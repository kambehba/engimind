import ast
import json
import re
import sys
from pathlib import Path

from app.ingestion import iter_files

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    tomllib = None

STDLIB_MODULES = set(sys.stdlib_module_names)


def _decorator_names(node: ast.AST) -> list[str]:
    return [ast.unparse(d) for d in getattr(node, "decorator_list", [])]


def _function_info(node: ast.FunctionDef | ast.AsyncFunctionDef) -> dict:
    return {
        "name": node.name,
        "line": node.lineno,
        "async": isinstance(node, ast.AsyncFunctionDef),
        "args": [a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs],
        "decorators": _decorator_names(node),
        "docstring": ast.get_docstring(node),
    }


def _class_info(node: ast.ClassDef) -> dict:
    return {
        "name": node.name,
        "line": node.lineno,
        "bases": [ast.unparse(b) for b in node.bases],
        "decorators": _decorator_names(node),
        "docstring": ast.get_docstring(node),
        "methods": [
            _function_info(child)
            for child in node.body
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
        ],
    }


def _imports(tree: ast.Module) -> list[dict]:
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append({"module": alias.name, "names": [], "level": 0, "line": node.lineno})
        elif isinstance(node, ast.ImportFrom):
            imports.append({
                "module": node.module or "",
                "names": [alias.name for alias in node.names],
                "level": node.level,
                "line": node.lineno,
            })
    return imports


def _local_top_level_names(root: Path, py_files: list[Path]) -> set[str]:
    """Names importable as top-level modules: the outermost package (a folder chain with
    __init__.py) containing each file, or the file's own name when it is not in a package,
    plus each file's root-level folder."""
    names = set()
    for path in py_files:
        top = path.with_suffix("") if path.name != "__init__.py" else path.parent
        while top.parent != root and (top.parent / "__init__.py").is_file():
            top = top.parent
        names.add(top.name)
        # Folders at the repo root are importable even without __init__.py (namespace packages).
        names.add(path.relative_to(root).parts[0].removesuffix(".py"))
    return names


def classify_import(module: str, level: int, local_names: set[str]) -> str:
    if level > 0:
        return "internal"
    top = module.split(".")[0]
    if top in local_names:
        return "internal"
    if top in STDLIB_MODULES:
        return "stdlib"
    return "third_party"


def analyze_python_file(path: Path, root: Path, local_names: set[str]) -> dict:
    rel = path.relative_to(root).as_posix()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=rel)
    except SyntaxError as exc:
        return {"path": rel, "error": f"SyntaxError: {exc.msg} (line {exc.lineno})"}
    except (OSError, ValueError) as exc:
        return {"path": rel, "error": f"{type(exc).__name__}: {exc}"}

    imports = _imports(tree)
    for imp in imports:
        imp["kind"] = classify_import(imp["module"], imp["level"], local_names)

    return {
        "path": rel,
        "classes": [_class_info(n) for n in tree.body if isinstance(n, ast.ClassDef)],
        "functions": [
            _function_info(n) for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ],
        "imports": imports,
    }


def _parse_requirements(path: Path) -> list[str]:
    deps = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        deps.append(line)
    return deps


def _parse_pyproject(path: Path) -> list[str]:
    if tomllib is None:
        return []
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError):
        return []
    deps = list(data.get("project", {}).get("dependencies", []))
    for group in data.get("project", {}).get("optional-dependencies", {}).values():
        deps.extend(group)
    poetry = data.get("tool", {}).get("poetry", {}).get("dependencies", {})
    deps.extend(f"{name} {spec}" if isinstance(spec, str) else name for name, spec in poetry.items() if name != "python")
    return deps


def _parse_package_json(path: Path) -> list[str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return []
    deps = []
    for section in ("dependencies", "devDependencies"):
        deps.extend(f"{name}@{version}" for name, version in data.get(section, {}).items())
    return deps


MANIFEST_PARSERS = {
    "requirements.txt": _parse_requirements,
    "pyproject.toml": _parse_pyproject,
    "package.json": _parse_package_json,
}


def declared_dependencies(root: Path) -> list[dict]:
    manifests = []
    for path in iter_files(root):
        parser = MANIFEST_PARSERS.get(path.name)
        if parser is None and re.fullmatch(r"requirements.*\.txt", path.name):
            parser = _parse_requirements
        if not parser:
            continue
        rel = path.relative_to(root).as_posix()
        try:
            manifests.append({"path": rel, "dependencies": parser(path)})
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            manifests.append({"path": rel, "dependencies": [], "error": f"{type(exc).__name__}: {exc}"})
    return manifests


def analyze_code(root: Path) -> dict:
    py_files = [p for p in iter_files(root) if p.suffix == ".py"]
    local_names = _local_top_level_names(root, py_files)
    modules = [analyze_python_file(p, root, local_names) for p in py_files]

    third_party = sorted({
        imp["module"].split(".")[0]
        for m in modules
        for imp in m.get("imports", [])
        if imp["kind"] == "third_party"
    })

    return {
        "summary": {
            "python_files": len(modules),
            "classes": sum(len(m.get("classes", [])) for m in modules),
            "methods": sum(len(c["methods"]) for m in modules for c in m.get("classes", [])),
            "functions": sum(len(m.get("functions", [])) for m in modules),
            "imports": sum(len(m.get("imports", [])) for m in modules),
            "parse_errors": sum(1 for m in modules if "error" in m),
        },
        "third_party_imports": third_party,
        "declared_dependencies": declared_dependencies(root),
        "modules": modules,
    }
