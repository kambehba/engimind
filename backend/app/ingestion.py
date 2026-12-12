import os
import shutil
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

IGNORED_DIRS = {
    ".git", ".hg", ".svn", ".venv", "venv", "env", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".tox", ".idea", ".vscode", "dist", "build",
}

LANGUAGES = {
    ".py": "Python", ".js": "JavaScript", ".jsx": "JavaScript", ".ts": "TypeScript",
    ".tsx": "TypeScript", ".java": "Java", ".cs": "C#", ".c": "C", ".h": "C",
    ".cpp": "C++", ".hpp": "C++", ".go": "Go", ".rs": "Rust", ".rb": "Ruby",
    ".php": "PHP", ".kt": "Kotlin", ".swift": "Swift", ".scala": "Scala",
    ".sh": "Shell", ".ps1": "PowerShell", ".sql": "SQL", ".html": "HTML",
    ".css": "CSS", ".scss": "CSS", ".json": "JSON", ".yaml": "YAML", ".yml": "YAML",
    ".toml": "TOML", ".xml": "XML", ".md": "Markdown", ".txt": "Text",
}

GIT_URL_PREFIXES = ("https://", "http://", "ssh://", "git@")
CLONE_TIMEOUT_SECS = 300
CHUNK_SIZE = 1024 * 1024


class IngestionError(Exception):
    pass


def is_git_url(source: str) -> bool:
    return source.startswith(GIT_URL_PREFIXES)


@contextmanager
def open_repository(source: str) -> Iterator[Path]:
    """Yield a local folder for `source`, which is a local path or a git URL.

    Git URLs are shallow-cloned into a temporary folder that is deleted afterwards.
    """
    if not is_git_url(source):
        root = Path(source).expanduser()
        if not root.is_dir():
            raise IngestionError(f"Folder not found: {source}")
        yield root.resolve()
        return

    tmp = Path(tempfile.mkdtemp(prefix="engimind-"))
    try:
        target = tmp / "repo"
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", "--quiet", "--", source, str(target)],
                check=True,
                capture_output=True,
                text=True,
                timeout=CLONE_TIMEOUT_SECS,
            )
        except FileNotFoundError as exc:
            raise IngestionError("git is not installed or not on PATH") from exc
        except subprocess.TimeoutExpired as exc:
            raise IngestionError(f"Cloning timed out after {CLONE_TIMEOUT_SECS}s") from exc
        except subprocess.CalledProcessError as exc:
            raise IngestionError(f"git clone failed: {exc.stderr.strip()}") from exc
        yield target
    finally:
        _remove_tree(tmp)


def _remove_tree(path: Path) -> None:
    # Git marks object files read-only, which blocks deletion on Windows.
    def make_writable_and_retry(func, target, _exc):
        os.chmod(target, stat.S_IWRITE)
        func(target)

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=make_writable_and_retry)
    else:
        shutil.rmtree(path, onerror=make_writable_and_retry)


def iter_files(root: Path) -> Iterator[Path]:
    # Symlinks are skipped so a repository cannot point the scan outside its own tree.
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        for name in sorted(filenames):
            path = Path(dirpath, name)
            if not path.is_symlink() and path.is_file():
                yield path


def count_lines(path: Path) -> int | None:
    """Count lines in chunks so large files are never fully loaded; returns None for binary files."""
    lines = 0
    last_byte = b""
    try:
        with path.open("rb") as f:
            first = True
            while chunk := f.read(CHUNK_SIZE):
                if first and b"\0" in chunk[:8192]:
                    return None
                first = False
                lines += chunk.count(b"\n")
                last_byte = chunk[-1:]
    except OSError:
        return None
    return lines + (1 if last_byte and last_byte != b"\n" else 0)


def build_inventory(root: Path) -> dict:
    files = []
    languages: dict[str, dict] = {}
    for path in iter_files(root):
        language = LANGUAGES.get(path.suffix.lower(), "Other")
        size = path.stat().st_size
        lines = count_lines(path)
        files.append({
            "path": path.relative_to(root).as_posix(),
            "language": language,
            "size_bytes": size,
            "lines": lines,
        })
        stats = languages.setdefault(language, {"files": 0, "lines": 0, "size_bytes": 0})
        stats["files"] += 1
        stats["lines"] += lines or 0
        stats["size_bytes"] += size

    return {
        "total_files": len(files),
        "total_lines": sum(f["lines"] or 0 for f in files),
        "languages": dict(sorted(languages.items(), key=lambda kv: -kv[1]["files"])),
        "files": files,
    }
