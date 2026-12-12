import subprocess
import textwrap

import pytest
from fastapi.testclient import TestClient

from app import ingestion
from app.main import app

client = TestClient(app)


@pytest.fixture
def sample_repo(tmp_path):
    repo = tmp_path / "sample"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "service.py").write_text(textwrap.dedent('''
        import os
        import requests
        from pkg import helpers
        from .helpers import add


        class Greeter(Base):
            """Says hello."""

            def greet(self, name):
                return f"hi {name}"

            async def fetch(self, url):
                return requests.get(url)


        def main():
            print(add(1, 2), os.getcwd())
    '''))
    (repo / "pkg" / "helpers.py").write_text("def add(a, b):\n    return a + b\n")
    (repo / "broken.py").write_text("def oops(:\n")
    (repo / "README.md").write_text("# Sample\n")
    (repo / "requirements.txt").write_text("requests==2.32.3\n# comment\nfastapi>=0.100\n")
    (repo / "package.json").write_text('{"dependencies": {"react": "^18.0.0"}}')
    (repo / "node_modules" / "lib").mkdir(parents=True)
    (repo / "node_modules" / "lib" / "index.js").write_text("module.exports = 1;\n")
    return repo


def test_inventory_local_path(sample_repo):
    response = client.post("/repos/inventory", json={"source": str(sample_repo)})
    assert response.status_code == 200
    inventory = response.json()["inventory"]

    paths = {f["path"] for f in inventory["files"]}
    assert "pkg/service.py" in paths
    assert "README.md" in paths
    assert not any(p.startswith("node_modules/") for p in paths)
    assert inventory["languages"]["Python"]["files"] == 4
    helpers = next(f for f in inventory["files"] if f["path"] == "pkg/helpers.py")
    assert helpers["lines"] == 2


def test_analyze_extracts_code_structure(sample_repo):
    response = client.post("/repos/analyze", json={"source": str(sample_repo)})
    assert response.status_code == 200
    intel = response.json()["code_intelligence"]

    service = next(m for m in intel["modules"] if m["path"] == "pkg/service.py")
    greeter = service["classes"][0]
    assert greeter["name"] == "Greeter"
    assert greeter["bases"] == ["Base"]
    assert greeter["docstring"] == "Says hello."
    assert [m["name"] for m in greeter["methods"]] == ["greet", "fetch"]
    assert greeter["methods"][1]["async"] is True
    assert [f["name"] for f in service["functions"]] == ["main"]

    kinds = {(i["module"], i["level"]): i["kind"] for i in service["imports"]}
    assert kinds[("os", 0)] == "stdlib"
    assert kinds[("requests", 0)] == "third_party"
    assert kinds[("pkg", 0)] == "internal"
    assert kinds[("helpers", 1)] == "internal"

    assert intel["third_party_imports"] == ["requests"]
    assert intel["summary"]["parse_errors"] == 1
    manifests = {m["path"]: m["dependencies"] for m in intel["declared_dependencies"]}
    assert manifests["requirements.txt"] == ["requests==2.32.3", "fastapi>=0.100"]
    assert manifests["package.json"] == ["react@^18.0.0"]


def test_missing_folder_returns_400(tmp_path):
    response = client.post("/repos/inventory", json={"source": str(tmp_path / "nope")})
    assert response.status_code == 400
    assert "Folder not found" in response.json()["detail"]


def _git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_git_url_is_cloned_and_cleaned_up(sample_repo, tmp_path, monkeypatch):
    _git("init", "-q", cwd=sample_repo)
    _git("add", ".", cwd=sample_repo)
    _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init", cwd=sample_repo)
    monkeypatch.setattr(ingestion, "GIT_URL_PREFIXES", ingestion.GIT_URL_PREFIXES + ("file://",))

    clone_dirs = []
    real_mkdtemp = ingestion.tempfile.mkdtemp

    def tracking_mkdtemp(**kwargs):
        path = real_mkdtemp(dir=tmp_path, **kwargs)
        clone_dirs.append(path)
        return path

    monkeypatch.setattr(ingestion.tempfile, "mkdtemp", tracking_mkdtemp)

    response = client.post("/repos/analyze", json={"source": sample_repo.as_uri()})
    assert response.status_code == 200
    assert response.json()["code_intelligence"]["summary"]["classes"] == 1
    assert clone_dirs and not any(ingestion.Path(d).exists() for d in clone_dirs)


def test_bad_git_url_returns_400(tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion, "GIT_URL_PREFIXES", ingestion.GIT_URL_PREFIXES + ("file://",))
    response = client.post("/repos/inventory", json={"source": (tmp_path / "missing").as_uri()})
    assert response.status_code == 400
    assert "git clone failed" in response.json()["detail"]


def test_symlinks_are_not_followed(sample_repo, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text("class Secret:\n    pass\n")
    (outside / "requirements.txt").write_text("leaked==1.0\n")
    (sample_repo / "linked.py").symlink_to(outside / "secret.py")
    (sample_repo / "linked_dir").symlink_to(outside, target_is_directory=True)

    response = client.post("/repos/analyze", json={"source": str(sample_repo)})
    assert response.status_code == 200
    body = response.json()
    paths = {f["path"] for f in body["inventory"]["files"]}
    assert "linked.py" not in paths
    assert not any(p.startswith("linked_dir/") for p in paths)
    assert body["code_intelligence"]["summary"]["classes"] == 1


def test_count_lines_streams_in_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion, "CHUNK_SIZE", 4)
    text = tmp_path / "a.txt"
    text.write_bytes(b"one\ntwo\nthree")
    assert ingestion.count_lines(text) == 3
    text.write_bytes(b"one\ntwo\n")
    assert ingestion.count_lines(text) == 2
    empty = tmp_path / "empty.txt"
    empty.write_bytes(b"")
    assert ingestion.count_lines(empty) == 0
    binary = tmp_path / "b.bin"
    binary.write_bytes(b"ab\0cd\n")
    assert ingestion.count_lines(binary) is None


def test_malformed_and_unreadable_files_do_not_abort_analysis(sample_repo, monkeypatch):
    (sample_repo / "package.json").write_text('{"dependencies": null}')
    unreadable = sample_repo / "pkg" / "locked.py"
    unreadable.write_text("x = 1\n")

    from pathlib import Path
    real_read_text = Path.read_text

    def fake_read_text(self, *args, **kwargs):
        if self.name in ("locked.py", "requirements.txt"):
            raise PermissionError("denied")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fake_read_text)

    response = client.post("/repos/analyze", json={"source": str(sample_repo)})
    assert response.status_code == 200
    intel = response.json()["code_intelligence"]
    locked = next(m for m in intel["modules"] if m["path"] == "pkg/locked.py")
    assert "PermissionError" in locked["error"]
    manifests = {m["path"]: m for m in intel["declared_dependencies"]}
    assert "error" in manifests["package.json"]
    assert "PermissionError" in manifests["requirements.txt"]["error"]
    assert intel["summary"]["classes"] == 1


def test_module_inside_package_does_not_shadow_third_party_import(tmp_path):
    repo = tmp_path / "repo"
    (repo / "myapp").mkdir(parents=True)
    (repo / "myapp" / "__init__.py").write_text("")
    (repo / "myapp" / "requests.py").write_text("")
    (repo / "myapp" / "cli.py").write_text("import requests\nimport myapp.requests\n")

    response = client.post("/repos/analyze", json={"source": str(repo)})
    intel = response.json()["code_intelligence"]
    cli = next(m for m in intel["modules"] if m["path"] == "myapp/cli.py")
    assert [i["kind"] for i in cli["imports"]] == ["third_party", "internal"]
    assert intel["third_party_imports"] == ["requests"]


def test_root_level_namespace_package_is_internal(tmp_path):
    repo = tmp_path / "repo"
    (repo / "nspkg").mkdir(parents=True)
    (repo / "nspkg" / "util.py").write_text("")
    (repo / "main.py").write_text("import nspkg.util\n")

    response = client.post("/repos/analyze", json={"source": str(repo)})
    intel = response.json()["code_intelligence"]
    main = next(m for m in intel["modules"] if m["path"] == "main.py")
    assert main["imports"][0]["kind"] == "internal"
    assert intel["third_party_imports"] == []
