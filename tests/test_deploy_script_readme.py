"""The deploy script's Space README names the real source, never a placeholder."""

import importlib.util
import subprocess
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / ".claude/skills/hf-space-deploy/scripts/deploy_webapp.py"
)


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location("deploy_webapp_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _repo(tmp_path, remote=None):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    if remote:
        subprocess.run(
            ["git", "-C", str(tmp_path), "remote", "add", "origin", remote], check=True
        )
    return tmp_path


@pytest.mark.parametrize(
    "remote",
    [
        "git@github.com:owner/app.git",
        "https://github.com/owner/app.git",
        "https://user:secret@github.com/owner/app",
        "ssh://git@github.com/owner/app.git",
    ],
)
def test_the_readme_links_the_repo_remote(script, tmp_path, remote):
    body = script.space_readme_body("App", repo_dir=_repo(tmp_path, remote), package="app")
    assert "- Source: https://github.com/owner/app\n" in body
    assert "your GitHub repo" not in body and "secret" not in body


def test_no_remote_no_source_line(script, tmp_path):
    body = script.space_readme_body("App", repo_dir=_repo(tmp_path), package="app")
    assert "Source" not in body
    assert "https://pypi.org/project/app/" in body
