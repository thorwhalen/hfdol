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
        "ssh://git@github.com:22/owner/app.git",
        "https://github.com/owner/app?token=made-up#frag",
        "https://u:p@ss-made-up@github.com/owner/app",
    ],
)
def test_the_readme_links_the_repo_remote(script, tmp_path, remote):
    body = script.space_readme_body("App", repo_dir=_repo(tmp_path, remote), package="app")
    assert "- Source: https://github.com/owner/app\n" in body
    assert "your GitHub repo" not in body and "secret" not in body and "made-up" not in body


def test_no_remote_no_source_line(script, tmp_path):
    body = script.space_readme_body("App", repo_dir=_repo(tmp_path), package="app")
    assert "Source" not in body
    assert "https://pypi.org/project/app/" in body


def test_an_https_port_is_kept(script, tmp_path):
    repo = _repo(tmp_path, "https://git.example.com:8443/group/app.git")
    assert "- Source: https://git.example.com:8443/group/app\n" in script.space_readme_body(
        "App", repo_dir=repo, package="app"
    )


@pytest.mark.parametrize(
    "remote",
    [
        "a@made-up-token@github.com:owner/app",
        "me@laptop:/home/me/private/app.git",
        "ssh://root@10.0.0.5/srv/git/app",
        "me@box.example.org:/srv/git/app.git",
        "git@github.com:/owner/app.git",
    ],
)
def test_no_source_line_for_a_private_machine_or_a_mangled_remote(script, tmp_path, remote):
    body = script.space_readme_body("App", repo_dir=_repo(tmp_path, remote), package="app")
    assert "Source" not in body


def test_an_http_remote_with_a_port_stays_http(script, tmp_path):
    repo = _repo(tmp_path, "http://git.example.com:8080/group/app.GIT")
    assert "- Source: http://git.example.com:8080/group/app\n" in script.space_readme_body(
        "App", repo_dir=repo, package="app"
    )


@pytest.mark.parametrize(
    "remote",
    [
        "https://192.168.1.5/group/app.git",
        "http://localhost:3000/group/app",
        "https://gitlab/group/app",
        "https://git.corp.internal/group/app",
        "https://nas.local/group/app",
        "https://box.lan/group/app",
        "https://git.home.arpa/group/app",
        "https://[::1]/group/app",
        "https://nas.local./group/app",
        "https://localhost./group/app",
        "https://gitlab./group/app",
        "https://127.1/group/app",
        "https://192.168.1/group/app",
        "https://0x7f.0.0.1/group/app",
        "https://git.corp/group/app",
        "git@localhost.:group/app",
        "https://nas.localdomain/group/app",
        "https://box.tail1234.ts.net/group/app",
        "https://git.test/group/app",
        "https://nas.local\u3002/group/app",
        "https://[v1.fe80::a]/group/app",
    ],
)
def test_no_source_line_for_an_http_remote_on_a_private_host(script, tmp_path, remote):
    body = script.space_readme_body("App", repo_dir=_repo(tmp_path, remote), package="app")
    assert "Source" not in body


def test_a_path_parameter_is_dropped_and_a_malformed_remote_gives_no_line(script, tmp_path):
    repo = _repo(tmp_path, "https://github.com/owner/app;v=1")
    assert "- Source: https://github.com/owner/app\n" in script.space_readme_body(
        "App", repo_dir=repo, package="app"
    )
    repo = _repo(tmp_path / "c", "https://github.com/group;x/app")
    assert "- Source: https://github.com/group/app\n" in script.space_readme_body(
        "App", repo_dir=repo, package="app"
    )
    repo = _repo(tmp_path / "b", "https://[abc/owner/app")
    assert "Source" not in script.space_readme_body("App", repo_dir=repo, package="app")


def test_a_given_source_wins_and_none_leaves_the_line_out(script, tmp_path):
    repo = _repo(tmp_path, "https://github.com/owner/app.git")
    given = script.space_readme_body(
        "App", repo_dir=repo, package="app", source="https://example.org/mirror/app"
    )
    assert "- Source: https://example.org/mirror/app\n" in given
    assert "Source" not in script.space_readme_body(
        "App", repo_dir=repo, package="app", source=None
    )


def test_readme_keep_leaves_out_the_readme_only_when_the_space_has_one(script):
    class _Api:
        def __init__(self, has):
            self.has = has

        def file_exists(self, repo_id, filename, *, repo_type):
            assert (filename, repo_type) == ("README.md", "space")
            return self.has

    base = ("a/**",)
    assert script.upload_ignore_patterns(base, "keep", _Api(True), "me/s") == (*base, "README.md")
    assert script.upload_ignore_patterns(base, "keep", _Api(False), "me/s") == base
    assert script.upload_ignore_patterns(base, "write", _Api(True), "me/s") == base


@pytest.mark.parametrize(
    "options, message",
    [(["--source", "x", "--no-source"], "not allowed with"), (["--source", " "], "needs an address")],
)
def test_source_options_are_checked_before_anything_runs(script, monkeypatch, capsys, options, message):
    monkeypatch.setattr(
        "sys.argv", ["deploy", "--space", "a/b", "--repo", ".", "--package", "p", *options]
    )
    monkeypatch.setattr(script, "build_ui", lambda repo_dir: pytest.fail("ran"))
    with pytest.raises(SystemExit) as exit_:
        script.main()
    assert exit_.value.code == 2 and message in capsys.readouterr().err


def test_a_trailing_dot_and_empty_path_segments_are_dropped(script, tmp_path):
    repo = _repo(tmp_path, "https://github.com./owner//app/;x")
    assert "- Source: https://github.com/owner/app\n" in script.space_readme_body(
        "App", repo_dir=repo, package="app"
    )
