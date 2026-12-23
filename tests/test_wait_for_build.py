"""wait_for_build: only RUNNING is success; intermediate stages keep it polling."""

import types

import huggingface_hub
import pytest

from hfdol import deploy


def _fake_api(stages):
    stages = iter(stages)

    class _Api:
        def __init__(self, token=None):
            pass

        def space_info(self, repo_id):
            return types.SimpleNamespace(runtime=types.SimpleNamespace(stage=next(stages)))

    return _Api


def _wait(monkeypatch, stages):
    monkeypatch.setattr(huggingface_hub, "HfApi", _fake_api(stages))
    monkeypatch.setattr(deploy.time, "sleep", lambda s: None)
    return deploy.wait_for_build(
        "me/space", token="t", timeout=60, on_stage_change=lambda *a: None
    )


def test_running_building_keeps_polling_until_running(monkeypatch):
    result = _wait(monkeypatch, ["BUILDING", "RUNNING_BUILDING", "APP_STARTING", "RUNNING"])
    assert result.final_stage == "RUNNING" and result.succeeded


def test_running_building_alone_is_not_success():
    assert not deploy.BuildResult("RUNNING_BUILDING", 0).succeeded


@pytest.mark.parametrize(
    "stage", ["CONFIG_ERROR", "NO_APP_FILE", "PAUSED", "STOPPED", "BUILD_ERROR"]
)
def test_terminal_stages_stop_at_once(monkeypatch, stage):
    result = _wait(monkeypatch, ["BUILDING", stage, "RUNNING"])
    assert result.final_stage == stage
    assert not result.succeeded and not result.timed_out
