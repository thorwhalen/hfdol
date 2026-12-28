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



def test_deleting_is_terminal(monkeypatch):
    result = _wait(monkeypatch, ["DELETING", "RUNNING"])
    assert result.final_stage == "DELETING"
    assert not result.succeeded and not result.timed_out


@pytest.mark.parametrize("stale", ["RUNNING", "PAUSED", "STOPPED", "BUILD_ERROR"])
def test_a_stage_from_before_the_reboot_is_not_the_outcome(monkeypatch, stale):
    monkeypatch.setattr(
        huggingface_hub, "HfApi", _fake_api([stale, stale, "BUILDING", "RUNNING"])
    )
    monkeypatch.setattr(deploy.time, "sleep", lambda s: None)
    result = deploy.wait_for_build(
        "me/space", token="t", timeout=60, on_stage_change=lambda *a: None, stale_stage=stale
    )
    assert result.final_stage == "RUNNING" and result.succeeded
    assert "BUILDING" in result.stages_seen  # not the stage of before the reboot


def test_a_rebuild_that_fails_with_the_stale_stage_again_ends_the_wait(monkeypatch):
    monkeypatch.setattr(huggingface_hub, "HfApi", _fake_api(["CONFIG_ERROR"] * 10))
    monkeypatch.setattr(deploy.time, "sleep", lambda s: None)
    result = deploy.wait_for_build(
        "me/space", token="t", timeout=60, on_stage_change=lambda *a: None,
        stale_stage="CONFIG_ERROR", stale_polls=3,
    )
    assert result.final_stage == "CONFIG_ERROR" and not result.timed_out


def test_deploy_webapp_hands_the_stage_of_the_reboot_request_to_the_wait(monkeypatch):
    seen = {}
    monkeypatch.setattr(deploy, "create_or_update_space", lambda *a, **k: None)
    monkeypatch.setattr(deploy, "upload_app_dir", lambda *a, **k: None)
    monkeypatch.setattr(
        deploy, "factory_reboot", lambda *a, **k: types.SimpleNamespace(stage="PAUSED")
    )

    def wait(repo_id, **kwargs):
        seen.update(kwargs)
        return deploy.BuildResult("RUNNING", 0)

    monkeypatch.setattr(deploy, "wait_for_build", wait)
    deploy.deploy_webapp("me/space", ".", token="t")
    assert seen["stale_stage"] == "PAUSED"


@pytest.mark.parametrize("stage", [None, "SOME_NEW_STAGE"])
def test_a_stage_in_neither_set_keeps_polling(monkeypatch, stage):
    result = _wait(monkeypatch, [stage, "BUILDING", "RUNNING"])
    assert result.final_stage == "RUNNING"


def test_every_stage_of_huggingface_hub_is_classified():
    """A newer hub may add a stage: it keeps the wait polling, and this asks to decide."""
    import warnings

    from huggingface_hub import SpaceStage

    classified = deploy._SUCCEEDED_STAGES | deploy._FAILED_STAGES | deploy._INTERMEDIATE_STAGES
    unclassified = {s.value for s in SpaceStage} - classified
    if unclassified:
        warnings.warn(f"hub stages not classified in hfdol.deploy: {sorted(unclassified)}")


def test_factory_reboot_returns_the_runtime_of_the_request(monkeypatch):
    runtime = types.SimpleNamespace(stage="RUNNING")

    class _Api:
        def __init__(self, token=None):
            pass

        def restart_space(self, repo_id, factory_reboot=False):
            return runtime

    monkeypatch.setattr(huggingface_hub, "HfApi", _Api)
    assert deploy.factory_reboot("me/space", token="t") is runtime
