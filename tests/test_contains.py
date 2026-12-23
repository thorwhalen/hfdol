"""``key in mapping`` checks the local cache; it never downloads."""

import pytest

from hfdol import base


@pytest.fixture
def local_datasets(monkeypatch):
    monkeypatch.setattr(base, "list_local_repos", lambda repo_type: ["me/cached"])
    store = base.HfDatasets()
    loads = []
    store.loader_func = lambda key: loads.append(key)  # would download
    return store, loads


def test_in_is_membership_in_the_local_keys(local_datasets):
    store, loads = local_datasets
    assert "me/cached" in store
    assert "me/not-cached" not in store
    assert loads == []  # nothing was loaded to answer


def test_in_with_a_key_that_is_no_repo_id(local_datasets):
    store, loads = local_datasets
    assert 42 not in store
    assert loads == []


def test_in_before_anything_was_downloaded(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "no-cache-yet"))
    monkeypatch.setattr(base, "scan_cache_dir", _scan_missing_cache(tmp_path))
    store = base.HfDatasets()
    assert "me/anything" not in store
    assert list(store) == [] and len(store) == 0


def _scan_missing_cache(tmp_path):
    from huggingface_hub import scan_cache_dir

    return lambda: scan_cache_dir(tmp_path / "no-cache-yet")
