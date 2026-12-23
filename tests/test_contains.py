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
