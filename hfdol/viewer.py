"""Look inside a Hugging Face dataset without downloading it: the dataset viewer.

The Hub's dataset viewer (``datasets-server.huggingface.co``) answers questions about a
dataset from metadata it has already computed: which configs and splits exist, the
schema and first rows of a split, per-column statistics, the Parquet files behind it,
and a Croissant record. That is enough to judge whether a dataset fits a need *before*
paying for the download.

This module is standard library only, so it imports in milliseconds and does not pull
``datasets`` or ``huggingface_hub``.

>>> url = _viewer_url('first-rows', dataset='a/b', config='default', split='train')
>>> url
'https://datasets-server.huggingface.co/first-rows?dataset=a%2Fb&config=default&split=train'

Network calls (not run as doctests)::

    search_datasets('llm pricing', limit=5)         # Hub search: list of dicts
    splits('labofsahil/LLM-Pricing-Data')           # [{'config': 'default', 'split': 'train', ...}]
    first_rows('labofsahil/LLM-Pricing-Data')       # {'features': [...], 'rows': [...]}
    statistics('labofsahil/LLM-Pricing-Data')       # per-column statistics
    croissant('labofsahil/LLM-Pricing-Data')        # Croissant 1.x JSON-LD record

A gated or private dataset needs a token: pass ``token=``, or set ``HF_TOKEN``.
"""

import json
import os
from urllib.parse import urlencode, quote
from urllib.request import Request, urlopen

VIEWER_ROOT = "https://datasets-server.huggingface.co"
HUB_API_ROOT = "https://huggingface.co/api"
DFLT_TIMEOUT_S = 30


class ViewerError(RuntimeError):
    """The dataset viewer answered with an error (unknown dataset, not ready, gated...)."""


def _viewer_url(endpoint: str, **params) -> str:
    query = urlencode({k: v for k, v in params.items() if v is not None})
    return f"{VIEWER_ROOT}/{endpoint}?{query}"


def _get_json(url: str, *, token: str | None = None, timeout: float = DFLT_TIMEOUT_S):
    token = token or os.environ.get("HF_TOKEN")
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urlopen(Request(url, headers=headers), timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:  # HTTPError carries the server's JSON error body
        body = getattr(e, "read", lambda: b"")()
        msg = body.decode("utf-8", "replace")[:500] if body else str(e)
        raise ViewerError(f"{url}: {msg}") from e
    if isinstance(data, dict) and "error" in data and len(data) <= 2:
        raise ViewerError(f"{url}: {data['error']}")
    return data


def search_datasets(
    query: str, *, limit: int = 20, sort: str | None = None, token: str | None = None
) -> list[dict]:
    """Search the Hub's datasets by text; each hit is the Hub's own JSON record.

    ``sort`` is a Hub sort key such as ``"downloads"`` or ``"likes"`` (descending).
    """
    params = {"search": query, "limit": limit}
    if sort:
        params.update(sort=sort, direction=-1)
    return _get_json(f"{HUB_API_ROOT}/datasets?{urlencode(params)}", token=token)


def is_valid(dataset: str, *, token: str | None = None) -> dict:
    """Which viewer features work for this dataset (``viewer``, ``preview``, ``search``...)."""
    return _get_json(_viewer_url("is-valid", dataset=dataset), token=token)


def splits(dataset: str, *, token: str | None = None) -> list[dict]:
    """The (config, split) pairs of a dataset."""
    return _get_json(_viewer_url("splits", dataset=dataset), token=token)["splits"]


def _resolve_split(dataset, config, split, token):
    if config and split:
        return config, split
    for s in splits(dataset, token=token):
        if (config is None or s["config"] == config) and (
            split is None or s["split"] == split
        ):
            return s["config"], s["split"]
    raise ViewerError(f"{dataset}: no split matches config={config!r} split={split!r}")


def info(dataset: str, *, config: str | None = None, token: str | None = None) -> dict:
    """Dataset info as computed by the viewer (features, sizes, description, licence...)."""
    return _get_json(_viewer_url("info", dataset=dataset, config=config), token=token)


def first_rows(
    dataset: str,
    *,
    config: str | None = None,
    split: str | None = None,
    token: str | None = None,
) -> dict:
    """Schema (``features``) and the first rows (up to 100) of one split.

    With no ``config``/``split`` the first split listed by :func:`splits` is used.
    """
    config, split = _resolve_split(dataset, config, split, token)
    url = _viewer_url("first-rows", dataset=dataset, config=config, split=split)
    return _get_json(url, token=token)


def rows(
    dataset: str,
    *,
    config: str | None = None,
    split: str | None = None,
    offset: int = 0,
    length: int = 100,
    token: str | None = None,
) -> dict:
    """A page of rows from anywhere in a split (``length`` at most 100)."""
    config, split = _resolve_split(dataset, config, split, token)
    url = _viewer_url(
        "rows",
        dataset=dataset,
        config=config,
        split=split,
        offset=offset,
        length=length,
    )
    return _get_json(url, token=token)


def statistics(
    dataset: str,
    *,
    config: str | None = None,
    split: str | None = None,
    token: str | None = None,
) -> dict:
    """Per-column statistics of one split (nulls, min/max/mean, histograms, frequencies)."""
    config, split = _resolve_split(dataset, config, split, token)
    url = _viewer_url("statistics", dataset=dataset, config=config, split=split)
    return _get_json(url, token=token)


def size(dataset: str, *, token: str | None = None) -> dict:
    """Row counts and byte sizes, per dataset, config and split."""
    return _get_json(_viewer_url("size", dataset=dataset), token=token)


def parquet_files(dataset: str, *, token: str | None = None) -> list[dict]:
    """The Parquet files the Hub converted the dataset to (URL, size, config, split).

    Their URLs can be range-read (DuckDB over ``https://``) to peek before downloading.
    """
    return _get_json(_viewer_url("parquet", dataset=dataset), token=token)[
        "parquet_files"
    ]


def croissant(dataset: str, *, token: str | None = None) -> dict:
    """The dataset's Croissant record (JSON-LD), as the Hub generates it."""
    return _get_json(
        f"{HUB_API_ROOT}/datasets/{quote(dataset, safe='/')}/croissant", token=token
    )
