# hfdol.viewer

Look inside a Hugging Face dataset without downloading it: the dataset viewer.

The Hub’s dataset viewer (`datasets-server.huggingface.co`) answers questions about a
dataset from metadata it has already computed: which configs and splits exist, the
schema and first rows of a split, per-column statistics, the Parquet files behind it,
and a Croissant record. That is enough to judge whether a dataset fits a need *before*
paying for the download.

This module is standard library only, so it imports in milliseconds and does not pull
`datasets` or `huggingface_hub`.

```pycon
>>> url = _viewer_url('first-rows', dataset='a/b', config='default', split='train')
>>> url
'https://datasets-server.huggingface.co/first-rows?dataset=a%2Fb&config=default&split=train'
```

Network calls (not run as doctests):

```default
search_datasets('llm pricing', limit=5)         # Hub search: list of dicts
splits('labofsahil/LLM-Pricing-Data')           # [{'config': 'default', 'split': 'train', ...}]
first_rows('labofsahil/LLM-Pricing-Data')       # {'features': [...], 'rows': [...]}
statistics('labofsahil/LLM-Pricing-Data')       # per-column statistics
croissant('labofsahil/LLM-Pricing-Data')        # Croissant 1.x JSON-LD record
```

A gated or private dataset needs a token: pass `token=`, or set `HF_TOKEN`.

### Functions

| [`croissant`](#hfdol.viewer.croissant)(dataset, \*[, token])                  | The dataset's Croissant record (JSON-LD), as the Hub generates it.                 |
|---------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------|
| [`first_rows`](#hfdol.viewer.first_rows)(dataset, \*[, config, split, token])  | Schema (`features`) and the first rows (up to 100) of one split.                   |
| [`info`](#hfdol.viewer.info)(dataset, \*[, config, token])               | Dataset info as computed by the viewer (features, sizes, description, licence...). |
| [`is_valid`](#hfdol.viewer.is_valid)(dataset, \*[, token])                   | Which viewer features work for this dataset (`viewer`, `preview`, `search`...).    |
| [`parquet_files`](#hfdol.viewer.parquet_files)(dataset, \*[, token])              | The Parquet files the Hub converted the dataset to (URL, size, config, split).     |
| [`rows`](#hfdol.viewer.rows)(dataset, \*[, config, split, offset, ...])  | A page of rows from anywhere in a split (`length` at most 100).                    |
| [`search_datasets`](#hfdol.viewer.search_datasets)(query, \*[, limit, sort, token]) | Search the Hub's datasets by text; each hit is the Hub's own JSON record.          |
| [`size`](#hfdol.viewer.size)(dataset, \*[, token])                       | Row counts and byte sizes, per dataset, config and split.                          |
| [`splits`](#hfdol.viewer.splits)(dataset, \*[, token])                     | The (config, split) pairs of a dataset.                                            |
| [`statistics`](#hfdol.viewer.statistics)(dataset, \*[, config, split, token])  | Per-column statistics of one split (nulls, min/max/mean, histograms, frequencies). |

### Exceptions

| [`ViewerError`](#hfdol.viewer.ViewerError)   | The dataset viewer answered with an error (unknown dataset, not ready, gated...).   |
|----------------------------------------------------------------|-------------------------------------------------------------------------------------|

### *exception* hfdol.viewer.ViewerError

Bases: [`RuntimeError`](https://docs.python.org/3/builtins/exceptions.html#RuntimeError)

The dataset viewer answered with an error (unknown dataset, not ready, gated…).

### hfdol.viewer.croissant(dataset, `*`, token=None)

The dataset’s Croissant record (JSON-LD), as the Hub generates it.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### hfdol.viewer.first_rows(dataset, `*`, config=None, split=None, token=None)

Schema (`features`) and the first rows (up to 100) of one split.

With no `config`/`split` the first split listed by [`splits()`](#hfdol.viewer.splits) is used.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### hfdol.viewer.info(dataset, `*`, config=None, token=None)

Dataset info as computed by the viewer (features, sizes, description, licence…).

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### hfdol.viewer.is_valid(dataset, `*`, token=None)

Which viewer features work for this dataset (`viewer`, `preview`, `search`…).

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### hfdol.viewer.parquet_files(dataset, `*`, token=None)

The Parquet files the Hub converted the dataset to (URL, size, config, split).

Their URLs can be range-read (DuckDB over `https://`) to peek before downloading.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### hfdol.viewer.rows(dataset, `*`, config=None, split=None, offset=0, length=100, token=None)

A page of rows from anywhere in a split (`length` at most 100).

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### hfdol.viewer.search_datasets(query, `*`, limit=20, sort=None, token=None)

Search the Hub’s datasets by text; each hit is the Hub’s own JSON record.

`sort` is a Hub sort key such as `"downloads"` or `"likes"` (descending).

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### hfdol.viewer.size(dataset, `*`, token=None)

Row counts and byte sizes, per dataset, config and split.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

### hfdol.viewer.splits(dataset, `*`, token=None)

The (config, split) pairs of a dataset.

* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)[[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)]

### hfdol.viewer.statistics(dataset, `*`, config=None, split=None, token=None)

Per-column statistics of one split (nulls, min/max/mean, histograms, frequencies).

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)
