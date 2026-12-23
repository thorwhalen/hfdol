# About this build

This documentation was built on **2026-12-23 16:49 UTC** from commit 22ef713 on branch main, for **hfdol 0.1.25** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.25) is ahead of the latest release on PyPI (0.1.24): these docs describe unreleased code.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 22ef713507f53ac22861ec9cd308c421dfee3a4e |
| Branch              | main                                     |
| Tags at this commit | 0.1.25                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/hfdol      |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/hfdol                                                              |
| Run          | 51386013510                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | e59c76f5be365c8fb4ed6ec810e4a14b8c8d29e9 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.30  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #536000                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.1.24, older than the documented version (0.1.25).

## Reproduce

```bash
git clone https://github.com/thorwhalen/hfdol && cd hfdol
git checkout 22ef713507f53ac22861ec9cd308c421dfee3a4e
pip install "epythet==0.2.30"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
