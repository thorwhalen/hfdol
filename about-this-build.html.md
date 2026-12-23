# About this build

This documentation was built on **2026-12-23 15:48 UTC** from commit 751b1e4 on branch main, for **hfdol 0.1.23** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.23) is behind the latest release on PyPI (0.1.24): `pip install hfdol` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 751b1e4e187829c5257c15066813507e2730fdbb |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/hfdol      |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/hfdol                                                              |
| Run          | 51372903185                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 751b1e4e187829c5257c15066813507e2730fdbb (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.28  |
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

Latest release: 0.1.24, newer than the documented version (0.1.23).

## Reproduce

```bash
git clone https://github.com/thorwhalen/hfdol && cd hfdol
git checkout 751b1e4e187829c5257c15066813507e2730fdbb
pip install "epythet==0.2.28"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
