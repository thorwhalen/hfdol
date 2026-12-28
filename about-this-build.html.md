# About this build

This documentation was built on **2026-12-28 05:54 UTC** from commit 349f4d5 on branch main, for **hfdol 0.1.26** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.26) is behind the latest release on PyPI (0.1.27): `pip install hfdol` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 349f4d529bf1b4edff9dd6227ec73b5590c94776 |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/hfdol      |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/hfdol                                                              |
| Run          | 52235048076                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 349f4d529bf1b4edff9dd6227ec73b5590c94776 (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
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

Latest release: 0.1.27, newer than the documented version (0.1.26).

## Reproduce

```bash
git clone https://github.com/thorwhalen/hfdol && cd hfdol
git checkout 349f4d529bf1b4edff9dd6227ec73b5590c94776
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
