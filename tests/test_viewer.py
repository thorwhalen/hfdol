"""The dataset viewer module: offline checks, plus one live call when asked for."""

import os
import subprocess
import sys

import pytest

from hfdol import viewer


def test_viewer_url_encodes_dataset_ids():
    url = viewer._viewer_url("splits", dataset="org/name", config=None)
    assert url == "https://datasets-server.huggingface.co/splits?dataset=org%2Fname"


def test_viewer_import_is_light():
    code = "import sys, hfdol.viewer; print('datasets' in sys.modules, 'huggingface_hub' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "False False", out.stderr


def test_lazy_names_still_resolve():
    import hfdol

    assert "datasets" in dir(hfdol) and "viewer" in dir(hfdol)
    with pytest.raises(AttributeError):
        hfdol.no_such_name


@pytest.mark.skipif(not os.environ.get("HFDOL_LIVE_TESTS"), reason="set HFDOL_LIVE_TESTS=1")
def test_first_rows_live():
    page = viewer.first_rows("labofsahil/LLM-Pricing-Data")
    assert page["features"] and page["rows"]
