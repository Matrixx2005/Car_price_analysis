"""Optional UI smoke tests: install requirements-ui.txt to run these."""
import pandas as pd
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from result_viewer import PAGES, ROOT


def test_every_page_renders_without_dataset_access(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Viewer must not open parquet datasets")

    monkeypatch.setattr(pd, "read_parquet", forbidden)
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    for page in PAGES:
        app.sidebar.radio[0].set_value(page).run()
        assert not app.exception
        assert len(app.dataframe) == 1
        assert not app.warning


def test_search_is_literal_and_handles_empty_result():
    app = AppTest.from_file(str(ROOT / "app.py")).run()
    app.text_input[0].set_value("[no such literal value").run()
    assert not app.exception
    assert app.dataframe[0].value.empty
