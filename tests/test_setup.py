"""Smoke test: the environment has every library the project needs."""
import importlib
import sys

import pytest

LIBS = ["pandas", "duckdb", "pyarrow", "sklearn", "lightgbm", "shap", "networkx",
        "fastapi", "pydantic", "streamlit", "rank_bm25", "ollama"]


def test_python_version():
    # LightGBM/SHAP wheels lag new Python releases, so we pin 3.11 (vault/Milestones/01 Setup & data cleaning.md).
    assert sys.version_info[:2] == (3, 11)


@pytest.mark.parametrize("name", LIBS)
def test_library_imports(name):
    importlib.import_module(name)
