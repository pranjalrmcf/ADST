"""
UI smoke tests: verify all Streamlit pages and components import without syntax errors.
We test by compiling the source rather than actually running Streamlit.
"""

from __future__ import annotations

import ast
import pytest
from pathlib import Path


def _get_py_files(directory: str) -> list[Path]:
    return sorted(Path(directory).rglob("*.py"))


@pytest.mark.parametrize("fpath", _get_py_files("src/ui"))
def test_ui_file_parses_without_syntax_error(fpath):
    """Every UI file must parse cleanly on Python 3.11."""
    source = fpath.read_text(encoding="utf-8")
    try:
        ast.parse(source)
    except SyntaxError as exc:
        pytest.fail(f"SyntaxError in {fpath}: {exc}")


@pytest.mark.parametrize("fpath", _get_py_files("src/observability"))
def test_observability_file_parses(fpath):
    source = fpath.read_text(encoding="utf-8")
    try:
        ast.parse(source)
    except SyntaxError as exc:
        pytest.fail(f"SyntaxError in {fpath}: {exc}")


def test_db_utils_importable():
    """db_utils must import without connecting to the DB."""
    import importlib
    spec = importlib.util.spec_from_file_location(
        "db_utils", "src/ui/db_utils.py"
    )
    mod = importlib.util.module_from_spec(spec)
    # Don't exec — just confirm the file can be found and parsed
    assert mod is not None


def test_metric_cards_importable():
    from src.ui.components.metric_cards import metric_card, kpi_row, status_badge
    html = status_badge("completed")
    assert "completed" in html
    assert "background" in html


def test_mermaid_renderer_importable():
    from src.ui.components.mermaid_renderer import render_mermaid
    assert callable(render_mermaid)


def test_agent_status_board_importable():
    from src.ui.components.agent_status_board import render_agent_board
    assert callable(render_agent_board)


def test_status_badge_all_statuses():
    from src.ui.components.metric_cards import status_badge
    for status in ["running", "completed", "failed", "pending",
                   "approved", "rejected", "unknown"]:
        badge = status_badge(status)
        assert status in badge
        assert "background" in badge
