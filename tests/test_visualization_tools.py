"""Tests for the chart tool (headless matplotlib)."""
import os

import pytest

pytest.importorskip("strands")
pytest.importorskip("matplotlib")

from src.tools import visualization_tools  # noqa: E402

ROWS = [
    {"deposition_method": "LPCVD", "propagation_loss_dB_cm": 0.35, "height_nm": 350},
    {"deposition_method": "PECVD", "propagation_loss_dB_cm": 0.20, "height_nm": 350},
    {"deposition_method": "Sputtering", "propagation_loss_dB_cm": 0.27, "height_nm": 400},
]


@pytest.fixture(autouse=True)
def chart_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(visualization_tools, "CHART_OUTPUT_DIR", str(tmp_path))
    return tmp_path


def _is_png(path: str) -> bool:
    with open(path, "rb") as f:
        return f.read(8) == b"\x89PNG\r\n\x1a\n"


def test_bar_chart_defaults_to_first_and_first_numeric_columns(chart_dir):
    out = visualization_tools.plot_chart(ROWS)
    assert out["x_column"] == "deposition_method"
    assert out["y_column"] == "propagation_loss_dB_cm"
    assert out["data_points"] == 3
    assert os.path.dirname(out["chart_path"]) == str(chart_dir)
    assert _is_png(out["chart_path"])


@pytest.mark.parametrize("chart_type", ["line", "scatter", "hist"])
def test_other_chart_types_render(chart_type):
    out = visualization_tools.plot_chart(
        ROWS, chart_type=chart_type, x_column="height_nm", y_column="propagation_loss_dB_cm",
        title="Loss by height",
    )
    assert out["chart_type"] == chart_type
    assert out["title"] == "Loss by height"
    assert _is_png(out["chart_path"])


def test_same_request_reuses_the_same_file():
    first = visualization_tools.plot_chart(ROWS, title="t")
    second = visualization_tools.plot_chart(ROWS, title="t")
    assert first["chart_path"] == second["chart_path"]


def test_errors_are_reported_not_raised():
    assert "error" in visualization_tools.plot_chart([])
    assert "error" in visualization_tools.plot_chart(ROWS, chart_type="pie")
    assert "error" in visualization_tools.plot_chart(ROWS, x_column="missing")
