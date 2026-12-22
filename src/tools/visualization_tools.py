"""Chart and plot generation tools."""
import hashlib
import json
import os

import matplotlib

matplotlib.use("Agg")  # headless rendering; must be set before pyplot is imported
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from strands import tool  # noqa: E402

from src.config.agent_config import CHART_OUTPUT_DIR  # noqa: E402

SUPPORTED_CHARTS = ("bar", "line", "scatter", "hist")


@tool
def plot_chart(
    data: list[dict], chart_type: str = "bar",
    x_column: str = "", y_column: str = "", title: str = "",
) -> dict:
    """Render a chart from tabular rows to a PNG file and return its path.

    Args:
        data: Rows as dicts, e.g. the output of query_dataset.
        chart_type: "bar", "line", "scatter", or "hist" (histogram of x_column).
        x_column: Column for the x axis; defaults to the first column.
        y_column: Column for the y axis; defaults to the first numeric column other than x.
        title: Chart title; defaults to "<y> vs <x>".
    """
    if not data:
        return {"error": "No data to plot."}
    if chart_type not in SUPPORTED_CHARTS:
        return {"error": f"Unsupported chart_type '{chart_type}'. Supported: {list(SUPPORTED_CHARTS)}"}

    df = pd.DataFrame(data)
    x = x_column or str(df.columns[0])
    if x not in df.columns:
        return {"error": f"Column '{x}' not found. Available: {list(df.columns)}"}
    if chart_type == "hist":
        y = None
    else:
        numeric = [c for c in df.select_dtypes(include="number").columns if c != x]
        y = y_column or (numeric[0] if numeric else None)
        if y is None or y not in df.columns:
            return {"error": f"No numeric y column to plot against '{x}'. Available: {list(df.columns)}"}

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=120)
    if chart_type == "bar":
        ax.bar(df[x].astype(str), df[y])
        if len(df) > 8:
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    elif chart_type == "line":
        ax.plot(df[x], df[y], marker="o")
    elif chart_type == "scatter":
        ax.scatter(df[x], df[y], s=14, alpha=0.8)
    else:
        ax.hist(pd.to_numeric(df[x], errors="coerce").dropna(), bins=30)
    ax.set_xlabel(x)
    ax.set_ylabel(y if y else "count")
    ax.set_title(title or (f"{y} vs {x}" if y else f"Distribution of {x}"))
    ax.grid(alpha=0.3)
    fig.tight_layout()

    os.makedirs(CHART_OUTPUT_DIR, exist_ok=True)
    digest = hashlib.sha256(
        json.dumps([data, chart_type, x, y, title], sort_keys=True, default=str).encode()
    ).hexdigest()[:12]
    path = os.path.join(CHART_OUTPUT_DIR, f"chart_{chart_type}_{digest}.png")
    fig.savefig(path)
    plt.close(fig)
    return {
        "chart_path": path,
        "chart_type": chart_type,
        "x_column": x,
        "y_column": y,
        "data_points": int(len(df)),
        "title": ax.get_title(),
    }
