"""Prepare the waveguide dataset as text documents for a Bedrock Knowledge Base.

Individual table rows make poor retrieval units, so the dataset is chunked
into Markdown documents — a fixed number of rows per document with the column
header repeated — plus one summary document with per-column statistics.
Upload the output directory with upload_s3.py and point the Knowledge Base
data source at that prefix.
"""
import json
import os

import pandas as pd

from src.config.agent_config import DATASET_PATH, KB_OUTPUT_DIR

DEFAULT_ROWS_PER_DOC = 200
TITLE = "SiN photonic waveguide loss & efficiency dataset"


def build_summary(df: pd.DataFrame) -> str:
    """Markdown overview: shape, numeric statistics and categorical value counts."""
    lines = [f"# {TITLE} — summary", "",
             f"{len(df):,} rows × {len(df.columns)} columns.", "",
             "## Columns", ""]
    lines += [f"- `{c}` ({dtype})" for c, dtype in df.dtypes.astype(str).items()]
    numeric = df.select_dtypes(include="number")
    if not numeric.empty:
        lines += ["", "## Numeric statistics", "",
                  "| column | min | mean | max |", "| --- | --- | --- | --- |"]
        lines += [f"| {c} | {numeric[c].min():.6g} | {numeric[c].mean():.6g} | {numeric[c].max():.6g} |"
                  for c in numeric.columns]
    categorical = df.select_dtypes(exclude="number")
    for c in categorical.columns:
        counts = df[c].value_counts().head(10)
        lines += ["", f"## `{c}` values", ""]
        lines += [f"- {value}: {count:,} rows" for value, count in counts.items()]
    return "\n".join(lines) + "\n"


def chunk_documents(df: pd.DataFrame, rows_per_doc: int = DEFAULT_ROWS_PER_DOC):
    """Yield (filename, markdown) pairs, each covering rows_per_doc rows."""
    for start in range(0, len(df), rows_per_doc):
        chunk = df.iloc[start:start + rows_per_doc]
        end = start + len(chunk) - 1
        body = chunk.to_csv(index=False)
        text = (f"# {TITLE} — rows {start}–{end}\n\n"
                f"Columns: {', '.join(df.columns)}\n\n```csv\n{body}```\n")
        yield f"rows_{start:06d}_{end:06d}.md", text


def prepare_kb_documents(
    dataset_path: str = DATASET_PATH,
    output_dir: str = KB_OUTPUT_DIR,
    rows_per_doc: int = DEFAULT_ROWS_PER_DOC,
) -> list[str]:
    """Write the summary and chunk documents to output_dir; return their paths."""
    if rows_per_doc < 1:
        raise ValueError("rows_per_doc must be at least 1")
    df = pd.read_csv(dataset_path)
    os.makedirs(output_dir, exist_ok=True)
    written = []

    summary_path = os.path.join(output_dir, "summary.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(build_summary(df))
    written.append(summary_path)

    for name, text in chunk_documents(df, rows_per_doc):
        path = os.path.join(output_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        written.append(path)

    manifest = {
        "source": dataset_path,
        "rows": int(len(df)),
        "rows_per_doc": rows_per_doc,
        "documents": [os.path.basename(p) for p in written],
    }
    manifest_path = os.path.join(output_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    written.append(manifest_path)
    return written


if __name__ == "__main__":
    paths = prepare_kb_documents()
    print(f"Wrote {len(paths)} knowledge-base documents to {os.path.dirname(paths[0])}")
