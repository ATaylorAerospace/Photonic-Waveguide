"""Dataset loading, filtering, and query tools."""
import logging

import pandas as pd
from strands import tool

from mcp_server.storage.s3_dataset import S3DatasetReader
from mcp_server.storage.s3_tables import S3TablesQuery
from src.config.agent_config import DATASET_PATH

logger = logging.getLogger(__name__)

_dataset_reader = S3DatasetReader()
_s3_tables = S3TablesQuery()
_df_cache = None


def _load_dataset() -> pd.DataFrame:
    global _df_cache
    if _df_cache is None:
        try:
            _df_cache = _dataset_reader.to_pandas()
        except FileNotFoundError:
            _df_cache = pd.read_csv(DATASET_PATH)
    return _df_cache


@tool
def query_dataset(
    filters: dict | None = None, columns: list[str] | None = None,
    group_by: str | None = None, agg_func: str = "mean", limit: int = 50,
) -> list[dict]:
    """Query the 90K-row waveguide dataset with optional filtering and aggregation.

    Uses S3 Tables with predicate pushdown when available — filters are evaluated
    at the storage layer so only matching rows are read into memory.

    `filters` maps column names to the exact value to match; a column that does
    not exist in the dataset is an error rather than being ignored.
    """
    read_columns = (
        list(dict.fromkeys([*columns, group_by]))
        if (columns is not None and group_by is not None)
        else columns
    )
    try:
        import pyarrow.dataset as ds
        filter_expr = None
        if filters:
            exprs = []
            for col, val in filters.items():
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    exprs.append(ds.field(col) == val)
                else:
                    exprs.append(ds.field(col) == str(val))
            if exprs:
                filter_expr = exprs[0]
                for e in exprs[1:]:
                    filter_expr = filter_expr & e
        # When aggregating, pull all matching rows so group statistics cover the
        # full dataset — the row limit applies to the aggregated output only.
        query_limit = 100000 if group_by else limit
        df = _s3_tables.query(filter_expr=filter_expr, columns=read_columns, limit=query_limit)
        if group_by and group_by in df.columns:
            # The key column must not be aggregated too, or reset_index() fails
            # trying to insert it twice.
            numeric_cols = [c for c in df.select_dtypes(include="number").columns if c != group_by]
            df = df.groupby(group_by)[numeric_cols].agg(agg_func).reset_index()
        return df.head(limit).to_dict(orient="records")
    except Exception as e:
        logger.warning("S3 Tables query failed (%s); falling back to local dataset.", e)
    df = _load_dataset()
    if filters:
        unknown = [col for col in filters if col not in df.columns]
        if unknown:
            # Skipping them would hand back unfiltered rows as if they matched.
            raise ValueError(
                f"Unknown filter column(s) {unknown}. Available columns: {list(df.columns)}"
            )
        for col, val in filters.items():
            df = df[df[col] == val]
    if read_columns:
        df = df[[c for c in read_columns if c in df.columns]]
    if group_by and group_by in df.columns:
        numeric_cols = [c for c in df.select_dtypes(include="number").columns if c != group_by]
        df = df.groupby(group_by)[numeric_cols].agg(agg_func).reset_index()
    return df.head(limit).to_dict(orient="records")


@tool
def query_low_loss_waveguides(
    max_loss_db_cm: float = 2.0,
    polarization: str = "TE",
    columns: list[str] | None = None,
    limit: int = 50,
) -> list[dict]:
    """Find waveguides below a propagation loss threshold."""
    try:
        df = _s3_tables.query_low_loss(
            max_loss_db_cm=max_loss_db_cm,
            polarization=polarization,
            columns=columns,
            limit=limit,
        )
        return df.to_dict(orient="records")
    except Exception as e:
        logger.warning("S3 Tables query failed (%s); falling back to local dataset.", e)
        df = _load_dataset()
        mask = (df["propagation_loss_dB_cm"] < max_loss_db_cm)
        if "polarization" in df.columns:
            mask = mask & (df["polarization"] == polarization)
        df = df[mask]
        if columns:
            df = df[[c for c in columns if c in df.columns]]
        return df.head(limit).to_dict(orient="records")


@tool
def read_dataset_columns(columns: list[str], limit: int = 50) -> list[dict]:
    """Read specific columns from the dataset using Parquet columnar reads.

    Returns at most `limit` rows — the full dataset has ~90K rows, far more
    than an agent context can hold.
    """
    try:
        table = _dataset_reader.read_columns(columns, limit=limit)
        return table.to_pandas().to_dict(orient="records")
    except Exception as e:
        logger.warning("Columnar read failed (%s); falling back to local dataset.", e)
        df = _load_dataset()
        cols = [c for c in columns if c in df.columns]
        return df[cols].head(limit).to_dict(orient="records")
