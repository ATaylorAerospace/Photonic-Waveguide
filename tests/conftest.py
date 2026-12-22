"""Shared test fixtures."""
import pytest


@pytest.fixture(autouse=True)
def no_downloaded_dataset(tmp_path, monkeypatch):
    """Keep tests off a locally downloaded dataset.

    The storage readers prefer data/parquet_cache/dataset.parquet when it
    exists, so once the real dataset has been downloaded they would read it
    instead of each test's own fixture data.
    """
    empty = str(tmp_path / "no_parquet_cache")
    for module in ("mcp_server.storage.s3_dataset", "mcp_server.storage.s3_tables"):
        monkeypatch.setattr(f"{module}.PARQUET_LOCAL_CACHE_DIR", empty)
