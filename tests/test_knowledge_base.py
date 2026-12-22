"""Tests for knowledge-base document preparation and upload (no AWS)."""
import json
import os

import pandas as pd
import pytest

from src.knowledge_base.prepare_kb import prepare_kb_documents
from src.knowledge_base.upload_s3 import upload_directory


@pytest.fixture
def dataset_csv(tmp_path):
    df = pd.DataFrame({
        "width_um": [1.0, 1.5, 2.0, 2.5, 3.0],
        "height_nm": [300, 400, 500, 400, 300],
        "deposition_method": ["LPCVD", "PECVD", "LPCVD", "Sputtering", "LPCVD"],
        "propagation_loss_dB_cm": [0.5, 0.3, 0.2, 0.4, 0.1],
    })
    path = tmp_path / "ds.csv"
    df.to_csv(path, index=False)
    return str(path)


def test_prepare_writes_summary_chunks_and_manifest(dataset_csv, tmp_path):
    out_dir = tmp_path / "kb"
    paths = prepare_kb_documents(dataset_csv, str(out_dir), rows_per_doc=2)
    names = sorted(os.path.basename(p) for p in paths)
    assert names == sorted([
        "summary.md", "rows_000000_000001.md", "rows_000002_000003.md",
        "rows_000004_000004.md", "manifest.json",
    ])
    summary = (out_dir / "summary.md").read_text()
    assert "5 rows × 4 columns" in summary
    assert "LPCVD: 3 rows" in summary
    chunk = (out_dir / "rows_000000_000001.md").read_text()
    assert "width_um,height_nm,deposition_method,propagation_loss_dB_cm" in chunk
    assert chunk.count("\n1.0,") + chunk.count("\n1.5,") == 2
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["rows"] == 5 and manifest["rows_per_doc"] == 2


def test_prepare_rejects_invalid_chunk_size(dataset_csv, tmp_path):
    with pytest.raises(ValueError):
        prepare_kb_documents(dataset_csv, str(tmp_path / "kb"), rows_per_doc=0)


class _FakeS3Client:
    def __init__(self):
        self.calls = []

    def upload_file(self, filename, bucket, key, ExtraArgs=None):
        self.calls.append((os.path.basename(filename), bucket, key, ExtraArgs["ContentType"]))


def test_upload_directory_uploads_every_file_under_prefix(dataset_csv, tmp_path):
    out_dir = tmp_path / "kb"
    prepare_kb_documents(dataset_csv, str(out_dir), rows_per_doc=5)
    client = _FakeS3Client()
    keys = upload_directory(str(out_dir), bucket="kb-bucket", prefix="/knowledge-base/", client=client)
    assert keys == ["knowledge-base/manifest.json", "knowledge-base/rows_000000_000004.md",
                    "knowledge-base/summary.md"]
    assert all(bucket == "kb-bucket" for _, bucket, _, _ in client.calls)
    assert {ctype for *_, ctype in client.calls} <= {"text/markdown", "application/json", "text/plain"}


def test_upload_directory_requires_bucket_and_directory(tmp_path):
    with pytest.raises(ValueError):
        upload_directory(str(tmp_path), bucket="", client=_FakeS3Client())
    with pytest.raises(FileNotFoundError):
        upload_directory(str(tmp_path / "missing"), bucket="b", client=_FakeS3Client())
