"""Tests for the shared S3 accessor and the model loader cache."""
import time

import joblib
import pytest

from mcp_server.storage.s3_access import S3Access
from src.models.serve import load_model


class TestS3Access:
    def test_failure_starts_a_cooldown(self):
        access = S3Access(region="us-west-2", cooldown_s=60.0)
        access.mark_unavailable(RuntimeError("Forbidden"))
        assert access.available is False
        assert access.filesystem() is None  # within the cool-down window

    def test_cooldown_expires(self):
        access = S3Access(region="us-west-2", cooldown_s=0.0)
        access.mark_unavailable(RuntimeError("Forbidden"))
        time.sleep(0.01)
        # After the cool-down the accessor tries again; with s3fs installed
        # that yields a filesystem object, without it another cool-down.
        fs = access.filesystem()
        pytest.importorskip("s3fs")
        assert fs is not None

    def test_readers_share_one_accessor_per_region(self):
        from mcp_server.storage.s3_access import shared_s3_access
        assert shared_s3_access("eu-west-1") is shared_s3_access("eu-west-1")
        assert shared_s3_access("eu-west-1") is not shared_s3_access("us-east-1")


class TestLoadModel:
    def test_reload_only_when_the_file_changes(self, tmp_path):
        path = tmp_path / "model.joblib"
        joblib.dump({"version": 1}, path)
        first = load_model(str(path))
        assert load_model(str(path)) is first
        time.sleep(0.01)
        joblib.dump({"version": 2}, path)
        # Ensure a distinct modification time even on coarse filesystems.
        new_mtime = path.stat().st_mtime + 1
        import os
        os.utime(path, (new_mtime, new_mtime))
        assert load_model(str(path)) == {"version": 2}
