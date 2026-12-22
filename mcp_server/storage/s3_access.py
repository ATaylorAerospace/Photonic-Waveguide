"""Shared S3 filesystem access with a failure cool-down.

Both storage readers probe S3 Express One Zone before falling back to local
data. Sharing one accessor per region means one probe, one filesystem and one
cool-down per process instead of one of each per reader.
"""
import logging
import threading
import time

logger = logging.getLogger(__name__)

# After a failed attempt, go straight to local data for this long instead of
# paying the credential/connection timeout on every call.
S3_RETRY_COOLDOWN_S = 300.0


class S3Access:
    """Lazily built s3fs filesystem that remembers when S3 was unreachable."""

    def __init__(self, region: str, cooldown_s: float = S3_RETRY_COOLDOWN_S):
        self.region = region
        self.cooldown_s = cooldown_s
        self._fs = None
        self._available: bool | None = None  # unknown until the first attempt
        self._retry_after = 0.0
        self._lock = threading.Lock()

    @property
    def available(self) -> bool | None:
        return self._available

    def filesystem(self):
        """Return the shared filesystem, or None while S3 is in cool-down."""
        with self._lock:
            if self._available is False and time.monotonic() < self._retry_after:
                return None
            if self._fs is None:
                try:
                    import s3fs
                    self._fs = s3fs.S3FileSystem(
                        anon=False, client_kwargs={"region_name": self.region}
                    )
                except Exception as e:
                    self._mark_unavailable_locked(e)
                    return None
            return self._fs

    def mark_available(self) -> None:
        with self._lock:
            self._available = True

    def mark_unavailable(self, error: Exception) -> None:
        with self._lock:
            self._mark_unavailable_locked(error)

    def _mark_unavailable_locked(self, error: Exception) -> None:
        logger.warning(
            "[S3Access] S3 unavailable (%s). Using local data for the next %.0fs.",
            error, self.cooldown_s,
        )
        self._available = False
        self._retry_after = time.monotonic() + self.cooldown_s


_shared: dict[str, S3Access] = {}
_shared_lock = threading.Lock()


def shared_s3_access(region: str) -> S3Access:
    """Process-wide accessor for a region, so readers share probes and cool-downs."""
    with _shared_lock:
        if region not in _shared:
            _shared[region] = S3Access(region)
        return _shared[region]
