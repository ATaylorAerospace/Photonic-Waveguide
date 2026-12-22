"""Model loading for inference."""
import os
from functools import lru_cache

import joblib


@lru_cache(maxsize=4)
def _load(model_path: str, mtime: float):
    return joblib.load(model_path)


def load_model(model_path: str):
    """Load a trained model, cached per (path, modification time).

    A retrained file is picked up without a restart, and repeated calls skip
    joblib.load (~50-100 ms per call).
    """
    model_path = os.path.abspath(model_path)
    return _load(model_path, os.path.getmtime(model_path))
