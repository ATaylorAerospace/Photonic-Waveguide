"""Train XGBoost regression models on the waveguide dataset."""
import json
import os

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from src.config.agent_config import DATASET_PATH, MODEL_ARTIFACTS_PATH
from src.models.features import prepare_features_and_target

MODEL_FILENAME = "xgboost_loss_model.joblib"
# Held-out validation metrics, written beside the model so predictions can cite them.
METRICS_FILENAME = "xgboost_loss_model.metrics.json"


def train_loss_model(dataset_path: str = DATASET_PATH, output_dir: str = MODEL_ARTIFACTS_PATH):
    """Train XGBoost model for propagation loss prediction.

    The model is written to the directory predict_loss reads from
    (MODEL_ARTIFACTS_PATH), so training and inference cannot disagree on
    where the artifact lives.
    """
    df = pd.read_csv(dataset_path)
    X, y, missing = prepare_features_and_target(df)
    if missing:
        print(f"Missing required columns: {missing}. Available: {list(df.columns)}")
        return None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42)
    model.fit(X_train, y_train)
    r2 = float(model.score(X_test, y_test))
    print(f"XGBoost R² score: {r2:.4f}")
    if r2 < 0.1:
        print(
            "The features explain almost none of the variation in propagation loss in "
            "this dataset; predictions will sit near the dataset mean."
        )
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, MODEL_FILENAME)
    joblib.dump(model, model_path)
    with open(os.path.join(output_dir, METRICS_FILENAME), "w") as f:
        json.dump({"validation_r2": r2, "validation_rows": len(y_test), "training_rows": len(y_train)}, f)
    print(f"Model saved to {model_path}")
    return model_path


if __name__ == "__main__":
    train_loss_model()
