"""XGBoost-based prediction tools for fast first-pass estimates."""
import json
import os

import pandas as pd
from strands import tool

from src.config.agent_config import MODEL_ARTIFACTS_PATH
from src.models.features import FEATURE_COLUMNS, encode_categorical
from src.models.serve import load_model

MODEL_PATH = MODEL_ARTIFACTS_PATH
# Below this held-out R² a prediction carries a warning.
LOW_R2 = 0.1


def _validation_r2() -> float | None:
    """Held-out R² recorded by train.py, or None for a model trained without it."""
    try:
        with open(os.path.join(MODEL_PATH, "xgboost_loss_model.metrics.json")) as f:
            return float(json.load(f)["validation_r2"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


@tool
def predict_loss(
    width_um: float, height_nm: float, wavelength_nm: float = 1550.0,
    polarization: str = "TE", deposition_method: str = "LPCVD",
    etch_method: str = "RIE", cladding: str = "SiO2",
    anneal_temp_c: float = 900.0, anneal_hours: float = 3.0,
) -> dict:
    """Predict propagation loss using XGBoost (fast first-pass estimate).

    For exact physics, use the MCP server's solve_waveguide_mode tool instead.

    Categorical inputs must be values the model was trained on:
    deposition_method LPCVD / PECVD / Sputtering, etch_method RIE / ICP /
    Wet Etch, cladding SiO2 / Air / Polymer, polarization TE / TM. The dataset
    anneals at 900 C or 1000 C for 1 or 3 hours; pass anneal_temp_c=0 and
    anneal_hours=0 for an unannealed film.
    """
    model_file = os.path.join(MODEL_PATH, "xgboost_loss_model.joblib")
    if not os.path.exists(model_file):
        return {"error": "Model not trained yet. Run: python -m src.models.train"}
    model = load_model(model_file)
    try:
        pol_enc = encode_categorical("polarization", polarization)
        dep_enc = encode_categorical("deposition_method", deposition_method)
        etch_enc = encode_categorical("etch_method", etch_method)
        clad_enc = encode_categorical("cladding_material", cladding)
    except ValueError as e:
        return {"error": str(e)}
    features = pd.DataFrame([[
        width_um, height_nm, wavelength_nm, pol_enc,
        dep_enc, etch_enc, clad_enc, anneal_temp_c, anneal_hours,
    ]], columns=FEATURE_COLUMNS)
    prediction = model.predict(features)
    result = {
        "predicted_propagation_loss_dB_cm": float(prediction[0]),
        "model": "XGBoost (fast first-pass)",
        "note": "For exact physics, use solve_waveguide_mode via MCP server",
    }
    r2 = _validation_r2()
    if r2 is not None:
        result["validation_r2"] = r2
        if r2 < LOW_R2:
            result["warning"] = (
                f"The model's held-out R² is {r2:.2f}: in the training dataset the inputs "
                "explain almost none of the variation in propagation loss, so this value "
                "is close to the dataset average and says little about this design."
            )
    return result
