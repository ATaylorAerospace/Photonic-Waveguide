"""ML model training, evaluation, and prediction tests."""
import numpy as np
import pandas as pd
import pytest

from src.models.evaluate import evaluate_model
from src.models.features import (
    CATEGORICAL_ENCODINGS,
    FEATURE_COLUMNS,
    encode_categorical,
    normalize_dataset_columns,
    parse_annealing,
    prepare_features_and_target,
)
from src.models.train import train_loss_model


@pytest.fixture
def synthetic_dataset_csv(tmp_path):
    rng = np.random.default_rng(42)
    n = 60
    widths = rng.uniform(0.5, 2.5, size=n)
    heights = rng.uniform(200.0, 600.0, size=n)
    wavelengths = rng.choice([1310.0, 1550.0], size=n)
    polarizations = rng.choice(["TE", "TM"], size=n)
    depositions = rng.choice(["LPCVD", "PECVD", "Sputtering"], size=n)
    etches = rng.choice(["RIE", "ICP", "Wet Etch"], size=n)
    claddings = rng.choice(["SiO2", "Air", "Polymer"], size=n)
    anneal_temps = rng.uniform(800.0, 1100.0, size=n)
    anneal_hours = rng.uniform(1.0, 5.0, size=n)
    loss = 1.5 - 0.3 * widths - 0.001 * heights + np.where(depositions == "LPCVD", -0.2, 0.2)

    df = pd.DataFrame({
        "width_um": widths,
        "height_nm": heights,
        "wavelength_nm": wavelengths,
        "polarization": polarizations,
        "deposition_method": depositions,
        "etch_method": etches,
        "cladding_material": claddings,
        "anneal_temp_c": anneal_temps,  # lowercase 'c' tests case-insensitive canonicalization
        "anneal_hours": anneal_hours,
        "propagation_loss_dB_cm": loss,
    })
    csv_path = tmp_path / "synthetic_waveguides.csv"
    df.to_csv(csv_path, index=False)
    return str(csv_path)


def published_rows() -> pd.DataFrame:
    """Rows shaped like the published HuggingFace dataset (its column names and values)."""
    return pd.DataFrame({
        "waveguide_width": [0.663, 1.246, 0.755, 1.9],
        "waveguide_height": [527.22, 532.0, 323.63, 410.0],
        "cladding_material": ["Air", "Polymer", "SiO2", "SiO2"],
        "deposition_method": ["LPCVD", "Sputtering", "PECVD", "LPCVD"],
        "etch_method": ["RIE", "ICP", "Wet Etch", "RIE"],
        "annealing_params": ["900C_1hr", "No_Anneal", "1000C_1hr", "900C_3hr"],
        "wavelength": [1578.67, 1542.95, 1508.9, 1550.0],
        "polarization": ["TE", "TM", "TM", "TE"],
        "insertion_loss": [3.687, 10.55, 2.599, 1.2],
        "propagation_loss": [0.584, 3.389, 2.965, 0.3],
        "batch_id": ["BATCH_37", "BATCH_23", "BATCH_3", "BATCH_12"],
    })


def test_encode_categorical_strips_whitespace():
    assert encode_categorical("polarization", " TM ") == 1
    assert encode_categorical("deposition_method", "PECVD") == 1
    assert encode_categorical("etch_method", "Wet Etch") == 2


def test_encode_categorical_rejects_unknown_values():
    # Falling back to code 0 would silently return another category's prediction.
    with pytest.raises(ValueError, match="Unknown etch_method"):
        encode_categorical("etch_method", "Unknown")


@pytest.mark.parametrize("recipe, expected", [
    ("900C_3hr", (900.0, 3.0)),
    ("1000C_1hr", (1000.0, 1.0)),
    ("No_Anneal", (0.0, 0.0)),
])
def test_parse_annealing(recipe, expected):
    assert parse_annealing(recipe) == expected


def test_parse_annealing_rejects_unknown_recipe():
    with pytest.raises(ValueError, match="Unrecognised anneal recipe"):
        parse_annealing("hot for a while")


def test_normalize_published_dataset_columns():
    raw = published_rows()
    df = normalize_dataset_columns(raw)
    for column in ("width_um", "height_nm", "wavelength_nm", "propagation_loss_dB_cm",
                   "insertion_loss_dB", "anneal_temp_C", "anneal_hours"):
        assert column in df.columns
    assert "waveguide_width" not in df.columns
    assert df["anneal_temp_C"].tolist() == [900.0, 0.0, 1000.0, 900.0]
    assert df["anneal_hours"].tolist() == [1.0, 0.0, 1.0, 3.0]
    # Untouched columns survive, and the original frame is not modified.
    assert df["batch_id"].tolist() == raw["batch_id"].tolist()
    assert "waveguide_width" in raw.columns
    # Applying it again changes nothing.
    pd.testing.assert_frame_equal(normalize_dataset_columns(df), df)


def test_prepare_features_accepts_the_published_dataset():
    X, y, missing = prepare_features_and_target(published_rows())
    assert missing == []
    assert list(X.columns) == FEATURE_COLUMNS
    assert X["deposition_method"].tolist() == [0, 2, 1, 0]
    assert X["etch_method"].tolist() == [0, 1, 2, 0]
    assert X["cladding_material"].tolist() == [1, 2, 0, 0]
    assert y.tolist() == [0.584, 3.389, 2.965, 0.3]


def test_prepare_features_rejects_unknown_categories():
    df = published_rows()
    df.loc[0, "deposition_method"] = "HDPCVD"
    with pytest.raises(ValueError, match="Unknown deposition_method"):
        prepare_features_and_target(df)


def test_encodings_cover_the_published_categories():
    assert set(CATEGORICAL_ENCODINGS["deposition_method"]) == {"LPCVD", "PECVD", "Sputtering"}
    assert set(CATEGORICAL_ENCODINGS["etch_method"]) == {"RIE", "ICP", "Wet Etch"}
    assert set(CATEGORICAL_ENCODINGS["cladding_material"]) == {"SiO2", "Air", "Polymer"}


def test_prepare_features_missing_columns():
    df = pd.DataFrame({"width_um": [1.0, 2.0]})
    X, y, missing = prepare_features_and_target(df)
    assert X is None
    assert y is None
    assert "height_nm" in missing


def test_train_evaluate_and_predict_loss(synthetic_dataset_csv, tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    model_path = train_loss_model(dataset_path=synthetic_dataset_csv, output_dir=str(model_dir))
    assert model_path is not None

    metrics = evaluate_model(model_path, synthetic_dataset_csv)
    assert set(metrics.keys()) == {"r2", "mae", "rmse", "num_samples"}
    assert metrics["num_samples"] == 60
    assert metrics["rmse"] >= 0.0
    assert metrics["mae"] >= 0.0

    from src.tools import prediction_tools
    monkeypatch.setattr(prediction_tools, "MODEL_PATH", str(model_dir))
    result = prediction_tools.predict_loss(width_um=1.5, height_nm=400.0)
    assert "predicted_propagation_loss_dB_cm" in result
    assert np.isfinite(result["predicted_propagation_loss_dB_cm"])


def test_predict_loss_reports_an_unknown_category(synthetic_dataset_csv, tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    train_loss_model(dataset_path=synthetic_dataset_csv, output_dir=str(model_dir))
    from src.tools import prediction_tools
    monkeypatch.setattr(prediction_tools, "MODEL_PATH", str(model_dir))
    result = prediction_tools.predict_loss(width_um=1.5, height_nm=400.0, deposition_method="HDPCVD")
    assert "Unknown deposition_method" in result["error"]
    assert "predicted_propagation_loss_dB_cm" not in result


def test_prediction_reports_the_validation_score(tmp_path, monkeypatch):
    # Loss drawn independently of every feature, as in the published dataset:
    # the model cannot beat the mean and the prediction must say so.
    rng = np.random.default_rng(0)
    df = pd.concat([published_rows()] * 50, ignore_index=True)
    df["propagation_loss"] = rng.uniform(0.1, 5.0, size=len(df))
    csv_path = tmp_path / "published.csv"
    df.to_csv(csv_path, index=False)
    model_dir = tmp_path / "models"
    assert train_loss_model(dataset_path=str(csv_path), output_dir=str(model_dir)) is not None

    from src.tools import prediction_tools
    monkeypatch.setattr(prediction_tools, "MODEL_PATH", str(model_dir))
    result = prediction_tools.predict_loss(width_um=1.5, height_nm=400.0)
    assert result["validation_r2"] < prediction_tools.LOW_R2
    assert "warning" in result


def test_prediction_without_recorded_metrics_has_no_score(synthetic_dataset_csv, tmp_path, monkeypatch):
    model_dir = tmp_path / "models"
    train_loss_model(dataset_path=synthetic_dataset_csv, output_dir=str(model_dir))
    (model_dir / "xgboost_loss_model.metrics.json").unlink()
    from src.tools import prediction_tools
    monkeypatch.setattr(prediction_tools, "MODEL_PATH", str(model_dir))
    result = prediction_tools.predict_loss(width_um=1.5, height_nm=400.0)
    assert "predicted_propagation_loss_dB_cm" in result
    assert "validation_r2" not in result
