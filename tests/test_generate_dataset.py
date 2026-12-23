"""Tests for the dataset generator and validator (no network)."""
import pandas as pd
import pytest

from data.generate_dataset import COLUMNS, generate
from data.validate_dataset import validate
from src.models.features import prepare_features_and_target


@pytest.fixture(scope="module")
def dataset():
    return generate(rows=12_000, seed=1)


def test_layout_matches_the_published_dataset(dataset):
    assert list(dataset.columns) == COLUMNS
    assert len(dataset) == 12_000


def test_generation_is_reproducible():
    pd.testing.assert_frame_equal(generate(rows=500, seed=3), generate(rows=500, seed=3))
    assert not generate(rows=500, seed=3).equals(generate(rows=500, seed=4))


def test_generated_data_passes_every_check(dataset):
    pytest.importorskip("xgboost")
    failed = [(name, detail) for name, passed, detail in validate(dataset) if not passed]
    assert failed == []


def test_code_can_train_on_it(dataset):
    X, y, missing = prepare_features_and_target(dataset)
    assert missing == []
    assert len(X) == len(dataset)
    assert (y > 0).all()


def test_validator_rejects_independently_sampled_columns(dataset):
    # Version 1 of the published data: outputs unrelated to the inputs.
    shuffled = dataset.copy()
    for column in ("propagation_loss", "scattering_loss", "effective_index", "mode_confinement_factor"):
        shuffled[column] = shuffled[column].sample(frac=1.0, random_state=0).to_numpy()
    failed = {name for name, passed, _ in validate(shuffled) if not passed}
    assert "rougher sidewalls scatter more" in failed
    assert "thicker cores have a higher effective index" in failed
    assert any(name.startswith("the code's") for name in failed)


def test_validator_reports_a_missing_column(dataset):
    results = validate(dataset.drop(columns=["batch_id"]))
    assert results == [("columns match the published layout", False, results[0][2])]


def test_dataset_card_lists_the_generated_columns():
    # data/huggingface/README.md is uploaded as the HuggingFace dataset card;
    # its declared features must match what the generator writes.
    yaml = pytest.importorskip("yaml")
    from pathlib import Path

    card = (Path(__file__).resolve().parent.parent / "data" / "huggingface" / "README.md").read_text()
    front_matter = yaml.safe_load(card.split("---")[1])
    assert [f["name"] for f in front_matter["dataset_info"]["features"]] == COLUMNS
    assert front_matter["dataset_size"] == 90_000


def test_analysis_prompt_names_real_columns():
    # The analysis agent builds queries from the column names in its prompt.
    import re

    from src.agents.system_prompts import ANALYSIS_PROMPT
    from src.models.features import normalize_dataset_columns

    columns = set(normalize_dataset_columns(generate(rows=50, seed=1)).columns)
    named = set(re.findall(r"\b[a-z]+(?:_[A-Za-z0-9]+)+\b", ANALYSIS_PROMPT))
    assert named, "prompt should name dataset columns"
    assert named <= columns, f"not in the dataset: {sorted(named - columns)}"
    assert "yield issues" not in ANALYSIS_PROMPT
