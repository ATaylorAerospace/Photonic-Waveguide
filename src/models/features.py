"""Shared feature specification for model training and inference.

train.py and prediction_tools.py must agree on the feature order and the
categorical encodings, otherwise the model is fed skewed inputs at predict
time. Both import from here — do not redefine encodings elsewhere.
"""
import re

# Ordered feature columns, named as in the normalized dataset / Glue schema.
FEATURE_COLUMNS = [
    "width_um",
    "height_nm",
    "wavelength_nm",
    "polarization",
    "deposition_method",
    "etch_method",
    "cladding_material",
    "anneal_temp_C",
    "anneal_hours",
]

TARGET_COLUMN = "propagation_loss_dB_cm"

# Fixed integer encodings for categorical columns, covering every value the
# published dataset contains. A value outside them is an error, never a guess.
CATEGORICAL_ENCODINGS = {
    "polarization": {"TE": 0, "TM": 1},
    "deposition_method": {"LPCVD": 0, "PECVD": 1, "Sputtering": 2},
    "etch_method": {"RIE": 0, "ICP": 1, "Wet Etch": 2},
    "cladding_material": {"SiO2": 0, "Air": 1, "Polymer": 2},
}

# The published dataset (Taylor658/SiN-photonic-waveguide-loss-efficiency)
# names its columns without units; the code carries the unit in the name.
RAW_COLUMN_RENAMES = {
    "waveguide_width": "width_um",
    "waveguide_height": "height_nm",
    "wavelength": "wavelength_nm",
    "propagation_loss": "propagation_loss_dB_cm",
    "insertion_loss": "insertion_loss_dB",
}
# Raw column holding the anneal recipe as one string, e.g. "900C_3hr" or "No_Anneal".
RAW_ANNEAL_COLUMN = "annealing_params"
_ANNEAL_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*C_(\d+(?:\.\d+)?)\s*hr\s*$", re.IGNORECASE)


def parse_annealing(value) -> tuple[float, float]:
    """Split an anneal recipe such as "900C_3hr" into (temperature in C, hours).

    "No_Anneal" is (0.0, 0.0), which is also how predict_loss expresses an
    unannealed film.
    """
    text = str(value).strip()
    if text.lower() == "no_anneal":
        return 0.0, 0.0
    match = _ANNEAL_PATTERN.match(text)
    if not match:
        raise ValueError(f"Unrecognised anneal recipe {value!r}; expected e.g. '900C_3hr' or 'No_Anneal'")
    return float(match.group(1)), float(match.group(2))


def normalize_dataset_columns(df):
    """Return the dataset with the column names the code uses.

    Renames the published dataset's unit-less columns and splits its anneal
    recipe into `anneal_temp_C` and `anneal_hours`. Columns that are already
    normalized are left alone, so this is safe to apply twice.
    """
    renames = {raw: name for raw, name in RAW_COLUMN_RENAMES.items()
               if raw in df.columns and name not in df.columns}
    df = df.rename(columns=renames)
    if RAW_ANNEAL_COLUMN in df.columns and "anneal_temp_C" not in df.columns:
        recipes = {recipe: parse_annealing(recipe) for recipe in df[RAW_ANNEAL_COLUMN].unique()}
        df = df.assign(
            anneal_temp_C=df[RAW_ANNEAL_COLUMN].map(lambda r: recipes[r][0]),
            anneal_hours=df[RAW_ANNEAL_COLUMN].map(lambda r: recipes[r][1]),
        )
    return df


def encode_categorical(column: str, value: str) -> int:
    """Encode a categorical value with the shared fixed mapping.

    Raises ValueError for a value the model was never trained on; mapping it
    to another category's code would return that category's prediction.
    """
    mapping = CATEGORICAL_ENCODINGS[column]
    key = str(value).strip()
    if key not in mapping:
        raise ValueError(f"Unknown {column} {value!r}; expected one of {list(mapping)}")
    return mapping[key]


def prepare_features_and_target(df):
    """Canonicalize column names and encode categorical features for training/evaluation.

    Accepts the published dataset as downloaded or already normalized. Returns
    `(X, y, missing_columns)` where `X` and `y` are `None` if any required
    columns are missing. Raises ValueError on a categorical value outside
    CATEGORICAL_ENCODINGS.
    """
    df = normalize_dataset_columns(df)
    canonical = {c.lower(): c for c in FEATURE_COLUMNS + [TARGET_COLUMN]}
    df = df.rename(columns={c: canonical[c.lower()] for c in df.columns
                            if c.lower() in canonical and canonical[c.lower()] not in df.columns})

    missing = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing:
        return None, None, missing

    df = df.copy()
    for col, mapping in CATEGORICAL_ENCODINGS.items():
        values = df[col].astype(str).str.strip()
        unknown = sorted(set(values.unique()) - set(mapping))
        if unknown:
            raise ValueError(f"Unknown {col} value(s) {unknown}; expected one of {list(mapping)}")
        df[col] = values.map(mapping).astype(int)

    return df[FEATURE_COLUMNS], df[TARGET_COLUMN], []
