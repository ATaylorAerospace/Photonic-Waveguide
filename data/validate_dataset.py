"""Validate a SiN waveguide dataset CSV before publishing it.

Checks the layout the code depends on, physical consistency, and that the
performance columns actually depend on the inputs (the property version 1 of
the published dataset lacked). Exits non-zero if any check fails.

    python data/validate_dataset.py data/generated/SiN-photonic-waveguide-loss-efficiency.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.generate_dataset import (  # noqa: E402
    ANNEAL_RECIPES,
    CLADDING_INDEX,
    COLUMNS,
    N_CORE,
    N_SUBSTRATE,
)
from src.models.features import (  # noqa: E402
    CATEGORICAL_ENCODINGS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    prepare_features_and_target,
)

# A model on the code's nine input features must explain at least this share
# of the variation in propagation loss, and must not explain all of it.
MIN_R2, MAX_R2 = 0.6, 0.99


def _spearman(a: pd.Series, b: pd.Series) -> float:
    return float(a.rank().corr(b.rank()))


def _held_out_r2(df: pd.DataFrame) -> float:
    """R² of the repository's own model recipe on a 20% hold-out (log target is not used)."""
    from sklearn.model_selection import train_test_split
    from xgboost import XGBRegressor

    X, y, missing = prepare_features_and_target(df)
    if missing:
        raise ValueError(f"missing columns {missing}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42)
    return float(model.fit(X_train, y_train).score(X_test, y_test))


def validate(df: pd.DataFrame) -> list[tuple[str, bool, str]]:
    """Run every check; returns (name, passed, detail) for each."""
    results: list[tuple[str, bool, str]] = []

    def check(name: str, passed: bool, detail: str = "") -> None:
        results.append((name, bool(passed), detail))

    check("columns match the published layout", list(df.columns) == COLUMNS,
          f"unexpected: {sorted(set(df.columns) - set(COLUMNS))}, missing: {sorted(set(COLUMNS) - set(df.columns))}")
    if set(COLUMNS) - set(df.columns):
        return results  # nothing else can be checked

    check("no missing values", not df.isna().any().any(), f"{int(df.isna().sum().sum())} empty cells")
    check("no duplicate rows", not df.duplicated().any(), f"{int(df.duplicated().sum())} duplicates")

    for column, mapping in CATEGORICAL_ENCODINGS.items():
        unknown = sorted(set(df[column].unique()) - set(mapping))
        check(f"{column} values are ones the code encodes", not unknown, f"unknown: {unknown}")
    unknown_recipes = sorted(set(df["annealing_params"].unique()) - set(ANNEAL_RECIPES))
    check("annealing_params values are known recipes", not unknown_recipes, f"unknown: {unknown_recipes}")
    check("every row is labelled Synthetic", (df["data_source"] == "Synthetic").all(),
          f"{df['data_source'].value_counts().to_dict()}")

    # --- physical consistency
    floor = np.maximum(df["cladding_material"].map(CLADDING_INDEX).to_numpy(), N_SUBSTRATE)
    n_eff = df["effective_index"].to_numpy()
    bad = int(((n_eff <= floor) | (n_eff >= N_CORE)).sum())
    check("effective index lies between the cladding/substrate and core indices", bad == 0, f"{bad} rows outside")
    confinement = df["mode_confinement_factor"]
    check("confinement factor is a fraction", confinement.between(0, 1).all(),
          f"range {confinement.min()}..{confinement.max()}")
    for column in ("propagation_loss", "scattering_loss", "insertion_loss", "uncertainty"):
        check(f"{column} is positive", (df[column] > 0).all(), f"min {df[column].min()}")
    excess = int((df["scattering_loss"] > df["propagation_loss"]).sum())
    check("scattering loss never exceeds propagation loss", excess == 0, f"{excess} rows")
    for column in ("coupling_efficiency_input", "coupling_efficiency_output"):
        check(f"{column} is a percentage", df[column].between(0, 100).all(), f"max {df[column].max()}")

    coupling_db = (-10 * np.log10(df["coupling_efficiency_input"] / 100)
                   - 10 * np.log10(df["coupling_efficiency_output"] / 100))
    residual = df["insertion_loss"] - (df["propagation_loss"] * df["device_length"] / 10 + coupling_db)
    check("insertion loss = propagation loss x length + coupling loss",
          residual.abs().quantile(0.99) < 0.25, f"99th-percentile mismatch {residual.abs().quantile(0.99):.3f} dB")

    recipes_per_batch = df.groupby("batch_id")[["deposition_method", "etch_method", "annealing_params"]].nunique()
    check("each batch has a single fabrication recipe", (recipes_per_batch == 1).all().all(),
          f"up to {int(recipes_per_batch.max().max())} values per batch")

    # --- the outputs depend on the inputs, in the right direction
    def trend(name: str, a: str, b: str, sign: int, minimum: float) -> None:
        rho = _spearman(df[a], df[b])
        check(name, sign * rho >= minimum, f"rank correlation {rho:+.2f} (need {'+' if sign > 0 else '-'}{minimum} or stronger)")

    trend("rougher sidewalls scatter more", "sidewall_roughness", "scattering_loss", +1, 0.3)
    trend("wider cores have a higher effective index", "waveguide_width", "effective_index", +1, 0.2)
    trend("thicker cores have a higher effective index", "waveguide_height", "effective_index", +1, 0.3)
    trend("thicker cores confine the mode better", "waveguide_height", "mode_confinement_factor", +1, 0.3)
    trend("tighter bends lose more", "bend_radius", "propagation_loss", -1, 0.02)
    trend("uncertainty grows with the measured loss", "propagation_loss", "uncertainty", +1, 0.5)

    by_deposition = df.groupby("deposition_method")["propagation_loss"].median()
    check("LPCVD films are lower-loss than PECVD films", by_deposition["LPCVD"] < by_deposition["PECVD"],
          f"medians {by_deposition.round(2).to_dict()}")
    by_anneal = df.groupby("annealing_params")["propagation_loss"].median()
    check("annealing lowers loss", by_anneal.drop("No_Anneal").max() < by_anneal["No_Anneal"],
          f"medians {by_anneal.round(2).to_dict()}")

    loss = df["propagation_loss"]
    check("propagation loss is not uniformly distributed", loss.mean() > 1.15 * loss.median(),
          f"mean {loss.mean():.2f}, median {loss.median():.2f}")

    try:
        r2 = _held_out_r2(df)
        check(f"the code's {len(FEATURE_COLUMNS)} features predict {TARGET_COLUMN} "
              f"(held-out R² between {MIN_R2} and {MAX_R2})", MIN_R2 <= r2 <= MAX_R2, f"R² = {r2:.3f}")
    except Exception as e:  # a failed fit is a failed check, not a crash
        check("the code's features predict propagation loss", False, f"could not fit: {e}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    results = validate(df)
    failed = [r for r in results if not r[1]]
    print(f"{args.csv}: {len(df):,} rows x {len(df.columns)} columns")
    for name, passed, detail in results:
        # A passing check's detail is only worth showing when it carries a number.
        show = detail and (not passed or ": []" not in detail)
        print(f"  {'PASS' if passed else 'FAIL'}  {name}" + (f"  [{detail}]" if show else ""))
    print(f"{len(results) - len(failed)} of {len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
