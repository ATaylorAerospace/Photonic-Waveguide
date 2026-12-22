"""Generate the SiN photonic waveguide dataset from a physics-informed model.

Version 1 of the published dataset drew every column independently, so loss,
effective index and confinement were unrelated to geometry or process and no
model could learn from it. This generator keeps the same 25 columns, units and
category values, but derives the performance columns from the inputs:

* effective_index, mode_confinement_factor - effective-index method for the
  core geometry, wavelength, polarization and cladding
* scattering_loss - grows with sidewall roughness squared and with the field
  at the sidewalls; roughness itself depends on the etch and the batch
* absorption - set by deposition method and anneal (N-H absorption near
  1520 nm), plus a polymer-cladding term
* bend loss and substrate leakage - from bend radius, confinement and
  cladding thickness
* propagation_loss - the sum of those terms, times a batch factor and noise
* insertion_loss - propagation loss over the device length plus the coupling
  loss implied by the two coupling-efficiency columns

Every row is synthetic and labelled so. The output is reproducible from the seed.

    python data/generate_dataset.py                 # 90,000 rows -> data/generated/
    python data/generate_dataset.py --rows 1000 --seed 7 --output sample.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent
# Same filename as the published file, so it can be uploaded as a drop-in replacement.
DEFAULT_OUTPUT = DATA_DIR / "generated" / "SiN-photonic-waveguide-loss-efficiency.csv"
DEFAULT_ROWS = 90_000
DEFAULT_SEED = 20260101
# Two batches for every deposition x etch x anneal recipe, so comparing one
# process step is not confounded with the others.
BATCHES_PER_RECIPE = 2
# A mode must sit this far above the higher of the substrate and cladding
# indices to count as guided; geometries that do not are not fabricated.
GUIDING_MARGIN = 0.02

# Column order of the published dataset.
COLUMNS = [
    "waveguide_width", "waveguide_height", "cladding_material", "cladding_thickness",
    "deposition_method", "etch_method", "sidewall_roughness", "annealing_params",
    "wavelength", "polarization", "input_power", "temperature", "bend_radius",
    "device_length", "insertion_loss", "propagation_loss", "coupling_efficiency_input",
    "coupling_efficiency_output", "scattering_loss", "effective_index",
    "mode_confinement_factor", "batch_id", "data_source", "measurement_method", "uncertainty",
]

N_CORE = 2.0          # Si3N4 near 1550 nm
N_SUBSTRATE = 1.444   # thermal SiO2 under every core
# Index of the material over and beside the core.
CLADDING_INDEX = {"SiO2": 1.444, "Air": 1.0, "Polymer": 1.50}
DEPOSITION_METHODS = ("LPCVD", "PECVD", "Sputtering")
ETCH_METHODS = ("RIE", "ICP", "Wet Etch")
ANNEAL_RECIPES = ("No_Anneal", "900C_1hr", "900C_3hr", "1000C_1hr")
MEASUREMENT_METHODS = ("cut-back", "OTDR", "ring_resonance", "microring_Q")

# Median RMS sidewall roughness (nm) left by each etch.
ETCH_ROUGHNESS_NM = {"RIE": 2.2, "ICP": 1.2, "Wet Etch": 3.6}
# Material absorption of the as-deposited film (dB/cm): the hydrogen-related
# part peaks near 1520 nm and anneals out; the rest does not.
HYDROGEN_ABSORPTION = {"LPCVD": 0.06, "PECVD": 1.6, "Sputtering": 0.45}
BACKGROUND_ABSORPTION = {"LPCVD": 0.02, "PECVD": 0.05, "Sputtering": 0.12}
# Fraction of the hydrogen-related absorption left after each anneal.
ANNEAL_HYDROGEN_REMAINING = {"No_Anneal": 1.0, "900C_1hr": 0.45, "900C_3hr": 0.28, "1000C_1hr": 0.15}
# Relative measurement uncertainty of each method.
METHOD_RELATIVE_UNCERTAINTY = {"cut-back": 0.08, "OTDR": 0.12, "ring_resonance": 0.04, "microring_Q": 0.03}


def _slab_mode(v):
    """(b, gamma) of the fundamental mode of a symmetric slab with normalized frequency v."""
    half_v2 = np.maximum(v, 1e-9) ** 2 / 2
    return 1 - np.log1p(half_v2) / half_v2, half_v2 / (1 + half_v2)


def effective_index_model(width_um, height_nm, wavelength_nm, n_cladding, is_tm):
    """Effective-index estimate of (n_eff, confinement, lateral confinement).

    The same method as mcp_server/tools/inverse_design.py, extended to other
    claddings (the oxide substrate and the upper cladding are averaged into
    one surrounding permittivity) and to the quasi-TM mode (its vertical slab
    mode sees the normalized frequency scaled by n_clad / n_core, which
    reproduces the eigenmode solver's TM index for the reference core).
    """
    k0 = 2 * np.pi / (wavelength_nm / 1000.0)
    eps_clad = (n_cladding**2 + N_SUBSTRATE**2) / 2
    contrast = N_CORE**2 - eps_clad
    v_height = k0 * (height_nm / 1000.0) * np.sqrt(contrast)
    v_height = np.where(is_tm, v_height * np.sqrt(eps_clad) / N_CORE, v_height)
    b_height, gamma_height = _slab_mode(v_height)
    slab_contrast = b_height * contrast
    b_width, gamma_width = _slab_mode(k0 * width_um * np.sqrt(slab_contrast))
    n_eff = np.sqrt(eps_clad + b_width * slab_contrast)
    return n_eff, gamma_height * gamma_width, gamma_width


def _batch_recipes(rng):
    """One (deposition, etch, anneal) recipe per batch, every combination equally often."""
    recipes = [
        (deposition, etch, anneal)
        for deposition in DEPOSITION_METHODS for etch in ETCH_METHODS for anneal in ANNEAL_RECIPES
    ] * BATCHES_PER_RECIPE
    order = rng.permutation(len(recipes))
    return [np.array([recipes[i][k] for i in order]) for k in range(3)]


def generate(rows: int = DEFAULT_ROWS, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Return `rows` synthetic waveguide records with the published column layout."""
    rng = np.random.default_rng(seed)
    batch_deposition, batch_etch, batch_anneal = _batch_recipes(rng)
    n_batches = len(batch_deposition)
    batch_roughness_factor = rng.lognormal(0.0, 0.10, size=n_batches)
    batch_loss_factor = rng.lognormal(0.0, 0.06, size=n_batches)

    # Draw candidates in chunks and keep the guided ones until there are enough.
    chunks, kept = [], 0
    while kept < rows:
        chunk = _generate_candidates(
            rng, max(2 * (rows - kept), 1000),
            batch_deposition, batch_etch, batch_anneal, batch_roughness_factor, batch_loss_factor,
        )
        chunks.append(chunk)
        kept += len(chunk)
    return pd.concat(chunks, ignore_index=True).iloc[:rows][COLUMNS]


def _generate_candidates(rng, rows, batch_deposition, batch_etch, batch_anneal,
                         batch_roughness_factor, batch_loss_factor) -> pd.DataFrame:
    # --- one fabrication recipe per batch, with its own roughness and loss offsets
    batch = rng.integers(0, len(batch_deposition), size=rows)

    deposition = batch_deposition[batch]
    etch = batch_etch[batch]
    anneal = batch_anneal[batch]

    # --- designed and operating inputs
    width = rng.uniform(0.5, 2.0, rows)
    height = rng.uniform(200.0, 600.0, rows)
    wavelength = rng.uniform(1500.0, 1600.0, rows)
    polarization = rng.choice(("TE", "TM"), size=rows)
    is_tm = polarization == "TM"
    cladding = rng.choice(tuple(CLADDING_INDEX), size=rows)
    cladding_thickness = rng.uniform(1.0, 5.0, rows)
    input_power = rng.uniform(-10.0, 10.0, rows)
    temperature = rng.uniform(20.0, 80.0, rows)
    bend_radius = rng.uniform(20.0, 200.0, rows)
    device_length = rng.uniform(1.0, 50.0, rows)

    roughness = (
        pd.Series(etch).map(ETCH_ROUGHNESS_NM).to_numpy()
        * batch_roughness_factor[batch]
        * rng.lognormal(0.0, 0.12, rows)
    ).clip(0.5, 5.0)

    # --- guided mode
    n_cladding = pd.Series(cladding).map(CLADDING_INDEX).to_numpy()
    n_eff, confinement, lateral_confinement = effective_index_model(
        width, height, wavelength, n_cladding, is_tm
    )
    eps_clad = (n_cladding**2 + N_SUBSTRATE**2) / 2
    contrast_ratio = (N_CORE**2 - eps_clad) / (N_CORE**2 - N_SUBSTRATE**2)

    # --- loss terms, dB/cm
    # Sidewall scattering: roughness squared times the field at the sidewalls,
    # stronger for higher index contrast; the TM field lies along the sidewalls.
    scattering = (
        0.45 * roughness**2 * (1 - lateral_confinement) / width * contrast_ratio**2
        * np.where(is_tm, 0.7, 1.0)
    )
    hydrogen_line = 0.3 + 0.7 * np.exp(-(((wavelength - 1520.0) / 25.0) ** 2))
    absorption = confinement * (
        pd.Series(deposition).map(HYDROGEN_ABSORPTION).to_numpy()
        * pd.Series(anneal).map(ANNEAL_HYDROGEN_REMAINING).to_numpy()
        * hydrogen_line
        + pd.Series(deposition).map(BACKGROUND_ABSORPTION).to_numpy()
    )
    absorption = absorption + np.where(cladding == "Polymer", 0.35 * (1 - confinement), 0.0)
    # Bend radiation falls off exponentially with radius, faster for tight modes.
    bend = 6.0 * np.exp(-bend_radius / (6.0 + 22.0 * (1 - confinement)))
    # Leakage through a thin cladding.
    leakage = 2.0 * (1 - confinement) * np.exp(-cladding_thickness / 0.45)

    common = batch_loss_factor[batch] * (1 + 0.0015 * (temperature - 25.0))
    scattering_loss = scattering * common * rng.lognormal(0.0, 0.05, rows)
    other_loss = (absorption + bend + leakage) * common * rng.lognormal(0.0, 0.08, rows)
    propagation_loss = scattering_loss + other_loss

    # --- coupling: tightly confined modes match a fibre mode less well
    def coupling_efficiency():
        return (92.0 - 50.0 * confinement + rng.normal(0.0, 3.0, rows)).clip(40.0, 90.0)

    coupling_in, coupling_out = coupling_efficiency(), coupling_efficiency()
    coupling_loss_db = -10 * np.log10(coupling_in / 100.0) - 10 * np.log10(coupling_out / 100.0)
    insertion_loss = propagation_loss * device_length / 10.0 + coupling_loss_db + rng.normal(0.0, 0.03, rows)

    method = rng.choice(MEASUREMENT_METHODS, size=rows)
    uncertainty = (
        pd.Series(method).map(METHOD_RELATIVE_UNCERTAINTY).to_numpy() * propagation_loss + 0.005
    )

    df = pd.DataFrame({
        "waveguide_width": width.round(3),
        "waveguide_height": height.round(2),
        "cladding_material": cladding,
        "cladding_thickness": cladding_thickness.round(2),
        "deposition_method": deposition,
        "etch_method": etch,
        "sidewall_roughness": roughness.round(2),
        "annealing_params": anneal,
        "wavelength": wavelength.round(2),
        "polarization": polarization,
        "input_power": input_power.round(2),
        "temperature": temperature.round(2),
        "bend_radius": bend_radius.round(2),
        "device_length": device_length.round(2),
        "insertion_loss": insertion_loss.round(3),
        "propagation_loss": propagation_loss.round(3),
        "coupling_efficiency_input": coupling_in.round(2),
        "coupling_efficiency_output": coupling_out.round(2),
        "scattering_loss": scattering_loss.round(3),
        "effective_index": (n_eff + rng.normal(0.0, 0.002, rows)).round(4),
        "mode_confinement_factor": (confinement + rng.normal(0.0, 0.005, rows)).clip(0.01, 0.99).round(3),
        "batch_id": [f"BATCH_{i + 1}" for i in batch],
        "data_source": "Synthetic",
        "measurement_method": method,
        "uncertainty": uncertainty.round(3),
    })
    # Rounding must not push the scattering part above the total.
    df["scattering_loss"] = np.minimum(df["scattering_loss"], df["propagation_loss"])
    guided = n_eff >= np.maximum(n_cladding, N_SUBSTRATE) + GUIDING_MARGIN
    return df[guided]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    df = generate(rows=args.rows, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote {len(df):,} rows x {len(df.columns)} columns to {args.output} (seed {args.seed})")
    print("Check it with: python data/validate_dataset.py " + str(args.output))


if __name__ == "__main__":
    main()
