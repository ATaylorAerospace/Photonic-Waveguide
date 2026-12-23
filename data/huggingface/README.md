---
language:
  - en
pretty_name: "SiN Photonic Waveguide Loss & Efficiency Dataset"
size_categories:
  - 50K<n<100K
license: mit
task_categories:
  - tabular-regression
tags:
  - photonics
  - silicon-nitride
  - waveguide
  - optical
  - dataset
  - synthetic
  - integrated-photonics
  - propagation-loss
dataset_info:
  features:
    - name: waveguide_width
      dtype: float
    - name: waveguide_height
      dtype: float
    - name: cladding_material
      dtype: string
    - name: cladding_thickness
      dtype: float
    - name: deposition_method
      dtype: string
    - name: etch_method
      dtype: string
    - name: sidewall_roughness
      dtype: float
    - name: annealing_params
      dtype: string
    - name: wavelength
      dtype: float
    - name: polarization
      dtype: string
    - name: input_power
      dtype: float
    - name: temperature
      dtype: float
    - name: bend_radius
      dtype: float
    - name: device_length
      dtype: float
    - name: insertion_loss
      dtype: float
    - name: propagation_loss
      dtype: float
    - name: coupling_efficiency_input
      dtype: float
    - name: coupling_efficiency_output
      dtype: float
    - name: scattering_loss
      dtype: float
    - name: effective_index
      dtype: float
    - name: mode_confinement_factor
      dtype: float
    - name: batch_id
      dtype: string
    - name: data_source
      dtype: string
    - name: measurement_method
      dtype: string
    - name: uncertainty
      dtype: float
dataset_size: 90000
dataset_version: "2.0.0"
---

<div align="center">

# 💎 SiN Photonic Waveguide Loss & Efficiency Dataset

**90,000 synthetic silicon nitride (Si₃N₄) waveguides, where loss, effective index and confinement follow from geometry, process and operating conditions.**

![Version](https://img.shields.io/badge/version-2.0.0-blue.svg)
![Rows](https://img.shields.io/badge/rows-90%2C000-brightgreen.svg)
![Columns](https://img.shields.io/badge/columns-25-brightgreen.svg)
![License](https://img.shields.io/badge/license-MIT-yellow.svg)
![Data](https://img.shields.io/badge/data-100%25%20synthetic-orange.svg)

[📋 At a Glance](#-at-a-glance) · [🆕 What's New](#-whats-new-in-200) · [🏗️ Structure](#️-dataset-structure) · [🧮 How Values Are Derived](#-how-the-values-are-derived) · [💡 Usage](#-usage) · [⚠️ Limitations](#️-limitations)

</div>

---

> ⚠️ **Disclaimer:** Every row is **synthetically generated** and labelled `Synthetic` in the `data_source` column. Parameter ranges and trends are informed by published SiN platform behaviour, but no row is a foundry measurement.

---

## 📋 At a Glance

| | |
|---|---|
| 🔢 **Rows** | 90,000 |
| 📊 **Columns** | 25 |
| 🧪 **Material** | Silicon Nitride (Si₃N₄) core on thermal SiO₂ |
| 🎯 **Primary Targets** | `propagation_loss`, `insertion_loss` |
| 🧬 **Generation** | Physics-informed: performance columns are computed from the inputs, then noise is added |
| 🏭 **Batches** | 72, each with one deposition × etch × anneal recipe |
| 🔁 **Reproducible** | Yes, from a fixed seed (`20260101`) |
| 🌍 **Language** | English |
| 📄 **License** | MIT |
| 🏷️ **Version** | 2.0.0 |

---

## 🆕 What's New in 2.0.0

Version 1 sampled every column independently, so loss, effective index and confinement were unrelated to the design. Version 2 keeps the **same 25 columns, units and category values** and changes how the values are produced.

| | Version 1.x | Version 2.0.0 |
|---|---|---|
| **Propagation loss** | Random, flat from 0.1 to 5 dB/cm | Sum of scattering, absorption, bend and leakage terms |
| **Effective index, confinement** | Unrelated to geometry | Computed from width, height, wavelength, cladding and polarization |
| **Scattering loss** | Independent of roughness; exceeded total loss in 3% of rows | Driven by sidewall roughness; never exceeds total loss |
| **Insertion loss** | Unrelated to the coupling-efficiency columns | Propagation loss × length + coupling loss from those columns |
| **Batches** | 50, each mixing every recipe | 72, one recipe each, every recipe equally represented |
| **`data_source`** | Half the rows labelled `Measurement` | Every row labelled `Synthetic` |
| **Learnable signal** | None: held-out R² ≈ 0 | Held-out R² ≈ 0.74 from nine design and process inputs, ≈ 0.98 once roughness, bend radius and cladding thickness are added |

> 💡 **Upgrading from 1.x:** column names and categories are unchanged, so existing loading code keeps working. Values, distributions and the number of batches differ, and models trained on 1.x should be retrained.

---

## ✨ Key Highlights

- 💎 **Material focus:** Si₃N₄ strip waveguides on SiO₂, with SiO₂, air or polymer upper cladding
- 🔗 **Columns that agree with each other:** effective index, confinement, scattering and insertion loss are all consistent with the row's geometry and process
- 🏭 **Realistic process structure:** sidewall roughness depends on the etch, absorption on deposition and anneal, and each batch carries its own small offset
- 📈 **A model can learn from it:** gradient-boosted trees reach a held-out R² of about 0.74 from nine design and process inputs, and about 0.98 with roughness, bend radius and cladding thickness added
- ✅ **Validated before release:** 30 automated checks cover layout, physical consistency and expected trends
- 🎯 **Use cases:**
  - 📏 Straight and bent waveguide loss prediction
  - 🏭 Process control and optimization studies
  - 📐 Design-parameter sensitivity analysis
  - 🧪 Teaching and benchmarking tabular regression on physically structured data

---

## 🏗️ Dataset Structure

Each row is one waveguide configuration with its simulated characterization.

### 📐 Waveguide Geometry

| Column | Unit | Range | Description |
|---|---|---|---|
| `waveguide_width` | µm | 0.5 – 2.0 | Core width |
| `waveguide_height` | nm | 200 – 600 | Core thickness |
| `bend_radius` | µm | 20 – 200 | Bend radius of curved sections |
| `device_length` | mm | 1 – 50 | Total device length |

### 🏭 Material & Fabrication

| Column | Unit | Values | Description |
|---|---|---|---|
| `cladding_material` | categorical | `SiO2`, `Air`, `Polymer` | Material over and beside the core (the substrate is always SiO₂) |
| `cladding_thickness` | µm | 1 – 5 | Upper cladding thickness |
| `deposition_method` | categorical | `LPCVD`, `PECVD`, `Sputtering` | Core deposition process |
| `etch_method` | categorical | `RIE`, `ICP`, `Wet Etch` | Core etch process |
| `sidewall_roughness` | nm | 0.6 – 5.0 | RMS sidewall roughness; depends on the etch and the batch |
| `annealing_params` | string | `No_Anneal`, `900C_1hr`, `900C_3hr`, `1000C_1hr` | Anneal temperature and duration |

### ⚙️ Operating Conditions

| Column | Unit | Range | Description |
|---|---|---|---|
| `wavelength` | nm | 1500 – 1600 | Operating wavelength |
| `polarization` | categorical | `TE`, `TM` | Quasi-TE or quasi-TM mode |
| `input_power` | dBm | −10 – 10 | Launched optical power |
| `temperature` | °C | 20 – 80 | Device temperature |

### 📈 Performance Metrics

| Column | Unit | Range (median) | Description |
|---|---|---|---|
| `propagation_loss` | dB/cm | 0.02 – 10.3 (0.49) | Total loss per unit length |
| `scattering_loss` | dB/cm | 0.003 – 10.2 (0.15) | Sidewall-scattering part of `propagation_loss` |
| `insertion_loss` | dB | 1.2 – 45.4 (5.5) | Total device loss, including both facets |
| `coupling_efficiency_input` | % | 40 – 90 | Input coupling efficiency |
| `coupling_efficiency_output` | % | 40 – 90 | Output coupling efficiency |
| `effective_index` | dimensionless | 1.46 – 1.81 (1.63) | Modal effective index |
| `mode_confinement_factor` | 0 to 1 | 0.09 – 0.87 (0.59) | Fraction of modal power in the core |

### 🏷️ Metadata

| Column | Unit | Values | Description |
|---|---|---|---|
| `batch_id` | string | `BATCH_1` … `BATCH_72` | Fabrication batch; one deposition, etch and anneal per batch |
| `data_source` | categorical | `Synthetic` | Provenance; identical on every row |
| `measurement_method` | categorical | `cut-back`, `OTDR`, `ring_resonance`, `microring_Q` | Simulated measurement technique (a label that sets `uncertainty`) |
| `uncertainty` | dB/cm | 0.006 – 1.1 | Uncertainty on `propagation_loss`; scales with the loss and the method |

---

## 🧮 How the Values Are Derived

Inputs (geometry, process, operating conditions) are sampled; everything else is computed from them and then perturbed with noise.

| Output | Driven by | Model |
|---|---|---|
| `effective_index`, `mode_confinement_factor` | width, height, wavelength, cladding, polarization | Effective-index method for a buried rectangular core |
| `sidewall_roughness` | etch method, batch | Etch-specific median (ICP 1.2 nm, RIE 2.2 nm, wet etch 3.7 nm) with batch and device spread |
| `scattering_loss` | roughness, lateral confinement, width, index contrast, polarization | Proportional to roughness² and to the field at the sidewalls |
| Absorption | deposition, anneal, wavelength, confinement, cladding | Hydrogen-related absorption peaking near 1520 nm that anneals out, plus a background term and a polymer-cladding term |
| Bend loss | bend radius, confinement | Exponential in radius; faster roll-off for tightly confined modes |
| Substrate leakage | cladding thickness, confinement | Exponential in cladding thickness |
| `propagation_loss` | all of the above, batch, temperature | Sum of the four loss terms × batch factor × noise |
| `coupling_efficiency_*` | confinement | Tighter modes couple less efficiently to a fibre mode |
| `insertion_loss` | propagation loss, length, coupling efficiencies | `propagation_loss × device_length / 10 + coupling loss (dB)` |
| `uncertainty` | propagation loss, measurement method | Method-specific relative uncertainty (3% – 12%) |

Only **guided** geometries are kept: a row's effective index must exceed both the cladding and substrate indices. Air-clad designs with small cores are therefore under-represented (about 27% of rows are air-clad, against 37% SiO₂ and 36% polymer).

<details>
<summary><b>📊 Trends you should find in the data</b></summary>

<br>

Median `propagation_loss` (dB/cm) by process choice:

| Deposition | Median | | Etch | Median | | Anneal | Median |
|---|---|---|---|---|---|---|---|
| `LPCVD` | 0.34 | | `ICP` | 0.33 | | `1000C_1hr` | 0.40 |
| `Sputtering` | 0.48 | | `RIE` | 0.48 | | `900C_3hr` | 0.46 |
| `PECVD` | 0.65 | | `Wet Etch` | 0.79 | | `900C_1hr` | 0.50 |
| | | | | | | `No_Anneal` | 0.64 |

Rank correlations:

| Relationship | Rank correlation |
|---|---|
| Sidewall roughness → scattering loss | +0.67 |
| Core height → confinement factor | +0.76 |
| Core height → effective index | +0.65 |
| Bend radius → propagation loss | −0.33 |
| Propagation loss → uncertainty | +0.84 |

For a 1.5 µm × 400 nm core in SiO₂ near 1550 nm, the effective index is about 1.70 (TE) and 1.63 (TM), within 1% of a fully vectorial eigenmode solve of the same structure.

</details>

<details>
<summary><b>✅ Checks run before release</b></summary>

<br>

The file passes all 30 checks in the companion repository's `data/validate_dataset.py`, including:

- 25 columns in the documented order, no missing values, no duplicate rows
- Only the documented category values; every row labelled `Synthetic`
- Effective index between the cladding/substrate and core indices on every row
- Scattering loss never exceeds propagation loss
- Insertion loss reproduces from its formula (99th-percentile mismatch 0.08 dB)
- Exactly one fabrication recipe per batch
- The expected direction for each trend listed above
- A gradient-boosted model on nine inputs reaches a held-out R² between 0.6 and 0.99 (0.74)

</details>

---

## 🔍 Example Row

```text
waveguide_width                = 1.381
waveguide_height               = 403.92
cladding_material              = SiO2
cladding_thickness             = 1.5
deposition_method              = LPCVD
etch_method                    = RIE
sidewall_roughness             = 2.4
annealing_params               = 900C_3hr
wavelength                     = 1512.04
polarization                   = TE
input_power                    = -5.39
temperature                    = 75.41
bend_radius                    = 186.49
device_length                  = 7.37
insertion_loss                 = 4.489
propagation_loss               = 0.165
coupling_efficiency_input      = 61.94
coupling_efficiency_output     = 58.87
scattering_loss                = 0.116
effective_index                = 1.7048
mode_confinement_factor        = 0.678
batch_id                       = BATCH_25
data_source                    = Synthetic
measurement_method             = ring_resonance
uncertainty                    = 0.012
```

---

## 💡 Usage

### 🚀 Load the Dataset

```python
from datasets import load_dataset

dataset = load_dataset("Taylor658/SiN-photonic-waveguide-loss-efficiency", split="train")
print(dataset[0])
```

### 🐼 Explore with pandas

```python
df = dataset.to_pandas()

# Median loss by process choice
print(df.groupby("deposition_method")["propagation_loss"].median())
print(df.groupby("etch_method")["propagation_loss"].median())
```

### 🎯 Regression Example

Predict `propagation_loss` from design and process inputs:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

features = [
    "waveguide_width", "waveguide_height", "wavelength", "sidewall_roughness",
    "bend_radius", "cladding_thickness", "polarization", "deposition_method",
    "etch_method", "cladding_material", "annealing_params",
]
X = pd.get_dummies(df[features], dtype=float)
y = df["propagation_loss"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1).fit(X_train, y_train)
print(f"Held-out R²: {model.score(X_test, y_test):.2f}")   # about 0.98
```

> 💡 Leave `insertion_loss`, `scattering_loss` and `uncertainty` out of the features when predicting `propagation_loss`: they are computed from it and would leak the answer.

### 🔗 Companion Resources

- 🛠️ [Photonic-Waveguide](https://github.com/ATaylorAerospace/Photonic-Waveguide): agentic SiN waveguide design workflow (modesolverpy, JAX, gdsfactory via FastMCP). It also holds the generator (`data/generate_dataset.py`) and validator (`data/validate_dataset.py`) for this dataset.
- 📊 [photonic-integrated-circuit-yield](https://huggingface.co/datasets/Taylor658/photonic-integrated-circuit-yield): companion yield dataset
- 🤖 [Photonics_Distill_Llama_70B](https://huggingface.co/Taylor658/Photonics_Distill_Llama_70B): photonics reasoning model

---

## ⚠️ Limitations

### 🧬 Synthetic Content
- No row is a measured device. Ranges and trends are informed by published SiN platform behaviour, but real values vary by foundry, tool set and process.

### 📏 Physics Simplifications
- The loss terms are plausible trends with coefficients chosen for realistic magnitudes; they are **not** a calibrated fabrication model.
- Effective index and confinement come from the effective-index method, which loses accuracy for small, weakly guiding cores. The oxide substrate and the upper cladding are averaged into one surrounding index.
- Refractive indices are fixed (Si₃N₄ 2.0, SiO₂ 1.444, polymer 1.50); material dispersion, stress-induced birefringence and thermo-optic index shifts are not modelled.
- `input_power` does not affect any output (no nonlinear loss), and `temperature` has only a small linear effect on loss.

### 📐 Measurement Realism
- `measurement_method` is a label that sets the size of `uncertainty`; no measurement was simulated, and artefacts such as facet variation, alignment drift and detector noise are not reproduced.

### 🚫 Not for Process Qualification
- Models trained on this data must be validated against measured devices before informing fabrication decisions.

---

## 📜 Version History

| Version | Changes |
|---|---|
| **2.0.0** | Regenerated with a physics-informed model: performance columns derive from the inputs, batches carry a single recipe (72 batches), only guided geometries are kept, every row is labelled `Synthetic`. Same columns, units and categories as 1.x. |
| 1.1.1 | Independently sampled columns (50 batches). Superseded. |

---

## 📄 License

Released under the **MIT License**. You may modify, distribute, and use it for commercial or non-commercial purposes with attribution.

---

## 🙌 Citation

```bibtex
@misc{sin_waveguide_loss_efficiency_2026,
  title  = {SiN Photonic Waveguide Loss \& Efficiency Dataset (Synthetic), version 2.0.0},
  author = {Taylor, A.},
  year   = {2026},
  howpublished = {\url{https://huggingface.co/datasets/Taylor658/SiN-photonic-waveguide-loss-efficiency}}
}
```

---

## 🧑‍💻 Contributing

- 💬 Open a Discussion to propose additional process parameters, cladding materials, or loss mechanisms
- 📡 Measured loss data from real devices is especially welcome, to calibrate the model behind the synthetic values

---

<div align="center">

**👨‍🚀 Author:** A Taylor · **🤗 Hugging Face:** [hf.co/Taylor658](https://huggingface.co/Taylor658) · **🐙 GitHub:** [ATaylorAerospace](https://github.com/ATaylorAerospace)

</div>
