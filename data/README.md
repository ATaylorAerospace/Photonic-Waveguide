# 📦 Dataset

## SiN Photonic Waveguide Loss & Efficiency Dataset

- **Source:** [HuggingFace — Taylor658/SiN-photonic-waveguide-loss-efficiency](https://huggingface.co/datasets/Taylor658/SiN-photonic-waveguide-loss-efficiency)
- **Size:** 90,000 rows × 25 columns
- **Type:** Synthetic (version 2.0.0, physics-informed)

### Download

```bash
python download_dataset.py
```

This creates both:
- `SiN_Photonic_Waveguide_Loss_Efficiency.csv` — human-readable, local dev fallback
- `parquet_cache/dataset.parquet` — columnar format for S3 Express One Zone / fast reads

### Hybrid Storage Architecture

This dataset is served through a three-layer storage system:

| Layer | Technology | Purpose |
|---|---|---|
| Bulk Data | S3 Express One Zone (Parquet) | 10x faster reads, columnar access, 50% lower request costs |
| Simulation Cache | Amazon DynamoDB | Sub-10ms lookups to prevent redundant physics calculations |
| SQL Queries | Amazon S3 Tables | Predicate pushdown — filter 90K rows without loading into RAM |

### Upload to S3 Express One Zone

```bash
# Create S3 Express One Zone directory bucket (one-time)
aws s3api create-bucket \
  --bucket photonic-waveguide-data--usw2-az1--x-s3 \
  --region us-west-2 \
  --create-bucket-configuration \
    'Location={Type=AvailabilityZone,Name=usw2-az1},Bucket={DataRedundancy=SingleAvailabilityZone,Type=Directory}'

# Upload Parquet file
aws s3 cp parquet_cache/dataset.parquet \
  s3://photonic-waveguide-data--usw2-az1--x-s3/dataset.parquet
```

### Columns

The dataset covers waveguide geometry, fabrication parameters, and performance metrics.
Refer to the HuggingFace dataset card (source: `huggingface/README.md`) for the full data dictionary.

The published dataset names its columns without units. `download_dataset.py` renames the
ones the code uses and splits the anneal recipe, keeping every other column as published
(`src/models/features.py` holds the mapping, and training accepts either form):

| Published column | Column in the downloaded files |
|---|---|
| `waveguide_width` (µm) | `width_um` |
| `waveguide_height` (nm) | `height_nm` |
| `wavelength` (nm) | `wavelength_nm` |
| `propagation_loss` (dB/cm) | `propagation_loss_dB_cm` |
| `insertion_loss` (dB) | `insertion_loss_dB` |
| `annealing_params` (e.g. `900C_3hr`, `No_Anneal`) | kept, plus `anneal_temp_C` and `anneal_hours` (0 / 0 for no anneal) |

Categorical values in the data: `deposition_method` LPCVD / PECVD / Sputtering,
`etch_method` RIE / ICP / Wet Etch, `cladding_material` SiO2 / Air / Polymer,
`polarization` TE / TM, and 72 batches `BATCH_1` … `BATCH_72`, each with a single
deposition, etch and anneal.

### Version 2.0.0: values derived from the inputs

Version 1 of the dataset sampled every column independently, so propagation loss did not vary
with geometry or process and a model trained on it scored a held-out R² of about 0. Version
2.0.0 keeps the same 25 columns and category values but derives the performance columns from
the inputs: effective index and confinement from an effective-index model of the core,
scattering from sidewall roughness, absorption from the deposition method and anneal, bend
loss from the bend radius, and insertion loss from propagation loss, length and the coupling
efficiencies. Only guided geometries are kept and every row is labelled `Synthetic`.

On version 2.0.0 the repository's XGBoost model reaches a held-out R² of about 0.74 from its
nine design and process inputs. `python -m src.models.train` prints the score and
`predict_loss` reports it with every prediction, adding a warning if it is low (as it would
be on a stale version 1 download — re-run `download_dataset.py` to refresh).

### Regenerating and publishing the dataset

The dataset is produced by `generate_dataset.py` (reproducible from its seed) and checked by
`validate_dataset.py` before it is published:

```bash
python generate_dataset.py                 # 90,000 rows -> generated/SiN-photonic-waveguide-loss-efficiency.csv
python validate_dataset.py generated/SiN-photonic-waveguide-loss-efficiency.csv
```

`validate_dataset.py` runs 30 checks (layout, category values, physical consistency, expected
trends, and that the code's own model can learn from the data) and exits non-zero if any
fails. Version 2.0.0 passes all 30; version 1 passed 15.

`huggingface/README.md` is the source of the dataset card shown on HuggingFace. To publish a
new version, upload the CSV under its existing filename together with the card:

```bash
hf auth login
hf upload Taylor658/SiN-photonic-waveguide-loss-efficiency \
  generated/SiN-photonic-waveguide-loss-efficiency.csv SiN-photonic-waveguide-loss-efficiency.csv \
  --repo-type dataset
hf upload Taylor658/SiN-photonic-waveguide-loss-efficiency \
  huggingface/README.md README.md --repo-type dataset
```

If the `datasets` download fails behind a proxy that blocks Hugging Face's Xet storage host,
run it with `HF_HUB_DISABLE_XET=1` to use plain HTTPS.

> ⚠️ This dataset is synthetic — predictions may differ from real foundry results.
