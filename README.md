![photonicwaveguide](docs/silnitride.png)

# 🔬 SiN Photonic Waveguide MCP Agent 🚀
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/ATaylorAerospace/Photonic-Waveguide/actions/workflows/ci.yml/badge.svg)](https://github.com/ATaylorAerospace/Photonic-Waveguide/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)](https://www.python.org/)
[![AWS](https://img.shields.io/badge/AWS-Bedrock%20AgentCore-orange.svg)](https://aws.amazon.com/bedrock/)
[![Dataset](https://img.shields.io/badge/HuggingFace-90K%20rows%20·%20v2.0.0-yellow.svg)](https://huggingface.co/datasets/Taylor658/SiN-photonic-waveguide-loss-efficiency)
[![MCP](https://img.shields.io/badge/MCP-FastMCP%20Server-green.svg)](https://github.com/jlowin/fastmcp)
[![Contact A Taylor](https://img.shields.io/badge/Contact-A%20Taylor-brightgreen.svg?logo=mail.ru&logoColor=white)](https://ataylor.getform.com/5w8wz)

An **Agentic AI Application** for analyzing, predicting, and optimizing Silicon Nitride (Si₃N₄) photonic waveguide performance. Powered by **deterministic physics tools** served via a **FastMCP server** — using **modesolverpy**, **JAX**, and **gdsfactory** — orchestrated by **AWS Bedrock Agents**, **Strands Agents SDK**, and **Amazon Bedrock AgentCore** for production-grade agentic infrastructure.

> 🚧 **Status:** Core agents stable · MCP physics server operational · AgentCore Runtime entrypoint included (cloud deployment not yet exercised end to end)

---

## 🤔 The Problem

Designing high-performance silicon nitride photonic waveguides is a complex, iterative process:

* **💥 Massive Parameter Space:** Waveguide geometry, cladding materials, deposition methods, etch processes, and annealing conditions create thousands of possible configurations.
* **🌀 Slow Design Cycles:** Traditional trial-and-error fabrication is expensive and time-consuming — each iteration takes weeks.
* **⚠️ Hidden Interactions:** Fabrication parameters interact in non-obvious ways, sidewall roughness, cladding choice, and annealing all affect loss in coupled ways.
* **🔥 Batch Variability:** Real fabrication runs show batch-to-batch variation that is difficult to predict or control without data-driven insights.
* **🧪 Fine-Tuning Limitations:** Fine-tuning a foundation model on waveguide data produces black-box predictions that cannot be mathematically verified, cannot perform true gradient-based inverse design, and cannot generate fabrication-ready outputs.

---

## 💡 The Solution

**SiN Photonic Waveguide MCP Agent** replaces foundation model fine-tuning with **deterministic physics solvers** served via a FastMCP server, complemented by ML models trained on 90,000 waveguide configurations:

* **🔬 Solve waveguide modes** — compute n_eff, optical confinement, mode field diameter, and group index with a fully vectorial finite-difference eigenmode solver (modesolverpy); repeated geometries are served from the DynamoDB cache in milliseconds.
* **⚡ Inverse design** — find optimal waveguide geometry via gradient-based optimization using automatic differentiation (JAX), not brute-force search.
* **🏭 Generate fabrication masks** — produce GDSII layout files automatically using gdsfactory (generic PDK), with inverse-taper edge couplers or grating couplers for I/O.
* **🔮 Fast-pass ML predictions** — an XGBoost model trained on the 90K configurations returns an instant propagation-loss estimate together with its held-out validation score (R² ≈ 0.74 on dataset version 2.0.0).
* **📊 Analyze fabrication data** — compare batches, find the process choices behind high loss, and uncover parameter correlations from the dataset.
* **🧪 Explain physics** — provide analytical photonic calculations and domain knowledge on demand.

> ⚠️ **Note:** This dataset is synthetic — predictions are based on synthetic training data and may differ from real foundry results. In version 2.0.0 the loss, effective index and confinement columns are derived from geometry, process and operating conditions (see [The Dataset](#-the-dataset)), so the XGBoost model has real structure to learn; `predict_loss` still reports its validation score with every prediction and warns when it is low. Use the physics tools for design decisions.

---

## 📦 The Dataset

The agent's analysis and prediction tools run on the [SiN Photonic Waveguide Loss & Efficiency dataset](https://huggingface.co/datasets/Taylor658/SiN-photonic-waveguide-loss-efficiency): 90,000 synthetic rows × 25 columns, **version 2.0.0**.

| | Version 1.x | Version 2.0.0 (current) |
| --- | --- | --- |
| **Propagation loss** | Random; unrelated to the design | Scattering + absorption + bend + leakage, from the inputs |
| **Effective index, confinement** | Unrelated to geometry | Effective-index model of the core (within 1% of the eigenmode solver for the reference core) |
| **Batches** | 50, each mixing every recipe | 72, one deposition × etch × anneal recipe each |
| **Validation checks passed** | 15 of 30 | 30 of 30 |
| **XGBoost held-out R²** | ≈ 0 | ≈ 0.74 |

* **Same layout:** column names, units and category values are unchanged from 1.x, so `data/download_dataset.py` and the query tools work as before.
* **Reproducible:** `data/generate_dataset.py` rebuilds the file from a fixed seed, and `data/validate_dataset.py` runs 30 checks before it is published.
* **Dataset card:** the card shown on HuggingFace is kept in `data/huggingface/README.md`.

If you downloaded the dataset before version 2.0.0, re-run `python data/download_dataset.py` and retrain with `python -m src.models.train`.

---

## 🧠 Why MCP Tools Instead of Fine-Tuning

| | Fine-Tuning a Foundation Model | MCP Physics Tools (This Repo) |
| --- | --- | --- |
| **Accuracy** | Limited to training data distribution | Wave optics solved directly for the requested configuration |
| **Optimization** | No true gradient-based inverse design | JAX autodiff drives the geometry to the target; a `converged` flag reports a miss |
| **Fabrication** | No layout output | GDSII layout files written by gdsfactory (generic PDK; map to a foundry PDK before tape-out) |
| **Compute** | Expensive retraining cycles | Deterministic calculations, cached per geometry |
| **Explainability** | Black-box predictions | Full mode profiles and convergence history |
| **Validation** | Cannot verify against wave optics | Any prediction or optimized geometry can be checked against the eigenmode solver |

---

## ✨ Features

| Module | Status | Description |
| --- | --- | --- |
| 🔬 Mode Solver Tool | ✅ Live | modesolverpy finite-difference eigenmode solver via MCP |
| ⚡ Inverse Design Tool | ✅ Live | JAX gradient-based optimization via MCP |
| 🏭 Mask Generation Tool | ✅ Live | gdsfactory GDSII layout generation via MCP |
| 🔮 Prediction Agent | ✅ Live | XGBoost fast-pass loss and efficiency prediction |
| ⚙️ Optimization Agent | ✅ Live | Inverse design parameter optimization |
| 📊 Analysis Agent | ✅ Live | Batch statistics and data exploration |
| 🧪 Physics Tools | ✅ Live | Analytical photonic calculations via MCP server |
| 📈 Visualization Tools | ✅ Live | `plot_chart` renders bar/line/scatter/histogram PNGs with matplotlib |
| 🧠 Knowledge Base | 🚧 Ingestion ready | Dataset chunked into Markdown documents and uploaded to S3 for a Bedrock Knowledge Base; KB/agent wiring planned |
| 💾 Session Memory | 🚧 Planned | Persistent user preferences via AgentCore Memory |
| 🛡️ Safety Policies | 🚧 Planned | Guardrails for design feasibility and uncertainty |

---

## 🏁 Getting Started

### Prerequisites

* ✅ Python 3.12+
* ✅ AWS Account with Bedrock model access enabled
* ✅ AWS CLI configured (`aws configure`)
* ✅ Docker (for AgentCore deployment)

### 🛠️ Setup

```bash
# Clone the repository
git clone https://github.com/ATaylorAerospace/Photonic-Waveguide.git
cd Photonic-Waveguide

# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install all dependencies (agent + physics + MCP)
pip install -r requirements.txt

# --- OR install the package with optional groups ---
pip install -e ".[physics,storage,dev]"

# Download the dataset from HuggingFace (used for batch analysis & RAG)
python data/download_dataset.py

# Train fast-pass XGBoost models (optional — for first-pass loss estimates)
python -m src.models.train

# Start the MCP physics server. The token is optional on loopback but
# required before exposing the server; the agent reads the same variable.
export MCP_SERVER_TOKEN=$(python -c "import secrets; print(secrets.token_hex(24))")
python -m mcp_server.server

# In a separate terminal (same MCP_SERVER_TOKEN) — run the agent
python -m src.agents.photonic_agent
```

### 🧪 Running Tests

```bash
pytest tests/
```

The same suite runs in GitHub Actions on every push and pull request (`.github/workflows/ci.yml`). Tests that need the physics backends (modesolverpy, gdsfactory, JAX) or a running MCP server skip themselves when those are absent, so the core suite stays fast.

---

## 🛠️ Technology Stack

| Layer | Technology |
| --- | --- |
| 🤖 Agent Framework | Strands Agents SDK (Python) |
| 🧠 LLM | Anthropic Claude Sonnet 4 via Amazon Bedrock |
| 🔬 Mode Solving | modesolverpy (fully vectorial finite-difference eigenmode solver) |
| ⚡ Inverse Design | JAX (autodiff gradient descent on an effective-index model) |
| 🏭 Mask Generation | gdsfactory + gdstk (GDSII Layout) |
| 🔌 Tool Protocol | FastMCP (Model Context Protocol) over HTTP, optional bearer token |
| 📈 Visualization | matplotlib (PNG charts from query results) |
| ☁️ Infrastructure | Amazon Bedrock AgentCore (Runtime entrypoint included; other services planned) |
| 📊 Fast Estimation | XGBoost, scikit-learn (first-pass predictions) |
| 📦 Bulk Data | Amazon S3 Express One Zone (Apache Parquet) |
| ⚡ Simulation Cache | Amazon DynamoDB (sub-10ms point lookups) |
| 🔎 Dataset Queries | PyArrow predicate pushdown over Parquet in S3 (Glue table provisioned for SQL engines) |
| 🔍 Observability | OpenTelemetry + CloudWatch (planned) |
| 🐳 Deployment | Docker + AgentCore Runtime |
| 🗄️ Vector Store | Amazon OpenSearch Serverless (planned) |
| 🔐 Identity | Amazon Cognito via AgentCore Identity (planned) |

---

## 🏛️ Architecture

The application uses a **physics first MCP architecture** where deterministic Python solvers replace foundation model fine-tuning:

```
┌─────────────────────────────────────────────────────────────┐
│                      User / Engineer                        │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│  Layer 1: Strands Agents SDK (Agent Framework)              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐                  │
│  │Prediction│  │Optimiza- │  │ Analysis │   Coordinator     │
│  │  Agent   │  │tion Agent│  │  Agent   │◄── Agent          │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘                  │
│       │              │              │                        │
│  ┌────▼─────┐  ┌────▼─────┐  ┌────▼─────┐                  │
│  │ML Tools  │  │MCP Client│  │Data      │  Physics &        │
│  │(XGBoost) │  │(calls    │  │Tools     │  Viz Tools        │
│  │          │  │ server)  │  │          │                    │
│  └──────────┘  └────┬─────┘  └──────────┘                   │
└──────────────────────┼──────────────────────────────────────┘
                       │ MCP over streamable HTTP (optional bearer token)
┌──────────────────────▼──────────────────────────────────────┐
│  Layer 2: FastMCP Physics Server (mcp_server/)              │
│  ┌────────────────┐ ┌──────────────┐ ┌───────────────┐     │
│  │solve_waveguide_│ │optimize_     │ │generate_      │     │
│  │mode            │ │waveguide     │ │mask           │     │
│  │                │ │              │ │               │     │
│  │ modesolverpy   │ │ JAX autodiff │ │ gdsfactory    │     │
│  │ (Eigenmode FDE)│ │ (Autodiff    │ │ (GDSII Layout)│     │
│  │                │ │  Gradient    │ │               │     │
│  │                │ │  Descent)    │ │               │     │
│  └────────────────┘ └──────────────┘ └───────────────┘     │
└─────────────────────────────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│  Layer 3: Amazon Bedrock AgentCore (Infrastructure)         │
│  Runtime · Memory · Gateway · Policy · Identity · Obs.      │
└─────────────────────────────────────────────────────────────┘
```

**🔬 Layer 1 — Strands Agents SDK:** Code-level agent logic with the `@tool` decorator, multi-agent orchestration using the "Agents as Tools" pattern (`ask_prediction_agent`, `ask_optimization_agent`, `ask_analysis_agent`), and model-agnostic LLM access. Tools call the MCP server for physics computations through an event-loop-safe client that sends the shared bearer token.

**⚡ Layer 2 — FastMCP Physics Server:** Three deterministic physics tools — **modesolverpy** for eigenmode solving, **JAX** for gradient-based inverse design, and **gdsfactory** for GDSII mask generation — served via a single FastMCP server.

**☁️ Layer 3 — Amazon Bedrock AgentCore:** Production infrastructure. The serverless Runtime is wired up today through `src/agents/agentcore_app.py`; persistent Memory, the MCP-based Gateway, natural-language Policy guardrails, Cognito Identity, and CloudWatch Observability are planned.

---

## 🔬 MCP Physics Tools — Deep Dive

### Tool 1: `solve_waveguide_mode` (modesolverpy)

When the prediction agent suggests a waveguide configuration (e.g., a 1.5µm wide, 400nm tall SiN core with SiO₂ cladding at 1550nm TE), the MCP server passes these exact parameters to modesolverpy. It runs a **fully vectorial finite-difference eigenmode solve** to calculate the effective refractive index, optical confinement factor, mode field diameter and group index of the lowest-order mode of the requested polarization, and reports the mode's TE fraction so the agent can see what it got. This lets the agent validate its ML-driven loss predictions against actual wave optics.

For the reference 1.5 µm × 400 nm core at 1550 nm it returns n_eff = 1.702, confinement 0.69 and group index 2.03 (quasi-TE). A TM request on a wide core widens the search automatically (2, then 6, then 10 modes), because higher-order TE modes sit above the first TM mode. A core too small to guide light (e.g. 0.3 µm × 100 nm) raises a clear error instead of returning the simulation window's box mode, whose n_eff lies below the cladding index.

Cost is explicit: at the default 20 nm grid one eigen-solve takes about 12 s on a 4-core machine (n_eff converged to ~1e-4; 30 nm agrees to the same level, 40 nm runs in ~2 s but is ~0.01 off), and the group index needs a second solve at λ + 1 nm. The tool therefore exposes `grid_step_um` and `include_group_index`, and every result is cached in DynamoDB so a repeated geometry returns in milliseconds.

### Tool 2: `optimize_waveguide` (JAX)

For rigorous, physics grounded inverse design to minimize insertion loss or hit a specific coupling efficiency, the MCP server runs **gradient descent** with **JAX automatic differentiation** on a differentiable analytic waveguide model. Instead of just querying the 90K dataset for the closest match, the agent mathematically "slides" down the loss gradient to a width and height that meet the target. The whole descent runs as a single compiled JAX loop (one compilation per metric, reused across requests), the returned convergence trace is sampled to at most 200 points (`history_stride` says how many iterations each point spans), and the `converged` flag reports whether the target was actually reached, so an unreachable target is never mistaken for an optimum.

* **Model:** the effective-index method — the core height sets a slab mode whose index then confines the mode laterally — so every metric depends on both width and height. Against the eigenmode solver's quasi-TE mode it is typically within 1% on n_eff and 0.02 on confinement (worst case measured: 3% and 0.11 on a tall, narrow 0.6 µm × 600 nm core). The loss terms are heuristics in the confinement, not a fabrication model.
* **Step size:** a Polyak step, which needs no tuning because a reachable target has a known optimum (zero error). Default requests converge in roughly 10–60 iterations; `learning_rate` caps each step as a fraction of the search range.
* **Scope:** a SiN core in SiO₂, quasi-TE. `polarization` and `constraints` are recorded but do not change the result. Confirm a final geometry with `solve_waveguide_mode`.

### Tool 3: `generate_mask` (gdsfactory)

Once the agent has optimized the waveguide, the engineer needs to physically build it. gdsfactory is the industry-standard Python library for photonic layout generation. The MCP server exposes a `generate_mask` tool that, when the user finalizes the design, uses gdsfactory to automatically render the **GDSII file** — a straight waveguide section of the requested length with inverse tapers (down to a 0.2 µm tip) or elliptical grating couplers at both ends — and returns the file path to the user's workspace. The core height is not a mask dimension, so it is stored with the width and I/O type in the cell's metadata. Output filenames are suffixed with a hash of the design parameters, so two different designs can never overwrite each other's mask file (and the DynamoDB cache can never serve a stale one).

---

## 🗄️ Hybrid Storage Architecture

For a high-precision photonics MCP server, a single database is insufficient. The data needs fall into two distinct categories — **bulk experimental data** (the 90K rows) and **fast stateful lookups** (simulation cache) — requiring a hybrid approach.

### Layer 1: Bulk Data — Amazon S3 Express One Zone (Parquet)

The `SiN-photonic-waveguide-loss-efficiency` dataset is stored in **Apache Parquet** format on **S3 Express One Zone**.

* **Why S3 Express One Zone:** Built for AI/ML workloads, offering 10x faster access and single-digit millisecond latency vs standard S3. This matters when the analysis tools page through the dataset on every agent turn.
* **Why Parquet:** Enables columnar reads — the analysis tools can grab only waveguide widths and heights without loading the entire 90K rows of metadata. Dramatically reduces memory footprint and I/O.
* **Cost Efficiency:** While storage is slightly higher than S3 Standard, request costs are 50% lower — saving money when `photonic_agent.py` frequently queries the dataset for global search.

```python
# Example: Columnar read from S3 Express One Zone
import pyarrow.parquet as pq
table = pq.read_table(
    "s3://photonic-waveguide-data--usw2-az1--x-s3/dataset.parquet",
    columns=["width_um", "height_nm", "propagation_loss_dB_cm"]
)
```

### Layer 2: Simulation Cache — Amazon DynamoDB

Individual results from `modesolverpy` runs and `gdsfactory` layout paths are stored in **DynamoDB** for sub-10ms point lookups.

* **Why DynamoDB:** Before running an expensive eigenmode solve, the MCP server checks DynamoDB to see if that exact waveguide geometry (`Width: 1.5µm, Height: 400nm, λ: 1550nm, TE`) has been simulated before. This prevents redundant physics calculations.
* **Schema:** A SHA-256 hash of the validated tool inputs is the partition key; the tool's full result (for a mode solve: n_eff, confinement factor, MFD, group index, TE fraction) is stored as JSON.
* **TTL:** Cache entries expire after 30 days to prevent stale results from dominating the cache.

```
┌─────────────────────────────────────────────────────────┐
│  DynamoDB Table: photonic-simulation-cache-dev           │
│                                                          │
│  PK: geometry_hash (SHA-256 of sorted params)           │
│  SK: "MODE#1550.0nm#TE" | "OPTIM#propagation_loss#0.2"  │
│      | "GDS#edge_coupler"                               │
│                                                          │
│  Attributes:                                             │
│    result  (the tool's full output, as JSON)            │
│    params  (the validated inputs, as JSON)              │
│    created_at, ttl                                       │
└─────────────────────────────────────────────────────────┘
```

### Layer 3: SQL Dataset Queries — Amazon S3 Tables

**S3 Tables** provides a managed table experience directly on top of the Parquet files in S3.

> ℹ️ **Current implementation:** `mcp_server/storage/s3_tables.py` runs these filters with PyArrow's dataset API (predicate and column pushdown) against the Parquet object in the Express bucket, falling back to the local Parquet/CSV copy. The storage stack also registers a Glue table over a copy of the data so SQL engines such as Athena can query it; the `S3_TABLES_DATABASE` / `S3_TABLES_TABLE` settings are reserved for that path and are not read by the server yet.

* **Benefit:** Run SQL-like filters (e.g., `SELECT * WHERE propagation_loss_dB_cm < 2.0 AND polarization = 'TE'`) directly against the HuggingFace dataset stored in S3, without loading it into memory first.
* **Impact:** Makes the MCP server's knowledge tools much lighter on RAM — the agent's analysis sub-agent can query 90K rows without ever loading the full DataFrame.

```python
# Example: S3 Tables query via PyArrow dataset
import pyarrow.dataset as ds
dataset = ds.dataset(
    "s3://photonic-waveguide-data--usw2-az1--x-s3/",
    format="parquet"
)
low_loss = dataset.to_table(
    filter=(ds.field("propagation_loss_dB_cm") < 2.0) &
           (ds.field("polarization") == "TE"),
    columns=["width_um", "height_nm", "propagation_loss_dB_cm"]
)
```

### Storage Flow

```
┌──────────────────────────────────────────────────────────────┐
│  MCP Server receives tool call                               │
│                                                              │
│  1. CHECK CACHE (DynamoDB)                                   │
│     └─ geometry_hash → hit? → return cached result           │
│                                                              │
│  2. CACHE MISS → RUN PHYSICS                                 │
│     ├─ modesolverpy / JAX / gdsfactory                      │
│     └─ WRITE result to DynamoDB cache                        │
│                                                              │
│  3. DATASET QUERIES (S3 Express One Zone)                    │
│     ├─ Parquet columnar reads for the analysis tools         │
│     └─ S3 Tables SQL filters for analysis sub-agent          │
└──────────────────────────────────────────────────────────────┘
```

---

## 📁 Repository Layout

```
Photonic-Waveguide/
├── README.md                       # Project documentation
├── LICENSE                         # MIT
├── pyproject.toml                  # Python project config
├── requirements.txt                # Python dependencies
├── .gitignore
├── .dockerignore                   # Keeps data/models/docs out of the image
├── .github/workflows/ci.yml        # Test suite on every push / pull request
│
├── docs/
│   ├── silnitride.png              # README banner (rendered, do not edit by hand)
│   └── banner/banner.html          # Banner source → scripts/render_banner.py
│
├── mcp_server/
│   ├── __init__.py
│   ├── server.py                   # FastMCP server entry point
│   ├── auth.py                     # Optional bearer-token auth (MCP_SERVER_TOKEN)
│   ├── config.py                   # Material library & server config
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── mode_solver.py          # modesolverpy eigenmode solver
│   │   ├── _modesolverpy_compat.py # NumPy 2 / SciPy shims for modesolverpy
│   │   ├── inverse_design.py       # JAX inverse design engine
│   │   └── mask_gen.py             # gdsfactory GDSII generation
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── cache.py                # DynamoDB simulation cache
│   │   ├── s3_access.py            # Shared S3 filesystem with failure cool-down
│   │   ├── s3_dataset.py           # S3 Express One Zone Parquet reader
│   │   └── s3_tables.py            # Filtered dataset queries (PyArrow pushdown)
│   └── schemas/
│       ├── __init__.py
│       └── waveguide.py            # Pydantic I/O models
│
├── data/
│   ├── download_dataset.py         # Fetch dataset from HuggingFace
│   ├── generate_dataset.py         # Regenerate the dataset from a physics-informed model
│   ├── validate_dataset.py         # 30 consistency checks to run before publishing
│   ├── huggingface/README.md       # Source of the HuggingFace dataset card
│   └── README.md                   # Data dictionary and notes
│
├── src/
│   ├── __init__.py
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── photonic_agent.py       # Coordinator agent + REPL
│   │   ├── agentcore_app.py        # AgentCore Runtime entrypoint (/invocations, /ping)
│   │   ├── model.py                # Shared Bedrock model factory
│   │   ├── sub_agent_tools.py      # Sub-agents exposed as coordinator tools
│   │   ├── prediction_agent.py     # ML inference sub-agent
│   │   ├── optimization_agent.py   # Design optimization sub-agent
│   │   ├── analysis_agent.py       # Data analysis sub-agent
│   │   └── system_prompts.py       # All agent system prompts
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── mcp_client.py           # Event-loop-safe MCP client helper
│   │   ├── data_tools.py           # Dataset loading and filtering
│   │   ├── prediction_tools.py     # XGBoost inference tools
│   │   ├── optimization_tools.py   # MCP client → optimize_waveguide
│   │   ├── physics_tools.py        # MCP client → solve_waveguide_mode
│   │   ├── mask_tools.py           # MCP client → generate_mask
│   │   └── visualization_tools.py  # matplotlib charts rendered to PNG
│   ├── models/
│   │   ├── __init__.py
│   │   ├── train.py                # Train regression models
│   │   ├── features.py             # Shared feature order, encodings and dataset column mapping
│   │   ├── evaluate.py             # Model evaluation and metrics
│   │   └── serve.py                # Cached model loading for inference
│   ├── knowledge_base/
│   │   ├── __init__.py
│   │   ├── prepare_kb.py           # Chunk the dataset into Markdown docs for a Bedrock KB
│   │   └── upload_s3.py            # Upload the documents to S3
│   └── config/
│       ├── __init__.py
│       ├── aws_config.py           # AWS resource configuration
│       └── agent_config.py         # Agent parameters
│
├── infrastructure/
│   ├── cloudformation/
│   │   ├── agentcore-stack.yaml    # AgentCore resources
│   │   ├── bedrock-agent-stack.yaml# Bedrock Agent + KB
│   │   └── data-stack.yaml         # S3 + OpenSearch
│   │   └── storage-stack.yaml      # S3 + DynamoDB + Glue table + IAM role
│   ├── cdk/
│   │   ├── app.py                  # CDK app entry point
│   │   └── stacks/
│   │       ├── agent_stack.py
│   │       ├── data_stack.py
│   │       └── observability_stack.py
│   └── docker/
│       ├── Dockerfile              # AgentCore Runtime container
│       └── docker-compose.yml      # Local development
│
├── tests/
│   ├── test_tools.py               # Unit tests for tools
│   ├── conftest.py                 # Keeps tests off a locally downloaded dataset
│   ├── test_agents.py              # Coordinator wiring (direct + sub-agent tools)
│   ├── test_agentcore_app.py       # AgentCore Runtime entrypoint (stubbed agent)
│   ├── test_auth.py                # Bearer-token auth against a live FastMCP server
│   ├── test_mcp_client.py          # MCP client helper (unwrapping, loop safety, token)
│   ├── test_predictions.py         # Training, evaluation and prediction round trip
│   ├── test_data_tools.py          # Dataset query tools (in-memory dataset)
│   ├── test_visualization_tools.py # Chart rendering
│   ├── test_knowledge_base.py      # KB document preparation and upload
│   ├── test_storage.py             # Cache hashing and storage fallbacks
│   ├── test_s3_access.py           # Shared S3 cool-down and model loader cache
│   ├── test_mcp_server.py          # MCP server schema tests
│   ├── test_inverse_design.py      # JAX optimizer (needs jax)
│   ├── test_mode_solver.py         # Eigenmode solver (needs modesolverpy)
│   ├── test_mask_gen.py            # GDSII generation (needs gdsfactory)
│   ├── test_download_dataset.py    # Download script path handling
│   ├── test_generate_dataset.py    # Dataset generator and validator
│   ├── test_eval_scenarios.py      # Keeps evals/ in sync with tool schemas
│   ├── test_mcp_integration.py     # MCP integration tests (needs running server)
│   └── evals/
│       ├── eval_config.yaml        # AgentCore Evaluations config
│       └── eval_scenarios.json     # Test scenarios
│
├── notebooks/
│   ├── 01_data_exploration.ipynb   # EDA on the dataset
│   ├── 02_model_training.ipynb     # Train and evaluate models
│   └── 03_agent_demo.ipynb         # Interactive agent demo
│
└── scripts/
    ├── setup_aws.sh                # AWS resource provisioning
    ├── deploy_agentcore.sh         # Deploy to AgentCore Runtime
    ├── render_banner.py            # Re-render docs/silnitride.png from its HTML source
    └── run_evals.sh                # Run evaluation suite
```

---

## ▶️ Usage Examples

### 🔬 Mode Solving Query

```python
agent("What is the effective refractive index and confinement factor for a "
      "1.5µm wide, 400nm tall SiN waveguide with SiO2 cladding "
      "at 1550nm TE polarization?")
```

### 🔮 Prediction Query

```python
agent("What propagation loss should I expect for a 1.5µm wide, 400nm tall "
      "SiN waveguide with SiO2 cladding, deposited by LPCVD, etched with RIE, "
      "annealed at 900°C for 3 hours, operating at 1550nm TE polarization "
      "at room temperature?")
```

### ⚙️ Optimization Query

```python
agent("I need propagation loss below 0.3 dB/cm at 1550nm TE. What waveguide "
      "dimensions and fabrication process should I use? "
      "I'm constrained to LPCVD deposition.")
```

### 🏭 Mask Generation Query

```python
agent("Generate a GDSII mask for my optimized 1.2µm wide, 350nm tall waveguide. "
      "Use a 10mm straight section with edge couplers.")
```

### 📊 Analysis Query

```python
agent("Compare the average propagation loss across the three deposition methods. "
      "Which gives the lowest loss for TE polarization at 1550nm?")
```

### 🧪 Batch QC Query

```python
agent("Show me the propagation-loss statistics for BATCH_12. "
      "How does it compare to BATCH_23?")
```

### 📈 Chart Query

```python
agent("Plot the mean propagation loss per deposition method as a bar chart.")
# -> query_dataset(group_by="deposition_method") feeds plot_chart, which writes
#    output/charts/chart_bar_<hash>.png and returns the path
```

---

## 🧠 Knowledge Base Ingestion

The dataset can be turned into retrieval-friendly documents for an Amazon Bedrock Knowledge Base: a summary document with per-column statistics plus Markdown chunks of 200 rows each, with the column header repeated so every chunk stands on its own.

```bash
# Write output/knowledge_base/{summary.md, rows_*.md, manifest.json}
python -m src.knowledge_base.prepare_kb

# Upload them to s3://$KB_S3_BUCKET/$KB_S3_PREFIX for the Knowledge Base data source
export KB_S3_BUCKET=my-kb-bucket
python -m src.knowledge_base.upload_s3
```

Wiring the resulting Knowledge Base into the agent as a retrieval tool is still on the roadmap.

---

## 🚀 Deployment

### Start the MCP Physics Server

```bash
# Run the FastMCP server (must be running before the agent)
export MCP_SERVER_TOKEN=$(python -c "import secrets; print(secrets.token_hex(24))")
python -m mcp_server.server
# Listens on http://127.0.0.1:8000/mcp by default; set MCP_SERVER_HOST=0.0.0.0
# to expose it beyond the local machine — and keep MCP_SERVER_TOKEN set when
# you do, since without it the server accepts unauthenticated requests.
```

### Deploy to AgentCore Runtime

`src/agents/agentcore_app.py` wraps the coordinator agent in the AgentCore Runtime contract (`POST /invocations`, `GET /ping` on port 8080). Try it without any container:

```bash
python -m src.agents.agentcore_app

curl -X POST http://localhost:8080/invocations \
     -H 'Content-Type: application/json' \
     -d '{"prompt": "What is n_eff for a 1.5um x 400nm SiN waveguide at 1550nm TE?"}'
```

To deploy, install the CLI and run the script. The first run configures the deployment for that entrypoint and writes `.bedrock_agentcore.yaml`:

```bash
# The `agentcore` command ships in the starter toolkit, not in bedrock-agentcore itself
pip install bedrock-agentcore-starter-toolkit

# Build and run the runtime container locally (requires Docker)
scripts/deploy_agentcore.sh --local

# Deploy to AWS
scripts/deploy_agentcore.sh
```

> ℹ️ The deployed agent calls the physics tools at `MCP_SERVER_URL`, so the MCP server must be hosted somewhere the runtime can reach. The entrypoint is tested locally; a full cloud deployment has not been exercised from this repository yet. AWS now steers new projects to its `@aws/agentcore` CLI, and the starter-toolkit CLI used here prints a notice saying so.

### Docker Compose (Local Development)

```bash
# Start both MCP server and agent (pass MCP_SERVER_TOKEN to enable auth)
MCP_SERVER_TOKEN=change-me docker compose -f infrastructure/docker/docker-compose.yml up
```

### Environment Variables

```bash
export AWS_REGION=us-west-2
export AWS_PROFILE=photonic-agent-dev
export BEDROCK_MODEL_ID=us.anthropic.claude-sonnet-4-20250514-v1:0
export DATASET_PATH=data/SiN_Photonic_Waveguide_Loss_Efficiency.csv
export MODEL_ARTIFACTS_PATH=models/
export CHART_OUTPUT_DIR=output/charts    # where plot_chart writes PNGs
export MCP_SERVER_URL=http://localhost:8000/mcp
export MCP_SERVER_HOST=127.0.0.1   # server bind address; 0.0.0.0 to expose
export MCP_SERVER_PORT=8000
export MCP_SERVER_TOKEN=            # shared bearer token (server + agent); empty = no auth

# Knowledge base ingestion
export KB_OUTPUT_DIR=output/knowledge_base
export KB_S3_BUCKET=                # bucket for the Bedrock Knowledge Base data source
export KB_S3_PREFIX=knowledge-base/

# Hybrid Storage Architecture (defaults match scripts/setup_aws.sh with ENV=dev)
export S3_BUCKET_NAME=photonic-waveguide-data--usw2-az1--x-s3
export S3_DATASET_KEY=dataset.parquet
export DYNAMODB_TABLE_NAME=photonic-simulation-cache-dev
export S3_TABLES_DATABASE=photonic_waveguide_db_dev
export S3_TABLES_TABLE=waveguide_measurements
```

---

## 🔧 Recent Fixes & Performance Improvements

### Round 8 — README accuracy

* Planned AgentCore services (Memory, Gateway, Policy, Identity, Observability) and the vector store are marked as planned; only the Runtime entrypoint is wired up.
* Dataset queries are described as they work today (PyArrow pushdown over Parquet), and the DynamoDB diagram shows the attributes actually stored.
* Removed the "yield" wording (the dataset has no yield column) and the "ready for foundry submission" claim (layouts use the generic PDK); the repository layout lists four missing files.

### Round 7 — dataset version 2.0.0

* **Published dataset regenerated:** the HuggingFace dataset is now version 2.0.0, produced by `data/generate_dataset.py`. Loss, effective index and confinement follow from the inputs, each of the 72 batches has one recipe, and every row is labelled `Synthetic`.
* **Model score:** the XGBoost model's held-out R² rises from about 0 to about 0.74, so `predict_loss` now separates designs instead of returning the dataset average.
* **Dataset card in the repo:** `data/huggingface/README.md` is the source of the HuggingFace card, and a test keeps its column list in step with the generator.

### Round 6 — a dataset the model can learn from

* **Generator:** `data/generate_dataset.py` rebuilds the 90,000-row dataset with the same columns and categories, deriving effective index, confinement and every loss term from the inputs (see `data/README.md`). It is reproducible from its seed.
* **Validator:** `data/validate_dataset.py` runs 30 checks before publishing. The generated data passes all of them; the version 1 file passed 15.
* **Result:** trained on the generated data, the repository's XGBoost model reaches a held-out R² of about 0.74 (about 0 on the version 1 file) and its predictions separate designs.

### Round 5 — the code now matches the published dataset

* **Column names:** the code expected `width_um`, `propagation_loss_dB_cm`, `anneal_temp_C`… but the HuggingFace dataset publishes `waveguide_width`, `propagation_loss`, a single `annealing_params` string, and so on. Training stopped with "Missing required columns" and `query_low_loss_waveguides` filtered on a column that did not exist. `data/download_dataset.py` now writes the names the code uses (keeping every original column), and training accepts the dataset in either form.
* **Category values:** the encodings listed HDPCVD, ICP-RIE, Wet and SiN, none of which occur in the data, while the real Sputtering, ICP, Wet Etch and Polymer silently fell back to another category's code. The encodings now cover exactly the published values, and an unknown value is an error in training and in `predict_loss`.
* **Honest predictions:** training records the held-out R² next to the model and `predict_loss` returns it, with a warning when it is low. On the version 1 data it was about 0, because propagation loss there did not vary with the inputs.
* **Glue table:** the schema in `storage-stack.yaml` now lists all 27 columns of the downloaded file in order (it listed 12, one of which did not exist).
* Verified end to end against the real 90,000-row download: the download script, training, `predict_loss`, and the dataset query tools.

### Round 4 — inverse design that converges, a stricter solver

* **Inverse design actually converges:** with default settings the optimizer never moved — the squared error was identical at iteration 0 and 200 for every metric, and the midpoint of the search range (2.65 µm × 450 nm) came back as the answer. The old model also derived every metric from the width alone, so the returned height was meaningless. It is now an effective-index model that depends on both dimensions and agrees with the eigenmode solver (about 1% on n_eff, 0.02 on confinement for typical cores), driven by a Polyak step size inside the same compiled loop; default requests converge in roughly 10–60 iterations.
* **Mode solver refuses non-guided modes:** a core too small to confine light used to return the simulation window's box mode (n_eff below the cladding index) as a normal result. It is now an error.
* **TM modes of wide cores:** a TM request on a 5 µm core failed because higher-order TE modes sit above the first TM mode; the solver now widens its mode search automatically.
* **Mask metadata and tapers:** `generate_mask` stores the core height in the GDS cell metadata as documented (it was dropped before), and the inverse-taper tip is never wider than the waveguide.
* **Dataset filters fail loudly:** `query_dataset` raises on a filter column that does not exist instead of silently returning unfiltered rows.
* **AgentCore path that exists:** there was no runtime entrypoint to deploy and the documented install did not provide the `agentcore` command. `src/agents/agentcore_app.py` and `scripts/deploy_agentcore.sh` now provide both.
* **Honest prompts and docs:** agent prompts name the tools the agents actually hold and tell them to check `converged`; the README no longer claims global optima or "eigenmode expansion" (modesolverpy is a finite-difference eigenmode solver).
* **Banner:** the mode inset now shows the buried core the solver models (it drew a core on a substrate), and the convergence inset is a real default-settings run.

### Round 3 — security, features and a compiled optimizer

* **Bearer-token auth on the MCP server:** setting `MCP_SERVER_TOKEN` turns on FastMCP's static token verifier (`mcp_server/auth.py`); the agent's MCP client sends the same token and Docker Compose passes it to both services. Without a token the server still runs, but only loopback binding is appropriate.
* **Mode-solver cost is a parameter:** `solve_waveguide_mode` takes `grid_step_um` (20 nm default, ~12 s per eigen-solve; 40 nm ≈ 2 s) and `include_group_index` (the group index needs a second solve). Warm-starting the second solve from the first eigenvector was measured and rejected — it was slower. The MCP client now has an explicit 300 s timeout (`MCP_CLIENT_TIMEOUT_S`) so long solves are not cut off.
* **Compiled descent:** the inverse-design loop runs entirely inside one `jax.lax.while_loop` (no host round-trip per iteration, one compilation per metric) and returns a sampled convergence trace (≤ 200 points plus `history_stride`) instead of up to 5,000 values.
* **Charts are real:** `plot_chart` renders bar, line, scatter and histogram PNGs with matplotlib into `CHART_OUTPUT_DIR`, named by content so identical requests reuse the file.
* **Knowledge-base ingestion:** `src/knowledge_base/prepare_kb.py` chunks the dataset into Markdown documents with a statistics summary and manifest; `upload_s3.py` pushes them to S3 for a Bedrock Knowledge Base data source.
* **One S3 probe per process:** both storage readers share an `S3Access` object, so a failed S3 attempt puts every reader into the same five-minute cool-down instead of each probing (and timing out) on its own.
* **Shared model loader:** `src/models/serve.py` owns the mtime-keyed model cache used by prediction and evaluation alike.
* **CI, notebooks, banner:** GitHub Actions runs the suite on every push and pull request; the notebooks import the repository without manual path tweaks; and the README banner is rendered from `docs/banner/banner.html` by `scripts/render_banner.py`, so it tracks the architecture instead of being a static picture.

### Physics tools on a fresh install

* **Compatible dependency set:** modesolverpy 0.4.4 predates NumPy 2 and modern SciPy, while gdsfactory's dependencies require them. `mcp_server/tools/_modesolverpy_compat.py` restores the handful of removed APIs modesolverpy relies on, so all three physics tools now run side by side on current NumPy/SciPy/JAX/gdsfactory. The unused `sax` dependency (whose NumPy requirement conflicted with modesolverpy) was dropped.
* **Mode solver correctness:** confinement and mode-field diameter are computed on the solver's cell-centre grids with the field oriented `[y, x]`; a `polarization="TM"` request now returns the lowest-order quasi-TM mode (previously always the fundamental TE mode), and the result reports the mode's TE fraction.
* **Mask generator on gdsfactory 9:** the generic PDK is activated automatically, each design gets its own layout cell (repeat calls no longer fail on a duplicate cell name), and grating couplers attach directly to the waveguide instead of to the inverse-taper tip.
* **Infrastructure that matches the code:** the CloudFormation IAM role grants the `s3express:CreateSession` and `dynamodb:DescribeTable` permissions the server actually needs, config defaults use the `-dev` resource names the setup script provisions, and the setup script uploads the Parquet copy the Glue table points at.
* **Packaging and scripts:** `pip install -e .` now pulls in `pyarrow` (imported unconditionally by the storage layer), `pytest tests/` works from a checkout, `DATASET_PATH` / `MODEL_ARTIFACTS_PATH` are honoured everywhere, `data/download_dataset.py` works from any directory, and the Docker image serves the MCP server by default with a `.dockerignore` keeping data, models and docs out of the build context.

### Efficiency and robustness

* **Inverse design compiles once per metric:** the JIT-compiled loss/gradient function takes the target, wavelength and bounds as traced arguments, so new requests no longer pay a fresh compilation; results carry a `converged` flag and targets outside the model's range (e.g. a confinement above 1) are rejected up front.
* **Cheaper dataset access:** a failed S3 attempt is remembered for five minutes instead of being retried (and logged) on every call, column reads stop at the requested row limit instead of reading whole columns, and `query_low_loss_waveguides` reads only the rows it returns.
* **Agents as tools:** the three specialist sub-agents now run on the configured Bedrock model and are exposed to the coordinator as `ask_prediction_agent`, `ask_optimization_agent` and `ask_analysis_agent`; agent-side settings live in one place (`src/config/agent_config.py`) and tool defaults come from `mcp_server/config.py`.
* **REPL and model cache:** responses are printed once (the streaming callback is disabled), Ctrl-D exits cleanly, and the XGBoost model cache is keyed on the file's modification time so a retrained model is picked up without a restart.
* **Safer default bind:** the MCP server listens on `127.0.0.1` unless `MCP_SERVER_HOST` says otherwise (the Docker image sets `0.0.0.0`).

### Earlier round

* **Correct mask caching:** generated GDS filenames now carry a geometry hash, so designs sharing a filename can no longer overwrite each other while the DynamoDB cache serves a stale path. `output_filename` is validated as a bare filename (no path separators) to prevent writes outside the output directory.
* **Honest mask API:** unused `bend_radius_um` and `routing` parameters were removed from `generate_mask` (layouts are straight sections with tapers/couplers); `num_bends` was dropped from the output.
* **Event-loop-safe MCP clients:** agent tools now call the physics server through a shared helper (`src/tools/mcp_client.py`) that works inside or outside a running asyncio loop and unwraps MCP results into plain dicts.
* **Faster inverse design:** the optimizer uses a JIT-compiled `jax.value_and_grad` in normalized coordinates — one model evaluation per iteration and no hand-tuned per-parameter gradient scaling.
* **Faster predictions:** the XGBoost model is loaded once and cached instead of being re-read from disk on every call.
* **Leaner data queries:** S3 Tables reads stop as soon as the row limit is reached, aggregations run natively in Arrow, and `read_dataset_columns` is capped (default 50 rows) so tools can't dump the full 90K-row dataset into the agent context.
* **Robust mode analysis:** the confinement calculation no longer guesses the field orientation from the array shape (superseded by the cell-centre grid handling above).
* **Non-blocking startup & visible errors:** the DynamoDB cache connects lazily on first use instead of at import, and cache/storage fallbacks are logged instead of silently swallowed. Tool inputs are validated before cache lookups, so invalid or unnormalized requests can't fragment or poison the cache.

---

## 🙏 Contributing

Contributions of all kinds are welcome:

* **🔬 Physics Tools:** Improve solver accuracy or add new backends.
* **⚡ Optimization Algorithms:** Add new inverse design strategies.
* **🏭 Mask Generation:** Expand layout capabilities and PDK support.
* **🔮 Prediction Models:** Improve ML accuracy with new architectures.
* **📖 Documentation:** Improve developer experience.
* **🖼️ Banner:** `docs/silnitride.png` is rendered from `docs/banner/banner.html` by `python scripts/render_banner.py` (headless Chromium); update the HTML alongside architecture changes rather than editing the PNG.
* **🧪 Tests:** Increase test coverage.
* **📡 Real-World Datasets:** Measured fabrication and characterization data from real devices are especially welcome as they help validate and improve both the physics tools and prediction models.

---

## 👤 Author

**A Taylor**

[![Contact A Taylor](https://img.shields.io/badge/Contact-A%20Taylor-brightgreen.svg?logo=mail.ru&logoColor=white)](https://ataylor.getform.com/5w8wz)

---

## 📄 License

MIT © A Taylor 2026
