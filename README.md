# Energy Efficiency — Random Forest Regressor

This repository contains a small implementation of a Random Forest regressor built
from scratch (no scikit-learn for the model) and a training/EDA pipeline for the
UCI Energy Efficiency dataset (Heating and Cooling loads).

Repository layout
- `energyefficiency/` — canonical package with modular code:
  - `data/ingest.py` — download & load dataset, feature/target split and train/test split
  - `eda/eda.py` — exploratory data analysis utilities and image outputs
  - `model/` — `tree.py` (CART regression tree) and `random_forest.py` (ensemble)
  - `pipeline/train_pipeline.py` — training orchestration; accepts hyperparameters
  - `utils/eval.py` — metrics and plotting helpers
  - `cli.py` — small CLI to run `eda` and `train`
  - `run_eda.py`, `run_train.py` — programmatic entrypoints exposing `main()`
- `rfregressor/` — development environment and supporting files (contains the venv used during development)
- `artifacts/` — generated outputs (EDA plots, metrics, model metadata)
- `requirements.txt` — Python dependencies (pandas, numpy, matplotlib, seaborn, requests, openpyxl, pytest)

Quick start (Windows PowerShell)

1. Create and activate a virtual environment (recommended to use a fresh `.venv`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. Run EDA (downloads the dataset automatically if missing):

```powershell
python -m energyefficiency.cli eda
```

3. Train the Random Forest (defaults):

```powershell
python -m energyefficiency.cli train
```

4. Train with custom hyperparameters and target:

```powershell
python -m energyefficiency.cli train --n-estimators 50 --max-depth 12 --min-samples-split 2 --max-features 3 --target Cooling_Load --out-dir artifacts/run_cooling
```

Outputs
- EDA: `artifacts/eda/` (describe.csv, correlation.csv, heatmap, histograms, pairplot)
- Training: `artifacts/run/` (metrics.json, pred_vs_true.png, model_metadata.json)