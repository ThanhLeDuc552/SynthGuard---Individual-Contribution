# SAP-DCG: Sequential Adaptive Processing & Deep Conditional Generative Framework

A modular, four-stage intrusion detection resampling and evaluation pipeline for network flow datasets (specifically **NF-UNSW-NB15-v3**).

The framework integrates CTGAN deep conditional generation derived from Minh's pipeline (`minh/`) and two-tier intrusion detection & quality evaluation derived from Tuan's pipeline (`tuan/`):

1. **Intra-Attack SMOTE-NC Resampling** with a class-specific Synthetic Deficit calculation:
   $$t_c = \max\left(n_c, \min(t_{\max}, y_{\max} \cdot n_c)\right), \quad n_{\text{syn}} = \max(0, t_c - n_c)$$
2. **Deep Tabular Generative Modeling** (CTGAN / TVAE) trained under a fixed gradient update budget (42,000 steps), incorporating Minh's NetFlow preprocessing, PAC batch alignment, and conditional rejection sampling (`sample_by_class`) / pool sampling (`sample_pool_by_class`).
3. **Protocol-Aware Synthetic Sample Filtering** using inverse log/scaling transformations, NetFlow physical invariants, a 5-fold cross-validated XGBoost Out-Of-Fold (OOF) confidence gate, and Edited Nearest Neighbors (ENN, $n=3$) boundary checking.
4. **Two-Tier Intrusion Detection System (IDS)** derived from Tuan's ML-IDS:
   - **Tier 1 (Benign vs Attack Detector)**: Supervised XGBoost + IsolationForest & signed-log robust-Z anomaly detector (calibrated to `max_fpr`).
   - **Tier 2 (Multiclass AttackTyper)**: Multi-class XGBoost with balanced sample weights ($w = \text{balanced}^{0.5}$) and confidence gating (low confidence $\to$ `"Unknown"`).
5. **Unified Multi-Round Sequential Tuner**: Tunes hyperparameters across all four components sequentially with Optuna and $\epsilon$ early stopping criteria.
6. **5-Pillar Synthetic Data Quality Evaluation**: Measures Coverage, Validity, Fidelity (KS & correlation), Privacy (DCR & closer-to-train rate), and Utility (TRTR, TSTR, TR+S, ML Efficacy Ratio).

---

## Directory Structure

```
SAP-DCG/
├── README.md                     # Framework documentation & usage guide
├── run_pipeline.py               # Standalone CLI execution script
├── requirements.txt              # Python package dependencies
├── __init__.py                   # Package exports for SAP-DCG
│
├── dataset/                      # Self-contained dataset storage
│   ├── NF-UNSW-NB15-v3.csv       # Raw benchmark dataset (~577 MB)
│   ├── NetFlow_v3_Features.csv   # NetFlow-v3 schema definitions
│   ├── synthetic_deficit.json    # Pre-computed deficit quotas (n_syn, t_c, n_c)
│   ├── dev_splits/               # 80% Dev partition splits (train, val, test)
│   ├── holdout_set/              # 20% Pristine Holdout test set
│   ├── original/                 # Raw NetFlow v3 benchmark backup
│   ├── IDS-multiclass-classification/ # Resampled augmented datasets
│   └── generators/               # Legacy standalone generator inputs
│
├── components/                   # Modular pipeline components
│   ├── __init__.py
│   ├── dataset_splitter.py       # Independent partitioning & Benign/Attack disaggregation
│   ├── intra_attack_resampler.py # Component 1: Steps 1-6 SMOTE-NC & deficit logic
│   ├── tabular_generators.py     # Component 2: CTGAN (NetFlowPreprocessor) & TVAE (TVAEPreprocessor + per-class SDV)
│   ├── synthetic_sample_filter.py# Component 3: Domain rules, 5-Fold OOF gate & ENN (n=3)
│   └── final_ids_model.py        # Component 4: Two-Tier IDS model & 5-pillar metrics
│
├── orchestration/                # Multi-round coordination & optimization
│   ├── __init__.py
│   ├── pipeline_tuner.py         # Unified Tuner consolidating Rounds 1–4 optimization
│   └── pipeline_orchestrator.py  # Master 4-round sequential tuning pipeline
│
├── notebooks/                    # Interactive Jupyter diagnostic notebooks (DuckDB-accelerated)
│   ├── nf_unsw_v3_ctgan.ipynb    # CTGAN results & 8-section empirical diagnostics
│   └── nf_unsw_v3_tvae.ipynb     # TVAE results & 8-section empirical diagnostics
│
├── results/                      # Experiment outputs & comparison reports
│   ├── ctgan/                    # CTGAN pipeline runs (result_1, result_2)
│   ├── tvae/                     # TVAE pipeline runs (result_1)
│   └── ctgan_vs_tvae_comparison_report.md # Cross-generator empirical comparison
│
└── docs/                         # Architecture & dataset documentation
    ├── pipeline_plan.md          # Master pipeline plan, architecture & hyperparameters
    └── data_info.md              # Dataset hierarchy, active splits & legacy inventory
```

---

## The Core Components & Modules

| Module / Component | File | Key Responsibilities & Derived Logic |
| :--- | :--- | :--- |
| **Dataset Splitter** | `components/dataset_splitter.py` | Standalone reproducible dataset partitioning (single seed); extracts 80/20 Holdout and 70/10/20 Train/Val/Test dev splits; disaggregates Benign vs Attack flows upfront for independent processing. |
| **Component 1** | `components/intra_attack_resampler.py` | Calculates Synthetic Deficit $n_{\text{syn}}$ per minority attack class, normalizes continuous features, and resamples attack flows via SMOTE-NC without altering Benign distributions. |
| **Component 2** | `components/tabular_generators.py` | **CTGAN & TVAE Paths**: For **CTGAN**, uses `NetFlowPreprocessor`, PAC-aligned batch sizing, and conditional rejection sampling (`sample_by_class`). For **TVAE**, uses `TVAEPreprocessor` (`min_code_count=3`, `log_threshold=1000.0`) and trains per-minority-class `sdv.single_table.TVAESynthesizer` models (`_train_tvae`) with `sample_pool_by_class`, exporting per-class `.pkl` models to `weights/` and metadata via `get_generator_details()`. Both run under 42,000 gradient updates. |
| **Component 3** | `components/synthetic_sample_filter.py` | Enforces physical NetFlow domain invariants (TCP flag consistency, packet/byte constraints); gates samples via 5-Fold OOF XGBoost confidence; prunes boundary outliers via ENN ($n=3$). Fitted once upfront on real training flows. |
| **Component 4** | `components/final_ids_model.py` | **Tuan's Logic**: Two-Tier IDS architecture (Tier 1 Binary + Anomaly gating, Tier 2 AttackTyper multiclass). Optional sample weighting (`weight_method="none"` by default). Computes Macro F1, Balanced Accuracy, Detection Rate (DR), False Alarm Rate (FAR), MCC, PR-AUC, and 5-pillar synthetic quality metrics (`evaluate_synthetic_quality`). |

---

## Multi-Round Sequential Tuning Pipeline

The [`PipelineTuner`](orchestration/pipeline_tuner.py) and [`SequentialTuningPipeline`](orchestration/pipeline_orchestrator.py) coordinate the 4 sequential rounds:

1. **Upfront Initialization**: Disaggregates `train_benign` and `train_attacks` upfront; fits the 5-fold OOF XGBoost predictor and ENN index on real training attack flows before tuning starts.
2. **Round 1 (Component 1)**: Exhaustively evaluates SMOTE-NC multiplier factor $y_{\text{max}} \in [1, 5, 10, 15, 20, 25, 30, 40]$ without early stopping based on validation Macro F1 of the IDS model; plots the $y_{\max}$ tuning curve (`round1_ymax_tuning.png`).
3. **Round 2 (Component 2)**: Trains generator with fixed 42,000 gradient updates on the optimal Round 1 pre-balanced dataset; generates $10 \times n_{\text{syn}}$ candidate pool and evaluates downstream.
4. **Round 3 (Component 3)**: Exhaustively evaluates OOF confidence gate threshold $\theta_{\text{OOF}} \in [0.4, 0.5, 0.6, 0.7, 0.8]$ without early stopping; plots the threshold tuning curve (`round3_threshold_tuning.png`) and consolidated summary (`tuning_curves_summary.png`).
5. **Final Round (Component 4)**: Optimizes final Two-Tier IDS model hyperparameters (`n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_confidence`, `max_fpr`) using Tuan's search space. Evaluates performance across Validation, Test, and pristine Holdout sets, computes normalized Wasserstein & centroid distances, and reports 5-pillar synthetic data quality.

---

## Environment Setup

Tested on **WSL2 Ubuntu + Python 3.12 + CUDA (RTX 4050)**.

- **Use Python 3.12.** Python 3.14 has no wheels for `torch` / `sdv` / `ctgan` yet.
- **On WSL, copy the project into the Linux filesystem** (e.g. `~/SAP-DCG`) instead of running from `/mnt/c/...`; reading the large CSVs through `/mnt/c` is very slow.

```bash
# install uv (once)
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.bashrc

cd ~/SAP-DCG
uv venv --python 3.12 .venv
source .venv/bin/activate

# torch with CUDA first, then the rest
uv pip install torch --index-url https://download.pytorch.org/whl/cu124
uv pip install -r requirements.txt

# check GPU
python -c "import torch; print(torch.cuda.is_available())"
```

> A `uv` venv has no `pip` inside it: use `uv pip install ...`. Plain `pip install` hits Ubuntu's system pip
> and fails with `externally-managed-environment`.

### Known version issues
| Symptom | Cause | Fix |
|---|---|---|
| `TypeError: Invalid value for dtype 'str'` in `ctgan_generator.py` (`inverse`, line ~159) during CTGAN sampling | pandas 3.x string dtype rejects numeric rare values | Use `pandas<3` (pinned in `requirements.txt`) |
| `AttributeError: 'dict' object has no attribute 'columns'` in `tvae_generator.py` at `model.fit({"t": Z})` | `sdv` 1.32 single-table `fit()` expects a DataFrame | **Open.** Pin the `sdv` version the team used, or change to `model.fit(Z)` |

---

## Filter Diagnostics & Filter v2

The original `SyntheticSampleFilter` rejects ~97–100% of samples **even when the samples are real attack flows**,
which is why CTGAN/TVAE keep only a handful of synthetic rows. Full analysis: [`docs/filter_issues.md`](docs/filter_issues.md).

| File | Purpose |
|---|---|
| [`components/synthetic_sample_filter_v2.py`](components/synthetic_sample_filter_v2.py) | `SyntheticSampleFilterV2`: copy of the filter with fixes F1–F6, F8, F9. **The pipeline still uses the original filter.** |
| [`notebooks/filter_feature_diagnostics.ipynb`](notebooks/filter_feature_diagnostics.ipynb) | Feature typing (constant / categorical / spiky), per-class constant columns, NetFlow rule violations on real data, derived-feature check, per-gate pass rates. |
| [`notebooks/filter_v1_vs_v2_test.ipynb`](notebooks/filter_v1_vs_v2_test.ipynb) | Compares v1 vs v2 (and your own configs) on GOOD / BAD pools, exports CSV + DOCX report. |

### Run the notebooks
Requires `dataset/dev_splits/NF-UNSW-NB15-v3_{train,val}.csv`.

```bash
cd ~/SAP-DCG && source .venv/bin/activate
cd notebooks
jupyter notebook --no-browser   # open the printed http://localhost:8888/...?token=... link in a Windows browser
```
Or open the `.ipynb` in VS Code (WSL extension) with the `.venv` kernel.

- **Run from the `notebooks/` folder** (the notebooks locate `components/` and `dataset/` relative to it).
- **Run → Run All Cells.** Each notebook takes ~3–6 min (ENN is the slowest step).
- If an import fails after pulling new code, **Kernel → Restart Kernel** and run again.

### `filter_v1_vs_v2_test.ipynb`
Three test pools, all passed through `recompute_derived_features()` like generator output:

| Pool | What it is | A good filter should |
|---|---|---|
| GOOD real | real val attack flows | keep most |
| BAD wrong label | same flows, wrong class label | reject almost all |
| BAD shuffled | each column shuffled within class | reject almost all |

- **Try other settings:** edit the `CONFIGS` cell (parameters are documented in the cell above it), then re-run from that cell.
- **Test a real synthetic pool:** set `SYN_CSV` in section 5 (must be an *unfiltered* pool with an `Attack` column).
- **Export:** section 6 writes `outputs/filter_test/<timestamp>/` with `summary.csv`, `per_class_good.csv`,
  `oof_thresholds.csv`, `configs.csv` and `filter_test_report.docx`. Add comments to `NOTES` first if you want them in the report.

Reference result (% of pool kept):

| Filter | GOOD ↑ | BAD wrong label ↓ | BAD shuffled ↓ |
|---|---|---|---|
| v1 (original) | 0.00 | 0.00 | 0.00 |
| v2 | 67.31 | 5.41 | 0.00 |

### Using v2 in code
```python
from synthetic_sample_filter_v2 import SyntheticSampleFilterV2

flt = SyntheticSampleFilterV2(
    random_state=42,
    per_class_oof=True,   # F3: per-class OOF threshold
    oof_quantile=0.2,     #     threshold_c = min(0.6, q0.2 of real OOF confidence of class c)
    enn_min_agree=1,      # F4: neighbours (of 3) that must share the class; 2 = original, 0 = off
    cap_strategy="random" # F6: "random" or "top_oof" (original)
)
flt.fit_oof_predictor(train_attacks)
flt.fit_enn(train_attacks)
res = flt.filter_samples(synthetic_df=pool, real_train_df=train_attacks, syn_deficit=syn_deficit, oof_threshold=0.6)
kept = res["kept_df"]
```
It has the same interface as `SyntheticSampleFilter`. Switching the pipeline to v2 means changing the import and the
constructor in `orchestration/pipeline_orchestrator.py` (line ~135) and `orchestration/pipeline_tuner.py` (line ~818).
Not done yet: team decision.

---

## Standalone Usage

```bash
# Display CLI options
python run_pipeline.py --help

# Execute full pipeline with CTGAN generator and destination output folder
python run_pipeline.py --generator ctgan --t-max 10000 --output-dir outputs/experiment_1

# Execute full pipeline with TVAE generator
python run_pipeline.py --generator tvae --t-max 10000 --output-dir outputs/tvae_experiment
```

### Destination Output Artifacts

When executing `run_pipeline.py` with `--output-dir <path>` (or `--out-dir` / `--dest-dir`), all pipeline artifacts, checkpoints, and tuning plots are automatically exported to that destination directory:

| Artifact | File Format | Description |
| :--- | :--- | :--- |
| `evaluation_report.md` | Markdown (`.md`) | Comprehensive report: overall metrics table (Validation, Test, Holdout), per-class precision/recall/F1, confusion matrix, 5-pillar synthetic quality metrics, candidate evaluation tables, and embedded tuning plots. |
| `round1_ymax_tuning.png` | PNG Image | Publication-quality tuning curve across SMOTE-NC multiplication factors $y_{\max}$. |
| `round3_threshold_tuning.png` | PNG Image | Publication-quality tuning curve across OOF filter confidence thresholds $\theta_{\text{OOF}}$. |
| `tuning_curves_summary.png` | PNG Image | Consolidated 2-panel summary plot comparing Round 1 and Round 3 tuning curves. |
| `best_params.json` | JSON | All optimal hyperparameters discovered across Rounds 1–4. |
| `pipeline_tuning_summary.json` | JSON | Complete numerical evaluation payload across all partitions and tuning rounds. |
| `round2_best_weights.pt` | PyTorch / Metadata | Saved weights and preprocessor state for CTGAN, or TVAE checkpoint metadata (with per-class `.pkl` models in `weights/`). |
| `final_ids_model.joblib` | Model Checkpoint | Serialized state of the trained Two-Tier Intrusion Detection System. |
| `unsw_nb15_final_pipeline_train.csv` | CSV Dataset | The finalized, augmented NetFlow training dataset with balanced minority attack classes. |
| `synthetic_samples_kept.csv` | CSV Dataset | The quality-filtered synthetic attack flows generated by CTGAN/TVAE and retained by the sample filter. |

