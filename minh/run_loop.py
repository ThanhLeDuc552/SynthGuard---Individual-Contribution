"""Run the candidate pool + regeneration loop on a trained CTGAN (v1 or v2).

Put generation_loop.py and fix_pipeline.py in src/, this file in the project root, then e.g.

  python run_loop.py --quick                       # small test: 300 rows per class, 3 rounds
  python run_loop.py                               # real run: as many rows per class as the CTGAN can give (cap 2000)

Defaults match the v1 run (TAG smote10k). Change the three paths for v2.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import pairwise_distances_argmin_min, pairwise_distances

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src import fix_pipeline as f
from src.generation_loop import LoopConfig, run_loop, ctgan_generator

ap = argparse.ArgumentParser()
ap.add_argument("--train-csv", default=str(ROOT / "dataset" / "UNSW_NB15" / "final" / "unsw_nb15_attacks_smote_10k.csv"),
                help="the exact rows the CTGAN was trained on. v1 = the 123,977-row smote_10k file; v2 = the 121,920-row _v2 file")
ap.add_argument("--model", default=str(ROOT / "outputs" / "ctgan_unsw_nb15_smote_10k_smote10k.pt"))
ap.add_argument("--out", default=str(ROOT / "outputs" / "loop_v1"))
ap.add_argument("--per-class", type=int, default=2000, help="rows to release per class (the target)")
ap.add_argument("--tau", type=float, default=0.5, help="accept a row if risk < tau")
ap.add_argument("--max-rounds", type=int, default=6)
ap.add_argument("--ref", type=int, default=30000, help="training rows used as the reference set for the distance score")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
if a.quick: a.per_class, a.max_rounds, a.ref = 300, 3, 8000
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

# ---- 1. data and model ----------------------------------------------------------------------------
train = pd.read_csv(a.train_csv)
print("train rows:", len(train), "| classes:", train[f.LABEL].nunique(), "(v1 should be 123977, v2 121920)")
from ctgan import CTGAN
model = CTGAN.load(a.model)
p = f.fit_prep(train)                      # prep is learned from the real training rows only (not saved with the model)

# ---- 2. stand-in risk score: closeness to the training set (distance to closest record) ----------------
# NOT a membership-inference score. It is a placeholder with the same interface (row -> 0..1, high = risky)
# until the Cyber team's scorer exists. risk = share of training rows whose own nearest-neighbour distance
# is LARGER than the candidate's distance to its nearest training row, so 1.0 = closer than any typical member.
feat = [c for c in train.columns if c != f.LABEL and c not in p["drop"]]
def embed(df):
    X = df[feat].replace([np.inf, -np.inf], np.nan).fillna(0).astype(float).copy()
    for c in p["log"]:
        if c in X: X[c] = np.log1p(X[c].clip(lower=0))
    return ((X - mu) / sd).to_numpy(dtype=np.float32)
base = train[feat].replace([np.inf, -np.inf], np.nan).fillna(0).astype(float).copy()
for c in p["log"]:
    if c in base: base[c] = np.log1p(base[c].clip(lower=0))
mu, sd = base.mean(), base.std().replace(0, 1)
rng = np.random.default_rng(a.seed)
ref_idx = rng.choice(len(train), size=min(a.ref, len(train)), replace=False)
REF = embed(train.iloc[ref_idx])
probe = embed(train.iloc[ref_idx[: min(3000, len(ref_idx))]])
# nearest OTHER reference row for each probe row (the 0-distance self match is skipped)
d_self = np.sort(pairwise_distances(probe, REF, n_jobs=-1), axis=1)[:, 1]
d_self_sorted = np.sort(d_self)
def scorer(df):
    d = pairwise_distances_argmin_min(embed(df), REF)[1]
    return 1.0 - np.searchsorted(d_self_sorted, d, side="left") / len(d_self_sorted)

# ---- 3. loop --------------------------------------------------------------------------------------
classes = train[f.LABEL].value_counts().index.tolist()
cfg = LoopConfig(targets={c: a.per_class for c in classes}, tau=a.tau, max_rounds=a.max_rounds, seed=a.seed)
t0 = time.time()
release, pool, report = run_loop({"ctgan": ctgan_generator(model, p, f.inverse)}, scorer, train, cfg)
print(report.to_string())
print(f"done in {(time.time()-t0)/60:.1f} min | released {len(release)} rows")

# ---- 4. save --------------------------------------------------------------------------------------
release.to_csv(out / "released.csv", index=False)
pool.to_csv(out / "candidate_pool.csv", index=False)     # every candidate with source, round, risk, status
report.to_csv(out / "loop_report.csv")
json.dump(vars(a), open(out / "run_config.json", "w"), indent=1)
print("saved to", out)
