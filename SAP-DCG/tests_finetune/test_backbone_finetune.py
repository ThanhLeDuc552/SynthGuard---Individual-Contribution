#!/usr/bin/env python3
"""
Experiment: backbone-only vs per-class-from-scratch vs backbone + per-class fine-tune (CTGAN),
on rare attack classes. Real train attack flows only (no SMOTE-NC rows).

Protocol: val -> select per-class fine-tune params (privacy gate first, then utility);
test -> reported once, never used for selection; holdout untouched.

Usage:  python test_backbone_finetune.py [--quick] [--backbone-steps N] [--rare-threshold N]
"""
import argparse, itertools, json, pickle, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "components"))
warnings.filterwarnings("ignore")

from ctgan_generator_ft import CTGANGenerator          # noqa: E402
from dataset_splitter import DatasetSplitter            # noqa: E402

DATA = HERE.parents[1] / "dataset/UNSW_NB15/oversampled/unsw_nb15_attacks_original.csv"
SEED = 42


# ----------------------------------------------------------------------------- metrics
class Space:
    """Standardised log1p space fitted on real train rows; used for DCR / ENN."""
    def __init__(self, train, feats):
        self.feats = feats
        X = train[feats].astype(float).clip(lower=0)
        self.mu, self.sd = np.log1p(X).mean(), np.log1p(X).std().replace(0, 1)

    def __call__(self, df):
        X = df[self.feats].astype(float).clip(lower=0)
        return ((np.log1p(X) - self.mu) / self.sd).to_numpy()


def dup_rate(syn, real_all, feats):
    r = set(map(tuple, real_all[feats].round(6).to_numpy()))
    return float(np.mean([tuple(x) in r for x in syn[feats].round(6).to_numpy()]))


def privacy_stats(syn, train, cls, sp, feats):
    real_c = sp(train[train.Attack == cls])
    s = sp(syn)
    nn = NearestNeighbors(n_neighbors=1).fit(real_c)
    dcr = nn.kneighbors(s)[0][:, 0]
    nn2 = NearestNeighbors(n_neighbors=2).fit(real_c)
    loo = nn2.kneighbors(real_c)[0][:, 1]                    # real->real nearest (leave-one-out)
    return dict(dup=dup_rate(syn, train, feats), dcr_med=float(np.median(dcr)),
                real_loo_med=float(np.median(loo)), dcr_ratio=float(np.median(dcr) / max(np.median(loo), 1e-9)))


def enn_agree(syn, train, cls, sp, k=5):
    nn = NearestNeighbors(n_neighbors=k).fit(sp(train))
    idx = nn.kneighbors(sp(syn))[1]
    lab = train.Attack.to_numpy()[idx]
    return float(np.mean((lab == cls).mean(axis=1) > 0.5))


def make_clf(seed):
    return RandomForestClassifier(n_estimators=120, n_jobs=-1, random_state=seed, min_samples_leaf=1)


def class_f1(train, extra, eval_df, cls, feats, seed):
    tr = pd.concat([train, extra], ignore_index=True) if extra is not None else train
    clf = make_clf(seed).fit(tr[feats], tr.Attack)
    pred = clf.predict(eval_df[feats])
    return f1_score(eval_df.Attack == cls, pred == cls)


def oof_conf(syn, cls, clf_real, feats):
    cols = list(clf_real.classes_)
    return float(clf_real.predict_proba(syn[feats])[:, cols.index(cls)].mean())


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--backbone-steps", type=int, default=1500)
    ap.add_argument("--scratch-steps", type=int, default=600)
    ap.add_argument("--rare-threshold", type=int, default=1000)
    ap.add_argument("--target-n", type=int, default=1000, help="augment class up to this many rows")
    ap.add_argument("--min-dcr-ratio", type=float, default=0.5, help="privacy gate: syn DCR >= ratio * real LOO NN dist")
    ap.add_argument("--eval-seeds", type=int, default=3)
    a = ap.parse_args()

    df = pd.read_csv(DATA)
    sp_ = DatasetSplitter(random_state=SEED)
    df = sp_.clean_dataset(df)
    S = sp_.split_train_val_test_holdout(df)
    train, val, test = S["train"], S["val"], S["test"]       # holdout deliberately never touched
    feats = [c for c in train.columns if c not in ("Attack", "Label")]
    med = train[feats].replace([np.inf, -np.inf], np.nan).median()      # train-only statistics
    for d in (train, val, test):
        d[feats] = d[feats].replace([np.inf, -np.inf], np.nan).fillna(med)
    counts = train.Attack.value_counts()
    rare = [c for c in counts.index if counts[c] < a.rare_threshold]
    print("train counts:\n", counts.to_string(), "\nrare classes:", rare)

    space = Space(train, feats)
    gen = CTGANGenerator(device="cpu", random_state=SEED, weights_dir=HERE / "outputs" / "weights")
    t0 = time.time()
    cache = HERE / "outputs" / f"backbone_{a.backbone_steps}.pkl"
    if cache.exists():
        st = pickle.load(open(cache, "rb"))
        gen.preprocessor, gen.unified_model, gen.backbone_D, gen.backbone_pac = st
        print("backbone loaded from cache", cache.name)
    else:
        print("backbone:", gen.train_backbone(train, steps=a.backbone_steps))
        pickle.dump((gen.preprocessor, gen.unified_model, gen.backbone_D, gen.backbone_pac), open(cache, "wb"))

    grid = list(itertools.product([100, 300, 800], [2e-5, 1e-4], [False, True])) if not a.quick \
        else list(itertools.product([100, 300], [1e-4], [False, True]))
    clf_real = make_clf(SEED).fit(train[feats], train.Attack)

    rows, sel_log = [], []
    for cls in rare:
        n_c = int(counts[cls]); n_syn = max(300, a.target_n - n_c)
        print(f"\n=== {cls}: n_train={n_c} val={int((val.Attack==cls).sum())} test={int((test.Attack==cls).sum())} n_syn={n_syn}")

        def evaluate(syn, tag, params=None):
            pv = privacy_stats(syn, train, cls, space, feats)
            f1v = np.mean([class_f1(train, syn, val, cls, feats, SEED + s) for s in range(1)])
            return dict(cls=cls, config=tag, params=params, f1_val=f1v, conf=oof_conf(syn, cls, clf_real, feats),
                        enn=enn_agree(syn, train, cls, space), **pv,
                        admissible=(pv["dup"] == 0 and pv["dcr_ratio"] >= a.min_dcr_ratio))

        # (1) backbone only
        syn1 = gen.sample_class(gen.unified_model, cls, n_syn, conditional=True, seed=SEED)
        r1 = evaluate(syn1, "1_backbone_only")
        # (2) scratch per class
        m2 = gen.train_scratch_class(train, cls, steps=a.scratch_steps)
        syn2 = gen.sample_class(m2, cls, n_syn, conditional=False, seed=SEED)
        r2 = evaluate(syn2, "2_scratch_per_class")
        # (3) backbone + fine-tune: grid on val, privacy gate then utility
        cands = []
        for steps, lr, fz in grid:
            m3 = gen.finetune_class(train, cls, steps=steps, lr=lr, freeze_early=fz)
            syn3 = gen.sample_class(m3, cls, n_syn, conditional=True, seed=SEED)
            r = evaluate(syn3, "3_backbone_finetune", dict(steps=steps, lr=lr, freeze_early=fz))
            r["score"] = r["f1_val"] + 0.25 * r["conf"] + 0.25 * r["enn"]
            cands.append((r, syn3)); sel_log.append(r)
            print(f"   ft steps={steps:4d} lr={lr:.0e} freeze={fz!s:5} f1v={r['f1_val']:.3f} conf={r['conf']:.2f} "
                  f"enn={r['enn']:.2f} dup={r['dup']:.3f} dcr_ratio={r['dcr_ratio']:.2f} adm={r['admissible']}")
        ok = [c for c in cands if c[0]["admissible"]]
        if ok:
            best, syn3 = max(ok, key=lambda c: c[0]["score"])
        else:
            best, syn3 = None, None
        print("   selected:", best["params"] if best else "NONE admissible (falls back to backbone-only)")
        r3 = dict(best) if best else dict(r1, config="3_backbone_finetune(fallback=1)", params=None)

        # final report: val + test F1 (several classifier seeds), no-augmentation baseline
        base_v = np.mean([class_f1(train, None, val, cls, feats, SEED + s) for s in range(a.eval_seeds)])
        base_t = np.mean([class_f1(train, None, test, cls, feats, SEED + s) for s in range(a.eval_seeds)])
        syn_map = {"1_backbone_only": syn1, "2_scratch_per_class": syn2, "3_backbone_finetune": syn3 if syn3 is not None else syn1}
        for r in (r1, r2, r3):
            key = r["config"].split("(")[0]
            syn = syn_map[key]
            r["f1_val_avg"] = np.mean([class_f1(train, syn, val, cls, feats, SEED + s) for s in range(a.eval_seeds)])
            r["f1_test_avg"] = np.mean([class_f1(train, syn, test, cls, feats, SEED + s) for s in range(a.eval_seeds)])
            r["f1_val_base"], r["f1_test_base"] = base_v, base_t
            rows.append(r)

    res = pd.DataFrame(rows)
    out = HERE / "outputs"
    res.to_csv(out / "comparison.csv", index=False)
    pd.DataFrame(sel_log).to_csv(out / "finetune_grid_val.csv", index=False)
    cols = ["cls", "config", "f1_val_base", "f1_val_avg", "f1_test_base", "f1_test_avg", "dup", "dcr_ratio", "enn", "admissible"]
    print("\n" + res[cols].round(3).to_string(index=False))
    print(f"\ntotal {time.time()-t0:.0f}s ; saved to {out}")


if __name__ == "__main__":
    main()
