#!/usr/bin/env python3
"""
Control (0): CTGAN trained on the SMOTE/SMOTE-NC datasets in dataset/UNSW_NB15/final_v3
(the current pipeline), vs the real-only backbone (+ per-class fine-tune result from comparison.csv).
Same real split / metrics / classifier as test_backbone_finetune.py. Val/test are real rows only.
Caveat: the SMOTE files were built from an unknown split, so some of our val/test rows may be inside
them (overlap printed); this can only INFLATE the SMOTE-trained numbers.
"""
import pickle, sys, warnings
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "components"))
warnings.filterwarnings("ignore")
import test_backbone_finetune as T
from ctgan_generator_ft import CTGANGenerator
from dataset_splitter import DatasetSplitter

STEPS, RARE = 1500, ["Shellcode", "Analysis", "Worms"]
FILES = {"smote_10k": "unsw_nb15_attacks_smote_10k.csv", "smotenc": "unsw_nb15_attacks_smotenc.csv"}
FINAL = T.DATA.parents[1] / "final_v3"

df = pd.read_csv(T.DATA); sp_ = DatasetSplitter(random_state=T.SEED); df = sp_.clean_dataset(df)
S = sp_.split_train_val_test_holdout(df); train, val, test = S["train"], S["val"], S["test"]
feats = [c for c in train.columns if c not in ("Attack", "Label")]
med = train[feats].replace([np.inf, -np.inf], np.nan).median()
for d in (train, val, test):
    d[feats] = d[feats].replace([np.inf, -np.inf], np.nan).fillna(med)
space = T.Space(train, feats); counts = train.Attack.value_counts()
clf_real = T.make_clf(T.SEED).fit(train[feats], train.Attack)
key = lambda d: set(pd.util.hash_pandas_object(d[feats].round(6), index=False))

rows = []
for name, fn in FILES.items():
    sm = pd.read_csv(FINAL / fn); sm[feats] = sm[feats].replace([np.inf, -np.inf], np.nan).fillna(med)
    ks = key(sm)
    ov = lambda d: float(np.mean([k in ks for k in pd.util.hash_pandas_object(d[feats].round(6), index=False)]))
    print(f"[{name}] rows={len(sm)} exact-overlap with our val={ov(val):.2f} test={ov(test):.2f}")
    cache = HERE / "outputs" / f"backbone_{name}_{STEPS}.pkl"
    gen = CTGANGenerator(device="cpu", random_state=T.SEED, weights_dir=HERE / "outputs" / "weights")
    if cache.exists():
        gen.preprocessor, gen.unified_model, gen.backbone_D, gen.backbone_pac = pickle.load(open(cache, "rb"))
    else:
        print("  training on SMOTE data:", gen.train_backbone(sm, steps=STEPS))
        pickle.dump((gen.preprocessor, gen.unified_model, gen.backbone_D, gen.backbone_pac), open(cache, "wb"))
    for cls in RARE:
        n_syn = max(300, 1000 - int(counts[cls]))
        syn = gen.sample_class(gen.unified_model, cls, n_syn, conditional=True, seed=T.SEED)
        pv = T.privacy_stats(syn, train, cls, space, feats)
        r = dict(cls=cls, config=f"0_trained_on_{name}", dup=pv["dup"], dcr_ratio=pv["dcr_ratio"],
                 enn=T.enn_agree(syn, train, cls, space), conf=T.oof_conf(syn, cls, clf_real, feats),
                 f1_val_avg=np.mean([T.class_f1(train, syn, val, cls, feats, T.SEED + s) for s in range(3)]),
                 f1_test_avg=np.mean([T.class_f1(train, syn, test, cls, feats, T.SEED + s) for s in range(3)]))
        rows.append(r); print(r)
res = pd.DataFrame(rows); res.to_csv(HERE / "outputs" / "smote_baseline.csv", index=False)
real = pd.read_csv(HERE / "outputs" / "comparison.csv")
cols = ["cls", "config", "f1_val_avg", "f1_test_avg", "dup", "dcr_ratio", "enn"]
base = real[["cls", "f1_val_base", "f1_test_base"]].drop_duplicates().assign(config="no_augmentation").rename(
    columns={"f1_val_base": "f1_val_avg", "f1_test_base": "f1_test_avg"})
print(pd.concat([base, real[cols], res[cols]]).sort_values(["cls", "config"]).round(3).to_string(index=False))
