#!/usr/bin/env python3
"""Diagnostics (no F1): (A) dataset sanity of real + SMOTE files, (B) mode-collapse / validity of generated rows."""
import pickle, sys, warnings
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.neighbors import NearestNeighbors
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "components")); warnings.filterwarnings("ignore")
import test_backbone_finetune as T
from ctgan_generator_ft import CTGANGenerator, CAT_CANDIDATES
from dataset_splitter import DatasetSplitter
OUT = HERE / "outputs"; FINAL = T.DATA.parents[1] / "final_v3"
RARE = ["Shellcode", "Analysis", "Worms"]
CNT = ["IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS"]

raw = pd.read_csv(T.DATA); feats = [c for c in raw.columns if c not in ("Attack", "Label")]


def rules(d):
    """Logical NetFlow constraints; returns violation rate per rule."""
    r = {
        "negative_value": (d[feats] < 0).any(axis=1),
        "non_integer_count": (d[CNT] % 1 != 0).any(axis=1),
        "nan_or_inf": ~np.isfinite(d[feats].astype(float)).all(axis=1),
        "pkts0_bytes>0_in": (d.IN_PKTS == 0) & (d.IN_BYTES > 0),
        "pkts0_bytes>0_out": (d.OUT_PKTS == 0) & (d.OUT_BYTES > 0),
        "bytes<pkts_in": d.IN_BYTES < d.IN_PKTS,
        "shortest>longest_pkt": d.SHORTEST_FLOW_PKT > d.LONGEST_FLOW_PKT,
        "min_ip_len>max_ip_len": d.MIN_IP_PKT_LEN > d.MAX_IP_PKT_LEN,
        "min_ttl>max_ttl": d.MIN_TTL > d.MAX_TTL,
        "dur_in>flow_dur": d.DURATION_IN > d.FLOW_DURATION_MILLISECONDS,
        "tcp_flags_on_non_tcp": (d.PROTOCOL != 6) & (d.TCP_FLAGS > 0),
        "icmp_type_on_non_icmp": (d.PROTOCOL != 1) & (d.ICMP_TYPE > 0),
        "iat_min>max": d.SRC_TO_DST_IAT_MIN > d.SRC_TO_DST_IAT_MAX,
    }
    return pd.Series({k: float(v.mean()) for k, v in r.items()})


# ------------------------------------------------------------------ A. dataset sanity
print("=" * 90, "\nA. DATASET SANITY\n", "=" * 90, sep="")
sets = {"real_original": raw, "smote_10k": pd.read_csv(FINAL / "unsw_nb15_attacks_smote_10k.csv"),
        "smotenc": pd.read_csv(FINAL / "unsw_nb15_attacks_smotenc.csv")}
rr = {}
for n, d in sets.items():
    rr[n] = rules(d)
    fe = int(d.duplicated(subset=feats).sum()); full = int(d.duplicated().sum())
    conflict = 0
    if fe:
        dd = d[d.duplicated(subset=feats, keep=False)]
        conflict = int((dd.groupby(feats, dropna=False).Attack.nunique() > 1).sum())
    print(f"{n}: rows={len(d)} dup_rows(all cols)={full} dup_feature_rows={fe} label_conflicts(same features, diff Attack)={conflict} "
          f"inf={int(np.isinf(d[feats].astype(float)).sum().sum())} nan={int(d[feats].isna().sum().sum())} "
          f"const_cols={[c for c in feats if d[c].nunique() <= 1]}")
print("\nrule violation rate by dataset:\n", pd.DataFrame(rr).round(4).to_string())
rows = []
spc = T.Space(raw.replace([np.inf, -np.inf], np.nan).fillna(0), feats)
for n, d in sets.items():
    for cls in RARE:
        x = d[d.Attack == cls]
        X = spc(x.replace([np.inf, -np.inf], np.nan).fillna(0))
        nn = NearestNeighbors(n_neighbors=2).fit(X).kneighbors(X)[0][:, 1]
        rows.append(dict(dataset=n, cls=cls, n=len(x), unique_rows=round(x.drop_duplicates(subset=feats).shape[0] / len(x), 3),
                         nn_dist_median=round(float(np.median(nn)), 3), frac_nn_dist_lt_0p05=round(float((nn < 0.05).mean()), 3)))
print("\nper-class diversity inside each dataset (unique ratio, within-set NN distance):\n", pd.DataFrame(rows).to_string(index=False))

# ------------------------------------------------------------------ B. generated data
print("\n" + "=" * 90, "\nB. GENERATOR OUTPUT: MODE COLLAPSE + VALIDITY\n", "=" * 90, sep="")
sp_ = DatasetSplitter(random_state=T.SEED)
S = sp_.split_train_val_test_holdout(sp_.clean_dataset(raw.copy()), verbose=False)
train = S["train"]; med = train[feats].replace([np.inf, -np.inf], np.nan).median()
train[feats] = train[feats].replace([np.inf, -np.inf], np.nan).fillna(med)
space = T.Space(train, feats); counts = train.Attack.value_counts()
codes = [c for c in CAT_CANDIDATES if c in feats and train[c].nunique() > 1]


def load(path):
    g = CTGANGenerator(device="cpu", random_state=T.SEED, weights_dir=OUT / "weights")
    g.preprocessor, g.unified_model, g.backbone_D, g.backbone_pac = pickle.load(open(path, "rb"))
    return g


gens = {"backbone_real": load(OUT / "backbone_1500.pkl"), "smote_10k": load(OUT / "backbone_smote_10k_1500.pkl"),
        "smotenc": load(OUT / "backbone_smotenc_1500.pkl")}
real_rules = {c: rules(train[train.Attack == c]) for c in RARE}


def tvd(a, b):
    pa, pb = a.value_counts(normalize=True), b.value_counts(normalize=True)
    idx = pa.index.union(pb.index)
    return 0.5 * float((pa.reindex(idx, fill_value=0) - pb.reindex(idx, fill_value=0)).abs().sum())


def diag(syn, cls, tag, hit=None):
    real = train[train.Attack == cls]; n = len(syn)
    R, Sx = space(real), space(syn)
    std_r, std_s = R.std(0), Sx.std(0); ok = std_r > 1e-9
    nn_ss = NearestNeighbors(n_neighbors=2).fit(Sx).kneighbors(Sx)[0][:, 1]   # syn->syn (collapse => ~0)
    nn_rr = NearestNeighbors(n_neighbors=2).fit(R).kneighbors(R)[0][:, 1]
    rad = max(np.quantile(nn_rr, 0.9) * 2, 1e-6)
    cov = float((NearestNeighbors(n_neighbors=1).fit(Sx).kneighbors(R)[0][:, 0] <= rad).mean())  # real rows covered by syn
    r = rules(syn)
    return dict(cls=cls, source=tag, n=n,
                unique_row_ratio=round(syn.drop_duplicates(subset=feats).shape[0] / n, 3),
                std_ratio_med=round(float(np.median(std_s[ok] / std_r[ok])), 2),
                std_ratio_min=round(float((std_s[ok] / std_r[ok]).min()), 2),
                cols_const_in_syn=int(sum(syn[c].nunique() <= 1 and real[c].nunique() > 1 for c in feats)),
                nn_ss_med=round(float(np.median(nn_ss)), 3), nn_rr_med=round(float(np.median(nn_rr)), 3),
                pct_syn_near_dup=round(float((nn_ss < 0.01).mean()), 3),
                coverage_of_real=round(cov, 3),
                code_tvd=round(float(np.mean([tvd(real[c], syn[c]) for c in codes])), 3),
                code_distinct=f"{np.mean([syn[c].nunique() for c in codes]):.1f}/{np.mean([real[c].nunique() for c in codes]):.1f}",
                rule_viol_syn=round(float(r.drop("negative_value").mean()), 4),
                rule_viol_real=round(float(real_rules[cls].drop("negative_value").mean()), 4),
                cond_hit_rate=hit)


def hit_rate(cls, m, k=2000):
    b = m.sample(k, condition_column="Attack", condition_value=cls)
    return round(float((b.Attack == cls).mean()), 3)


res = []
for cls in RARE:
    n_syn = max(300, 1000 - int(counts[cls])); print(f"-- {cls}: n_train={counts[cls]}")
    for k, g in gens.items():
        res.append(diag(g.sample_class(g.unified_model, cls, n_syn, True, seed=T.SEED), cls,
                        f"{k}(conditional)", hit_rate(cls, g.unified_model)))
    g = gens["backbone_real"]
    m3 = g.finetune_class(train, cls, steps=300, lr=1e-4)
    res.append(diag(g.sample_class(m3, cls, n_syn, True, seed=T.SEED), cls, "finetune_300@1e-4", hit_rate(cls, m3)))
    m2 = g.train_scratch_class(train, cls, steps=600)
    res.append(diag(g.sample_class(m2, cls, n_syn, False, seed=T.SEED), cls, "scratch_600"))
    ref = train[train.Attack == cls].sample(min(n_syn, counts[cls]), random_state=0)
    res.append(diag(ref, cls, "REFERENCE real subsample"))
df = pd.DataFrame(res); df.to_csv(OUT / "diagnostics_collapse.csv", index=False)
pd.set_option("display.width", 250)
for cls in RARE:
    print(f"\n[{cls}]\n", df[df.cls == cls].drop(columns="cls").to_string(index=False))
pd.DataFrame(rr).to_csv(OUT / "diagnostics_dataset_rules.csv")
