"""Candidate pool + regeneration loop for SynthGuard's generation module.

Flow, per attack class:
    generate candidates -> drop exact copies of training rows -> score each row (MIA risk, 0..1)
    -> accept rows with risk < tau, reject the rest -> regenerate the deficit -> repeat until the
    class target is reached, rounds run out, or the generator stalls.

The generator and the risk scorer are plugged in as plain callables, so the loop works with the
CTGAN from fix_pipeline.py, a TVAE, or both, and with whatever scorer the risk-scoring module
(shadow generators + calibration) ends up exposing.

    generator(cls, n, seed) -> DataFrame   rows of class `cls`, original column space, label column set
    scorer(df)              -> array       risk per row in [0, 1], higher = more likely a training member
"""
from dataclasses import dataclass, field
import numpy as np, pandas as pd

LABEL = "Attack"
META = ["_cls", "_src", "_round", "_risk", "_status"]


@dataclass
class LoopConfig:
    targets: dict                       # class -> number of rows to release
    tau: object = 0.5                   # accept if risk < tau; float, or dict class -> float
    oversample: float = 1.5             # ask for this many times the deficit (before the acceptance-rate correction)
    max_rounds: int = 10
    patience: int = 2                   # stop a class after this many rounds with no new accepted row
    batch_min: int = 200
    batch_max: int = 200_000
    drop_train_copies: bool = True      # a synthetic row identical to a training row is rejected outright
    seed: int = 0


def _hash_rows(df, cols):
    return pd.util.hash_pandas_object(df[cols], index=False).to_numpy()


class CandidatePool:
    """Every generated row with its source, round, risk and status (accepted / rejected_risk / rejected_dup)."""

    def __init__(self):
        self.parts = []

    def add(self, df, cls, src, rnd, risk, status):
        d = df.copy()
        d["_cls"], d["_src"], d["_round"], d["_risk"], d["_status"] = cls, src, rnd, risk, status
        self.parts.append(d)

    def frame(self):
        return pd.concat(self.parts, ignore_index=True) if self.parts else pd.DataFrame(columns=META)

    def accepted(self, cls=None):
        f = self.frame()
        f = f[f["_status"] == "accepted"]
        return f if cls is None else f[f["_cls"] == cls]


def run_loop(generators, scorer, train, cfg, log=print):
    """generators: dict name -> callable. Returns (release, pool, report)."""
    gens = generators if isinstance(generators, dict) else {"gen": generators}
    feats = [c for c in train.columns if c != LABEL]
    seen = set(_hash_rows(train, feats)) if cfg.drop_train_copies else set()
    pool, rows = CandidatePool(), []
    rng = np.random.default_rng(cfg.seed)

    for cls, target in cfg.targets.items():
        tau = cfg.tau[cls] if isinstance(cfg.tau, dict) else cfg.tau
        have, made, dup, hi, idle, stop = 0, 0, 0, 0, 0, "max_rounds"
        kept_hashes = set()
        for rnd in range(1, cfg.max_rounds + 1):
            deficit = target - have
            if deficit <= 0:
                stop = "done"; break
            rate = max(have / made, 0.05) if made and have else (1.0 if not made else 0.05)
            n_req = int(np.clip(np.ceil(deficit * cfg.oversample / rate), cfg.batch_min, cfg.batch_max))
            got_new = 0
            for name, g in gens.items():
                n_g = max(1, n_req // len(gens))
                cand = g(cls, n_g, int(rng.integers(1 << 31)))
                cand = cand[cand[LABEL] == cls].reset_index(drop=True)       # labels are never overwritten
                made += len(cand)
                if cand.empty:
                    continue
                h = _hash_rows(cand, feats)
                is_dup = np.array([x in seen or x in kept_hashes for x in h])
                if is_dup.any():
                    pool.add(cand[is_dup], cls, name, rnd, np.nan, "rejected_dup"); dup += int(is_dup.sum())
                cand, h = cand[~is_dup].reset_index(drop=True), h[~is_dup]
                if cand.empty:
                    continue
                risk = np.asarray(scorer(cand), dtype=float)
                ok = risk < tau
                pool.add(cand[ok], cls, name, rnd, risk[ok], "accepted")
                pool.add(cand[~ok], cls, name, rnd, risk[~ok], "rejected_risk")
                kept_hashes.update(h[ok]); have += int(ok.sum()); hi += int((~ok).sum()); got_new += int(ok.sum())
            idle = idle + 1 if got_new == 0 else 0
            if have >= target:
                stop = "done"; break
            if idle >= cfg.patience:
                stop = "stalled"; break
        rows.append(dict(cls=cls, target=target, accepted=min(have, target), generated=made,
                         rejected_dup=dup, rejected_risk=hi, rounds=rnd, stop=stop,
                         shortfall=max(target - have, 0)))
        log(f"  {cls}: accepted {min(have, target)}/{target} ({stop}, {rnd} rounds)")

    report = pd.DataFrame(rows).set_index("cls")
    acc = pool.accepted()
    # if a class has more accepted rows than its target, keep the lowest-risk ones
    acc = acc.sort_values("_risk")
    release = acc[acc.groupby("_cls").cumcount() < acc["_cls"].map(cfg.targets)] if len(acc) else acc
    release = release.drop(columns=META, errors="ignore").sample(frac=1, random_state=cfg.seed).reset_index(drop=True)
    return release, pool.frame(), report


def ctgan_generator(model, p, inverse, label=LABEL, max_tries=6):
    """Adapter for the single CTGAN from fix_pipeline.py: conditional sampling on one class, then inverse transform.
    `inverse` is fix_pipeline.inverse. Returns only rows whose generated label equals the requested class."""
    def gen(cls, n, seed):
        out, tries = [], 0
        while sum(map(len, out)) < n and tries < max_tries:
            s = model.sample(max(n * 2, 100), condition_column=label, condition_value=cls)
            out.append(s[s[label] == cls]); tries += 1
        s = pd.concat(out, ignore_index=True).head(n) if out else pd.DataFrame(columns=[label])
        return inverse(s, p, seed) if len(s) else s
    return gen
