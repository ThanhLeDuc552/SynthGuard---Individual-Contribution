#!/usr/bin/env python3
"""
CTGAN Tabular Deep Generative Model (Component 2 - CTGAN)

[FINETUNE VARIANT] Adds backbone -> per-class fine-tune (see class CTGANGenerator.train_backbone /
finetune_class / train_scratch_class). Derived from Minh's CTGAN training and tuning pipeline (`minh/src/ctgan_pipeline.py`,
`minh/src/fix_pipeline.py`, and `minh/notebooks/07_tune_ctgan.ipynb`):
- NetFlow-aware preprocessing (fit, transform, inverse):
  - Categorical handling with TOP_K common codes and rare value reconstruction.
  - Dropping constant and quasi-constant columns, restored on inverse.
  - Log1p transform on skewed numeric features (skew > 5), expm1 on inverse.
  - Post-generation validity constraints: clipping to real max, non-negative bounds,
    and rounding integer count columns (packets, bytes).
- Batch size and pac alignment (step = pac if pac % 2 == 0 else pac * 2).
- Conditional generation with rejection sampling (sample_by_class / sample_matched):
  Enforces exact class match, filters misconditioned flows, reports shortfalls.
- Checkpoint persistence and gradient update budget alignment.
"""

import os
import sys
import time
import pickle
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any

import numpy as np
import pandas as pd

# Prevent OpenMP runtime library conflict on Linux/Windows
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

try:
    from ctgan import CTGAN
except ImportError:
    raise ImportError("ctgan package is required. Install via `pip install ctgan`.")

curr_dir = Path(__file__).resolve().parent
COMPONENTS_DIR = curr_dir.parent / "components"
for _p in (curr_dir, COMPONENTS_DIR):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from intra_attack_resampler import resolve_paths

# Candidate categorical / discrete code columns in NetFlow schemas
CAT_CANDIDATES = [
    "PROTOCOL", "L7_PROTO", "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
    "ICMP_TYPE", "ICMP_IPV4_TYPE", "DNS_QUERY_TYPE", "FTP_COMMAND_RET_CODE",
    "MIN_TTL", "MAX_TTL",
]
ID_COLS = ["DNS_QUERY_ID"]
TOP_K_CATEGORICAL = 30
SKEW_LIMIT = 5.0

CTGAN_DIMS = {
    "256x256": (256, 256),
    "256x256x256": (256, 256, 256),
    "512x512": (512, 512),
}


class NetFlowPreprocessor:
    """
    Learns feature transformations, bounds, and categorical encodings strictly from real training data.
    Derived from `minh/src/fix_pipeline.py`.
    """

    def __init__(self, label_col: str = "Attack", top_k: int = TOP_K_CATEGORICAL, skew_limit: float = SKEW_LIMIT):
        self.label_col = label_col
        self.top_k = top_k
        self.skew_limit = skew_limit
        self.meta: Dict[str, Any] = {}

    def fit(self, df: pd.DataFrame) -> "NetFlowPreprocessor":
        p: Dict[str, Any] = {}
        clean_df = df.replace([np.inf, -np.inf], np.nan)

        # Categoricals: candidate columns + any object columns present
        obj_cols = [c for c in clean_df.columns if clean_df[c].dtype == "object" and c != self.label_col]
        p["cat"] = [c for c in CAT_CANDIDATES if c in clean_df.columns and c != self.label_col]
        for c in obj_cols:
            if c not in p["cat"]:
                p["cat"].append(c)

        # Drop constant, ID, or quasi-constant (>99.9% identical) columns
        drop_dict = {}
        for c in clean_df.columns:
            if c == self.label_col or c == "Label":
                continue
            if c in ID_COLS or clean_df[c].nunique(dropna=True) <= 1:
                mode_val = clean_df[c].mode(dropna=True)
                drop_dict[c] = mode_val.iloc[0] if len(mode_val) > 0 else 0
            elif clean_df[c].value_counts(normalize=True, dropna=True).iloc[0] > 0.999:
                drop_dict[c] = clean_df[c].mode(dropna=True).iloc[0]

        p["drop"] = drop_dict
        p["cat"] = [c for c in p["cat"] if c not in p["drop"]]
        p["num"] = [c for c in clean_df.columns if c not in p["cat"] + list(p["drop"]) + [self.label_col, "Label"]]

        # Top K categories and rare values for reconstruction
        p["top"] = {c: set(clean_df[c].value_counts().index[:self.top_k]) for c in p["cat"]}
        p["rare_vals"] = {c: clean_df.loc[~clean_df[c].isin(p["top"][c]), c].dropna().to_numpy() for c in p["cat"]}

        # Skewed continuous features -> log1p
        p["log"] = [c for c in p["num"] if clean_df[c].min() >= 0 and clean_df[c].skew() > self.skew_limit]
        p["median"] = clean_df[p["num"]].median().fillna(0.0)
        p["max"] = clean_df[p["num"]].max().fillna(1.0)
        p["min"] = clean_df[p["num"]].min().fillna(0.0)
        p["is_int"] = {c: bool(np.all(np.isclose(clean_df[c].dropna() % 1, 0))) for c in p["num"]}
        p["order"] = list(df.columns)

        self.meta = p
        return self

    @staticmethod
    def _as_str(series: pd.Series) -> np.ndarray:
        if series.dtype.kind in "iuf":
            return series.map(
                lambda v: "nan" if pd.isna(v) else (str(int(v)) if float(v).is_integer() else str(v))
            ).to_numpy()
        return series.astype(str).to_numpy()

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        p = self.meta
        clean_df = df.replace([np.inf, -np.inf], np.nan)
        drop_cols = [c for c in p["drop"] if c in clean_df.columns]
        out = clean_df.drop(columns=drop_cols + (["Label"] if "Label" in clean_df.columns else [])).copy()

        for c in p["num"]:
            if c in out.columns:
                out[c] = out[c].fillna(p["median"][c])
                if c in p["log"]:
                    out[c] = np.log1p(out[c].clip(lower=0))

        for c in p["cat"]:
            if c in out.columns:
                out[c] = np.where(out[c].isin(p["top"][c]), self._as_str(out[c]), "other")

        return out

    def inverse(self, syn: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
        p = self.meta
        rng = np.random.default_rng(seed)
        out = syn.copy()

        for c in p["num"]:
            if c in out.columns:
                if c in p["log"]:
                    out[c] = np.expm1(out[c])
                # Validity clipping: lower bound at 0 if real was non-negative, upper bound at real max
                lower_bound = 0.0 if p["min"][c] >= 0 else p["min"][c]
                out[c] = out[c].clip(lower=lower_bound, upper=p["max"][c])
                if p["is_int"][c]:
                    out[c] = out[c].round()

        for c in p["cat"]:
            if c in out.columns:
                m = out[c] == "other"
                if m.any() and len(p["rare_vals"][c]) > 0:
                    out.loc[m, c] = rng.choice(p["rare_vals"][c], size=int(m.sum()))
                out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0)

        for c, v in p["drop"].items():
            out[c] = v

        # Align columns to original order
        target_cols = [c for c in p["order"] if c in out.columns]
        extra_cols = [c for c in out.columns if c not in target_cols]
        return out[target_cols + extra_cols]


class CTGANGenerator:
    """
    Manager for CTGAN Generative Model for Network Intrusion Data.
    Derived from Minh's training and tuning architecture.

    Features:
      - NetFlow preprocessing & post-generation validity enforcement.
      - Fixed gradient update budget calculation (default: 42,000 steps).
      - Conditional generation with rejection sampling (`sample_by_class`).
      - Weight persistence & checkpoint storage.
    """

    def __init__(
        self,
        fixed_gradient_updates: int = 42000,
        random_state: int = 42,
        device: Optional[str] = None,
        weights_dir: Optional[Union[str, Path]] = None,
    ):
        self.model_type = "ctgan"
        self.fixed_gradient_updates = fixed_gradient_updates
        self.random_state = random_state

        # Resolve compute device
        if device is None:
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Checkpoint directory
        if weights_dir is None:
            _, _, final_dir = resolve_paths()
            self.weights_dir = final_dir / "generators/CTGAN/weights"
        else:
            self.weights_dir = Path(weights_dir).resolve()
        self.weights_dir.mkdir(parents=True, exist_ok=True)

        self.models: Dict[str, Any] = {}
        self.unified_model: Optional[Any] = None
        self.preprocessor: Optional[NetFlowPreprocessor] = None
        self.best_weights_path: Optional[Path] = None
        self.training_diagnostics: Dict[str, Any] = {}

    def calculate_epochs(self, n_samples: int, batch_size: int, max_epochs_cap: int = 5000) -> int:
        """
        Calculates epochs needed to achieve exactly fixed_gradient_updates:
          steps_per_epoch = max(1, n_samples // batch_size)
          epochs = ceil(fixed_gradient_updates / steps_per_epoch)
        """
        steps_per_epoch = max(1, n_samples // batch_size)
        epochs = int(np.ceil(self.fixed_gradient_updates / steps_per_epoch))
        if max_epochs_cap is not None:
            epochs = min(epochs, max_epochs_cap)
        return max(1, epochs)

    def _resolve_batch_size_and_pac(self, n_samples: int, requested_batch_size: int, requested_pac: int = 10) -> Tuple[int, int]:
        """
        Ensures batch_size is compatible with CTGAN's pac constraint:
          batch_size % pac == 0 and batch_size % 2 == 0
          bs not larger than the data
        """
        if n_samples >= 100:
            pac = requested_pac
        elif n_samples >= 20:
            pac = min(requested_pac, 2)
        else:
            pac = 1

        step = pac if pac % 2 == 0 else pac * 2
        batch_size = (requested_batch_size // step) * step
        batch_size = max(step * 2, min(batch_size, (n_samples // step) * step))
        if batch_size == 0:
            batch_size = max(step * 2, step)
        return int(batch_size), int(pac)

    def train(
        self,
        train_attacks: pd.DataFrame,
        syn_deficit: Dict[str, int],
        feature_cols: Optional[List[str]] = None,
        categorical_cols: Optional[List[str]] = None,
        batch_size: int = 500,
        epochs: Optional[int] = None,
        pac: int = 10,
        embedding_dim: int = 128,
        unified_generator: bool = True,
        verbose: bool = False,
        **model_kwargs,
    ) -> Dict[str, Any]:
        """
        Trains CTGAN on attack flows.
        Supports both:
          - Unified generator (Minh's design): One generator conditioned on 'Attack' column.
          - Per-minority-class generators: Slices model per minority class.
        """
        import torch
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        t0 = time.time()
        target_classes = [cls for cls, n_syn in syn_deficit.items() if n_syn > 0]
        print(f"\n>>> [Generators Train] Training CTGAN ({'Unified' if unified_generator else 'Per-Class'})...")
        print(f"    Target Classes:          {target_classes}")
        print(f"    Fixed Gradient Updates:  {self.fixed_gradient_updates:,} steps")
        print(f"    Compute Device:          {self.device.upper()}")

        # Initialize and fit NetFlow preprocessor
        self.preprocessor = NetFlowPreprocessor(label_col="Attack")
        self.preprocessor.fit(train_attacks)
        transformed_attacks = self.preprocessor.transform(train_attacks)

        diagnostics = {}
        use_cuda = (self.device != "cpu")

        if unified_generator:
            # Train a unified generator across all attack flows
            n_samples = len(transformed_attacks)
            bs, resolved_pac = self._resolve_batch_size_and_pac(n_samples, batch_size, pac)
            calc_epochs = epochs if epochs is not None else self.calculate_epochs(n_samples, bs)

            discrete_cols = [c for c in self.preprocessor.meta["cat"] if c in transformed_attacks.columns]
            if "Attack" not in discrete_cols and "Attack" in transformed_attacks.columns:
                discrete_cols.append("Attack")

            print(f"    - Fitting Unified CTGAN ({n_samples:,} flows, {calc_epochs} epochs, bs={bs}, pac={resolved_pac})...")

            clean_kwargs = {k: v for k, v in model_kwargs.items() if k not in ["epochs", "batch_size", "pac", "cuda", "verbose"]}
            if "generator_dim" in clean_kwargs and isinstance(clean_kwargs["generator_dim"], str):
                clean_kwargs["generator_dim"] = CTGAN_DIMS.get(clean_kwargs["generator_dim"], (256, 256))
            if "discriminator_dim" in clean_kwargs and isinstance(clean_kwargs["discriminator_dim"], str):
                clean_kwargs["discriminator_dim"] = CTGAN_DIMS.get(clean_kwargs["discriminator_dim"], (256, 256))

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = CTGAN(
                    epochs=calc_epochs,
                    batch_size=bs,
                    pac=resolved_pac,
                    embedding_dim=embedding_dim,
                    cuda=use_cuda,
                    verbose=verbose,
                    **clean_kwargs,
                )
                model.fit(transformed_attacks, discrete_columns=discrete_cols)

            self.unified_model = model
            self.models = {"unified": model}
            diagnostics["unified"] = {
                "samples": n_samples,
                "epochs": calc_epochs,
                "batch_size": bs,
                "elapsed_sec": round(time.time() - t0, 2),
            }
        else:
            # Per-minority-class models
            self.unified_model = None
            self.models = {}
            for cls_name in target_classes:
                df_cls = transformed_attacks[transformed_attacks["Attack"] == cls_name].copy()
                n_samples = len(df_cls)
                if n_samples == 0:
                    continue

                bs, resolved_pac = self._resolve_batch_size_and_pac(n_samples, batch_size, pac)
                cls_epochs = epochs if epochs is not None else self.calculate_epochs(n_samples, bs)

                discrete_cols = [c for c in self.preprocessor.meta["cat"] if c in df_cls.columns]
                t_cls = time.time()

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model = CTGAN(
                        epochs=cls_epochs,
                        batch_size=bs,
                        pac=resolved_pac,
                        embedding_dim=embedding_dim,
                        cuda=use_cuda,
                        verbose=verbose,
                        **model_kwargs,
                    )
                    model.fit(df_cls, discrete_columns=discrete_cols)

                self.models[cls_name] = model
                diagnostics[cls_name] = {
                    "samples": n_samples,
                    "epochs": cls_epochs,
                    "batch_size": bs,
                    "elapsed_sec": round(time.time() - t_cls, 2),
                }

        total_elapsed = time.time() - t0
        self.training_diagnostics = diagnostics
        print(f"    Generators training completed in {total_elapsed:.2f}s.\n")
        return diagnostics

    # ------------------------------------------------------------------
    # Backbone -> per-class fine-tuning (transfer learning)
    # The ctgan library re-creates transformer/sampler/G/D/optimizers on every fit(),
    # so a 2nd fit() is NOT fine-tuning. We run the training loop ourselves.
    # ------------------------------------------------------------------
    @staticmethod
    def _build_nets(model, data_dim: int, cond_dim: int, pac: int):
        from ctgan.synthesizers.ctgan import Generator, Discriminator
        G = Generator(model._embedding_dim + cond_dim, model._generator_dim, data_dim).to(model._device)
        D = Discriminator(data_dim + cond_dim, model._discriminator_dim, pac=pac).to(model._device)
        return G, D

    @staticmethod
    def _freeze_early(G, D):
        """Freeze the first generator residual block and the first discriminator block."""
        for p in G.seq[0].parameters():
            p.requires_grad = False
        for m in list(D.seq)[:3]:  # Linear, LeakyReLU, Dropout
            for p in m.parameters():
                p.requires_grad = False

    @staticmethod
    def _gan_steps(model, G, D, train_data, sampler, steps, batch_size, pac,
                   lr_g, lr_d, decay=1e-6):
        """Re-implementation of ctgan's inner loop (`steps` = generator updates)."""
        import torch
        from torch import optim
        dev = model._device
        optG = optim.Adam([p for p in G.parameters() if p.requires_grad], lr=lr_g, betas=(0.5, 0.9), weight_decay=decay)
        optD = optim.Adam([p for p in D.parameters() if p.requires_grad], lr=lr_d, betas=(0.5, 0.9), weight_decay=decay)
        mean = torch.zeros(batch_size, model._embedding_dim, device=dev)
        std = mean + 1
        G.train(); D.train()
        for _ in range(steps):
            for _n in range(model._discriminator_steps):
                fakez = torch.normal(mean=mean, std=std)
                condvec = sampler.sample_condvec(batch_size)
                if condvec is None:
                    c1 = c2 = None
                    real = sampler.sample_data(train_data, batch_size, None, None)
                else:
                    c1, m1, col, opt = condvec
                    c1 = torch.from_numpy(c1).to(dev)
                    fakez = torch.cat([fakez, c1], dim=1)
                    perm = np.arange(batch_size); np.random.shuffle(perm)
                    real = sampler.sample_data(train_data, batch_size, col[perm], opt[perm])
                    c2 = c1[perm]
                fakeact = model._apply_activate(G(fakez))
                real = torch.from_numpy(real.astype("float32")).to(dev)
                fake_cat = torch.cat([fakeact, c1], dim=1) if c1 is not None else fakeact
                real_cat = torch.cat([real, c2], dim=1) if c1 is not None else real
                y_fake, y_real = D(fake_cat), D(real_cat)
                pen = D.calc_gradient_penalty(real_cat, fake_cat, dev, pac)
                loss_d = -(torch.mean(y_real) - torch.mean(y_fake))
                optD.zero_grad(set_to_none=False)
                pen.backward(retain_graph=True)
                loss_d.backward()
                optD.step()

            fakez = torch.normal(mean=mean, std=std)
            condvec = sampler.sample_condvec(batch_size)
            if condvec is None:
                c1 = m1 = None
            else:
                c1, m1, _, _ = condvec
                c1 = torch.from_numpy(c1).to(dev)
                m1 = torch.from_numpy(m1).to(dev)
                fakez = torch.cat([fakez, c1], dim=1)
            fake = G(fakez)
            fakeact = model._apply_activate(fake)
            y_fake = D(torch.cat([fakeact, c1], dim=1) if c1 is not None else fakeact)
            ce = 0 if condvec is None else model._cond_loss(fake, c1, m1)
            loss_g = -torch.mean(y_fake) + ce
            optG.zero_grad(set_to_none=False)
            loss_g.backward()
            optG.step()
        G.eval()
        return float(loss_g.detach().cpu()), float(loss_d.detach().cpu())

    def _fit_gan(self, df, discrete_cols, steps, batch_size, pac, embedding_dim, **kw):
        """Train a fresh CTGAN with our own loop; returns (model, discriminator)."""
        from ctgan.data_transformer import DataTransformer
        from ctgan.data_sampler import DataSampler
        model = CTGAN(epochs=1, batch_size=batch_size, pac=pac, embedding_dim=embedding_dim,
                      cuda=(self.device != "cpu"), verbose=False, **kw)
        model._transformer = DataTransformer()
        model._transformer.fit(df, discrete_cols)
        data = model._transformer.transform(df)
        model._data_sampler = DataSampler(data, model._transformer.output_info_list, model._log_frequency)
        G, D = self._build_nets(model, model._transformer.output_dimensions,
                                model._data_sampler.dim_cond_vec(), pac)
        model._generator = G
        self._gan_steps(model, G, D, data, model._data_sampler, steps, batch_size, pac,
                        model._generator_lr, model._discriminator_lr)
        return model, D

    def train_backbone(self, train_attacks: pd.DataFrame, steps: int = 42000, batch_size: int = 500,
                       pac: int = 10, embedding_dim: int = 128, **model_kwargs) -> Dict[str, Any]:
        """Backbone = unified CTGAN on REAL train attack flows only (no SMOTE-NC rows)."""
        import torch
        torch.manual_seed(self.random_state); np.random.seed(self.random_state)
        t0 = time.time()
        self.preprocessor = NetFlowPreprocessor(label_col="Attack").fit(train_attacks)
        tr = self.preprocessor.transform(train_attacks)
        disc = [c for c in self.preprocessor.meta["cat"] if c in tr.columns] + ["Attack"]
        bs, pac = self._resolve_batch_size_and_pac(len(tr), batch_size, pac)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model, D = self._fit_gan(tr, disc, steps, bs, pac, embedding_dim, **model_kwargs)
        self.unified_model, self.backbone_D, self.backbone_pac = model, D, pac
        self.models = {"unified": model}
        self.training_diagnostics = {"backbone": {"samples": len(tr), "steps": steps, "batch_size": bs,
                                                   "pac": pac, "elapsed_sec": round(time.time() - t0, 1)}}
        return self.training_diagnostics["backbone"]

    def finetune_class(self, train_attacks: pd.DataFrame, cls: str, steps: int, lr: float,
                       freeze_early: bool = False, seed: Optional[int] = None):
        """
        Fine-tune a copy of the backbone on one class' REAL rows.
        Keeps the backbone transformer (same column layout), loads G/D weights, builds a
        data sampler on class rows only, trains `steps` generator updates at small lr.
        pac is frozen to the backbone's (D's first layer depends on pac); batch size <= n_c.
        """
        import copy, torch
        from ctgan.data_sampler import DataSampler
        seed = self.random_state if seed is None else seed
        torch.manual_seed(seed); np.random.seed(seed)
        base = self.unified_model
        model = copy.deepcopy(base)
        D = copy.deepcopy(self.backbone_D)
        G = model._generator
        df = self.preprocessor.transform(train_attacks[train_attacks["Attack"] == cls])
        data = model._transformer.transform(df)
        n, pac = len(df), self.backbone_pac
        bs = max(pac * 2, min(base._batch_size, (n // pac) * pac))
        sampler = DataSampler(data, model._transformer.output_info_list, model._log_frequency)
        model._data_sampler = sampler
        if freeze_early:
            self._freeze_early(G, D)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._gan_steps(model, G, D, data, sampler, steps, bs, pac, lr, lr)
        model._batch_size_ft = bs
        return model

    def train_scratch_class(self, train_attacks: pd.DataFrame, cls: str, steps: int,
                            embedding_dim: int = 128, seed: Optional[int] = None):
        """Control (2): per-class CTGAN trained from scratch on the class' real rows."""
        import torch
        seed = self.random_state if seed is None else seed
        torch.manual_seed(seed); np.random.seed(seed)
        df = self.preprocessor.transform(train_attacks[train_attacks["Attack"] == cls]).drop(columns=["Attack"])
        disc = [c for c in self.preprocessor.meta["cat"] if c in df.columns]
        bs, pac = self._resolve_batch_size_and_pac(len(df), 500, 10)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model, _ = self._fit_gan(df, disc, steps, bs, pac, embedding_dim)
        return model

    def sample_class(self, model, cls: str, n: int, conditional: bool, max_rounds: int = 10,
                     seed: int = 0) -> pd.DataFrame:
        """Sample n rows of class `cls` (rejection sampling on 'Attack' if conditional) and invert."""
        import torch
        torch.manual_seed(seed); np.random.seed(seed)
        parts, need, rounds = [], n, 0
        while need > 0 and rounds < max_rounds:
            size = int(max(2 * need, 200))
            if conditional:
                b = model.sample(size, condition_column="Attack", condition_value=cls)
                b = b[b["Attack"] == cls]
            else:
                b = model.sample(size)
                b["Attack"] = cls
            parts.append(b.head(need)); need = n - sum(len(p) for p in parts); rounds += 1
        raw = pd.concat(parts, ignore_index=True)
        out = self.preprocessor.inverse(raw, seed=seed)
        out["Label"] = 1
        return out

    def get_generator_details(self) -> Dict[str, Any]:
        """Returns detailed CTGAN generator metadata, mode, and diagnostics."""
        return {
            "library": "ctgan.CTGAN",
            "mode": "unified" if self.unified_model is not None else "per_class",
            "diagnostics": self.training_diagnostics,
        }

    def sample(
        self,
        syn_deficit: Dict[str, int],
        multiplier: int = 10,
        max_rounds: int = 10,
        verbose: bool = False,
    ) -> pd.DataFrame:
        """
        Samples synthetic flows according to syn_deficit using conditional rejection sampling (`sample_by_class`).
        Applies inverse transformation with validity clipping and integer rounding.
        """
        print(f">>> [Generators Sample] Drawing candidate synthetic pool ({multiplier}x deficit quota)...")
        quotas = {cls: int(multiplier * n) for cls, n in syn_deficit.items() if n > 0}
        if not quotas:
            return pd.DataFrame()

        t0 = time.time()
        raw_parts = []

        if self.unified_model is not None:
            # Conditional rejection sampling (Minh's sample_by_class)
            report = []
            for cls, quota_n in quotas.items():
                kept, drawn, rounds, hits = [], 0, 0, 0
                need = quota_n
                while need > 0 and rounds < max_rounds:
                    rate = hits / drawn if drawn else 0.5
                    size = int(min(50_000, np.ceil(need * max(2.0, 1.5 / max(rate, 0.005))) + 10))
                    try:
                        batch = self.unified_model.sample(size, condition_column="Attack", condition_value=cls)
                    except Exception:
                        # Fallback if condition not supported
                        batch = self.unified_model.sample(size)

                    drawn += len(batch)
                    if "Attack" in batch.columns:
                        match = batch[batch["Attack"] == cls]
                    else:
                        match = batch.copy()
                        match["Attack"] = cls

                    hits += len(match)
                    kept.append(match.head(need))
                    need = quota_n - sum(len(k) for k in kept)
                    rounds += 1

                got = pd.concat(kept, ignore_index=True) if kept else pd.DataFrame()
                report.append((cls, quota_n, len(got), drawn, len(got) / drawn if drawn else 0.0))
                raw_parts.append(got)

            if verbose:
                rep_df = pd.DataFrame(report, columns=["class", "quota", "got", "drawn", "match_rate"])
                print(rep_df.to_string(index=False))
        else:
            # Per-class generator sampling
            for cls_name, model in self.models.items():
                if cls_name not in quotas:
                    continue
                draw_count = quotas[cls_name]
                batch = model.sample(draw_count)
                batch["Attack"] = cls_name
                raw_parts.append(batch)

        if not raw_parts:
            return pd.DataFrame()

        df_raw = pd.concat(raw_parts, ignore_index=True)

        # Apply inverse transformation for validity (bounds clipping, expm1, integer rounding)
        if self.preprocessor is not None:
            df_syn = self.preprocessor.inverse(df_raw, seed=self.random_state)
        else:
            df_syn = df_raw

        # Ensure Label = 1 for all synthetic attack flows
        df_syn["Label"] = 1

        elapsed = time.time() - t0
        print(f"    Generated Raw Candidate Pool: {len(df_syn):,} synthetic flows across {len(quotas)} classes in {elapsed:.2f}s.\n")
        return df_syn

    def save_weights(self, filename: Optional[Union[str, Path]] = None) -> Path:
        """Saves CTGAN generator weights and NetFlowPreprocessor state."""
        if filename is None:
            save_path = self.weights_dir / "ctgan_best_weights.pt"
        else:
            p = Path(filename)
            if p.is_absolute() or str(filename).find("/") != -1 or str(filename).find("\\") != -1:
                save_path = p.resolve()
            else:
                save_path = self.weights_dir / p

        save_path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "models": self.models,
            "unified_model": self.unified_model,
            "preprocessor": self.preprocessor,
            "diagnostics": self.training_diagnostics,
        }
        with open(save_path, "wb") as f:
            pickle.dump(state, f)

        self.best_weights_path = save_path
        print(f"    [Generators Checkpoint] Saved weights to: {save_path.name}")
        return save_path

    def load_weights(self, filepath: Optional[Union[str, Path]] = None) -> bool:
        """Loads saved CTGAN generator checkpoints."""
        load_path = Path(filepath) if filepath else self.best_weights_path
        if load_path is None or not load_path.exists():
            print(f"    [Warning] Checkpoint not found at {load_path}")
            return False

        with open(load_path, "rb") as f:
            state = pickle.load(f)

        if isinstance(state, dict) and "unified_model" in state:
            self.models = state.get("models", {})
            self.unified_model = state.get("unified_model", None)
            self.preprocessor = state.get("preprocessor", None)
            self.training_diagnostics = state.get("diagnostics", {})
        else:
            self.models = state

        print(f"    [Generators Checkpoint] Loaded weights from: {load_path.name}")
        return True


__all__ = [
    "CTGANGenerator",
    "NetFlowPreprocessor",
    "CTGAN_DIMS",
    "CAT_CANDIDATES",
    "ID_COLS",
    "TOP_K_CATEGORICAL",
    "SKEW_LIMIT",
]


if __name__ == "__main__":
    print("Component 2 (ctgan_generator.py) loaded successfully.")
