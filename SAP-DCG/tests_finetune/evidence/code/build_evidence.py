import hashlib, shutil, datetime, subprocess
from pathlib import Path
import pandas as pd

SRC = Path(r"d:/Projects/Project A/SynthGuard-team/SAP-DCG/tests_finetune")
DST = SRC / "evidence"
if DST.exists():
    shutil.rmtree(DST)
(DST / "code").mkdir(parents=True); (DST / "results").mkdir(); (DST / "logs").mkdir()

code = ["ctgan_generator_ft.py", "test_backbone_finetune.py", "test_smote_baseline.py", "diagnose_collapse_and_data.py"]
for f in code: shutil.copy2(SRC / f, DST / "code" / f)
orig = SRC.parent / "components" / "ctgan_generator.py"
shutil.copy2(orig, DST / "code" / "ORIGINAL_ctgan_generator.py")
for f in ["comparison.csv", "finetune_grid_val.csv", "smote_baseline.csv", "diagnostics_collapse.csv", "diagnostics_dataset_rules.csv"]:
    shutil.copy2(SRC / "outputs" / f, DST / "results" / f)
for f in ["run_full.log", "run_smote.log", "run_diag.log"]:
    shutil.copy2(SRC / "outputs" / f, DST / "logs" / f)

R = DST / "results"
col = pd.read_csv(R / "diagnostics_collapse.csv"); grid = pd.read_csv(R / "finetune_grid_val.csv")
rules = pd.read_csv(R / "diagnostics_dataset_rules.csv", index_col=0); comp = pd.read_csv(R / "comparison.csv")
sm = pd.read_csv(R / "smote_baseline.csv")

def row(cls, prefix):
    return col[(col.cls == cls) & col.source.str.startswith(prefix)].iloc[0]

claims = []
for cls, req in [("Shellcode", 300), ("Analysis", 450), ("Worms", 937)]:
    b = row(cls, "backbone_real"); f = row(cls, "finetune")
    claims.append(f"| Backbone conditional hit-rate, {cls} | {b.cond_hit_rate:.1%} | rows returned {int(b.n)} of {req} | results/diagnostics_collapse.csv |")
    claims.append(f"| Fine-tune hit-rate, {cls} | {f.cond_hit_rate:.1%} | rows returned {int(f.n)} of {req} | results/diagnostics_collapse.csv |")
gen = col[~col.source.str.startswith("REFERENCE")]
claims.append(f"| Unique-row ratio, all generated sources | min {gen.unique_row_ratio.min():.3f} | no collapse to repeated rows | results/diagnostics_collapse.csv |")
claims.append(f"| Near-duplicate synthetic rows, all sources | max {gen.pct_syn_near_dup.max():.3f} | none | results/diagnostics_collapse.csv |")
ratio = (gen.nn_ss_med / gen.nn_rr_med)
claims.append(f"| Syn-to-syn NN distance / real-to-real NN distance | {ratio.min():.0f}x to {ratio.max():.0f}x (all sources) | rows scattered, not collapsed | results/diagnostics_collapse.csv |")
claims.append(f"| Coverage of real rows by synthetic rows | {gen.coverage_of_real.min():.2f} to {gen.coverage_of_real.max():.2f} | under-trained | results/diagnostics_collapse.csv |")
claims.append(f"| Fine-tune grid configs passing privacy gate | {int(grid.admissible.sum())} of {len(grid)} | gate never rejected | results/finetune_grid_val.csv |")
claims.append(f"| non_integer_count rate, smotenc | {rules.loc['non_integer_count','smotenc']:.1%} | unrounded counts | results/diagnostics_dataset_rules.csv |")
claims.append(f"| nan_or_inf rate, real_original | {rules.loc['nan_or_inf','real_original']:.1%} | 6,022 rows | results/diagnostics_dataset_rules.csv |")
claims.append(f"| icmp_type_on_non_icmp rate, real_original | {rules.loc['icmp_type_on_non_icmp','real_original']:.1%} | faulty rule (caveat) | results/diagnostics_dataset_rules.csv |")

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
files = sorted(p for p in DST.rglob("*") if p.is_file() and p.name != "EVIDENCE.md")
def mt(p): return datetime.datetime.fromtimestamp((SRC / p.relative_to(DST).name if False else p).stat().st_mtime).strftime("%Y-%m-%d %H:%M")
sha_rows = "\n".join(f"| {p.relative_to(DST).as_posix()} | {p.stat().st_size:,} | {sha(p)} |" for p in files)

md = f"""# Evidence index: Sprint 2 contribution (Nguyen Hong Minh, 105554913)

Generated {datetime.date.today()} from `SAP-DCG/tests_finetune/`. Numbers in section 2 are recomputed from the CSV files in `results/` by `build_evidence.py`, not typed by hand.

## 1. What each item shows

| Contribution (Summary section 1) | Evidence files |
| --- | --- |
| A. Backbone + per-class fine-tune implementation | code/ctgan_generator_ft.py (diff against code/ORIGINAL_ctgan_generator.py) |
| B. Experiment harness, controls, privacy gate | code/test_backbone_finetune.py, code/test_smote_baseline.py, results/comparison.csv, results/finetune_grid_val.csv, results/smote_baseline.csv, logs/run_full.log, logs/run_smote.log |
| C. Mode-collapse and dataset diagnostics | code/diagnose_collapse_and_data.py, results/diagnostics_collapse.csv, results/diagnostics_dataset_rules.csv, logs/run_diag.log |

Reproduce: `python code/test_backbone_finetune.py --backbone-steps 1500`, then `test_smote_baseline.py`, then `diagnose_collapse_and_data.py` (CPU, several hours in total; needs `ctgan`, `duckdb`, `imbalanced-learn`).

## 2. Claims and the numbers behind them

| Claim | Value | Meaning | Source |
| --- | --- | --- | --- |
{chr(10).join(claims)}

Dataset defects counted in `logs/run_diag.log` section A (printed by the script, not in a CSV): real_original has 1,171 duplicate-feature rows and 917 feature vectors with conflicting labels; smotenc has 2,087 exact duplicate rows and 498 conflicting-label groups; smote_10k exact overlap with our val/test rows is 0.75 / 0.74 (logs/run_smote.log).

## 3. Known weaknesses of this evidence

- The first comparison (results/comparison.csv, results/smote_baseline.csv) rests on very few synthetic rows for the backbone-only and SMOTE-trained configurations; see the `n` column in results/diagnostics_collapse.csv. Do not cite its F1 values as a result.
- logs/run_full.log ends with a wrong total runtime (`total 41457s`); the machine was suspended during the run. Backbone training time is reported separately in the same log (503 s).
- The ICMP rule in the diagnostic is faulty (flags about 88% of real rows), so `rule_viol_*` columns are not reliable.
- Backbone models are 1,500 steps on CPU, not the intended 42,000. Model files (`*.pkl`, 16 to 27 MB each) are in `outputs/` and are not copied here.
- These files were not committed to git when this index was made. Add the commit hash after committing.

## 4. Integrity (SHA-256 of every file in this folder)

| File | Bytes | SHA-256 |
| --- | --- | --- |
{sha_rows}
"""
(DST / "EVIDENCE.md").write_text(md, encoding="utf-8")
shutil.copy2(__file__, DST / "code" / "build_evidence.py")
print(md[:3500])
