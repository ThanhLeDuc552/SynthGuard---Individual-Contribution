# Evidence index: Sprint 2 contribution (Nguyen Hong Minh, 105554913)

Generated 2026-11-30 from `SAP-DCG/tests_finetune/`. Numbers in section 2 are recomputed from the CSV files in `results/` by `build_evidence.py`, not typed by hand.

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
| Backbone conditional hit-rate, Shellcode | 0.3% | rows returned 8 of 300 | results/diagnostics_collapse.csv |
| Fine-tune hit-rate, Shellcode | 97.4% | rows returned 300 of 300 | results/diagnostics_collapse.csv |
| Backbone conditional hit-rate, Analysis | 0.3% | rows returned 17 of 450 | results/diagnostics_collapse.csv |
| Fine-tune hit-rate, Analysis | 96.6% | rows returned 450 of 450 | results/diagnostics_collapse.csv |
| Backbone conditional hit-rate, Worms | 0.3% | rows returned 41 of 937 | results/diagnostics_collapse.csv |
| Fine-tune hit-rate, Worms | 5.4% | rows returned 633 of 937 | results/diagnostics_collapse.csv |
| Unique-row ratio, all generated sources | min 1.000 | no collapse to repeated rows | results/diagnostics_collapse.csv |
| Near-duplicate synthetic rows, all sources | max 0.000 | none | results/diagnostics_collapse.csv |
| Syn-to-syn NN distance / real-to-real NN distance | 7x to 43x (all sources) | rows scattered, not collapsed | results/diagnostics_collapse.csv |
| Coverage of real rows by synthetic rows | 0.00 to 0.79 | under-trained | results/diagnostics_collapse.csv |
| Fine-tune grid configs passing privacy gate | 36 of 36 | gate never rejected | results/finetune_grid_val.csv |
| non_integer_count rate, smotenc | 36.4% | unrounded counts | results/diagnostics_dataset_rules.csv |
| nan_or_inf rate, real_original | 7.6% | 6,022 rows | results/diagnostics_dataset_rules.csv |
| icmp_type_on_non_icmp rate, real_original | 87.8% | faulty rule (caveat) | results/diagnostics_dataset_rules.csv |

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
| code/ctgan_generator_ft.py | 31,572 | 75a49eda9db7d7e7ffc3171acd377903c71bb28b9cfaffb9436b9eec6d3271d1 |
| code/diagnose_collapse_and_data.py | 7,718 | 795ca7e066cadfc89790de2d6e8b4ca226cf500615c5e1f7bcbdd7f179b06054 |
| code/ORIGINAL_ctgan_generator.py | 21,413 | 9cc0f702e673fcafc00082078c08b4dc3a5c6c8becc3dd2e5dd6ceff5b0be458 |
| code/test_backbone_finetune.py | 9,206 | 928f9087ae905fe2e1690314c298e647c373d8e61187296e06cf258d965aa95d |
| code/test_smote_baseline.py | 3,767 | 1c1d7f5aee03b2dc85791e560a3ca9bb4ef039894a3c61191e2b37d3d51cff77 |
| logs/run_diag.log | 7,618 | 4303efc2854c17a1987980e853c1e8b41d3351a6a26f0c0fc53c036978ba5b5c |
| logs/run_full.log | 6,390 | 4e4766565b6417552a0934a8612b0d96778e7889b7fb267639dfeedf137bc9f6 |
| logs/run_smote.log | 3,982 | 034cdaa31ce8076867079efce9af598a5b818b6376a968fe8fed14bba69a1fde |
| results/comparison.csv | 2,331 | 2906b2fc6b945a77c7389b84df716a758c0acf396e3ab80114be56cdb2985388 |
| results/diagnostics_collapse.csv | 2,058 | b923fe9ece50dbfdac11f1802ae9de68025eb4cd089ff57eae10d78e23817423 |
| results/diagnostics_dataset_rules.csv | 502 | 4504724825e762d0630aa32b67de3a06a53206188a7fc83160a4443be5ec908a |
| results/finetune_grid_val.csv | 7,937 | 6e825296bd0f90541c9e31be09a4ea3806cfd3009666b1ed55a241e97db0f7b1 |
| results/smote_baseline.csv | 809 | fa4a6355edc92d7b8d13b54599c23a101752ece39ef31c2bb18bb94601145cc4 |
