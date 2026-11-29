# Synthetic Filter v2 (fix)

The original `SyntheticSampleFilter` rejects ~97–100% of samples, even real attack flows.
Details: [`docs/filter_issues.md`](docs/filter_issues.md).

## Files

- [`components/synthetic_sample_filter_v2.py`](components/synthetic_sample_filter_v2.py): `SyntheticSampleFilterV2`, same interface as the original, with the fixes. The pipeline still uses the original filter.
- [`notebooks/filter_v1_vs_v2_test.ipynb`](notebooks/filter_v1_vs_v2_test.ipynb): compares v1 vs v2 and exports CSV + DOCX to `outputs/filter_test/`.
- [`notebooks/filter_feature_diagnostics.ipynb`](notebooks/filter_feature_diagnostics.ipynb): feature-type and filter-rule checks on real data.

## Run

From `notebooks/` (~3–6 min): `jupyter notebook`, open a notebook, **Run All Cells**.
Edit the `CONFIGS` cell to try other settings.

## Result

| Filter | Real flows kept ↑ | Wrong-label kept ↓ | Shuffled kept ↓ |
|---|---|---|---|
| v1 (original) | 0.00% | 0.00% | 0.00% |
| v2 | 67.31% | 5.41% | 0.00% |
