# When Do Hierarchical Models Work in Panel Time Series?
## A Noise-Corrected Diagnostic and Validation Benchmark

Reproducibility repository for a KDD 2027 Datasets & Benchmarks
submission. Code is MIT-licensed (see LICENSE). Every number in
the paper traces to a named file in `artifacts/`, produced by a
single canonical run of one script in `code/`. Every number in the
response to reviewers traces the same way to `artifacts/rebuttal/`.

## Layout
```
code/             eleven self-contained scripts (run order below):
                  seven for the paper, four for the response
frozen_inputs/    frozen upstream artifacts (provenance below)
artifacts/        canonical outputs, one folder per study
```

## Artifacts -> paper map
```
recalibration/     Sec 5, Fig 1, Table 1; thresholds JSON
vdem_diagnostics/  Sec 6, Fig 2, Tables 3-4 inputs
baselines/         Table 2 (Task 1 leaderboard); Task 2 CV
                   selector (Sec 7.2)
tcbv_calibration/  Sec 7.1-7.2; Fig 3 (appendix); split audit
studyM/            Sec 7.3-7.4; Fig 4 + per-arm table (appendix)
paper_figures/     column-sized Figs 3-4
rebuttal/          response to reviewers (scripts 8-11):
  vdem_group_cis.csv, uncertainty_summary.json
                   V-Dem intervals; Task 2 paired bootstrap
  vdem_hac_groups.csv
                   HAC noise-floor sensitivity
  task1_py_leaderboard.csv
                   Pesaran-Yamagata Task 1 entries
  task2_linear_target.csv
                   second Task 2 target (linear family)
  unbalanced_condition.csv, extensions_summary.json
                   unbalanced-lengths condition and summary
  vdem_crc_alignment.csv, alignment_summary.json
                   V-Dem dependence index, front vs calendar
                   alignment; SSA vs non-OECD floor contrast
  second_panel_diagnostics.csv, second_panel_exclusions.csv,
  second_panel_summary.json
                   second real panel (realized volatility)
```

## Run order and runtimes (Google Colab; set RECAL_BASE to run locally against this repo's layout)
1. `recal_bv_nc.py`         CPU ~5 min   -> recalibration/
2. `vdem_rediag.py`         CPU ~2 min   -> vdem_diagnostics/
3. `tcbv_calibration.py`    CPU ~3 min   -> tcbv_calibration/
   (regenerates every sweep panel from its condition seed and
   VERIFIES draw-exactness against frozen_inputs/
   study7_v3_results.csv before any new computation; aborts on
   mismatch)
4. `studyM_mixed_panel.py`  GPU (T4) ~40 min -> studyM/
   (resume-safe per (arm, rep))
5. `paper_figures.py`       CPU seconds  -> paper_figures/
6. `task2_split_eval.py`    CPU seconds  -> tcbv_calibration/
   task2_split_audit.json   (split-half selection audit, Sec 7.2)
7. `external_baselines.py`  CPU ~15 min  -> baselines/
   (Task 1 leaderboard: weighted DerSimonian-Laird and REML;
   Task 2 CV-linear selector. Verifies its regenerated grid
   row-by-row against the canonical recalibration CSVs and the
   sweep against archived values; aborts on any mismatch)

Response to reviewers (run after 1-3 and 7; each opens by
reproducing canonical values before computing anything new):

8. `rebuttal_uncertainty.py`  CPU ~2 min  -> rebuttal/
   (stratified country bootstrap within regions, 5,000 draws, for
   dispersion and the noise floor, with the full-panel draw built
   from the same regional resamples; delete-one country jackknife
   for the dependence index; HAC (Newey-West, lag 2) noise-floor
   sensitivity with the OLS-defined entry set held fixed; paired
   bootstrap, 10,000 draws, for the Task 2 SNR vs CV-selector
   comparison. Gates: reproduces vdem_diag_groups.csv, then the
   cached aggregation reproduces it again, before resampling)
9. `rebuttal_extensions.py`   CPU ~5 min  -> rebuttal/
   (Pesaran-Yamagata statistic as a Task 1 entry under two
   decision rules fixed in advance; a second Task 2 target from a
   linear estimator family, same frozen external holdout; a new
   unbalanced-lengths condition, unit lengths uniform on 15-80
   with a shared calendar end, scored with front- and
   calendar-aligned dependence index. Gates: grid regeneration
   matches the canonical recalibration CSVs; sweep panels
   regenerate draw-exact; the real-data recipe reproduces the
   canonical balanced statistics)
10. `rebuttal_alignment.py`   CPU ~1 min  -> rebuttal/
    (V-Dem dependence index under front- and calendar-aligned
    residual pairs, per group, with delete-one jackknife SEs; the
    SSA minus non-OECD noise-floor contrast. Gate: front-aligned
    values reproduce vdem_diag_groups.csv)
11. `rebuttal_second_panel.py`  CPU ~2 min  -> rebuttal/
    (the canonical recipe end to end on a second real panel:
    daily realized volatility for eight equity indices, log scale
    fixed before running; delete-one jackknife SEs for all
    statistics; thresholds recalibrated at the panel's own
    geometry from 200 seeded synthetic panels. Gates: recipe
    reproduces vdem_diag_groups.csv; generator reproduces
    canonical val_base statistics. Requires the panel file; see
    provenance below)

Note on gate tolerances: dispersion statistics are checked to
1e-9; the dependence index, which accumulates thousands of
pairwise correlations, is checked to 1e-7, since its last bits
differ across numpy/BLAS builds. Both are several orders of
magnitude below the reported standard errors.

## Using the suite as a benchmark
A candidate diagnostic supplies per-panel statistics plus a
calibration rule. Task 1 (regime recovery): calibrate on the
calibration stream, score 4-class accuracy per held-out
condition. Task 2 (outcome prediction): score AUC / balanced
accuracy of a pre-fit statistic against the frozen sweep's
realized hierarchy outcomes. Entries selecting among candidate
statistics must report a nested or split-half audit
(see task2_split_eval.py). Current entries: Task 1: raw index,
weighted DL, REML, unweighted moment correction (reference),
Pesaran-Yamagata calibrated (pooled-median threshold on the mean
adjusted statistic) and native (Bonferroni 5% test); Task 2:
CV-linear selector, pre-fit SNR (reference), each scored against
two targets (neural and linear family).

Known failure mode (unbalanced panels): when units differ in
length and share a calendar end, front-aligned residual pairs
hide a common factor. Compute the dependence index on
calendar-aligned pairs (script 10 implements this).

## Frozen inputs and provenance
- `HDL_merged_notdev_selected.csv`: V-Dem-derived panel, 18,604
  rows, 134 eligible countries, 10 indicators (public V-Dem
  data; paper Appendix B documents variables and preprocessing).
- `study7_v3_results.csv`: per-replication estimator outcomes of
  the frozen length-heterogeneity sweep (120 replications).
  Reused, never rerun; regeneration is verified against this
  file's archived index values.
- `vdem/seed_{42,123,7}/democracy_results.csv`: frozen per-seed
  V-Dem estimator results; regional outcomes (paper Table 4) are
  recomputed from these files.
- `hnavar_joint_final.py`: frozen H-NAVAR implementation used
  unmodified by the mixed-panel study.
- Second panel (script 11): daily realized volatility for eight
  international equity indices (S&P 500, DAX, CAC 40, FTSE 100,
  OMX Stockholm, Nikkei 225, KOSPI, Hang Seng), 2,615 trading days
  per series, constructed from intraday returns. Source: B. Son,
  Y. Lee, S. Park, and J. Lee, "Forecasting global stock market
  volatility: the impact of volatility spillover index in
  spatial-temporal graph-based model," Journal of Forecasting
  42(7):1539-1559, 2023. Terms: research use, as described in
  the cited article. The series is not redistributed here;
  redistribution rights will be confirmed with the source before
  any data release. Obtain it from that source and place it at
  `data/rv_dataset.csv` under RECAL_BASE (wide format: first
  column a time index, one column per index).

## Determinism and verification
All synthetic generation is seeded (documented condition-seed
formulas); the mixed-panel study seeds torch and is reproducible
across processes. Scripts 3, 7, and 8-11 embed hard verification
gates against frozen/canonical artifacts and abort on mismatch.
`sha256_manifest.txt` lists checksums for every file present at
assembly.
