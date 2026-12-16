# ============================================================
# CAMERA-READY: SECOND PANEL, SYNCHRONIZED BLOCK BOOTSTRAP
# (script 13; run after script 12)
# ============================================================
# Attaches intervals to the estimator contrasts from script 12.
# Resamples HOLDOUT DATES in moving blocks, with the SAME block
# indices applied to every unit, seed, scale and arm, so serial
# dependence within a series and contemporaneous dependence across
# the eight indices are both preserved. Seeds and units are not
# resampled (fixed design).
# GATE: reproduces the per-scale MSEs in the summary JSON to 1e-9
# from the per-date losses before resampling.
# INPUTS:  camera_ready/second_panel/runs/*_dates.csv,
#          camera_ready/second_panel/second_panel_estimator_summary.json
# OUTPUTS: camera_ready/second_panel/bootstrap_contrasts.csv,
#          camera_ready/second_panel/bootstrap_summary.json
# Runtime: seconds (CPU).
# ============================================================
import os, sys, json, numpy as np, pandas as pd
IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/KDD_HNAVAR'
else:
    BASE = os.environ.get('RECAL_BASE', './KDD_HNAVAR_local')
OUT_DIR  = os.path.join(BASE, 'camera_ready', 'second_panel')
RUN_DIR  = os.path.join(OUT_DIR, 'runs')
SUM_PATH = os.path.join(OUT_DIR, 'second_panel_estimator_summary.json')
assert os.path.exists(SUM_PATH), SUM_PATH
with open(SUM_PATH) as f:
    SUMMARY = json.load(f)
SEEDS  = SUMMARY['config']['SEEDS']
SCALES = SUMMARY['config']['SCALES']
ARMS   = ['pool_A', 'pool_B', 'hnavar', 'cold']
N_BOOT = 10_000
BLOCKS = [5, 16, 30]        # 16 is about sqrt(262); the main result
MAIN_B = 16
BOOT_SEED = 20261215
CIRCULAR = False            # False: moving blocks (run of record);
                            # True: circular blocks (no end-weighting)

# ── load per-date losses ─────────────────────────────────
parts = []
for sc in SCALES:
    for sd in SEEDS:
        p = os.path.join(RUN_DIR, f'{sc}_seed{sd}_dates.csv')
        assert os.path.exists(p), p
        parts.append(pd.read_csv(p))
d = pd.concat(parts, ignore_index=True)
d['unit'] = d['unit'].astype(str)
units = sorted(d['unit'].unique()); dates = np.sort(d['date'].unique())
T, C = len(dates), len(units)
assert len(d) == T * C * len(SEEDS) * len(SCALES) * len(ARMS), len(d)
assert np.isfinite(d['sq_err']).all()
E = np.full((len(SCALES), len(ARMS), T, C, len(SEEDS)), np.nan)
si = {s: i for i, s in enumerate(SCALES)}; ai = {a: i for i, a in enumerate(ARMS)}
di = {t: i for i, t in enumerate(dates)}; ui = {u: i for i, u in enumerate(units)}
ki = {k: i for i, k in enumerate(SEEDS)}
E[d['scale'].map(si), d['arm'].map(ai), d['date'].map(di),
  d['unit'].map(ui), d['seed'].map(ki)] = d['sq_err'].to_numpy()
assert np.isfinite(E).all(), "incomplete per-date losses"
print(f"[load] {T} holdout dates, {C} units, {len(SEEDS)} seeds, "
      f"{len(SCALES)} scales, {len(ARMS)} arms")

# ── GATE: reproduce the summary's per-scale MSEs ─────────
M = E.mean(axis=(3, 4))                      # (scale, arm, date)
for sc in SCALES:
    for a in ARMS:
        rep = M[si[sc], ai[a]].mean()
        ref = SUMMARY['per_scale'][sc][f'mse_{a}']
        assert abs(rep - ref) < 1e-9, f"GATE {sc}/{a}: {rep} vs {ref}"
print("[gate] per-date losses reproduce the summary MSEs to 1e-9")

CONTRASTS = [
    ('demeaned', 'pool_A', 'demeaned', 'hnavar'),
    ('demeaned', 'pool_A', 'demeaned', 'cold'),
    ('demeaned', 'pool_A', 'demeaned', 'pool_B'),
    ('demeaned', 'pool_A', 'raw',      'pool_A'),
    ('demeaned', 'pool_A', 'raw',      'hnavar'),
    ('demeaned', 'pool_A', 'raw',      'cold'),
    ('demeaned', 'hnavar', 'demeaned', 'pool_B'),
    ('raw',      'hnavar', 'raw',      'pool_B'),
    ('raw',      'hnavar', 'raw',      'pool_A'),
    ('raw',      'cold',   'raw',      'pool_A'),
]

def block_indices(rng, T, B, R):
    n_blocks = int(np.ceil(T / B))
    if CIRCULAR:
        starts = rng.integers(0, T, size=(R, n_blocks))
        idx = ((starts[:, :, None] + np.arange(B)[None, None, :]) % T).reshape(R, -1)
    else:
        starts = rng.integers(0, T - B + 1, size=(R, n_blocks))
        idx = (starts[:, :, None] + np.arange(B)[None, None, :]).reshape(R, -1)
    return idx[:, :T]

rows = []
for B in BLOCKS:
    rng = np.random.default_rng(BOOT_SEED + B)
    idx = block_indices(rng, T, B, N_BOOT)                 # (R, T)
    boot = M[:, :, idx].mean(axis=-1)                       # (scale, arm, R)
    for s1, a1, s2, a2 in CONTRASTS:
        pt = M[si[s1], ai[a1]].mean() - M[si[s2], ai[a2]].mean()
        dist = boot[si[s1], ai[a1]] - boot[si[s2], ai[a2]]
        lo, hi = np.percentile(dist, [2.5, 97.5])
        rows.append(dict(block=B, first=f'{s1}/{a1}', second=f'{s2}/{a2}',
                         diff=float(pt), ci_lo=float(lo), ci_hi=float(hi),
                         excludes_zero=bool(lo > 0 or hi < 0),
                         frac_first_better=float((dist < 0).mean())))
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT_DIR, 'bootstrap_contrasts.csv'), index=False)

print(f"\n== Contrasts at block length {MAIN_B} (95% percentile intervals; "
      f"negative = first arm better) ==")
main = res[res.block == MAIN_B]
for _, r in main.iterrows():
    flag = '*' if r.excludes_zero else ' '
    print(f"  {flag} {r['first']:18s} - {r['second']:18s} "
          f"{r['diff']:+.4f}  [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]  "
          f"P(first better)={r.frac_first_better:.3f}")
print("\n== Stability across block lengths (excludes_zero) ==")
print(res.pivot(index=['first', 'second'], columns='block',
                values='excludes_zero').to_string())
with open(os.path.join(OUT_DIR, 'bootstrap_summary.json'), 'w') as f:
    json.dump(dict(n_boot=N_BOOT, blocks=BLOCKS, main_block=MAIN_B,
                   seed=BOOT_SEED, circular=CIRCULAR, T_holdout=int(T),
                   C=int(C), contrasts=res.to_dict(orient='records')),
              f, indent=2)
print(f"\n[done] {os.path.join(OUT_DIR, 'bootstrap_contrasts.csv')}")
