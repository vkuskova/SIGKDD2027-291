# ============================================================
# CAMERA-READY: SECOND REAL PANEL, FROZEN-ESTIMATOR OUTCOMES
# (script 12; run after script 11)
# ============================================================
# The registered prediction from the response to reviewers:
#   "pooled estimation with demeaning should dominate unit-specific
#    deviations" on the realized-volatility panel (cell C under the
#   geometry-matched thresholds: homogeneous, common factor present).
#
# What this cell does, on the same panel the diagnostics ran on
# (eight equity indices, daily log realized volatility, Son et al.
# 2023, Drive GNAVAR/data/rv_dataset.csv):
#
#   1. Holds out the last HOLD_FRAC of each unit's rows (external
#      holdout, never trained on), mirroring the V-Dem protocol
#      (last five years of each country) and the frozen sweep
#      convention (last 10% of windows). Evaluation is rolling
#      one-step-ahead forecasting with frozen parameters and observed
#      lagged inputs, as on V-Dem.
#   2. Fits the paper's four estimator families with the frozen
#      hnavar_joint_final.py, unmodified: Pool A (standalone pooled
#      NAVAR), H-NAVAR (joint, shared tau2), Pool B (H-NAVAR's own
#      pool with deltas zeroed), Cold-start (one NAVAR per unit).
#   3. Does this twice: on the panel as is ("raw"), and on the
#      cross-sectionally demeaned panel ("demeaned": the mean across
#      the eight units at each date is removed before fitting; a
#      contemporaneous transformation, observable at t-1 for every
#      lagged input). Demeaned forecasts are put back on the
#      original scale by adding a forecast of the common mean from
#      its own lags (an AdditiveVAR with N=1 from the frozen module),
#      so every feasible MSE below is on the same log-RV scale and
#      comparable across all eight arms. An oracle-factor diagnostic
#      replaces the forecast common mean with its realized value; it
#      isolates deviation-forecast performance and is not a feasible
#      forecast (it is reported separately, never compared with the
#      feasible arms).
#   4. Three seeds (42, 123, 7), the V-Dem seeds. The random state
#      is reset before every estimator family with a fixed offset,
#      identically in both scales, so raw and demeaned arms start
#      from the same initial parameters.
#
# Note on N=1: the frozen module's L1 sparsity terms average over
# off-diagonal contributions, and a one-variable panel has none, so
# those terms evaluate to nan with zero gradient. The module has no
# learning-rate schedule and no early stopping; checkpoint selection
# uses held-out MSE from the forward pass, which does not include
# the L1 terms. Every trained model is checked for finite parameters
# after training, and every prediction for finite values, so a
# nonfinite leak cannot reach the tables silently.
#
# MODEL FITS: per (scale, seed): Pool A, H-NAVAR, eight cold-starts,
# plus one factor model on the demeaned scale: 30 + 33 = 63 trained
# models in all (Pool B needs no separate fit).
#
# OUTPUTS (KDD_HNAVAR/camera_ready/second_panel/ on Drive;
#          artifacts/camera_ready/second_panel/ in the repository):
#   manifest.json                 configuration + SHA-256 of module,
#                                 data and this cell's estimator code
#   runs/<scale>_seed<seed>.csv   one atomic file per (scale, seed)
#   runs/<scale>_seed<seed>_dates.csv
#                                 per-date squared errors, every arm
#                                 (for a later synchronized block
#                                 bootstrap across units)
#   second_panel_estimator_results.csv   concatenation, 48 rows
#   second_panel_estimator_summary.json  per-scale means, gaps, win
#                                 rates, registered-prediction check
# RESUME: a (scale, seed) counts as done only if its run file holds
# all eight units and the manifest matches the current configuration.
# ============================================================

# ── Cell 1: Drive mount, paths, frozen module ─────────────
# Repository layout (set RECAL_BASE to run outside Colab):
#   $RECAL_BASE/frozen/hnavar_joint_final.py   (= frozen_inputs/)
#   $RECAL_BASE/data/rv_dataset.csv            (obtain from source;
#                                               see README provenance)
#   $RECAL_BASE/camera_ready/second_panel/     (= artifacts/camera_ready/)
import os, sys, json, math, time, hashlib, inspect, importlib.util
from itertools import product
IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE    = '/content/drive/MyDrive/KDD_HNAVAR'
    SP_PATH = '/content/drive/MyDrive/GNAVAR/data/rv_dataset.csv'
else:
    BASE    = os.environ.get('RECAL_BASE', './KDD_HNAVAR_local')
    SP_PATH = os.path.join(BASE, 'data', 'rv_dataset.csv')
MODULE_PATH = os.path.join(BASE, 'frozen', 'hnavar_joint_final.py')
OUT_DIR     = os.path.join(BASE, 'camera_ready', 'second_panel')
RUN_DIR     = os.path.join(OUT_DIR, 'runs')
os.makedirs(RUN_DIR, exist_ok=True)
for p in (MODULE_PATH, SP_PATH):
    assert os.path.exists(p), f"Missing input: {p}"

import numpy as np, pandas as pd, torch

_spec = importlib.util.spec_from_file_location("hj", MODULE_PATH)
hj = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(hj)
build_windows      = hj.build_windows
unit_window_ranges = hj.unit_window_ranges
to_device          = hj.to_device
AdditiveVAR        = hj.AdditiveVAR
HNAVARModel        = hj.HNAVARModel
train_pooled       = hj.train_pooled
train_hnavar_joint = hj.train_hnavar_joint
print("hnavar_joint_final.py loaded (frozen, unmodified)")
print("  train_pooled      ", inspect.signature(train_pooled))
print("  train_hnavar_joint", inspect.signature(train_hnavar_joint))

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")

# ── Cell 2: Configuration ──────────────────────────────────
# Estimator settings follow Table 6 of the paper. K is the
# downstream lag order of the V-Dem application: CONFIRM before
# running (the diagnostics use K=1 by recipe; the estimator's K is
# set in democracy_application_final.py).
K          = 1
H          = 32
EP_JOINT, EP_WARMUP = 600, 50
EP_POOL    = 400          # Pool A and the factor model
EP_COLD    = 400          # cold-start
LR, LR_TAU = 3e-4, 3e-3
VAL_FRAC   = 0.10         # internal per-unit checkpoint holdout (passed explicitly)
HOLD_FRAC  = 0.10         # external holdout: last 10% of rows
SEEDS      = [42, 123, 7]
SCALES     = ['raw', 'demeaned']
SP_LOG     = True
EXPECT_C, EXPECT_T = 8, 2615   # the panel the diagnostics ran on
ARMS       = ['pool_A', 'pool_B', 'hnavar', 'cold']

# the trainers must accept val_frac; otherwise this cell must not run
for fn in (train_pooled, train_hnavar_joint):
    assert 'val_frac' in inspect.signature(fn).parameters, fn.__name__

CSV_PATH  = os.path.join(OUT_DIR, 'second_panel_estimator_results.csv')
JSON_PATH = os.path.join(OUT_DIR, 'second_panel_estimator_summary.json')
MAN_PATH  = os.path.join(OUT_DIR, 'manifest.json')

# ── Cell 3: Load the panel (same preparation as script 11) ──
sp = pd.read_csv(SP_PATH)
tcol = sp.columns[0]
sp = sp.melt(id_vars=[tcol], var_name='unit', value_name='rv') \
       .rename(columns={tcol: 'time'})
tv = sp['time']
if not pd.api.types.is_numeric_dtype(tv):
    tv = pd.to_datetime(tv).astype('int64')
sp = sp.assign(_t=tv).sort_values(['unit', '_t']).dropna(subset=['rv'])
assert not sp.duplicated(['unit', '_t']).any(), "duplicate (unit, date) rows"
assert np.isfinite(sp['rv'].to_numpy(np.float64)).all(), "nonfinite rv values"
if SP_LOG:
    assert (sp['rv'] > 0).all(), "SP_LOG=True but rv has values <= 0"
    sp['rv'] = np.log(sp['rv'])
units = sorted(sp['unit'].unique())
series_log = {u: sp[sp.unit == u]['rv'].to_numpy(np.float64) for u in units}
dates      = {u: sp[sp.unit == u]['_t'].to_numpy() for u in units}
C = len(units)
assert C == EXPECT_C, f"expected {EXPECT_C} units, found {C}"
for u in units:
    assert np.all(np.diff(dates[u]) > 0), f"non-increasing calendar for {u}"
    assert np.array_equal(dates[u], dates[units[0]]), \
        "units must share one calendar (needed for cross-sectional demeaning)"
L = len(series_log[units[0]])
assert L == EXPECT_T, f"expected {EXPECT_T} rows per unit, found {L}"
L_tr = L - int(round(L * HOLD_FRAC))
assert K < L_tr < L
print(f"[panel] {C} units, T={L} rows each; train rows {L_tr}, "
      f"holdout rows {L - L_tr}")

# Common cross-sectional mean at each date (on the log scale)
Ymat   = np.stack([series_log[u] for u in units], axis=1)   # (L, C)
factor = Ymat.mean(axis=1)                                   # (L,)

# ── Cell 4: Helpers ────────────────────────────────────────
def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()

def mse(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    assert a.shape == b.shape, f"MSE shape mismatch: {a.shape} vs {b.shape}"
    assert a.size > 0, "empty evaluation sample"
    assert np.isfinite(a).all(), "nonfinite predictions"
    assert np.isfinite(b).all(), "nonfinite observations"
    return float(np.mean((a - b) ** 2))

def assert_finite_model(model, name):
    for pname, p in model.named_parameters():
        assert torch.isfinite(p).all().item(), f"{name}: nonfinite parameter {pname}"

def reset_seed(s):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def panel_for(scale):
    """Per-unit (L, 1) arrays on the log scale for the chosen scale."""
    if scale == 'raw':
        return [Ymat[:, i:i+1].copy() for i in range(C)]
    return [(Ymat[:, i] - factor)[:, None].copy() for i in range(C)]

def normalise_from_train(mats):
    """z-normalise with mean/sd of the stacked TRAIN rows, applied to
    all rows (the V-Dem convention)."""
    stacked = np.vstack([m[:L_tr] for m in mats])
    mu = stacked.mean(0)
    sd = np.where(stacked.std(0) < 1e-10, 1.0, stacked.std(0))
    return [((m - mu) / sd).astype(np.float32) for m in mats], mu, sd

def holdout_windows(s_norm):
    """Windows whose target lies in the holdout rows; lags are observed
    values and may reach back into the last K training rows."""
    X = np.stack([s_norm[t-K:t, :].T for t in range(L_tr, L)]).astype(np.float32)
    y = s_norm[L_tr:, :].astype(np.float32)
    return X, y

# ── Cell 5: One (scale, seed) run of the four families ─────
def run_one(scale, seed):
    mats = panel_for(scale)
    mats_n, mu, sd = normalise_from_train(mats)
    N = 1
    train_spec = [L_tr] * C
    Y_train = np.vstack([m[:L_tr] for m in mats_n])
    Xw, yw = build_windows(Y_train, train_spec, K)
    Xd, yd = to_device(Xw, DEVICE), to_device(yw, DEVICE)
    rngs = unit_window_ranges(train_spec, K)
    Xh = [to_device(holdout_windows(m)[0], DEVICE) for m in mats_n]
    truth_log = [Ymat[L_tr:, c] for c in range(C)]   # ORIGINAL log-RV scale, both arms
    hold_dates = dates[units[0]][L_tr:]

    # factor forecast (demeaned scale only): AdditiveVAR with N=1 on
    # the common mean's own lags, single-series mode of train_pooled
    if scale == 'demeaned':
        f_mu, f_sd = factor[:L_tr].mean(), max(factor[:L_tr].std(), 1e-10)
        f_n = ((factor - f_mu) / f_sd)[:, None].astype(np.float32)
        Xf, yf = build_windows(f_n[:L_tr], [L_tr], K)
        reset_seed(seed + 3000)
        fm = AdditiveVAR(N, K, H).to(DEVICE)
        train_pooled(fm, to_device(Xf, DEVICE), to_device(yf, DEVICE),
                     epochs=EP_POOL, lr=LR, val_frac=VAL_FRAC)
        assert_finite_model(fm, 'factor model')
        fm.eval()
        with torch.no_grad():
            Xfh, _ = holdout_windows(f_n)
            f_hat = fm(to_device(Xfh, DEVICE)).cpu().numpy()[:, 0] * f_sd + f_mu
        f_true = factor[L_tr:]
        factor_mse = mse(f_hat, f_true)
        del fm
    else:
        f_hat = f_true = np.zeros(L - L_tr)
        factor_mse = np.nan

    def to_log(pred_norm_unit):
        return pred_norm_unit * sd[0] + mu[0]

    # Pool A: standalone pooled NAVAR, panel mode
    reset_seed(seed)
    pa = AdditiveVAR(N, K, H).to(DEVICE)
    train_pooled(pa, Xd, yd, epochs=EP_POOL, lr=LR, ranges=rngs, val_frac=VAL_FRAC)
    assert_finite_model(pa, 'Pool A'); pa.eval()
    # H-NAVAR joint (per-unit checkpoint split done inside the trainer)
    reset_seed(seed + 1000)
    m = HNAVARModel(C, N, K, H).to(DEVICE)
    train_hnavar_joint(m, Xd, yd, rngs, epochs=EP_JOINT, lr=LR, lr_tau=LR_TAU,
                       warmup_epochs=EP_WARMUP, val_frac=VAL_FRAC)
    assert_finite_model(m, 'H-NAVAR'); m.eval()
    tau2_lrn = float(m.tau2.mean().item())
    assert np.isfinite(tau2_lrn)
    # cold-start: one NAVAR per unit on its own training windows
    cold_models = []
    for c in range(C):
        ws, we = rngs[c]
        reset_seed(seed + 2000 + c)
        cs = AdditiveVAR(N, K, H).to(DEVICE)
        train_pooled(cs, Xd[ws:we], yd[ws:we], epochs=EP_COLD, lr=LR, val_frac=VAL_FRAC)
        assert_finite_model(cs, f'Cold-start {units[c]}'); cs.eval()
        cold_models.append(cs)

    rows, date_rows = [], []
    with torch.no_grad():
        for c, u in enumerate(units):
            x_h = Xh[c]
            preds = dict(
                pool_A=pa(x_h).cpu().numpy()[:, 0],
                pool_B=m.predict_pool_only(x_h).cpu().numpy()[:, 0],
                hnavar=m.predict_unit(x_h, c).cpu().numpy()[:, 0],
                cold=cold_models[c](x_h).cpu().numpy()[:, 0])
            truth = truth_log[c]
            row = dict(unit=u, seed=seed, scale=scale, T_train=L_tr,
                       n_holdout=L - L_tr, tau2_learned=tau2_lrn,
                       factor_mse=factor_mse)
            for k, p in preds.items():
                feas = to_log(p) + f_hat
                row[f'mse_{k}'] = mse(feas, truth)
                row[f'mse_{k}_oracle_factor'] = (
                    mse(to_log(p) + f_true, truth) if scale == 'demeaned' else np.nan)
                sq = (feas - truth) ** 2
                for d, e in zip(hold_dates, sq):
                    date_rows.append(dict(unit=u, seed=seed, scale=scale,
                                          arm=k, date=int(d), sq_err=float(e)))
            row['mse_common_mean_only'] = (mse(f_hat, truth)
                                           if scale == 'demeaned' else np.nan)
            rows.append(row)
    del pa, m, cold_models
    if DEVICE.type == 'cuda': torch.cuda.empty_cache()
    return rows, date_rows

# ── Cell 6: Manifest gate, resume, main loop ───────────────
def _code_hash():
    """Hash of the estimator code in this cell (bytecode and constants
    of the functions above), so a change to the fitting logic
    invalidates cached runs; stable for a fixed Python version."""
    import types
    h = hashlib.sha256()
    def walk(code):
        h.update(code.co_code)
        for c in code.co_consts:
            if isinstance(c, types.CodeType): walk(c)      # nested functions
            else: h.update(repr(c).encode())
    for f in (mse, assert_finite_model, reset_seed, panel_for,
              normalise_from_train, holdout_windows, run_one):
        walk(f.__code__)
    h.update(sys.version.encode())
    return h.hexdigest()

CONFIG = dict(K=K, H=H, EP_JOINT=EP_JOINT, EP_WARMUP=EP_WARMUP,
              EP_POOL=EP_POOL, EP_COLD=EP_COLD, LR=LR, LR_TAU=LR_TAU,
              VAL_FRAC=VAL_FRAC, HOLD_FRAC=HOLD_FRAC, SEEDS=SEEDS,
              SCALES=SCALES, SP_LOG=SP_LOG, C=C, T=L, T_train=L_tr,
              units=[str(u) for u in units],
              module_sha256=sha256_file(MODULE_PATH),
              data_sha256=sha256_file(SP_PATH),
              code_sha256=_code_hash())
if os.path.exists(MAN_PATH):
    with open(MAN_PATH) as f:
        prev = json.load(f)
    assert prev == CONFIG, (
        "manifest.json does not match the current configuration; cached runs "
        "were produced under a different setup. Move the second_panel folder "
        "aside before rerunning.")
else:
    with open(MAN_PATH, 'w') as f:
        json.dump(CONFIG, f, indent=2)

def run_path(scale, seed, suffix=''):
    return os.path.join(RUN_DIR, f'{scale}_seed{seed}{suffix}.csv')

def run_done(scale, seed):
    p = run_path(scale, seed)
    if not os.path.exists(p): return False
    g = pd.read_csv(p)
    return (len(g) == C and set(g['unit'].astype(str)) == set(map(str, units))
            and np.isfinite(g[[f'mse_{a}' for a in ARMS]].to_numpy()).all())

t0 = time.time()
for scale in SCALES:
    for seed in SEEDS:
        if run_done(scale, seed):
            print(f"[{scale:8s} seed {seed:3d}] cached"); continue
        rows, date_rows = run_one(scale, seed)
        # atomic write: temp file then rename
        for suffix, data in (('', rows), ('_dates', date_rows)):
            tmp = run_path(scale, seed, suffix) + '.tmp'
            pd.DataFrame(data).to_csv(tmp, index=False)
            os.replace(tmp, run_path(scale, seed, suffix))
        g = pd.DataFrame(rows)
        print(f"[{scale:8s} seed {seed:3d}] tau2={g.tau2_learned.iloc[0]:.3f}  "
              f"PoolA={g.mse_pool_A.mean():.4f}  PoolB={g.mse_pool_B.mean():.4f}  "
              f"HN={g.mse_hnavar.mean():.4f}  cold={g.mse_cold.mean():.4f}  "
              f"({time.time()-t0:.0f}s)", flush=True)

# ── Cell 7: Concatenate, completeness gate, summary ────────
df = pd.concat([pd.read_csv(run_path(sc, sd)) for sc in SCALES for sd in SEEDS],
               ignore_index=True)
df['unit'] = df['unit'].astype(str)
expected = set(product(map(str, units), SEEDS, SCALES))
observed = set(df[['unit', 'seed', 'scale']].itertuples(index=False, name=None))
assert observed == expected, f"Missing: {expected - observed}; unexpected: {observed - expected}"
assert len(df) == C * len(SEEDS) * len(SCALES)
mse_cols = [f'mse_{a}' for a in ARMS]
assert np.isfinite(df[mse_cols].to_numpy()).all()
assert (df[mse_cols] >= 0).all().all()
df.to_csv(CSV_PATH, index=False)

df['gap_hn_vs_poolB'] = df['mse_hnavar'] - df['mse_pool_B']
df['gap_hn_vs_poolA'] = df['mse_hnavar'] - df['mse_pool_A']
summary = {}
print("\n== Held-out MSE on the log-RV scale, mean over units x seeds ==")
for scale in SCALES:
    g = df[df.scale == scale]
    s = dict(n_unit_seed=int(len(g)), tau2_learned=float(g.tau2_learned.mean()))
    for a in ARMS:
        s[f'mse_{a}'] = float(g[f'mse_{a}'].mean())
    s.update(
        gap_hn_vs_poolB=float(g.gap_hn_vs_poolB.mean()),
        win_hn_vs_poolB=float((g.gap_hn_vs_poolB < 0).mean()),
        gap_hn_vs_poolA=float(g.gap_hn_vs_poolA.mean()),
        win_hn_vs_poolA=float((g.gap_hn_vs_poolA < 0).mean()),
        cross_seed_sd_win_hn_vs_poolB=float(
            g.groupby('seed')['gap_hn_vs_poolB'].apply(lambda x: (x < 0).mean()).std(ddof=1)))
    if scale == 'demeaned':
        for a in ARMS:
            s[f'mse_{a}_oracle_factor'] = float(g[f'mse_{a}_oracle_factor'].mean())
        s['factor_mse'] = float(g.factor_mse.mean())
        s['mse_common_mean_only'] = float(g.mse_common_mean_only.mean())
    summary[scale] = s
    print(f"\n[{scale}]")
    for k, v in s.items():
        print(f"  {k:32s} {v:.4f}" if isinstance(v, float) else f"  {k:32s} {v}")

# Registered prediction, as stated in the response to reviewers:
# "pooled estimation with demeaning should dominate unit-specific
#  deviations". Criteria fixed before running, reported as found:
#  (1) unit-specific deviations do not pay: H-NAVAR vs its own Pool B
#      gap >= 0 and win rate <= 0.5, on each scale;
#  (2) demeaned pooled estimation beats every estimator with
#      unit-specific deviations (H-NAVAR and cold-start) on both
#      scales, and beats raw pooled estimation.
raw, dm = summary['raw'], summary['demeaned']
check = dict(
    deltas_do_not_pay_raw=bool(raw['gap_hn_vs_poolB'] >= 0 and raw['win_hn_vs_poolB'] <= 0.5),
    deltas_do_not_pay_demeaned=bool(dm['gap_hn_vs_poolB'] >= 0 and dm['win_hn_vs_poolB'] <= 0.5),
    demeaned_poolA_beats_demeaned_hnavar=bool(dm['mse_pool_A'] < dm['mse_hnavar']),
    demeaned_poolA_beats_demeaned_cold=bool(dm['mse_pool_A'] < dm['mse_cold']),
    demeaned_poolA_beats_raw_hnavar=bool(dm['mse_pool_A'] < raw['mse_hnavar']),
    demeaned_poolA_beats_raw_cold=bool(dm['mse_pool_A'] < raw['mse_cold']),
    demeaned_poolA_beats_raw_poolA=bool(dm['mse_pool_A'] < raw['mse_pool_A']),
    demeaned_poolA_minus_raw_poolA=float(dm['mse_pool_A'] - raw['mse_pool_A']))
best_scale, best_arm, best_mse = min(
    [(sc, a, summary[sc][f'mse_{a}']) for sc in SCALES for a in ARMS],
    key=lambda x: x[2])
check['best_arm_overall'] = dict(scale=best_scale, estimator=best_arm, mse=float(best_mse))
print("\n== Registered prediction check ==")
for k, v in check.items():
    print(f"  {k:38s} {v}")

with open(JSON_PATH, 'w') as f:
    json.dump(dict(config=CONFIG, per_scale=summary, registered_prediction=check),
              f, indent=2, default=float)
print(f"\n[done] {CSV_PATH}\n       {JSON_PATH}\n       per-date losses in {RUN_DIR}"
      f"   total {time.time()-t0:.0f}s")
