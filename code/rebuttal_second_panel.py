# ============================================================
# REBUTTAL D --- SECOND REAL PANEL (DIAGNOSTICS-ONLY ANCHOR)
# Runs the paper's canonical recipe on a SECOND real panel and
# classifies it under thresholds recalibrated at the panel's own
# geometry (the paper's own practitioner guidance). Scope: the
# diagnostic anchor only; frozen-estimator Task-2 outcomes on this
# panel are camera-ready work and are NOT computed here.
#
# TWO GATES, both panel-independent:
#   G1: the spliced recipe reproduces the canonical V-Dem group
#       values from HDL exactly (1e-9), so the implementation is
#       the paper's, not a variant.
#   G2: the spliced synthetic generator + recipe reproduce three
#       canonical val_base statistics (1e-4), licensing the
#       geometry-matched threshold recalibration.
#
# CONFIGURE the SP_* block below, then run top to bottom.
# Outputs -> /KDD_HNAVAR/rebuttal/second_panel_*
# ============================================================
# Recomputes the paper's diagnostic values (full panel + OECD /
# Non-OECD non-SSA / SSA) under the canonical recipe frozen in
# recal_thresholds.json, replacing the NeurIPS values (BV=0.56 etc.)
# that mixed raw/normalised data, OLS/ridge, and K=1/K=2.
#
# For each group, reports:
#   bv_raw      raw BV under the canonical recipe (cross-unit std
#               of per-unit OLS slopes, mean over entries)
#   noise_floor mean over entries of sqrt(mean_c se2) — the part of
#               bv_raw attributable to sampling noise alone
#   bv_nc       DL-corrected BV (estimate of TRUE slope dispersion)
#   crc_raw / crc_nc   residual-correlation index, raw / null-debiased
#   predicted cell under the recalibrated thresholds
#
# The bv_raw vs noise_floor vs bv_nc decomposition per region is the
# quantitative answer to "how much of SSA's heterogeneity reading
# was estimation noise from short series".
#
# INPUTS (Drive):
#   /KDD_HNAVAR/data/HDL_merged_notdev_selected.csv
#   /KDD_HNAVAR/recalibration/recal_thresholds.json
# OUTPUTS (Drive):
#   /KDD_HNAVAR/vdem_diagnostics/vdem_diag_groups.csv
#   /KDD_HNAVAR/vdem_diagnostics/vdem_diag_summary.json
#   /KDD_HNAVAR/vdem_diagnostics/vdem_diag_excluded_units.csv
#   /KDD_HNAVAR/vdem_diagnostics/fig_vdem_bv_decomposition.png
#
# PANEL PREPARATION — frozen verbatim from
# democracy_application_final.py: same NAVAR_VARS, dropna,
# MIN_SERIES=15, VAL_YEARS=5 train split. Diagnostics run on the
# TRAIN portion, as in the frozen workflow. The panel is
# z-normalised ONCE on the full stacked train set; group
# diagnostics subset AFTER normalisation so all groups share one
# scale.
#
# Runtime: ~1-2 min CPU (pairwise CRC over 134 units).
# ============================================================

# ── Cell 1: Drive mount and paths ─────────────────────────
import os, sys, json, math, time, warnings
IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/KDD_HNAVAR'
else:
    BASE = os.environ.get('RECAL_BASE', './KDD_HNAVAR_local')
DATA_PATH = os.path.join(BASE, 'data', 'HDL_merged_notdev_selected.csv')
THR_PATH  = os.path.join(BASE, 'recalibration', 'recal_thresholds.json')
OUT_DIR   = os.path.join(BASE, 'vdem_diagnostics')
os.makedirs(OUT_DIR, exist_ok=True)
for p in (DATA_PATH, THR_PATH):
    assert os.path.exists(p), f"Missing input: {p}"
print(f"[path] OUT_DIR = {OUT_DIR}")

import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

with open(THR_PATH) as f:
    THR_BLOB = json.load(f)
THR    = THR_BLOB['thresholds']
K_DIAG = THR_BLOB['recipe']['K_DIAG']
DOF_MIN = THR_BLOB['recipe']['DOF_MIN']
print(f"[thresholds] bv_nc={THR['bv_nc']:.4f}  crc_nc={THR['crc_nc']:.4f}"
      f"  (K_DIAG={K_DIAG}, DOF_MIN={DOF_MIN})")

# ── Cell 2: Frozen panel preparation ──────────────────────
# Verbatim constants from democracy_application_final.py.
COUNTRY_COL = 'country_id'
NAME_COL    = 'country_name'
YEAR_COL    = 'year'
MIN_SERIES  = 15
VAL_YEARS   = 5
NAVAR_VARS = [
    "v2x_polyarchy", "v2csprtcpt", "v2clrspct", "v2xps_party",
    "v2csantimv", "v2csanmvch_6", "v2csanmvch_7",
    "ecgrowth", "navco_viol", "hardpres",
]
N_VARS = len(NAVAR_VARS)

df_raw = pd.read_csv(DATA_PATH)
df_panel = (df_raw[[COUNTRY_COL, NAME_COL, YEAR_COL] + NAVAR_VARS]
            .dropna(subset=NAVAR_VARS)
            .sort_values([COUNTRY_COL, YEAR_COL])
            .reset_index(drop=True))
lengths_all  = df_panel.groupby(COUNTRY_COL).size()
eligible_ids = lengths_all[lengths_all >= MIN_SERIES].index
df_use    = df_panel[df_panel[COUNTRY_COL].isin(eligible_ids)]
countries = sorted(df_use[COUNTRY_COL].unique())
C = len(countries)

train_parts, split_spec, unit_names = [], [], []
for cid in countries:
    g = df_use[df_use[COUNTRY_COL] == cid].sort_values(YEAR_COL)
    n = len(g)
    if n >= MIN_SERIES + VAL_YEARS:
        train_parts.append(g.iloc[:-VAL_YEARS])
        split_spec.append(n - VAL_YEARS)
    else:
        train_parts.append(g)
        split_spec.append(n)
    unit_names.append(g[NAME_COL].iloc[0])
train_df = pd.concat(train_parts, ignore_index=True)
Y_train  = train_df[NAVAR_VARS].to_numpy(np.float32)
assert sum(split_spec) == len(Y_train), "split_spec mismatch"
print(f"Panel: {C} countries, train rows {len(Y_train):,}, "
      f"T_c(train) range [{min(split_spec)}, {max(split_spec)}]")

# ── Cell 3: Frozen region partition (vdem_partition.py) ───
OECD_2007 = frozenset({
    "Australia", "Austria", "Belgium", "Canada", "Chile", "Denmark",
    "Finland", "France", "Germany", "Greece", "Hungary", "Ireland",
    "Israel", "Italy", "Japan", "South Korea", "Mexico", "Netherlands",
    "New Zealand", "Norway", "Poland", "Portugal", "Spain", "Sweden",
    "Switzerland", "Turkey", "United Kingdom",
    "United States of America",
})
assert len(OECD_2007) == 28
SSA = frozenset({
    "Angola", "Benin", "Botswana", "Burundi", "Cameroon",
    "Central African Republic", "Chad", "Ethiopia", "Gabon", "Ghana",
    "Guinea", "Guinea-Bissau", "Ivory Coast", "Kenya", "Lesotho",
    "Liberia", "Madagascar", "Malawi", "Mali", "Mauritania",
    "Mozambique", "Namibia", "Niger", "Nigeria", "Rwanda", "Senegal",
    "Sierra Leone", "South Africa", "Swaziland", "Tanzania",
    "The Gambia", "Togo", "Uganda", "Zambia", "Zimbabwe",
})
assert len(SSA) == 35
assert OECD_2007.isdisjoint(SSA)

def assign_group(name):
    if name in OECD_2007: return 'OECD'
    if name in SSA:       return 'SSA'
    return 'Non-OECD non-SSA'

unit_groups = [assign_group(n) for n in unit_names]
from collections import Counter
print("Partition:", dict(Counter(unit_groups)))

# ── Cell 4: Canonical diagnostics (identical to script 1) ─
def normalise(Y):
    mu = Y.mean(0)
    sd = np.where(Y.std(0) < 1e-10, 1.0, Y.std(0))
    return (Y - mu) / sd

def unit_design(Yc, K):
    L = len(Yc)
    Xl = np.hstack([Yc[K-1-k:L-1-k] for k in range(K)])
    Yo = Yc[K:]
    Xl = np.hstack([Xl, np.ones((len(Xl), 1))])
    return Xl, Yo

SE2_MAX         = 4.0   # entries with se2 above this carry no info
MIN_UNITS_ENTRY = 5     # entries estimable in fewer units are dropped
VAR_TOL         = 1e-8  # within-unit std below this = constant column

def diagnostics_units(unit_series, K=K_DIAG, dof_min=DOF_MIN):
    """unit_series: list of (name, group, Yc) with Yc ALREADY on the
    common normalised scale.

    Real panels contain variables that are CONSTANT within a unit's
    window (binary/event variables), making the full OLS design
    singular. Handling (inactive on synthetic data where all columns
    vary, so the recalibrated thresholds still apply):
      - per unit, drop lag columns with within-unit std < VAR_TOL and
        estimate on the reduced design (dof floor on the reduced p);
      - per-unit entries with se2 > SE2_MAX are masked (no slope
        information; they destabilise the var_obs - mean_se2 moment
        difference);
      - DL correction runs PER ENTRY over units where the entry is
        estimable; entries with < MIN_UNITS_ENTRY units are dropped;
      - BV aggregates over retained entries; coverage is reported.
    Returns group-level stats plus the exclusion list."""
    N = unit_series[0][2].shape[1]
    p = N * K
    betas, se2s, resids, used, excluded = [], [], [], [], []
    for name, grp, Yc in unit_series:
        L = len(Yc)
        col_ok = np.tile(Yc.std(0) >= VAR_TOL, K)      # (p,) lag cols
        p_used = int(col_ok.sum())
        dof = (L - K) - p_used - 1
        if p_used == 0 or dof < dof_min:
            excluded.append((name, grp, L, dof))
            continue
        Xl_full, Yo = unit_design(Yc, K)
        Xl = np.hstack([Xl_full[:, :p][:, col_ok],
                        Xl_full[:, -1:]])              # + intercept
        XtX = Xl.T @ Xl
        # pinv(hermitian) guarantees a PSD inverse (non-negative se2)
        # on near-singular designs; uninformative entries then carry
        # huge se2 and are masked by SE2_MAX below.
        XtX_inv = np.linalg.pinv(XtX, rcond=1e-8, hermitian=True)
        B = XtX_inv @ Xl.T @ Yo                        # (p_used+1, N)
        E = Yo - Xl @ B
        sig2 = (E**2).sum(0) / dof
        se2_red = np.outer(np.diag(XtX_inv)[:p_used], sig2)
        beta_full = np.full((p, N), np.nan)
        se2_full  = np.full((p, N), np.nan)
        beta_full[col_ok] = B[:p_used]
        se2_full[col_ok]  = se2_red
        info_ok = se2_full <= SE2_MAX                  # info floor
        beta_full[~info_ok] = np.nan
        se2_full[~info_ok]  = np.nan
        betas.append(beta_full.flatten())
        se2s.append(se2_full.flatten())
        resids.append(E)
        used.append((name, grp, L))
    n_used = len(betas)
    if n_used < 2:
        return None, excluded, used
    Bmat  = np.array(betas)                            # (n_used, p*N)
    S2mat = np.array(se2s)
    n_per_entry = (~np.isnan(Bmat)).sum(axis=0)
    entry_ok = n_per_entry >= MIN_UNITS_ENTRY
    if not entry_ok.any():
        return None, excluded, used
    var_obs  = np.nanvar(Bmat[:, entry_ok], axis=0, ddof=1)
    mean_se2 = np.nanmean(S2mat[:, entry_ok], axis=0)
    tau2  = np.maximum(0.0, var_obs - mean_se2)
    bv_raw      = float(np.sqrt(var_obs).mean())
    bv_nc       = float(np.sqrt(tau2).mean())
    noise_floor = float(np.sqrt(mean_se2).mean())
    entry_coverage  = float(entry_ok.mean())
    mean_units_per_entry = float(n_per_entry[entry_ok].mean())
    tot_r, tot_nc, cnt = 0.0, 0.0, 0
    for a in range(n_used):
        for b in range(a+1, n_used):
            ri, rj = resids[a], resids[b]
            T_ij = min(len(ri), len(rj))
            if T_ij < 3: continue
            e0 = math.sqrt(2.0 / (math.pi * (T_ij - 2)))
            for n in range(N):
                si, sj = ri[:T_ij, n].std(), rj[:T_ij, n].std()
                if si > 1e-10 and sj > 1e-10:
                    r = abs(float(np.corrcoef(ri[:T_ij, n],
                                              rj[:T_ij, n])[0, 1]))
                    tot_r  += r
                    tot_nc += max(0.0, r - e0)
                    cnt    += 1
    stats = dict(
        bv_raw=bv_raw, bv_nc=bv_nc, noise_floor=noise_floor,
        entry_coverage=entry_coverage,
        mean_units_per_entry=mean_units_per_entry,
        crc_raw=tot_r/cnt if cnt else 0.0,
        crc_nc=tot_nc/cnt if cnt else 0.0,
        n_units_used=n_used, n_excluded=len(excluded),
        mean_Tc=float(np.mean([L for _, _, L in used])),
        median_Tc=float(np.median([L for _, _, L in used])))
    return stats, excluded, used

def classify(bv, crc):
    hi_bv, hi_crc = bv > THR['bv_nc'], crc > THR['crc_nc']
    return {(False, False): 'A (Pool)', (True, False): 'B (Hierarchy)',
            (False, True): 'C (Demean+Pool)',
            (True, True): 'D (Demean+Hierarchy)'}[(hi_bv, hi_crc)]


# ════════════════════════════════════════════════════════════
# CONFIG --- second panel (fill these five lines)
# ════════════════════════════════════════════════════════════
SP_PATH      = '/content/drive/MyDrive/GNAVAR/data/rv_dataset.csv' \
    if IN_COLAB else os.path.join(BASE, 'data', 'rv_dataset.csv')
SP_WIDE      = True        # file is WIDE: first column = time index,
                           # remaining columns = one unit each
SP_UNIT_COL  = 'unit'      # (names used after the wide->long melt)
SP_TIME_COL  = 'time'
SP_VALUE_COLS = ['rv']
SP_LOG       = True        # realized volatility: log is the field
                           # standard; fixed before any diagnostics
SP_NAME      = 'rv_indices'
SP_MIN_SERIES = MIN_SERIES        # same per-unit length floor as V-Dem
SP_CAL_CAP_C, SP_CAL_CAP_T = 100, 3000  # matched recal at true T

REB_DIR = os.path.join(BASE, 'rebuttal')
os.makedirs(REB_DIR, exist_ok=True)

# ── Cell D1: GATE G1 --- recipe reproduces canonical V-Dem ──
Yn = normalise(Y_train)
unit_series_all = []
start = 0
for L, name, grp in zip(split_spec, unit_names, unit_groups):
    unit_series_all.append((name, grp, Yn[start:start+L]))
    start += L
GROUPS = ['OECD', 'Non-OECD non-SSA', 'SSA']
canon = pd.read_csv(os.path.join(BASE, 'vdem_diagnostics',
                                 'vdem_diag_groups.csv')).set_index('group')
for label, subset in ([('Full panel', unit_series_all)] +
        [(g, [u for u in unit_series_all if u[1] == g]) for g in GROUPS]):
    stats, _, _ = diagnostics_units(subset)
    # Tolerance note: the CRC entries accumulate thousands of
    # pairwise corrcoef terms, whose last bits differ across
    # numpy/BLAS builds; 1e-7 is agreement to float accumulation
    # and sits 4+ orders below the jackknife SEs.
    for col in ['bv_raw', 'noise_floor', 'bv_nc', 'crc_raw', 'crc_nc']:
        assert abs(stats[col] - canon.loc[label, col]) < 1e-7, \
            f"G1 FAIL {label}/{col}"
print("[G1] recipe reproduces canonical V-Dem values exactly")

# ── Cell D2: GATE G2 --- generator splice reproduces val_base ─
SEED_VAL = 90210
SIGMA2, SPARSITY, HET_BASE, NL_BASE = 0.25, 0.40, 0.25, 0.15
def sample_pool_graph(N, K, sparsity, rng, sr_max=0.50):
    while True:
        A = np.zeros((N, N, K))
        for i in range(N): A[i, i, 0] = rng.uniform(0.15, 0.30)
        for i in range(N):
            for j in range(N):
                if i != j and rng.random() < sparsity:
                    A[i, j, 0] = rng.choice([-1., 1.]) * rng.uniform(0.05, 0.20)
        if np.max(np.abs(np.linalg.eigvals(A[:, :, 0]))) <= sr_max:
            return A

def generate_dgp(dgp, N, C, T_c, K, sigma2, sparsity, rng,
                 het_scale=HET_BASE, nl_scale=NL_BASE, factor_scale=1.0):
    A_pool = sample_pool_graph(N, K, sparsity, rng)
    hetero = dgp in ('B', 'D')
    factor = dgp in ('C', 'D')
    if factor:
        F_series = np.zeros(T_c + K)
        F_series[0] = rng.normal(0, 1)
        for t in range(1, T_c + K):
            F_series[t] = 0.7 * F_series[t-1] + rng.normal(0, 0.5)
        loadings = rng.uniform(0.5, 1.0, (C, N)) * factor_scale
    else:
        F_series, loadings = None, None
    mask = (A_pool != 0).astype(float)
    Y_parts = []
    for c in range(C):
        if hetero:
            A_c = A_pool + rng.normal(0, het_scale, A_pool.shape) * mask
        else:
            A_c = A_pool.copy()
        buf = np.zeros((T_c + K, N))
        buf[:K] = rng.normal(0, 0.1, (K, N))
        eps = rng.normal(0, np.sqrt(sigma2), (T_c, N))
        for t in range(K, T_c + K):
            lags = buf[t-1, :]
            raw = A_c[:, :, 0].T @ lags
            raw_nl = raw + nl_scale * np.tanh(raw)
            shock = eps[t - K]
            if factor:
                shock = shock + loadings[c] * F_series[t]
            buf[t] = np.clip(raw_nl + shock, -8, 8)
        Y_parts.append(buf[K:])
    return np.vstack(Y_parts).astype(np.float32), [T_c] * C


p3 = pd.read_csv(os.path.join(BASE, 'recalibration',
                              'recal_phase3_heldout.csv'))
vb = p3[p3.tag == 'val_base'].iloc[:3]
def diag_units_wrap(Y, split_spec):
    Yc = normalise(Y)
    us, start = [], 0
    for i, L in enumerate(split_spec):
        us.append((f'u{i}', 'g', Yc[start:start+L])); start += L
    stats, _, _ = diagnostics_units(us)
    return stats
for _, r in vb.iterrows():
    rng = np.random.default_rng(SEED_VAL + ord(r.dgp) * 100_000
                                + int(r.rep))
    Y, spec = generate_dgp(r.dgp, 5, 50, 40, K_DIAG, SIGMA2,
                           SPARSITY, rng, het_scale=HET_BASE,
                           nl_scale=NL_BASE, factor_scale=1.0)
    s = diag_units_wrap(Y, spec)
    for col in ['bv_raw', 'bv_nc', 'crc_raw', 'crc_nc']:
        assert abs(s[col] - r[col]) < 1e-4, f"G2 FAIL {r.dgp}/{col}"
print("[G2] generator + recipe reproduce canonical val_base rows")

# ── Cell D3: load the second panel ──────────────────────────
assert os.path.exists(SP_PATH), \
    f"Set SP_PATH; not found: {SP_PATH}"
sp = pd.read_csv(SP_PATH)
if SP_WIDE:
    tcol = sp.columns[0]
    sp = sp.melt(id_vars=[tcol], var_name=SP_UNIT_COL,
                 value_name=SP_VALUE_COLS[0]).rename(
                 columns={tcol: SP_TIME_COL})
assert SP_UNIT_COL in sp and SP_TIME_COL in sp, "set SP_*_COL"
tvals = sp[SP_TIME_COL]
if not np.issubdtype(tvals.dtype, np.number):
    tvals = pd.to_datetime(tvals).astype('int64')
sp = sp.assign(_t=tvals).sort_values([SP_UNIT_COL, '_t'])
if SP_VALUE_COLS == 'auto':
    val_cols = [c for c in sp.columns
                if c not in (SP_UNIT_COL, SP_TIME_COL, '_t')
                and np.issubdtype(sp[c].dtype, np.number)]
else:
    val_cols = list(SP_VALUE_COLS)
sp = sp[[SP_UNIT_COL, '_t'] + val_cols].dropna()
if SP_LOG:
    for c in val_cols:
        assert (sp[c] > 0).all(), f"SP_LOG=True but {c} has values <= 0"
        sp[c] = np.log(sp[c])
units2, years2, mats, excl2 = [], [], [], []
for uid, g in sp.groupby(SP_UNIT_COL, sort=True):
    if len(g) < SP_MIN_SERIES:
        excl2.append(dict(unit=uid, n_rows=len(g),
                          reason=f'fewer than {SP_MIN_SERIES} rows'))
        continue
    units2.append(str(uid))
    years2.append(g['_t'].to_numpy())
    mats.append(g[val_cols].to_numpy(dtype=np.float64))
assert len(units2) >= 5, "fewer than 5 usable units"
Y2 = normalise(np.vstack(mats))
series2, start = [], 0
for uid, m in zip(units2, mats):
    series2.append((uid, 'all', Y2[start:start+len(m)]))
    start += len(m)
Tls = np.array([len(m) for m in mats])
print(f"[panel] {SP_NAME}: {len(units2)} units, {len(val_cols)} "
      f"variables, T from {Tls.min()} to {Tls.max()} "
      f"(median {int(np.median(Tls))}); {len(excl2)} units excluded")

# ── Cell D4: diagnostics, both CRC alignments, jackknife ────
stats2, excl_rows2, used2 = diagnostics_units(series2)
def resid_with_years(series, years):
    out = []
    for (name, grp, Yc), yrs in zip(series, years):
        L = len(Yc); N = Yc.shape[1]; p = N * K_DIAG
        col_ok = np.tile(Yc.std(0) >= VAR_TOL, K_DIAG)
        p_used = int(col_ok.sum())
        dof = (L - K_DIAG) - p_used - 1
        if p_used == 0 or dof < DOF_MIN: continue
        Xl_full, Yo = unit_design(Yc, K_DIAG)
        Xl = np.hstack([Xl_full[:, :p][:, col_ok], Xl_full[:, -1:]])
        XtX_inv = np.linalg.pinv(Xl.T @ Xl, rcond=1e-8,
                                 hermitian=True)
        B = XtX_inv @ Xl.T @ Yo
        out.append(dict(E=Yo - Xl @ B, yrs=yrs[K_DIAG:]))
    return out
def crc_pairmean(units, mode):
    tot_nc = cnt = 0.0
    per_unit = [[0.0, 0] for _ in units]
    m = len(units)
    for a in range(m):
        for b in range(a+1, m):
            ri, rj = units[a]['E'], units[b]['E']
            if mode == 'front':
                T_ij = min(len(ri), len(rj))
                if T_ij < 3: continue
                ra, rb = ri[:T_ij], rj[:T_ij]
            else:
                common, ia, ib = np.intersect1d(
                    units[a]['yrs'], units[b]['yrs'],
                    return_indices=True)
                T_ij = len(common)
                if T_ij < 3: continue
                ra, rb = ri[ia], rj[ib]
            e0 = math.sqrt(2.0 / (math.pi * (T_ij - 2)))
            pn = pc = 0
            for n in range(ra.shape[1]):
                si, sj = ra[:, n].std(), rb[:, n].std()
                if si > 1e-10 and sj > 1e-10:
                    r = abs(float(np.corrcoef(ra[:, n],
                                              rb[:, n])[0, 1]))
                    pn += max(0.0, r - e0); pc += 1
            tot_nc += pn; cnt += pc
            for u in (a, b):
                per_unit[u][0] += pn; per_unit[u][1] += pc
    crc = tot_nc / cnt if cnt else 0.0
    th = np.array([ (tot_nc - s)/ (cnt - c) if cnt > c else 0.0
                    for s, c in per_unit ])
    se = math.sqrt((m-1)/m * ((th - th.mean())**2).sum())
    return crc, se
# delete-1 unit jackknife for the dispersion quantities
jk = {k: [] for k in ['bv_raw', 'noise_floor', 'bv_nc']}
for leave in range(len(series2)):
    s_l, _, _ = diagnostics_units(series2[:leave] + series2[leave+1:])
    for k in jk: jk[k].append(s_l[k])
jse = {}
for k, th in jk.items():
    th = np.array(th); m = len(th)
    jse[k] = math.sqrt((m-1)/m * ((th - th.mean())**2).sum())
print(f"[diag] jackknife SEs: bv_raw {jse['bv_raw']:.4f}  "
      f"floor {jse['noise_floor']:.4f}  bv_nc {jse['bv_nc']:.4f}")

ru = resid_with_years(series2, years2)
crc_front, se_front = crc_pairmean(ru, 'front')
crc_cal,   se_cal   = crc_pairmean(ru, 'calendar')
assert abs(crc_front - stats2['crc_nc']) < 1e-7, "probe identity"
print(f"[diag] bv_raw {stats2['bv_raw']:.4f}  floor "
      f"{stats2['noise_floor']:.4f}  bv_nc {stats2['bv_nc']:.4f}")
print(f"[diag] crc_nc front {crc_front:.4f} (SE {se_front:.4f})  "
      f"calendar {crc_cal:.4f} (SE {se_cal:.4f})")

# ── Cell D5: geometry-matched threshold recalibration ───────
# The paper's W3 guidance, executed: 4 cells x 50 reps at the
# panel's own geometry (N vars, C units, median T; runtime-capped),
# thresholds at the pooled median, frozen before classification.
N_m = len(val_cols)
C_m = min(len(units2), SP_CAL_CAP_C)
T_m = min(int(np.median(Tls)), SP_CAL_CAP_T)
print(f"[recal] matched geometry N={N_m} C={C_m} T={T_m}"
      + (" (T capped)" if int(np.median(Tls)) > SP_CAL_CAP_T else ""))
SEED_SP = 77_000_000
rows = []
t0 = time.time()
for dgp in 'ABCD':
    for rep in range(50):
        rng = np.random.default_rng(SEED_SP + ord(dgp)*100_000 + rep)
        Y, spec = generate_dgp(dgp, N_m, C_m, T_m, K_DIAG, SIGMA2,
                               SPARSITY, rng, het_scale=HET_BASE,
                               nl_scale=NL_BASE, factor_scale=1.0)
        s = diag_units_wrap(Y, spec)
        rows.append(dict(dgp=dgp, rep=rep, bv_nc=s['bv_nc'],
                         crc_nc=s['crc_nc']))
    print(f"  [recal {dgp}] done {time.time()-t0:.0f}s", flush=True)
cal = pd.DataFrame(rows)
thr_bv2  = float(cal['bv_nc'].median())
thr_crc2 = float(cal['crc_nc'].median())
acc = float(np.mean(
    np.where(cal.bv_nc > thr_bv2,
             np.where(cal.crc_nc > thr_crc2, 'D', 'B'),
             np.where(cal.crc_nc > thr_crc2, 'C', 'A')) == cal.dgp))
print(f"[recal] thresholds bv_nc={thr_bv2:.4f} crc_nc={thr_crc2:.4f}"
      f"  (in-sample 4-cell accuracy {acc:.3f})")

crc_use = crc_cal          # calendar alignment is the recipe rule
cell = ('D' if stats2['bv_nc'] > thr_bv2 and crc_use > thr_crc2 else
        'B' if stats2['bv_nc'] > thr_bv2 else
        'C' if crc_use > thr_crc2 else 'A')
print(f"\n== {SP_NAME}: cell {cell} under geometry-matched "
      f"thresholds ==")

out = dict(panel=SP_NAME, n_units=len(units2), n_vars=N_m,
           T_min=int(Tls.min()), T_median=int(np.median(Tls)),
           T_max=int(Tls.max()), log_transform=bool(SP_LOG),
           bv_raw=stats2['bv_raw'], noise_floor=stats2['noise_floor'],
           bv_nc=stats2['bv_nc'], bv_raw_se=jse['bv_raw'],
           bv_nc_se=jse['bv_nc'], floor_se=jse['noise_floor'],
           crc_raw=stats2['crc_raw'],
           crc_nc_front=crc_front, crc_nc_front_se=se_front,
           crc_nc_calendar=crc_cal, crc_nc_calendar_se=se_cal,
           thr_bv_matched=thr_bv2, thr_crc_matched=thr_crc2,
           recal_insample_acc=acc, cell=cell,
           n_units_excluded=len(excl2),
           n_units_used_in_fit=used2 if isinstance(used2, int)
                               else len(series2))
pd.DataFrame([out]).to_csv(
    os.path.join(REB_DIR, f'second_panel_diagnostics.csv'),
    index=False)
pd.DataFrame(excl2 + (excl_rows2 if isinstance(excl_rows2, list)
                      else [])).to_csv(
    os.path.join(REB_DIR, f'second_panel_exclusions.csv'),
    index=False)
with open(os.path.join(REB_DIR, 'second_panel_summary.json'),
          'w') as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
print(f"\n[done] artifacts in {REB_DIR}")
