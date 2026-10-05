# ============================================================
# REBUTTAL A — UNCERTAINTY QUANTIFICATION (KDD D&B #291)
# Canonical V-Dem recipe spliced VERBATIM from vdem_rediag.py;
# rebuttal cells appended after the recipe. Answers:
#   Z9Lk W1: CIs for corrected V-Dem estimates — stratified country
#            bootstrap within regions (BV, noise floor) and
#            delete-1 country jackknife (CRC, a pairwise-mean
#            statistic for which duplicate pseudo-countries have no
#            meaningful self-correlation)
#   Z9Lk W2: uncertainty for the Task-2 SNR-vs-CV comparison
#   ksba:    HAC-variance sensitivity of the V-Dem decomposition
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


# ── Cell 5 (verbatim): build normalised unit series ────────
Yn = normalise(Y_train)          # ONE global scale for all groups
unit_series_all = []
start = 0
for L, name, grp in zip(split_spec, unit_names, unit_groups):
    unit_series_all.append((name, grp, Yn[start:start+L]))
    start += L

REB_DIR = os.path.join(BASE, 'rebuttal')
os.makedirs(REB_DIR, exist_ok=True)
GROUPS = ['OECD', 'Non-OECD non-SSA', 'SSA']
targets = [('Full panel', unit_series_all)] + [
    (g, [u for u in unit_series_all if u[1] == g]) for g in GROUPS]

# ── Cell R1: GATE — canonical point values reproduce ───────
canon_path = os.path.join(BASE, 'vdem_diagnostics',
                          'vdem_diag_groups.csv')
assert os.path.exists(canon_path), f"Missing canonical {canon_path}"
canon = pd.read_csv(canon_path).set_index('group')
point = {}
for label, subset in targets:
    stats, _, _ = diagnostics_units(subset)
    point[label] = stats
    for col in ['bv_raw', 'noise_floor', 'bv_nc', 'crc_raw', 'crc_nc']:
        dev = abs(stats[col] - canon.loc[label, col])
        assert dev < 1e-9, f"GATE FAIL {label}/{col}: dev={dev}"
print("[gate] canonical group values reproduced exactly "
      f"({len(targets)} groups x 5 statistics)")

# ── Cell R2: cache per-unit statistics once (Full panel) ───
# One cache over ALL units; groups are index lists into it. Each
# bootstrap draw resamples WITHIN the three mutually exclusive
# regions and the Full-panel draw is the concatenation of the same
# three regional resamples, so all four results per draw belong to
# one pseudo-panel.
def fit_cache(subset):
    N = subset[0][2].shape[1]; p = N * K_DIAG
    rowsB, rowsS, resid, names, grps = [], [], [], [], []
    for name, grp, Yc in subset:
        L = len(Yc)
        col_ok = np.tile(Yc.std(0) >= VAR_TOL, K_DIAG)
        p_used = int(col_ok.sum())
        dof = (L - K_DIAG) - p_used - 1
        if p_used == 0 or dof < DOF_MIN: continue
        Xl_full, Yo = unit_design(Yc, K_DIAG)
        Xl = np.hstack([Xl_full[:, :p][:, col_ok], Xl_full[:, -1:]])
        XtX_inv = np.linalg.pinv(Xl.T @ Xl, rcond=1e-8,
                                 hermitian=True)
        B = XtX_inv @ Xl.T @ Yo
        E = Yo - Xl @ B
        sig2 = (E**2).sum(0) / dof
        se2_red = np.outer(np.diag(XtX_inv)[:p_used], sig2)
        bf = np.full((p, N), np.nan); sf = np.full((p, N), np.nan)
        bf[col_ok] = B[:p_used]; sf[col_ok] = se2_red
        info_ok = sf <= SE2_MAX
        bf[~info_ok] = np.nan; sf[~info_ok] = np.nan
        rowsB.append(bf.flatten()); rowsS.append(sf.flatten())
        resid.append(E); names.append(name); grps.append(grp)
    nU = len(rowsB)
    Bmat, S2mat = np.array(rowsB), np.array(rowsS)
    N = subset[0][2].shape[1]
    Rabs = np.full((nU, nU, N), np.nan)
    E0   = np.zeros((nU, nU))
    for a_ in range(nU):
        for b_ in range(a_+1, nU):
            ri, rj = resid[a_], resid[b_]
            T_ij = min(len(ri), len(rj))
            if T_ij < 3: continue
            E0[a_, b_] = E0[b_, a_] = math.sqrt(
                2.0/(math.pi*(T_ij-2)))
            for n in range(N):
                si = ri[:T_ij, n].std(); sj = rj[:T_ij, n].std()
                if si > 1e-10 and sj > 1e-10:
                    r = abs(float(np.corrcoef(ri[:T_ij, n],
                                              rj[:T_ij, n])[0, 1]))
                    Rabs[a_, b_, n] = Rabs[b_, a_, n] = r
    return dict(B=Bmat, S=S2mat, R=Rabs, E0=E0, n=nU,
                names=names, grps=np.array(grps))

def bv_from_rows(B, S):
    n_per = (~np.isnan(B)).sum(axis=0)
    ok = n_per >= MIN_UNITS_ENTRY
    var_obs  = np.nanvar(B[:, ok], axis=0, ddof=1)
    mean_se2 = np.nanmean(S[:, ok], axis=0)
    tau2 = np.maximum(0.0, var_obs - mean_se2)
    return (float(np.sqrt(var_obs).mean()),
            float(np.sqrt(mean_se2).mean()),
            float(np.sqrt(tau2).mean()))

def crc_from_idx(cache, idx):
    """CRC over DISTINCT unit indices (point values and jackknife)."""
    tot_r = tot_nc = cnt = 0
    m = len(idx)
    for a_ in range(m):
        for b_ in range(a_+1, m):
            rv = cache['R'][idx[a_], idx[b_]]
            e0 = cache['E0'][idx[a_], idx[b_]]
            good = ~np.isnan(rv)
            tot_r += float(rv[good].sum())
            tot_nc += float(np.maximum(0.0, rv[good] - e0).sum())
            cnt += int(good.sum())
    return (tot_r/cnt if cnt else 0.0, tot_nc/cnt if cnt else 0.0)

cache = fit_cache(unit_series_all)
gidx = {g: np.where(cache['grps'] == g)[0] for g in GROUPS}
all_idx = np.arange(cache['n'])
subsets = {'Full panel': all_idx, **gidx}

# identity gates: cache reproduces every canonical value exactly
for label, idx in subsets.items():
    br, fl, nc = bv_from_rows(cache['B'][idx], cache['S'][idx])
    cr, cn = crc_from_idx(cache, list(idx))
    for col, val in [('bv_raw', br), ('noise_floor', fl),
                     ('bv_nc', nc), ('crc_raw', cr), ('crc_nc', cn)]:
        assert abs(val - point[label][col]) < 1e-9, \
            f"CACHE IDENTITY FAIL {label}/{col}"
print("[gate] cached aggregation reproduces canonical values "
      "identically (all groups, all five statistics)")

# ── Cell R3a: E1 — stratified country bootstrap (BV, floor) ─
B_DRAWS = 5000
rng = np.random.default_rng(20261001)
keys = ['bv_raw', 'noise_floor', 'bv_nc']
draws = {label: {k: [] for k in keys} for label in subsets}
contrasts = {'bv_nc_SSA_minus_nonOECD': [],
             'bv_raw_SSA_minus_nonOECD': [],
             'floor_SSA_minus_OECD': []}
t0 = time.time()
for b_ in range(B_DRAWS):
    draw_idx = {g: gidx[g][rng.integers(0, len(gidx[g]),
                                        len(gidx[g]))]
                for g in GROUPS}
    full_idx = np.concatenate([draw_idx[g] for g in GROUPS])
    got = {}
    for label in subsets:
        idx = full_idx if label == 'Full panel' else draw_idx[label]
        br, fl, nc = bv_from_rows(cache['B'][idx], cache['S'][idx])
        got[label] = dict(bv_raw=br, noise_floor=fl, bv_nc=nc)
        for k in keys: draws[label][k].append(got[label][k])
    contrasts['bv_nc_SSA_minus_nonOECD'].append(
        got['SSA']['bv_nc'] - got['Non-OECD non-SSA']['bv_nc'])
    contrasts['bv_raw_SSA_minus_nonOECD'].append(
        got['SSA']['bv_raw'] - got['Non-OECD non-SSA']['bv_raw'])
    contrasts['floor_SSA_minus_OECD'].append(
        got['SSA']['noise_floor'] - got['OECD']['noise_floor'])
print(f"[E1] stratified bootstrap: {B_DRAWS} draws "
      f"({time.time()-t0:.0f}s)")

# ── Cell R3b: E1 — delete-1 country jackknife (CRC) ────────
jack_rows = []
for label, idx in subsets.items():
    idx = list(idx)
    n = len(idx)
    th_r, th_n = [], []
    for leave in range(n):
        sub = idx[:leave] + idx[leave+1:]
        cr, cn = crc_from_idx(cache, sub)
        th_r.append(cr); th_n.append(cn)
    for stat, th, pt in [('crc_raw', th_r, point[label]['crc_raw']),
                         ('crc_nc', th_n, point[label]['crc_nc'])]:
        th = np.array(th)
        se = math.sqrt((n-1)/n * ((th - th.mean())**2).sum())
        jack_rows.append(dict(group=label, stat=stat, point=pt,
                              jack_se=se, ci_lo=pt-1.96*se,
                              ci_hi=pt+1.96*se,
                              method='jackknife'))
print(f"[E1] CRC jackknife done")

ci_rows = []
for label in subsets:
    for k in keys:
        v = draws[label][k]
        lo, hi = np.percentile(v, [2.5, 97.5])
        ci_rows.append(dict(group=label, stat=k,
                            point=point[label][k],
                            jack_se=float('nan'),
                            ci_lo=float(lo), ci_hi=float(hi),
                            method='strat. bootstrap'))
ci_df = pd.DataFrame(ci_rows + jack_rows)
ci_df.to_csv(os.path.join(REB_DIR, 'vdem_group_cis.csv'),
             index=False)
print("\n== E1: V-Dem group uncertainty ==")
print(ci_df.round(4).to_string(index=False))

con_out = {}
obs = {'bv_nc_SSA_minus_nonOECD':
           point['SSA']['bv_nc'] - point['Non-OECD non-SSA']['bv_nc'],
       'bv_raw_SSA_minus_nonOECD':
           point['SSA']['bv_raw'] - point['Non-OECD non-SSA']['bv_raw'],
       'floor_SSA_minus_OECD':
           point['SSA']['noise_floor'] - point['OECD']['noise_floor']}
for k, v in contrasts.items():
    lo, hi = np.percentile(v, [2.5, 97.5])
    con_out[k] = dict(point=float(obs[k]),
                      bootstrap_mean=float(np.mean(v)),
                      ci_lo=float(lo), ci_hi=float(hi),
                      excludes_zero=bool(lo > 0 or hi < 0))
print("\n== E1: pre-specified contrasts "
      "(observed point; stratified-bootstrap CI) ==")
for k, v in con_out.items(): print(f"  {k}: {v}")

# ── Cell R4: E5 — HAC (Newey-West, lag 2) sensitivity ──────
# The SE2_MAX mask and entry set are defined by the OLS se2 and held
# FIXED; HAC replaces only the noise-floor plug-in. This isolates the
# plug-in effect: bv_raw is identical to the canonical values by
# construction, and any change appears only in floor and bv_nc.
NW_LAG = 2
def decomp_fixed_mask(subset):
    N = subset[0][2].shape[1]; p = N * K_DIAG
    rB, rSo, rSh = [], [], []
    for name, grp, Yc in subset:
        L = len(Yc)
        col_ok = np.tile(Yc.std(0) >= VAR_TOL, K_DIAG)
        p_used = int(col_ok.sum()); dof = (L - K_DIAG) - p_used - 1
        if p_used == 0 or dof < DOF_MIN: continue
        Xl_full, Yo = unit_design(Yc, K_DIAG)
        Xl = np.hstack([Xl_full[:, :p][:, col_ok], Xl_full[:, -1:]])
        XtX_inv = np.linalg.pinv(Xl.T @ Xl, rcond=1e-8,
                                 hermitian=True)
        B = XtX_inv @ Xl.T @ Yo; E = Yo - Xl @ B
        sig2 = (E**2).sum(0) / dof
        se2_ols = np.outer(np.diag(XtX_inv)[:p_used], sig2)
        se2_hac = np.zeros_like(se2_ols)
        for eq in range(E.shape[1]):
            u = E[:, eq:eq+1] * Xl
            Om = u.T @ u
            for l in range(1, NW_LAG+1):
                w = 1.0 - l/(NW_LAG+1)
                G = u[l:].T @ u[:-l]; Om += w*(G+G.T)
            V = XtX_inv @ Om @ XtX_inv
            se2_hac[:, eq] = np.maximum(np.diag(V)[:p_used], 0.0)
        bf = np.full((p, N), np.nan)
        so = np.full((p, N), np.nan); sh = np.full((p, N), np.nan)
        bf[col_ok] = B[:p_used]
        so[col_ok] = se2_ols; sh[col_ok] = se2_hac
        mask = so <= SE2_MAX               # OLS-defined, held fixed
        bf[~mask] = np.nan; so[~mask] = np.nan; sh[~mask] = np.nan
        rB.append(bf.flatten()); rSo.append(so.flatten())
        rSh.append(sh.flatten())
    B_ = np.array(rB); So = np.array(rSo); Sh = np.array(rSh)
    ok = (~np.isnan(B_)).sum(0) >= MIN_UNITS_ENTRY
    var_obs = np.nanvar(B_[:, ok], axis=0, ddof=1)
    fo = np.nanmean(So[:, ok], axis=0)
    fh = np.nanmean(Sh[:, ok], axis=0)
    return dict(bv_raw=float(np.sqrt(var_obs).mean()),
                floor_ols=float(np.sqrt(fo).mean()),
                floor_hac=float(np.sqrt(fh).mean()),
                nc_ols=float(np.sqrt(np.maximum(0, var_obs-fo)).mean()),
                nc_hac=float(np.sqrt(np.maximum(0, var_obs-fh)).mean()))
hac_rows = []
for label, subset in targets:
    h = decomp_fixed_mask(subset); h['group'] = label
    assert abs(h['bv_raw'] - point[label]['bv_raw']) < 1e-9, \
        "fixed-mask invariant violated"
    assert abs(h['floor_ols'] - point[label]['noise_floor']) < 1e-9
    hac_rows.append(h)
hac_df = pd.DataFrame(hac_rows)[
    ['group', 'bv_raw', 'floor_ols', 'floor_hac', 'nc_ols', 'nc_hac']]
hac_df.to_csv(os.path.join(REB_DIR, 'vdem_hac_groups.csv'),
              index=False)
print("\n== E5: HAC (NW lag 2) floor swap, OLS mask fixed ==")
print(hac_df.round(4).to_string(index=False))

# ── Cell R5: E2 — Task-2 paired bootstrap ──────────────────
tm = pd.read_csv(os.path.join(BASE, 'tcbv_calibration',
                              'tcbv_merged.csv'))
t2 = pd.read_csv(os.path.join(BASE, 'baselines',
                              'task2_baselines.csv'))
tm['snr'] = tm['bv_nc'] / tm['noise_floor']
j = tm.merge(t2, on=['T_c', 'pert_scale', 'rep'],
             suffixes=('', '_b'), validate='1:1')
assert len(j) == len(t2), "join mismatch tcbv/baselines"
# Rows are independent panels: the sweep seeds every
# (T_c, pert_scale, rep) triple separately
# (cond_seed = SEED + T_c*1e4 + pert*1e3*1e2 + rep), so 'rep' does
# NOT index a shared realization across design cells and the row
# bootstrap is the correct resampling unit.
assert not j.duplicated(['T_c', 'pert_scale', 'rep']).any()
y = j['win_b'].to_numpy() if 'win_b' in j else j['win'].to_numpy()
def auc_mw(x, y):
    r = pd.Series(x).rank().to_numpy()
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y==1].sum() - n1*(n1+1)/2) / (n1*n0))
assert set(np.unique(y)).issubset({0, 1})
assert 0 < y.sum() < len(y)
a_snr = auc_mw(j['snr'].to_numpy(), y)
a_cv  = auc_mw(j['cv_margin'].to_numpy(), y)
rng2 = np.random.default_rng(20261002)
d_snr, d_cv, d_d = [], [], []
for b in range(10000):
    ii = rng2.integers(0, len(j), len(j))
    yb = y[ii]
    if yb.sum() == 0 or yb.sum() == len(yb): continue
    s = auc_mw(j['snr'].to_numpy()[ii], yb)
    c = auc_mw(j['cv_margin'].to_numpy()[ii], yb)
    d_snr.append(s); d_cv.append(c); d_d.append(s - c)
t2_out = dict(
    auc_snr=round(a_snr, 3),
    auc_snr_ci=[round(float(np.percentile(d_snr, q)), 3)
                for q in (2.5, 97.5)],
    auc_cv=round(a_cv, 3),
    auc_cv_ci=[round(float(np.percentile(d_cv, q)), 3)
               for q in (2.5, 97.5)],
    delta_auc=round(a_snr - a_cv, 3),
    delta_auc_ci=[round(float(np.percentile(d_d, q)), 3)
                  for q in (2.5, 97.5)],
    n_replications=int(len(j)), n_boot=len(d_snr))
print("\n== E2: Task-2 uncertainty (paired bootstrap, 10k) ==")
for k, v in t2_out.items(): print(f"  {k}: {v}")

with open(os.path.join(REB_DIR, 'uncertainty_summary.json'),
          'w') as f:
    json.dump(dict(vdem_contrasts=con_out, task2=t2_out,
                   hac=hac_df.to_dict(orient='records')), f,
              indent=2)
print(f"\n[done] rebuttal artifacts in {REB_DIR}")
