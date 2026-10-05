# ============================================================
# REBUTTAL C — CALENDAR-ALIGNED CRC AND ONE ADDED CONTRAST
# Canonical V-Dem recipe spliced VERBATIM from vdem_rediag.py.
# (1) Computes the V-Dem dependence index under BOTH pair
#     alignments: front-aligned (the recipe as published; gated
#     against the canonical group values) and calendar-aligned
#     (pairs matched on actual years). The unbalanced-condition
#     experiment showed front alignment can hide a common factor
#     when units share a calendar end; V-Dem is such a panel, so
#     this is the direct check on the paper's Section 6.1
#     conclusion. Reported whichever way it comes out.
# (2) Adds the stratified-bootstrap contrast the W2 argument
#     rests on: noise floor, SSA minus non-OECD.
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
Yn = normalise(Y_train)
unit_series_all = []
start = 0
for L, name, grp in zip(split_spec, unit_names, unit_groups):
    unit_series_all.append((name, grp, Yn[start:start+L]))
    start += L

REB_DIR = os.path.join(BASE, 'rebuttal')
os.makedirs(REB_DIR, exist_ok=True)
GROUPS = ['OECD', 'Non-OECD non-SSA', 'SSA']
SMOKE = os.environ.get('ALIGN_SMOKE') == '1'

# ── Cell C1: per-unit years, same prep loop, asserted ──────
years_all = []
for cid in countries:
    g = df_use[df_use[COUNTRY_COL] == cid].sort_values(YEAR_COL)
    n = len(g)
    yrs = g[YEAR_COL].to_numpy()
    years_all.append(yrs[:n - VAL_YEARS] if n >= MIN_SERIES + VAL_YEARS
                     else yrs)
for (nm, gp, Yc), yrs in zip(unit_series_all, years_all):
    assert len(Yc) == len(yrs), f"year alignment mismatch {nm}"

# ── Cell C2: residuals exactly as diagnostics_units fits ───
def unit_residuals(subset_with_years):
    out = []
    for (name, grp, Yc), yrs in subset_with_years:
        L = len(Yc)
        N = Yc.shape[1]; p = N * K_DIAG
        col_ok = np.tile(Yc.std(0) >= VAR_TOL, K_DIAG)
        p_used = int(col_ok.sum())
        dof = (L - K_DIAG) - p_used - 1
        if p_used == 0 or dof < DOF_MIN: continue
        Xl_full, Yo = unit_design(Yc, K_DIAG)
        Xl = np.hstack([Xl_full[:, :p][:, col_ok], Xl_full[:, -1:]])
        XtX_inv = np.linalg.pinv(Xl.T @ Xl, rcond=1e-8,
                                 hermitian=True)
        B = XtX_inv @ Xl.T @ Yo
        out.append(dict(name=name, grp=grp, E=Yo - Xl @ B,
                        yrs=yrs[K_DIAG:]))
    return out

def crc_pairmean(units, mode):
    """mode 'front': ri[:T_ij] vs rj[:T_ij] (canonical).
       mode 'calendar': rows matched on actual years."""
    tot_r = tot_nc = cnt = 0
    per_unit_sums = [ [0.0, 0.0, 0] for _ in units ]  # for jackknife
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
            pr = pn = pc = 0
            for n in range(ra.shape[1]):
                si, sj = ra[:, n].std(), rb[:, n].std()
                if si > 1e-10 and sj > 1e-10:
                    r = abs(float(np.corrcoef(ra[:, n],
                                              rb[:, n])[0, 1]))
                    pr += r; pn += max(0.0, r - e0); pc += 1
            tot_r += pr; tot_nc += pn; cnt += pc
            for u, s in ((a, (pr, pn, pc)), (b, (pr, pn, pc))):
                per_unit_sums[u][0] += s[0]
                per_unit_sums[u][1] += s[1]
                per_unit_sums[u][2] += s[2]
    crc_raw = tot_r / cnt if cnt else 0.0
    crc_nc = tot_nc / cnt if cnt else 0.0
    # delete-1 jackknife on crc_nc: removing unit u removes its pairs
    n_jack = []
    for u in range(m):
        c_u = cnt - per_unit_sums[u][2]
        n_jack.append((tot_nc - per_unit_sums[u][1]) / c_u
                      if c_u else 0.0)
    th = np.array(n_jack)
    se = math.sqrt((m - 1) / m * ((th - th.mean())**2).sum())
    return crc_raw, crc_nc, se

canon_path = os.path.join(BASE, 'vdem_diagnostics',
                          'vdem_diag_groups.csv')
canon = pd.read_csv(canon_path).set_index('group')
targets = ([] if SMOKE else [('Full panel', None)]) + \
          [(g, g) for g in GROUPS]
rows = []
t0 = time.time()
for label, gsel in targets:
    sel = [ (u, y) for u, y in zip(unit_series_all, years_all)
            if gsel is None or u[1] == gsel ]
    units = unit_residuals(sel)
    fr_raw, fr_nc, fr_se = crc_pairmean(units, 'front')
    # Tolerance note: this probe recomputes the CRC through an
    # independent summation order (per-pair incremental sums), not
    # through diagnostics_units itself, so agreement across numpy/
    # BLAS builds is to float accumulation error (~1e-9..1e-8), not
    # bit-exact. 1e-7 is still 4+ orders below the jackknife SEs.
    for col, val in (('crc_raw', fr_raw), ('crc_nc', fr_nc)):
        dev = abs(val - canon.loc[label, col])
        assert dev < 1e-7, f"FRONT-ALIGN GATE FAIL {label}/{col} {dev}"
    ca_raw, ca_nc, ca_se = crc_pairmean(units, 'calendar')
    rows.append(dict(group=label, crc_nc_front=fr_nc,
                     jack_se_front=fr_se, crc_nc_calendar=ca_nc,
                     jack_se_calendar=ca_se, crc_raw_front=fr_raw,
                     crc_raw_calendar=ca_raw,
                     above_thr_calendar=bool(ca_nc > 0.0796)))
    print(f"[{label}] front {fr_nc:.4f}  calendar {ca_nc:.4f} "
          f"(SE {ca_se:.4f})  {time.time()-t0:.0f}s", flush=True)
al_df = pd.DataFrame(rows)
al_df.to_csv(os.path.join(REB_DIR, 'vdem_crc_alignment.csv'),
             index=False)
print("\n== V-Dem CRC under both alignments ==")
print(al_df.round(4).to_string(index=False))
print("[gate] front-aligned values matched canonical for all groups")

# ── Cell C3: added contrast — floor, SSA minus non-OECD ────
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


cache = fit_cache(unit_series_all)
gidx = {g: np.where(cache['grps'] == g)[0] for g in GROUPS}
pt = canon.loc['SSA','noise_floor'] - canon.loc['Non-OECD non-SSA',
                                                'noise_floor']
rng = np.random.default_rng(20261003)
vals = []
for b in range(5000):
    di = {g: gidx[g][rng.integers(0, len(gidx[g]), len(gidx[g]))]
          for g in GROUPS}
    f = {g: bv_from_rows(cache['B'][di[g]], cache['S'][di[g]])[1]
         for g in ('SSA', 'Non-OECD non-SSA')}
    vals.append(f['SSA'] - f['Non-OECD non-SSA'])
lo, hi = np.percentile(vals, [2.5, 97.5])
res = dict(contrast='noise_floor SSA minus non-OECD',
           point=float(pt), bootstrap_mean=float(np.mean(vals)),
           ci_lo=float(lo), ci_hi=float(hi),
           excludes_zero=bool(lo > 0 or hi < 0))
print("\n== Added contrast ==")
print(res)
with open(os.path.join(REB_DIR, 'alignment_summary.json'),
          'w') as f:
    json.dump(dict(crc_alignment=al_df.to_dict(orient='records'),
                   floor_contrast=res), f, indent=2)
print(f"\n[done] artifacts in {REB_DIR}")
