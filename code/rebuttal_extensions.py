# ============================================================
# REBUTTAL B — EXTENSIONS (KDD D&B #291)
# ============================================================
# Three experiments, each answering an explicit reviewer request;
# all cores spliced VERBATIM from canonical scripts and gated.
#
# E3 (Z9Lk W2, family tie): a SECOND Task-2 target in the LINEAR
#   family. Per frozen-sweep panel, hold out the last 10% of each
#   unit's rows (the frozen study's external-holdout convention);
#   fit a pooled ridge linear VAR and per-unit empirical-Bayes-
#   shrunk linear coefficients on the first 90%; label = 1 if the
#   shrunk model beats the pooled on held-out MSE. Test whether the
#   SAME pre-fit statistics that predict the neural outcome predict
#   the linear outcome. Gate: draw-exact sweep regeneration.
#
# E4 (imdm W1): Pesaran-Yamagata (2008) slope-homogeneity test as a
#   Task-1 leaderboard entry, run per equation on each grid panel.
#   Two decision rules, both pre-specified: (a) native test,
#   Bonferroni 5% across equations; (b) protocol entry, pooled-
#   calibration-median threshold on the mean adjusted statistic.
#   NOTE (disclosed): PY's stated scope excludes autoregressive
#   models; its behavior here is the off-label use practitioners
#   face. Gate: grid regeneration matches canonical phase CSVs.
#
# E6 (ksba, scope): one new held-out condition with UNBALANCED
#   per-unit lengths (T_u ~ Uniform{15..80}, shared calendar end),
#   scored with the real-data recipe (diagnostics_units) under the
#   FROZEN thresholds. Gate: diagnostics_units reproduces the
#   canonical balanced val_base statistics (the two recipes must
#   coincide on balanced, degeneracy-free panels).
#
# INPUTS (Drive): recalibration CSVs+thresholds, frozen study7,
#   tcbv_calibration/tcbv_merged.csv, baselines/task2_baselines.csv
# OUTPUTS: /KDD_HNAVAR/rebuttal/{task2_linear_target.csv,
#   task1_py_leaderboard.csv, unbalanced_condition.csv,
#   extensions_summary.json}
# Runtime: CPU only, ~6-12 min (grid regeneration dominates).
# ============================================================

import os, sys, json, math, time
IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE = '/content/drive/MyDrive/KDD_HNAVAR'
else:
    BASE = os.environ.get('RECAL_BASE', './KDD_HNAVAR_local')
P1_PATH = os.path.join(BASE, 'recalibration',
                       'recal_phase1_calibration.csv')
P3_PATH = os.path.join(BASE, 'recalibration',
                       'recal_phase3_heldout.csv')
THR_PATH = os.path.join(BASE, 'recalibration',
                        'recal_thresholds.json')
S7_PATH = os.path.join(BASE, 'frozen', 'study7_v3_results.csv')
TM_PATH = os.path.join(BASE, 'tcbv_calibration', 'tcbv_merged.csv')
T2_PATH = os.path.join(BASE, 'baselines', 'task2_baselines.csv')
REB_DIR = os.path.join(BASE, 'rebuttal')
os.makedirs(REB_DIR, exist_ok=True)
for p in (P1_PATH, P3_PATH, THR_PATH, S7_PATH, TM_PATH, T2_PATH):
    assert os.path.exists(p), f"Missing input: {p}"

import numpy as np, pandas as pd

SEED_CAL, SEED_VAL = 42, 90210
R_CAL = R_VAL = 50
DOF_MIN, K_DIAG = 5, 1
BASE_N, BASE_C, BASE_T = 5, 50, 40
SIGMA2, SPARSITY = 0.25, 0.40
HET_BASE, NL_BASE = 0.25, 0.15
if os.environ.get('BASE_SMOKE') == '1':
    R_CAL = R_VAL = 4
    print("[SMOKE MODE]")

# ── Verbatim cores (external_baselines.py) ─────────────────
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


def reml_tau2(b, s2, lo=0.0, hi=10.0, iters=80):
    """Golden-section max of the REML log-likelihood over tau2."""
    def nll(t2):
        w = 1.0 / (s2 + t2)
        mu = (w * b).sum() / w.sum()
        return -(0.5 * np.log(w).sum() - 0.5 * math.log(w.sum())
                 - 0.5 * (w * (b - mu) ** 2).sum())
    g = (math.sqrt(5) - 1) / 2
    a, d = lo, hi
    c_, b_ = d - g * (d - a), a + g * (d - a)
    fc, fb = nll(c_), nll(b_)
    for _ in range(iters):
        if fc < fb:
            d, b_, fb = b_, c_, fc
            c_ = d - g * (d - a); fc = nll(c_)
        else:
            a, c_, fc = c_, b_, fb
            b_ = a + g * (d - a); fb = nll(b_)
    return max(0.0, (a + d) / 2)


def diagnostics_multi(Y, split_spec, K=K_DIAG, dof_min=DOF_MIN):
    """recal_bv_nc.py diagnostics extended with dlw and reml
    heterogeneity estimators on the same betas/se2s."""
    Yn = normalise(Y)
    N = Yn.shape[1]
    p = N * K
    betas, se2s, resids = [], [], []
    start = 0
    for L in split_spec:
        Yc = Yn[start:start+L]; start += L
        T_eff = L - K
        dof = T_eff - p - 1
        if dof < dof_min:
            continue
        Xl, Yo = unit_design(Yc, K)
        XtX = Xl.T @ Xl
        try:
            XtX_inv = np.linalg.inv(XtX)
        except np.linalg.LinAlgError:
            continue
        B = XtX_inv @ Xl.T @ Yo
        E = Yo - Xl @ B
        sig2 = (E**2).sum(0) / dof
        diagXtX = np.diag(XtX_inv)[:p]
        se2 = np.outer(diagXtX, sig2)
        betas.append(B[:p].flatten())
        se2s.append(se2.flatten())
        resids.append(E)
    n_used = len(betas)
    if n_used < 2:
        return None
    Bmat = np.array(betas); S2mat = np.array(se2s)
    var_obs = Bmat.var(axis=0, ddof=1)
    mean_se2 = S2mat.mean(axis=0)
    tau2_ours = np.maximum(0.0, var_obs - mean_se2)
    # weighted DL and REML per entry
    k = n_used
    tau2_dlw = np.zeros(Bmat.shape[1])
    tau2_rml = np.zeros(Bmat.shape[1])
    for j in range(Bmat.shape[1]):
        b = Bmat[:, j]; s2 = np.maximum(S2mat[:, j], 1e-12)
        w = 1.0 / s2
        mu_w = (w * b).sum() / w.sum()
        Q = (w * (b - mu_w) ** 2).sum()
        S1, S2_ = w.sum(), (w ** 2).sum()
        denom = S1 - S2_ / S1
        tau2_dlw[j] = max(0.0, (Q - (k - 1)) / denom) if denom > 0 else 0.0
        tau2_rml[j] = reml_tau2(b, s2)
    # CRC (vectorised equal-length path; matches recal_bv_nc.py)
    tot_r, tot_nc, cnt = 0.0, 0.0, 0
    T_eq = len(resids[0])
    if T_eq >= 3:
        e0 = math.sqrt(2.0 / (math.pi * (T_eq - 2)))
        iu = np.triu_indices(n_used, k=1)
        for n in range(N):
            M = np.stack([r[:, n] for r in resids])
            ok = M.std(axis=1) > 1e-10
            Rm = np.corrcoef(M)
            pair_ok = ok[iu[0]] & ok[iu[1]]
            r_abs = np.abs(Rm[iu])[pair_ok]
            tot_r += float(r_abs.sum())
            tot_nc += float(np.maximum(0.0, r_abs - e0).sum())
            cnt += int(pair_ok.sum())
    return dict(
        bv_raw=float(np.sqrt(var_obs).mean()),
        bv_nc=float(np.sqrt(tau2_ours).mean()),
        bv_dlw=float(np.sqrt(tau2_dlw).mean()),
        bv_reml=float(np.sqrt(tau2_rml).mean()),
        crc_raw=tot_r / cnt if cnt else 0.0,
        crc_nc=tot_nc / cnt if cnt else 0.0)


CONDS = []
for T in [15, 25, 40, 80]:
    for d in 'ABCD':
        CONDS.append((f'p1_T{T}', d, BASE_N, BASE_C, T, R_CAL,
                      SEED_CAL, HET_BASE, NL_BASE, 1.0))
for d in 'ABCD':
    CONDS.append(('val_base', d, BASE_N, BASE_C, BASE_T, R_VAL,
                  SEED_VAL, HET_BASE, NL_BASE, 1.0))
for T in [15, 25, 80]:
    for d in 'ABCD':
        CONDS.append((f'val_T{T}', d, BASE_N, BASE_C, T, R_VAL,
                      SEED_VAL + 1_000_000, HET_BASE, NL_BASE, 1.0))
for C_ in [25, 100]:
    for d in 'ABCD':
        CONDS.append((f'val_C{C_}', d, BASE_N, C_, BASE_T, R_VAL,
                      SEED_VAL + 2_000_000, HET_BASE, NL_BASE, 1.0))
for d in 'ABCD':
    CONDS.append(('val_N8', d, 8, BASE_C, BASE_T, R_VAL,
                  SEED_VAL + 3_000_000, HET_BASE, NL_BASE, 1.0))
for d in 'ABCD':
    CONDS.append(('val_strongNL', d, BASE_N, BASE_C, BASE_T, R_VAL,
                  SEED_VAL + 4_000_000, HET_BASE, 0.60, 1.0))



S7_N, S7_C, S7_K = 5, 20, 1

def generate_sweep_panel(T_c, pert, rep):
    cond_seed = 42 + T_c * 10000 + int(pert * 1000) * 100 + rep
    rng = np.random.default_rng(cond_seed)
    A_pool = sample_pool_graph(S7_N, S7_K, SPARSITY, rng)
    Y_parts = []
    for c in range(S7_C):
        mask = (A_pool != 0).astype(float)
        A_c = A_pool + rng.normal(0, pert * 0.25, A_pool.shape) * mask
        if np.max(np.abs(np.linalg.eigvals(A_c[:, :, 0]))) > 0.95:
            for shrink in [0.5, 0.25, 0.1, 0.0]:
                A_try = A_pool + shrink * (A_c - A_pool)
                if np.max(np.abs(np.linalg.eigvals(A_try[:, :, 0]))) <= 0.90:
                    A_c = A_try; break
        buf = np.zeros((T_c + S7_K, S7_N))
        buf[:S7_K] = rng.normal(0, 0.1, (S7_K, S7_N))
        eps = rng.normal(0, np.sqrt(SIGMA2), (T_c, S7_N))
        for t in range(S7_K, T_c + S7_K):
            raw = A_c[:, :, 0].T @ buf[t-1, :]
            buf[t] = np.clip(raw + 0.15 * np.tanh(raw) + eps[t - S7_K],
                             -8, 8)
        Y_parts.append(buf[S7_K:])
    return np.vstack(Y_parts).astype(np.float32), [T_c] * S7_C

def bv_ridge_s7(Y, split_spec, K, alpha=0.01):
    N = Y.shape[1]; start = 0; betas = []
    for L in split_spec:
        Yc = Y[start:start+L]; start += L
        if L <= K + 1: continue
        Xl = np.hstack([Yc[K-1-k:L-1-k] for k in range(K)])
        Yo = Yc[K:]
        if len(Xl) < N*K + 1: continue
        XtX = Xl.T @ Xl
        B = np.linalg.solve(XtX + alpha*np.eye(XtX.shape[0]), Xl.T @ Yo)
        betas.append(B.flatten())
    if len(betas) < 2: return float('nan')
    return float(np.array(betas).std(axis=0).mean())



# ── E4a: regenerate grid, gate, compute PY per panel ───────
def py_stat_panel(Y, split_spec, K=K_DIAG):
    """Pesaran-Yamagata adjusted Delta per equation.
    Per unit, per equation: OLS of y_eq on all N lags + intercept;
    weighted-FE pooled slope estimate with weights 1/sigma_i^2;
    S~ = sum_i (b_i - b~)' (Xc_i' Xc_i / sigma_i^2) (b_i - b~),
    Xc = intercept-partialled (centered) lag matrix;
    Delta_adj = sqrt(C) (S~/C - k) / sqrt(V),
    V = 2k (T - k - 2) / T  (k = N regressors, one partialled
    intercept; T = regression rows). One-sided upper test."""
    Yn = normalise(Y)
    N = Yn.shape[1]; k = N
    units = []
    start = 0
    for L in split_spec:
        Yc = Yn[start:start+L]; start += L
        Xl, Yo = unit_design(Yc, K)      # [lags | 1]
        T = len(Xl)
        if T - k - 1 < 3: continue
        Xc = Xl[:, :k] - Xl[:, :k].mean(0)
        XtX = Xl.T @ Xl
        try:
            XtX_inv = np.linalg.inv(XtX)
        except np.linalg.LinAlgError:
            continue
        Bfull = XtX_inv @ Xl.T @ Yo
        E = Yo - Xl @ Bfull
        sig2 = (E**2).sum(0) / (T - k - 1)
        units.append(dict(b=Bfull[:k], sig2=np.maximum(sig2, 1e-12),
                          Q=Xc.T @ Xc, T=T))
    C = len(units)
    if C < 3: return None
    T = units[0]['T']
    deltas, pvals = [], []
    for eq in range(N):
        A = np.zeros((k, k)); rhs = np.zeros(k)
        for u in units:
            w = 1.0 / u['sig2'][eq]
            A += w * u['Q']; rhs += w * (u['Q'] @ u['b'][:, eq])
        btil = np.linalg.solve(A, rhs)
        S = 0.0
        for u in units:
            d = u['b'][:, eq] - btil
            S += float(d @ u['Q'] @ d) / u['sig2'][eq]
        V = 2.0 * k * (T - k - 2) / T
        d_adj = math.sqrt(C) * (S / C - k) / math.sqrt(V)
        deltas.append(d_adj)
        pvals.append(1.0 - 0.5 * (1.0 + math.erf(d_adj / math.sqrt(2))))
    return dict(py_mean=float(np.mean(deltas)),
                py_reject_bonf=int(min(pvals) < 0.05 / N))

t0 = time.time()
rows = []
for tag, dgp, N, C, T_c, reps, seed_base, hs, nl, fs in CONDS:
    for rep in range(reps):
        rng = np.random.default_rng(
            seed_base + ord(dgp) * 100_000 + rep)
        Y, spec = generate_dgp(dgp, N, C, T_c, K_DIAG, SIGMA2,
                               SPARSITY, rng, het_scale=hs,
                               nl_scale=nl, factor_scale=fs)
        d = diagnostics_multi(Y, spec)
        d.update(py_stat_panel(Y, spec))
        d.update(tag=tag, dgp=dgp, rep=rep)
        rows.append(d)
    print(f"[{tag} {dgp}] done  {time.time()-t0:.0f}s", flush=True)
grid = pd.DataFrame(rows)

# Verification gate vs canonical artifacts (verbatim)
canon = pd.concat([pd.read_csv(P1_PATH), pd.read_csv(P3_PATH)],
                  ignore_index=True)
canon = canon[~canon.tag.str.startswith('int_')]
mg = grid.merge(canon, on=['tag', 'dgp', 'rep'],
                suffixes=('', '_canon'), validate='1:1')
assert len(mg) == len(grid), "join mismatch with canonical CSVs"
for col in ['bv_raw', 'bv_nc', 'crc_raw', 'crc_nc']:
    dv = (mg[col] - mg[f'{col}_canon']).abs().max()
    assert dv < 1e-5, f"VERIFICATION FAILED: {col} max dev {dv}"
print(f"[gate] grid regeneration matches canonical CSVs "
      f"({len(mg)} panels)")

# ── E4b: PY as Task-1 entry ────────────────────────────────
THR = json.load(open(THR_PATH))
cal = grid[grid.tag == 'p1_T40']
heldout = grid[grid.tag.str.startswith('val_')]
thr_py = float(cal['py_mean'].median())
thr_crc = THR['thresholds']['crc_nc'] if 'thresholds' in THR \
          else THR['crc_nc']
def classify4(bv_like, crc, tb, tc):
    return np.where(bv_like > tb, np.where(crc > tc, 'D', 'B'),
                    np.where(crc > tc, 'C', 'A'))
het_true = heldout.dgp.isin(['B', 'D']).to_numpy()
res_rows = []
for name, score, tb in [
        ('PY (protocol, median thr)', heldout['py_mean'].to_numpy(),
         thr_py),
        ('PY (native, Bonferroni 5%)',
         heldout['py_reject_bonf'].to_numpy().astype(float), 0.5)]:
    het_pred = score > tb
    acc_het = float((het_pred == het_true).mean())
    pred4 = classify4(score, heldout['crc_nc'].to_numpy(), tb,
                      thr_crc)
    acc4 = float((pred4 == heldout.dgp.to_numpy()).mean())
    t15 = (heldout.tag == 'val_T15').to_numpy()
    res_rows.append(dict(entry=name, acc4=acc4,
                         acc4_T15=float((pred4[t15] ==
                             heldout.dgp.to_numpy()[t15]).mean()),
                         acc_het=acc_het,
                         acc_het_T15=float((het_pred[t15] ==
                             het_true[t15]).mean())))
    per_cond = {t: float((het_pred[(heldout.tag == t).to_numpy()] ==
                het_true[(heldout.tag == t).to_numpy()]).mean())
                for t in sorted(heldout.tag.unique())}
    print(f"\n{name}: het-axis per condition: {per_cond}")
py_df = pd.DataFrame(res_rows)
py_df.to_csv(os.path.join(REB_DIR, 'task1_py_leaderboard.csv'),
             index=False)
print("\n== E4: Pesaran-Yamagata as Task-1 entry ==")
print(py_df.round(3).to_string(index=False))
print("(reference entries, canonical leaderboard: raw 0.772/"
      "T15 0.250; dlw 0.919/0.485; reml 0.908/0.480; "
      "ours 0.956/0.720)")

# ── E3: linear-family Task-2 target ────────────────────────
def linear_family_label(Y, split_spec, alpha=1.0, hold_frac=0.10):
    """Frozen-study external-holdout convention: last 10% of each
    unit's rows never seen in fitting. Pooled ridge vs per-unit
    EB-shrunk (weighted-DL tau2, shrinkage toward the precision-
    weighted mean), both evaluated on the held-out windows."""
    Yn = normalise(Y)
    units = []
    start = 0
    for L in split_spec:
        Yc = Yn[start:start+L]; start += L
        n_hold = max(1, int(round(L * hold_frac)))
        Xl, Yo = unit_design(Yc, K_DIAG)
        units.append(dict(Xtr=Xl[:-n_hold], Ytr=Yo[:-n_hold],
                          Xte=Xl[-n_hold:], Yte=Yo[-n_hold:]))
    Xp = np.vstack([u['Xtr'] for u in units])
    Yp = np.vstack([u['Ytr'] for u in units])
    Bp = np.linalg.solve(Xp.T @ Xp + alpha*np.eye(Xp.shape[1]),
                         Xp.T @ Yp)
    betas, se2s = [], []
    for u in units:
        Xu, Yu = u['Xtr'], u['Ytr']
        dof = len(Xu) - Xu.shape[1]
        if dof < 3:
            betas.append(None); se2s.append(None); continue
        XtX_inv = np.linalg.pinv(Xu.T @ Xu, rcond=1e-8,
                                 hermitian=True)
        Bu = XtX_inv @ Xu.T @ Yu
        Eu = Yu - Xu @ Bu
        sig2 = (Eu**2).sum(0) / dof
        betas.append(Bu)
        se2s.append(np.maximum(np.outer(np.diag(XtX_inv), sig2),
                               1e-10))
    ok = [i for i, b in enumerate(betas) if b is not None]
    Ball = np.stack([betas[i] for i in ok])
    S2all = np.stack([se2s[i] for i in ok])
    kk = len(ok)
    W = 1.0 / S2all
    mu_w = (W * Ball).sum(0) / W.sum(0)
    Q = (W * (Ball - mu_w)**2).sum(0)
    S1, S2_ = W.sum(0), (W**2).sum(0)
    denom = np.maximum(S1 - S2_/S1, 1e-10)
    tau2 = np.maximum(0.0, (Q - (kk - 1)) / denom)
    mse_p = mse_s = n = 0.0
    for i, u in enumerate(units):
        Xv, Yv = u['Xte'], u['Yte']
        mse_p += float(((Xv @ Bp - Yv)**2).sum())
        if betas[i] is None:
            Bs = mu_w
        else:
            lam = tau2 / (tau2 + se2s[i])
            Bs = mu_w + lam * (betas[i] - mu_w)
        mse_s += float(((Xv @ Bs - Yv)**2).sum())
        n += Yv.size
    return int(mse_s < mse_p), (mse_p - mse_s) / n

s7 = pd.read_csv(S7_PATH).drop_duplicates(
    subset=['T_c', 'pert_scale', 'rep'], keep='last')
t0 = time.time()
lin_rows, mism = [], 0
for _, r in s7.iterrows():
    T_c, pert, rep = int(r['T_c']), float(r['pert_scale']), \
                     int(r['rep'])
    Y, spec = generate_sweep_panel(T_c, pert, rep)
    if not np.isclose(bv_ridge_s7(Y, spec, 1), r['bv'],
                      rtol=0, atol=1e-4):
        mism += 1; continue
    lab, marg = linear_family_label(Y, spec)
    lin_rows.append(dict(T_c=T_c, pert_scale=pert, rep=rep,
                         win_linear=lab, margin_linear=marg,
                         win_neural=int(r['mse_hn_vs_poolB'] < 0)))
assert mism == 0, f"{mism} sweep regeneration mismatches"
lin = pd.DataFrame(lin_rows)
print(f"\n[gate] all {len(lin)} sweep panels draw-exact "
      f"({time.time()-t0:.0f}s)")

tm = pd.read_csv(TM_PATH)
t2b = pd.read_csv(T2_PATH)
tm['snr'] = tm['bv_nc'] / tm['noise_floor']
tm['tc_x_snr'] = tm['T_c'] * tm['snr']
j = (lin.merge(tm, on=['T_c', 'pert_scale', 'rep'], validate='1:1')
        .merge(t2b[['T_c', 'pert_scale', 'rep', 'cv_margin']],
               on=['T_c', 'pert_scale', 'rep'], validate='1:1'))
assert len(j) == len(lin)
def auc_mw(x, y):
    r = pd.Series(x).rank().to_numpy()
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1*(n1+1)/2) / (n1*n0))
bal = j['win_linear'].mean()
print(f"\n== E3: linear-family Task-2 target ==")
print(f"label balance: shrunk beats pooled in "
      f"{j['win_linear'].sum()}/{len(j)} panels ({bal:.1%}); "
      f"neural target balance {j['win_neural'].mean():.1%}")
lead = []
for stat in ['snr', 'tc_x_snr', 'bv_nc', 'cv_margin']:
    row = dict(statistic=stat)
    for tgt in ['win_linear', 'win_neural']:
        y = j[tgt].to_numpy()
        if 0 < y.sum() < len(y):
            row[f'auc_{tgt}'] = round(auc_mw(j[stat].to_numpy(), y), 3)
        else:
            row[f'auc_{tgt}'] = float('nan')
    lead.append(row)
lead_df = pd.DataFrame(lead)
print(lead_df.to_string(index=False))
j.to_csv(os.path.join(REB_DIR, 'task2_linear_target.csv'),
         index=False)

# ── E6: unbalanced-lengths held-out condition ──────────────
# Verbatim real-data recipe (vdem_rediag.py):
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



def crc_both_alignments(Y, split_spec):
    """Mechanism probe for the unbalanced condition. Recomputes the
    per-unit residuals exactly as diagnostics_units does, then the
    CRC under BOTH pair alignments:
      front: ri[:T_ij]  (the canonical recipe's convention)
      end:   ri[-T_ij:] (calendar-aligned when units share the
             calendar END, as this condition's generator does)
    Returns (crc_nc_front, crc_nc_end). The front value is gated
    against diagnostics_units' canonical output per panel."""
    Yn = normalise(Y)
    resids = []
    start = 0
    for L in split_spec:
        Yc = Yn[start:start+L]; start += L
        col_ok = np.tile(Yc.std(0) >= VAR_TOL, K_DIAG)
        p_used = int(col_ok.sum())
        dof = (L - K_DIAG) - p_used - 1
        if p_used == 0 or dof < DOF_MIN: continue
        Xl_full, Yo = unit_design(Yc, K_DIAG)
        Xl = np.hstack([Xl_full[:, :Yc.shape[1]*K_DIAG][:, col_ok],
                        Xl_full[:, -1:]])
        XtX_inv = np.linalg.pinv(Xl.T @ Xl, rcond=1e-8,
                                 hermitian=True)
        B = XtX_inv @ Xl.T @ Yo
        resids.append(Yo - Xl @ B)
    N = Y.shape[1]
    out = []
    for mode in ('front', 'end'):
        tot_nc, cnt = 0.0, 0
        for a in range(len(resids)):
            for b in range(a+1, len(resids)):
                ri, rj = resids[a], resids[b]
                T_ij = min(len(ri), len(rj))
                if T_ij < 3: continue
                e0 = math.sqrt(2.0 / (math.pi * (T_ij - 2)))
                ra = ri[:T_ij] if mode == 'front' else ri[-T_ij:]
                rb = rj[:T_ij] if mode == 'front' else rj[-T_ij:]
                for n in range(N):
                    si, sj = ra[:, n].std(), rb[:, n].std()
                    if si > 1e-10 and sj > 1e-10:
                        r = abs(float(np.corrcoef(ra[:, n],
                                                  rb[:, n])[0, 1]))
                        tot_nc += max(0.0, r - e0)
                        cnt += 1
        out.append(tot_nc / cnt if cnt else 0.0)
    return out[0], out[1]

def generate_dgp_unbal(dgp, N, C, Tmin, Tmax, K, sigma2, sparsity,
                       rng, het_scale=HET_BASE, nl_scale=NL_BASE):
    """generate_dgp with per-unit lengths T_u ~ Uniform{Tmin..Tmax}
    drawn inside the panel draw; units share the calendar END, so
    the common factor's last T_u+K values drive unit u. All other
    mechanics identical to the balanced generator."""
    T_us = rng.integers(Tmin, Tmax + 1, C)
    T_max = int(T_us.max())
    A_pool = sample_pool_graph(N, K, sparsity, rng)
    hetero = dgp in ('B', 'D')
    factor = dgp in ('C', 'D')
    if factor:
        F_series = np.zeros(T_max + K)
        F_series[0] = rng.normal(0, 1)
        for t in range(1, T_max + K):
            F_series[t] = 0.7 * F_series[t-1] + rng.normal(0, 0.5)
        loadings = rng.uniform(0.5, 1.0, (C, N))
    mask = (A_pool != 0).astype(float)
    Y_parts, spec = [], []
    for c in range(C):
        T_u = int(T_us[c])
        if hetero:
            A_c = A_pool + rng.normal(0, het_scale,
                                      A_pool.shape) * mask
        else:
            A_c = A_pool.copy()
        buf = np.zeros((T_u + K, N))
        buf[:K] = rng.normal(0, 0.1, (K, N))
        eps = rng.normal(0, np.sqrt(sigma2), (T_u, N))
        if factor:
            F_u = F_series[-(T_u + K):]
        for t in range(K, T_u + K):
            raw = A_c[:, :, 0].T @ buf[t-1, :]
            raw_nl = raw + nl_scale * np.tanh(raw)
            shock = eps[t - K]
            if factor:
                shock = shock + loadings[c] * F_u[t]
            buf[t] = np.clip(raw_nl + shock, -8, 8)
        Y_parts.append(buf[K:]); spec.append(T_u)
    return np.vstack(Y_parts).astype(np.float32), spec

def diag_units_wrap(Y, split_spec):
    Yn = normalise(Y)
    us, start = [], 0
    for i, L in enumerate(split_spec):
        us.append((f'u{i}', 'g', Yn[start:start+L])); start += L
    stats, excl, used = diagnostics_units(us)
    return stats

# Gate: on BALANCED, degeneracy-free panels the real-data recipe
# must reproduce the canonical synthetic-recipe statistics.
val_base_canon = pd.read_csv(P3_PATH)
val_base_canon = val_base_canon[val_base_canon.tag == 'val_base']
max_dev = 0.0
for _, r in val_base_canon.iterrows():
    rng = np.random.default_rng(SEED_VAL + ord(r.dgp) * 100_000
                                + int(r.rep))
    Y, spec = generate_dgp(r.dgp, BASE_N, BASE_C, BASE_T, K_DIAG,
                           SIGMA2, SPARSITY, rng,
                           het_scale=HET_BASE, nl_scale=NL_BASE,
                           factor_scale=1.0)
    s = diag_units_wrap(Y, spec)
    for col in ['bv_raw', 'bv_nc', 'crc_raw', 'crc_nc']:
        max_dev = max(max_dev, abs(s[col] - r[col]))
assert max_dev < 1e-4, \
    f"RECIPE-COINCIDENCE GATE FAILED: max dev {max_dev}"
print(f"\n[gate] real-data recipe reproduces canonical balanced "
      f"val_base statistics (max dev {max_dev:.2e}, "
      f"{len(val_base_canon)} panels)")

thr_bv = THR['thresholds']['bv_nc'] if 'thresholds' in THR \
         else THR['bv_nc']
SEED_UNBAL = SEED_VAL + 5_000_000
unb_rows = []
t0 = time.time()
for dgp in 'ABCD':
    for rep in range(R_VAL):
        rng = np.random.default_rng(SEED_UNBAL
                                    + ord(dgp) * 100_000 + rep)
        Y, spec = generate_dgp_unbal(dgp, BASE_N, BASE_C, 15, 80,
                                     K_DIAG, SIGMA2, SPARSITY, rng)
        s = diag_units_wrap(Y, spec)
        crc_front, crc_end = crc_both_alignments(Y, spec)
        assert abs(crc_front - s['crc_nc']) < 1e-9, \
            "mechanism-probe identity gate failed"
        pred = classify4(np.array([s['bv_nc']]),
                         np.array([s['crc_nc']]),
                         thr_bv, thr_crc)[0]
        pred_end = classify4(np.array([s['bv_nc']]),
                             np.array([crc_end]),
                             thr_bv, thr_crc)[0]
        unb_rows.append(dict(dgp=dgp, rep=rep, bv_nc=s['bv_nc'],
                             crc_nc=s['crc_nc'], crc_nc_end=crc_end,
                             mean_Tu=float(np.mean(spec)),
                             pred=pred, ok=int(pred == dgp),
                             pred_end=pred_end,
                             ok_end=int(pred_end == dgp)))
        if (rep + 1) % 10 == 0:
            print(f"  [unbal {dgp}] {rep+1}/{R_VAL}  "
                  f"{time.time()-t0:.0f}s", flush=True)
unb = pd.DataFrame(unb_rows)
print(f"\n== E6: unbalanced-lengths condition "
      f"(T_u ~ U{{15..80}}, frozen thresholds, "
      f"{time.time()-t0:.0f}s) ==")
per_cell = unb.groupby('dgp')['ok'].mean()
per_cell_end = unb.groupby('dgp')['ok_end'].mean()
print("per-cell accuracy (canonical, front-aligned CRC):",
      dict(per_cell.round(3)))
print(f"overall: {unb['ok'].mean():.3f}  (n={len(unb)})")
print("per-cell accuracy (end-aligned CRC variant):",
      dict(per_cell_end.round(3)))
print(f"overall: {unb['ok_end'].mean():.3f}")
print("mean crc_nc by cell, front vs end:")
print(unb.groupby('dgp')[['crc_nc', 'crc_nc_end']]
      .mean().round(4).to_string())
unb.to_csv(os.path.join(REB_DIR, 'unbalanced_condition.csv'),
           index=False)

with open(os.path.join(REB_DIR, 'extensions_summary.json'),
          'w') as f:
    json.dump(dict(
        e4_py=py_df.to_dict(orient='records'),
        e3_linear=dict(label_balance=float(bal),
                       leaderboard=lead_df.to_dict(orient='records')),
        e6_unbalanced=dict(
            overall=float(unb['ok'].mean()),
            per_cell={k: float(v) for k, v in per_cell.items()},
            overall_end_aligned=float(unb['ok_end'].mean()),
            per_cell_end={k: float(v)
                          for k, v in per_cell_end.items()})),
        f, indent=2)
print(f"\n[done] rebuttal artifacts in {REB_DIR}")
