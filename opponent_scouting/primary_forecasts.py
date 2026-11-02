"""Primary tests P1, P2, P3 (ANALYSIS_PLAN_REVISED.md Section 6, PLAN_ADDENDUM.md).

LOFO is primary. Forward chaining (train on earlier seasons only) and the post-game inactive record
(F1+, pregame timing unverified) are sensitivity analyses outside the Holm family.
Forecast models minimize the sum over training spells of spell-mean log-loss plus 1.0 x squared norm of
the non-intercept coefficients (standardized features, standardization within the training fold).
"""
import os, sys, time, pickle, hashlib, json
import numpy as np
import pandas as pd
from scipy import stats, optimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "case_study"))
from case_common import std_A, cos_dist, inclusion_ok, IU, PT8

TMP = os.path.join(os.environ["TEMP"], "supp_audit")
OUT = os.path.join(TMP, "scout")
RES = HERE
T0 = time.time()
LAM = 1.0
XC = ["init_share", "usage", "mpg", "ppg", "onoff_off", "onoff_net", "log_npre"]


def log(msg):
    print(f"[{time.time()-T0:6.0f}s] {msg}", flush=True)


def rng_for(m, salt):
    s = int(hashlib.md5(f"{m['team']}{m['yy']}{m['player_id']}{salt}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng([29, s])


def unitv(A):
    v = A[IU]
    return v / np.linalg.norm(v)


def full_of(u):
    M = np.zeros((8, 8)); M[IU] = u
    return M + M.T


def smooth(P):
    return 0.995 * P + 0.005 / 8


D = pickle.load(open(os.path.join(OUT, "spells.pkl"), "rb"))
spells = D["spells"]
tgt = pd.read_parquet(os.path.join(OUT, "tg_types.parquet")).fillna(0).set_index(["gid", "off"])
tgt["src_foul"] = 1 - tgt.src_inf - tgt.src_proxy
ina = pd.read_parquet(os.path.join(OUT, "inact.parquet"))
ina_set = ina.groupby(["gid", "team"]).pid.agg(set).to_dict()
NC = [f"n{k}" for k in range(8)]
log(f"loaded {len(spells)} spells; I1 agreement {D['i1']:.4f}")


def cnt(games, team, cols=NC):
    idx = [(g, team) for g in games if (g, team) in tgt.index]
    return tgt.loc[idx, cols].to_numpy(float).sum(axis=0) if idx else np.zeros(len(cols))


def Bsum(s, games):
    B = np.zeros((len(s["pids"]), 8))
    for g in games:
        if g in s["G"]:
            B += s["G"][g]
    return B


# ------------------------------------------------------------------ geometry (cached)
GEO = os.path.join(OUT, "geom.pkl")
if os.path.exists(GEO):
    geo = pickle.load(open(GEO, "rb"))
    log("geometry read from cache")
else:
    geo = []
    for i, s in enumerate(spells):
        m = s["meta"]; rng = rng_for(m, "geom")
        Bp = Bsum(s, s["pre"]); Bl = Bp.copy(); Bl[s["p_idx"]] = 0
        Ap, Al = std_A(Bp, rng, 300), std_A(Bl, rng, 300)
        Be = Bsum(s, s["eval"])
        Ae = std_A(Be, rng, 300) if inclusion_ok(Be) else None
        mm = min(len(s["eval"]), len(s["pre"]) // 2)
        pre = np.array(s["pre"]); noise = []
        for _ in range(20):
            q = rng.permutation(pre)
            noise.append(cos_dist(std_A(Bsum(s, q[:mm]), rng, 80), std_A(Bsum(s, q[mm:2 * mm]), rng, 80)))
        geo.append(dict(Upre=unitv(Ap), Uloo=unitv(Al), Ueval=None if Ae is None else unitv(Ae),
                        noise_med=float(np.nanmedian(noise)), m_noise=mm))
        if (i + 1) % 25 == 0:
            log(f"  geometry {i+1}/{len(spells)}")
    pickle.dump(geo, open(GEO, "wb"))

# ------------------------------------------------------------------ spell arrays
S = len(spells)
team = np.array([s["meta"]["team"] for s in spells]); yy = np.array([int(s["meta"]["yy"]) for s in spells])
Lpre = np.array([s["meta"]["L_pred_pre"] for s in spells])
X = np.array([[s["x_conv"][k] for k in XC] for s in spells], float)
F0 = np.zeros((S, 8)); F1 = np.zeros((S, 8)); C = np.zeros((S, 8)); N = np.zeros((S, 8))
BASE = np.zeros((S, 8)); V = np.zeros((S, 8)); U = np.zeros((S, 8, 8))
rows_plus = []          # F1+ rows: (spell, F1+ mix, counts)
xfit_pre = np.zeros(S)
regime = []
for i, (s, g) in enumerate(zip(spells, geo)):
    tm = s["meta"]["team"]
    Bp = Bsum(s, s["pre"]); T = Bp.sum(); bp = Bp[s["p_idx"]]
    F0[i] = Bp.sum(0) / T; F1[i] = (Bp.sum(0) - bp) / (T - bp.sum())
    c = (full_of(g["Uloo"]) - full_of(g["Upre"])).sum(1); C[i] = c - c.mean()
    N[i] = cnt(s["eval"], tm)
    BASE[i] = (Bp.sum(0) - bp) / T; V[i] = bp / T; U[i] = full_of(g["Uloo"])
    for ge in s["eval"]:
        out = {s["meta"]["player_id"]} | ina_set.get((ge, tm), set())
        Bq = Bp.copy()
        for k, pid in enumerate(s["pids"]):
            if pid in out:
                Bq[k] = 0
        n_g = cnt([ge], tm)
        if n_g.sum() > 0:
            rows_plus.append((i, Bq.sum(0) / Bq.sum(), n_g))
    # cross-fitted F0 log-loss on held-out pre-absence games (5 folds by game)
    pg = [cnt([x], tm) for x in s["pre"]]
    tot = 0.0
    for f in range(5):
        tr = sum(pg[j] for j in range(len(pg)) if j % 5 != f)
        te = sum(pg[j] for j in range(len(pg)) if j % 5 == f)
        tot += -(te * np.log(smooth(tr / tr.sum()))).sum()
    xfit_pre[i] = tot / sum(p.sum() for p in pg)
    cols = ["n_all", "n_typed", "conf_mean", "src_inf", "src_proxy", "src_foul"]
    def reg(games):
        idx = [(x, tm) for x in games if (x, tm) in tgt.index]
        d = tgt.loc[idx, cols]; w = d.n_typed
        return dict(untyped=1 - d.n_typed.sum() / d.n_all.sum(),
                    **{c2: float((d[c2] * w).sum() / w.sum()) for c2 in cols[2:]})
    rp, re_ = reg(s["pre"]), reg(s["eval"])
    regime.append({f"d_{k}": re_[k] - rp[k] for k in rp})
regime = pd.DataFrame(regime)
assert (N.sum(1) > 0).all()
ev_hash = hashlib.sha256(np.ascontiguousarray(N).tobytes()).hexdigest()
log(f"arrays built; evaluation possessions {int(N.sum())} across {S} spells; counts sha256 {ev_hash[:16]}")
LLO = -(N * np.log(np.where(N > 0, N / N.sum(1, keepdims=True), 1))).sum(1) / N.sum(1)


# ------------------------------------------------------------------ models
def sig(z):
    return 1 / (1 + np.exp(-z))


def prep(Z, tr):
    Z = Z.copy()
    med = np.nanmedian(Z[tr], axis=0)
    r, c = np.where(np.isnan(Z)); Z[r, c] = med[c]
    mu, sd = Z[tr].mean(0), Z[tr].std(0); sd[sd < 1e-9] = 1
    return (Z - mu) / sd


def probs(kind, w, Z, sp, F1r):
    """Row forecasts. sp maps rows to spells; F1r is the row-level removal baseline (F1 or F1+)."""
    d = Z.shape[1]
    if kind in ("F2", "F2L", "F3"):
        gam = sig(w[0] + Z[sp] @ w[1:1 + d])
        P = gam[:, None] * F0[sp] + (1 - gam[:, None]) * F1r
        if kind == "F3":
            beta = w[1 + d] + w[2 + d] * Z[sp, -1]
            P = P * np.exp(beta[:, None] * C[sp])
    elif kind == "F3b":
        eta = w[0] + w[1] * Z[sp, -1]
        W = np.exp(eta[:, None, None] * U[sp]); W /= W.sum(2, keepdims=True)
        P = BASE[sp] + np.einsum("rk,rkj->rj", V[sp], W)
    return smooth(P / P.sum(1, keepdims=True))


def n_par(kind, d):
    return {"F2": 1 + d, "F2L": 1 + d, "F3": 3 + d, "F3b": 2}[kind]


def penal(kind, w, d):
    if kind == "F3b":
        return LAM * w[1] ** 2
    pen = (w[1:1 + d] ** 2).sum()
    if kind == "F3":
        pen += w[2 + d] ** 2
    return LAM * pen


def fit_predict(kind, train, test, sp, F1r, Nr):
    """train/test: boolean masks over spells. Returns spell-level LL for test spells (nan elsewhere)."""
    Zfull = np.column_stack([X, Lpre]) if kind != "F2" else X
    Z = prep(Zfull, train)
    d = Z.shape[1]
    wr = 1 / np.bincount(sp, weights=Nr.sum(1), minlength=S)[sp]
    rtr = train[sp]

    def obj(w):
        P = probs(kind, w, Z, sp[rtr], F1r[rtr])
        return (wr[rtr] * -(Nr[rtr] * np.log(P)).sum(1)).sum() + penal(kind, w, d)

    w = optimize.minimize(obj, np.zeros(n_par(kind, d)), method="L-BFGS-B").x
    rte = test[sp]
    P = probs(kind, w, Z, sp[rte], F1r[rte])
    assert np.all(P > 0) and np.allclose(P.sum(1), 1)
    ll = np.bincount(sp[rte], weights=wr[rte] * -(Nr[rte] * np.log(P)).sum(1), minlength=S)
    out = np.full(S, np.nan); out[test] = ll[test]
    return out, w, P, sp[rte]


def run_scheme(scheme, kinds, sp, F1r, Nr):
    """scheme 'lofo' or 'fc'. Returns dict kind -> spell LL."""
    res = {k: np.full(S, np.nan) for k in kinds}
    if scheme == "lofo":
        folds = [(team != f, team == f) for f in np.unique(team)]
    else:
        folds = [(yy < y, yy == y) for y in (23, 24)]
    for tr, te in folds:
        for k in kinds:
            ll, w, P, spr = fit_predict(k, tr, te, sp, F1r, Nr)
            res[k][te] = ll[te]
            if scheme == "lofo" and len(sp) == S:
                PROB.setdefault(k, np.zeros((S, 8)))[spr] = P
    return res


PROB = {}


def static_ll(P, sp, Nr):
    wr = 1 / np.bincount(sp, weights=Nr.sum(1), minlength=S)[sp]
    return np.bincount(sp, weights=wr * -(Nr * np.log(smooth(P))).sum(1), minlength=S)


# ------------------------------------------------------------------ inference helpers
fr = np.unique(team); fidx = {f: np.where(team == f)[0] for f in fr}


def boot(fn, n=2000, seed=39):
    rng = np.random.default_rng(seed); v = []
    for _ in range(n):
        idx = np.concatenate([fidx[fr[j]] for j in rng.integers(0, len(fr), len(fr))])
        v.append(fn(idx))
    v = np.array(v); v = v[np.isfinite(v)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def signflip(delta, n=10000, seed=41):
    ok = np.isfinite(delta); obs = delta[ok].mean()
    rng = np.random.default_rng(seed)
    sgn_f = rng.choice([-1, 1], size=(n, len(fr)))
    fmap = {f: j for j, f in enumerate(fr)}
    sgn = sgn_f[:, [fmap[t] for t in team[ok]]]
    null = (sgn * delta[ok]).mean(1)
    return float(obs), float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n + 1))


def summarize(name, delta, mask=None):
    dlt = delta.copy()
    if mask is not None:
        dlt[~mask] = np.nan
    ok = np.isfinite(dlt)
    obs, p = signflip(dlt)
    lo, hi = boot(lambda idx: np.nanmean(dlt[idx]))
    sp_r = stats.spearmanr(dlt[ok], Lpre[ok])[0]
    log(f"  {name}: mean {obs:+.5f}  95% CI [{lo:+.5f}, {hi:+.5f}]  sign-flip p {p:.4f}  "
        f"spells {ok.sum()}  favors SI in {np.mean(dlt[ok] > 0):.0%}  Spearman(delta, L_pre) {sp_r:+.3f}")
    return dict(mean=obs, lo=lo, hi=hi, p=p, n=int(ok.sum()), share_pos=float(np.mean(dlt[ok] > 0)), rho_L=float(sp_r))


def gap_closure(llR, llS, llO, mask=None):
    ok = np.isfinite(llR) & np.isfinite(llS)
    if mask is not None:
        ok &= mask
    f = lambda idx: (llR[idx][ok[idx]] - llS[idx][ok[idx]]).sum() / (llR[idx][ok[idx]] - llO[idx][ok[idx]]).sum()
    g = f(np.arange(S)); lo, hi = boot(f)
    return float(g), lo, hi


results = {}
sp1 = np.arange(S)
KINDS = ["F2", "F2L", "F3", "F3b"]

# ================================================================== P1
log("P1: fitting F2, F2L, F3, F3b (LOFO, 28 folds)")
ll = run_scheme("lofo", KINDS, sp1, F1, N)
ll["F0"] = static_ll(F0, sp1, N); ll["F1"] = static_ll(F1, sp1, N); ll["O"] = LLO
d1 = ll["F2"] - ll["F3"]
log("P1 decomposition, mean spell log-loss (lower is better):")
for k in ["F0", "F1", "F2", "F2L", "F3", "F3b", "O"]:
    log(f"    {k:4s} {np.mean(ll[k]):.5f}")
results["P1"] = summarize("P1  LL(F2) - LL(F3)", d1)
gc = gap_closure(ll["F2"], ll["F3"], ll["O"])
results["P1"]["gap_closure"] = gc
log(f"  P1 gap closure {gc[0]:+.4f}  95% CI [{gc[1]:+.4f}, {gc[2]:+.4f}]  (practical threshold 0.10)")
results["P1_parts"] = {
    "F1_vs_F0": summarize("F0 - F1 (mechanical removal gain)", ll["F0"] - ll["F1"]),
    "F2_vs_F1": summarize("F1 - F2 (learned retention gain)", ll["F1"] - ll["F2"]),
    "F2L_vs_F2": summarize("F2 - F2L (scalar SI magnitude)", ll["F2"] - ll["F2L"]),
    "F3_vs_F2L": summarize("F2L - F3 (relationship content)", ll["F2L"] - ll["F3"]),
    "F3b_vs_F2L": summarize("F2L - F3b (redistribution variant)", ll["F2L"] - ll["F3b"]),
}

# ================================================================== P2
has_eval = np.array([g["Ueval"] is not None for g in geo])
Upre = np.array([g["Upre"] for g in geo]); Uloo = np.array([g["Uloo"] for g in geo])
Uev = np.array([g["Ueval"] if g["Ueval"] is not None else np.full(28, np.nan) for g in geo])
noise = np.array([g["noise_med"] for g in geo])
dG0 = 1 - (Upre * Uev).sum(1); dG1 = 1 - (Uloo * Uev).sum(1)
d2 = dG0 - dG1
log(f"P2: {has_eval.sum()} of {S} spells have evaluation games passing the inclusion rule")
results["P2"] = summarize("P2  dist(G0) - dist(G1)", d2, has_eval)
results["P2"].update(G1_beats_G0=float(np.mean(d2[has_eval] > 0)),
                     mean_dG0=float(np.nanmean(dG0)), mean_dG1=float(np.nanmean(dG1)),
                     mean_noise=float(np.nanmean(noise[has_eval])),
                     delta_over_noise=float(np.nanmean(d2) / np.nanmean(noise[has_eval])))
log(f"  mean dist G0 {np.nanmean(dG0):.4f}, G1 {np.nanmean(dG1):.4f}, noise floor {np.nanmean(noise[has_eval]):.4f}; "
    f"G1 beats G0 in {results['P2']['G1_beats_G0']:.0%}")


def blend_fit(train, test, with_L):
    Z = prep(np.column_stack([X, Lpre]) if with_L else X, train)
    tr = train & has_eval

    def g(w, idx):
        lam = sig(w[0] + Z[idx] @ w[1:])
        G = (1 - lam)[:, None] * Upre[idx] + lam[:, None] * Uloo[idx]
        G /= np.linalg.norm(G, axis=1, keepdims=True)
        return 1 - (G * Uev[idx]).sum(1)

    w = optimize.minimize(lambda w: g(w, tr).sum() + LAM * (w[1:] ** 2).sum(), np.zeros(1 + Z.shape[1]),
                          method="L-BFGS-B").x
    out = np.full(S, np.nan); te = test & has_eval; out[te] = g(w, te)
    return out


def blend_scheme(scheme, with_L):
    out = np.full(S, np.nan)
    folds = [(team != f, team == f) for f in fr] if scheme == "lofo" else [(yy < y, yy == y) for y in (23, 24)]
    for tr, te in folds:
        o = blend_fit(tr, te, with_L); out[te] = o[te]
    return out


dG2, dG3 = blend_scheme("lofo", False), blend_scheme("lofo", True)
results["P2_G3_vs_G2"] = summarize("dist(G2) - dist(G3) (SI magnitude in the blend)", dG2 - dG3, has_eval)

# ================================================================== P3
Y1 = (1 - (Upre * Uev).sum(1)) - noise
Y2 = ll["F2"] - xfit_pre


def ridge_lofo(Xm, y, mask, folds_kind="lofo"):
    pred = np.full(S, np.nan)
    folds = [(team != f, team == f) for f in fr] if folds_kind == "lofo" else [(yy < v, yy == v) for v in (23, 24)]
    for tr, te in folds:
        tr = tr & mask; te = te & mask
        if te.sum() == 0 or tr.sum() < 10:
            continue
        Z = prep(Xm, tr)
        Zc = Z[tr] - Z[tr].mean(0); yc = y[tr] - y[tr].mean()
        b = np.linalg.solve(Zc.T @ Zc + LAM * np.eye(Z.shape[1]), Zc.T @ yc)
        pred[te] = y[tr].mean() + (Z[te] - Z[tr].mean(0)) @ b
    return pred


def r2(y, p, idx=None):
    idx = np.arange(S) if idx is None else idx
    ok = np.isfinite(y[idx]) & np.isfinite(p[idx])
    yy_, pp = y[idx][ok], p[idx][ok]
    return 1 - ((yy_ - pp) ** 2).sum() / ((yy_ - yy_.mean()) ** 2).sum()


def p3(y, mask, name, folds_kind="lofo", n_perm=1000, score=None):
    pc = ridge_lofo(X, y, mask, folds_kind)
    ps = ridge_lofo(np.column_stack([X, Lpre]), y, mask, folds_kind)
    if score is not None:
        pc[~score] = np.nan; ps[~score] = np.nan
    ok = np.isfinite(pc) & np.isfinite(ps) & np.isfinite(y)
    dr2 = r2(y, ps) - r2(y, pc)
    drho = stats.spearmanr(ps[ok], y[ok])[0] - stats.spearmanr(pc[ok], y[ok])[0]
    lo, hi = boot(lambda idx: r2(y, ps, idx) - r2(y, pc, idx))
    p = np.nan
    if n_perm:
        rng = np.random.default_rng(38); blocks = [fidx[f] for f in fr]; cntp = 0
        for k in range(n_perm):
            order = rng.permutation(len(blocks)); pv = np.concatenate([Lpre[blocks[o]] for o in order])
            Lp = np.empty(S); pos = 0
            for b in blocks:
                Lp[b] = pv[pos:pos + len(b)]; pos += len(b)
            pp = ridge_lofo(np.column_stack([X, Lp]), y, mask, folds_kind)
            cntp += (r2(y, pp) - r2(y, pc)) >= dr2
            if (k + 1) % 250 == 0:
                log(f"    {name} permutation {k+1}/{n_perm}")
        p = (cntp + 1) / (n_perm + 1)
    log(f"  {name}: R2_oos C {r2(y, pc):+.4f}, C+SI {r2(y, ps):+.4f}, delta {dr2:+.4f} [{lo:+.4f}, {hi:+.4f}], "
        f"delta rho {drho:+.3f}, perm p {p:.4f}, spells {ok.sum()}")
    return dict(r2_C=float(r2(y, pc)), r2_CSI=float(r2(y, ps)), delta_r2=float(dr2), lo=lo, hi=hi,
                delta_rho=float(drho), p=float(p), n=int(ok.sum()))


log("P3: ridge LOFO, C vs C+SI, 1,000 franchise-block permutations of L_pre")
results["P3_Y1"] = p3(Y1, has_eval, "P3 Y1 displacement")
results["P3_Y2"] = p3(Y2, np.ones(S, bool), "P3 Y2 staleness (co-primary sensitivity)")

# ================================================================== Holm
pv = np.array([results["P1"]["p"], results["P2"]["p"], results["P3_Y1"]["p"]])
order = np.argsort(pv); adj = np.empty(3); run = 0
for r_, j in enumerate(order):
    run = max(run, (3 - r_) * pv[j]); adj[j] = min(1, run)
for k, a in zip(["P1", "P2", "P3_Y1"], adj):
    results[k]["p_holm"] = float(a)
    lo, hi = results[k]["lo"], results[k]["hi"]
    est = results[k]["mean"] if k != "P3_Y1" else results[k]["delta_r2"]
    results[k]["pass"] = bool(est > 0 and lo > 0 and a < 0.05)
log("Holm-adjusted: " + ", ".join(f"{k} p={results[k]['p_holm']:.4f} pass={results[k]['pass']}" for k in ["P1", "P2", "P3_Y1"]))

# ================================================================== sensitivity: forward chaining
log("Forward chaining (2023-24 trained on 2022-23; 2024-25 trained on 2022-23 and 2023-24)")
fcm = yy >= 23
llf = run_scheme("fc", ["F2", "F3"], sp1, F1, N)
results["FC_P1"] = summarize("FC P1 LL(F2) - LL(F3)", llf["F2"] - llf["F3"], fcm)
results["FC_P1"]["gap_closure"] = gap_closure(llf["F2"], llf["F3"], LLO, fcm)
log(f"  FC P1 gap closure {results['FC_P1']['gap_closure'][0]:+.4f}")
results["FC_P1_LOFO_same_spells"] = summarize("LOFO P1 on the same spells", d1, fcm)
results["FC_P2"] = summarize("FC P2 (no learned parameters; identical to LOFO)", d2, has_eval & fcm)
results["FC_P2_G3_vs_G2"] = summarize("FC dist(G2) - dist(G3)", blend_scheme("fc", False) - blend_scheme("fc", True), has_eval & fcm)
results["FC_P3_Y1"] = p3(Y1, has_eval, "FC P3 Y1", "fc", n_perm=0, score=fcm)
results["FC_P3_Y2"] = p3(Y2, np.ones(S, bool), "FC P3 Y2", "fc", n_perm=0, score=fcm)
log(f"  spells scored under forward chaining: {fcm.sum()} (2022-23 spells: {(yy == 22).sum()}, not scorable)")

# ================================================================== sensitivity: post-game inactive record (F1+)
log("Sensitivity: F1+ from the post-game inactive record (pregame timing unverified)")
spP = np.array([r[0] for r in rows_plus]); F1P = np.array([r[1] for r in rows_plus]); NP = np.array([r[2] for r in rows_plus])
llp = run_scheme("lofo", ["F2", "F3"], spP, F1P, NP)
llp["F1plus"] = static_ll(F1P, spP, NP)
llp["F1"] = static_ll(F1[spP], spP, NP)
llp["O"] = LLO
results["INACT_F1plus_vs_F1"] = summarize("LL(F1) - LL(F1+)", llp["F1"] - llp["F1plus"])
results["INACT_P1"] = summarize("P1 with F1+ base: LL(F2+) - LL(F3+)", llp["F2"] - llp["F3"])
results["INACT_P1"]["gap_closure"] = gap_closure(llp["F2"], llp["F3"], LLO)

# ================================================================== label checks for P1 and P2
log("Label checks: season-specific")
for y in (22, 23, 24):
    results[f"P1_season_{y}"] = summarize(f"P1 20{y}-{y+1}", d1, yy == y)
    results[f"P2_season_{y}"] = summarize(f"P2 20{y}-{y+1}", d2, has_eval & (yy == y))
log("Label checks: regime shift (evaluation minus pre-absence)")
for c in regime.columns:
    rL = stats.spearmanr(regime[c], Lpre)[0]; r1 = stats.spearmanr(regime[c], d1)[0]
    log(f"    {c:12s} mean {regime[c].mean():+.4f}  sd {regime[c].std():.4f}  rho(L_pre) {rL:+.3f}  rho(P1 delta) {r1:+.3f}")
Rm = np.column_stack([np.ones(S), (regime - regime.mean()).to_numpy()])
b = np.linalg.lstsq(Rm, d1, rcond=None)[0]
results["P1_regime_adjusted_mean"] = float(b[0])
ok2 = has_eval
b2 = np.linalg.lstsq(Rm[ok2], d2[ok2], rcond=None)[0]
results["P2_regime_adjusted_mean"] = float(b2[0])
log(f"  regime-adjusted mean delta: P1 {b[0]:+.5f}, P2 {b2[0]:+.5f}")
log("Label checks: collapsed taxonomy (PNR + DRIVE + PULL_UP merged), P1")
MERGE = [0, 1, 1, 3, 4, 5, 6, 1]
Mt = np.zeros((8, 6)); keep = [0, 1, 3, 4, 5, 6]
for k, t in enumerate(MERGE):
    Mt[k, keep.index(t)] = 1
Nc = N @ Mt
llc = {}
for k in ["F2", "F3"]:
    llc[k] = -(Nc * np.log(PROB[k] @ Mt)).sum(1) / Nc.sum(1)
results["P1_collapsed"] = summarize("P1 collapsed taxonomy", llc["F2"] - llc["F3"])

# ================================================================== save
spell_tab = pd.DataFrame(dict(team=team, yy=yy, player=[s["meta"]["player"] for s in spells],
                              player_id=[s["meta"]["player_id"] for s in spells], L_pre=Lpre,
                              n_eval_games=[len(s["eval"]) for s in spells], n_eval_poss=N.sum(1).astype(int),
                              LL_F0=ll["F0"], LL_F1=ll["F1"], LL_F2=ll["F2"], LL_F2L=ll["F2L"], LL_F3=ll["F3"],
                              LL_F3b=ll["F3b"], LL_oracle=LLO, d_P1=d1, dist_G0=dG0, dist_G1=dG1, d_P2=d2,
                              dist_G2=dG2, dist_G3=dG3, noise_med=noise, Y1=Y1, Y2=Y2, LL_xfit_pre=xfit_pre,
                              LL_F2_fc=llf["F2"], LL_F3_fc=llf["F3"], LL_F2_inact=llp["F2"], LL_F3_inact=llp["F3"]))
spell_tab = pd.concat([spell_tab, pd.DataFrame(X, columns=XC), regime], axis=1)
spell_tab.to_csv(os.path.join(RES, "primary_spell_results.csv"), index=False)
np.savez(os.path.join(OUT, "lofo_probs.npz"), F2=PROB["F2"], F3=PROB["F3"], F0=smooth(F0), F1=smooth(F1))
results["eval_counts_sha256"] = ev_hash
json.dump(results, open(os.path.join(RES, "primary_results.json"), "w"), indent=1, default=float)
log("saved primary_spell_results.csv and primary_results.json")
