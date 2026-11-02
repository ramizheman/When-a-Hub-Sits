"""Secondary tests S1-S4 and descriptive D1 (ANALYSIS_PLAN_REVISED.md Sections 7-8, PLAN_ADDENDUM.md).
Requires build_inputs.py and primary_forecasts.py outputs."""
import os, sys, time, pickle, hashlib, json
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "case_study"))
from case_common import std_A, cos_dist, inclusion_ok, IU, PT8, CELL_NAMES, load_data, SI_OUT

TMP = os.path.join(os.environ["TEMP"], "supp_audit")
OUT = os.path.join(TMP, "scout")
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:6.0f}s] {msg}", flush=True)


D = pickle.load(open(os.path.join(OUT, "spells.pkl"), "rb")); spells = D["spells"]
prim = pd.read_csv(os.path.join(HERE, "primary_spell_results.csv"), dtype={"player_id": str})
geo = pickle.load(open(os.path.join(OUT, "geom.pkl"), "rb"))
PR = np.load(os.path.join(OUT, "lofo_probs.npz"))
tgt = pd.read_parquet(os.path.join(OUT, "tg_types.parquet")).fillna(0).set_index(["gid", "off"])
ini = pd.read_parquet(os.path.join(OUT, "tg_ini.parquet"))
ini_g = {k: dict(zip(d.ini, d.n)) for k, d in ini.groupby(["gid", "off"])}
eff = pd.read_parquet(os.path.join(OUT, "tg_eff.parquet"))
eff = eff[eff.off.str.len() == 3][["gid", "off", "poss", "pts", "tov", "ftp"]].drop_duplicates(["gid", "off"])
eff = eff.merge(eff.rename(columns={"off": "o2", "poss": "opp_poss", "pts": "opp_pts"})[["gid", "o2", "opp_poss", "opp_pts"]], on="gid")
eff = eff[eff.off != eff.o2].drop(columns="o2").drop_duplicates(["gid", "off"]).set_index(["gid", "off"])
shots = pd.read_parquet(os.path.join(OUT, "shots.parquet"))
mt = pd.read_parquet(os.path.join(OUT, "match.parquet"))
S = len(spells)
team = prim.team.to_numpy(); yy = prim.yy.to_numpy(); Lpre = prim.L_pre.to_numpy()
XC = ["init_share", "usage", "mpg", "ppg", "onoff_off", "onoff_net", "log_npre"]
X = prim[XC].to_numpy(float)
fr = np.unique(team); fidx = {f: np.where(team == f)[0] for f in fr}
R = {}
log("loaded")


# ------------------------------------------------------------------ helpers
def rk(v):
    return pd.Series(v).rank().to_numpy()


def pspear(x, y, *cs):
    ok = np.isfinite(x) & np.isfinite(y)
    for c in cs:
        ok &= np.isfinite(c)
    Xm = np.column_stack([np.ones(ok.sum())] + [rk(c[ok]) for c in cs])
    e1 = rk(x[ok]) - Xm @ np.linalg.lstsq(Xm, rk(x[ok]), rcond=None)[0]
    e2 = rk(y[ok]) - Xm @ np.linalg.lstsq(Xm, rk(y[ok]), rcond=None)[0]
    return float(stats.pearsonr(e1, e2)[0])


def boot(fn, n=2000, seed=39):
    rng = np.random.default_rng(seed); v = []
    for _ in range(n):
        idx = np.concatenate([fidx[fr[j]] for j in rng.integers(0, len(fr), len(fr))])
        try:
            v.append(fn(idx))
        except Exception:
            pass
    v = np.array(v, float); v = v[np.isfinite(v)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def block_perm(vals, n, seed):
    rng = np.random.default_rng(seed); blocks = [fidx[f] for f in fr]
    for _ in range(n):
        order = rng.permutation(len(blocks)); pv = np.concatenate([vals[blocks[o]] for o in order])
        out = np.empty(S); pos = 0
        for b in blocks:
            out[b] = pv[pos:pos + len(b)]; pos += len(b)
        yield out


def corr_test(name, y, controls, n_perm=2000, mask=None):
    """Partial Spearman(y, L_pre | controls), franchise bootstrap CI and franchise-block permutation of L_pre (two-sided)."""
    y = y.copy()
    if mask is not None:
        y[~mask] = np.nan
    obs = pspear(y, Lpre, *controls)
    lo, hi = boot(lambda idx: pspear(y[idx], Lpre[idx], *[c[idx] for c in controls]))
    null = np.array([pspear(y, Lp, *controls) for Lp in block_perm(Lpre, n_perm, 38)])
    p = float((np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1))
    log(f"  {name}: partial rho {obs:+.3f} [{lo:+.3f}, {hi:+.3f}] perm p {p:.4f} n {np.isfinite(y).sum()}")
    return dict(rho=obs, lo=lo, hi=hi, p=p, n=int(np.isfinite(y).sum()))


def mean_test(name, d, n=10000):
    ok = np.isfinite(d); obs = d[ok].mean()
    rng = np.random.default_rng(41); fmap = {f: j for j, f in enumerate(fr)}
    sg = rng.choice([-1, 1], size=(n, len(fr)))[:, [fmap[t] for t in team[ok]]]
    p = float((np.sum(np.abs((sg * d[ok]).mean(1)) >= abs(obs)) + 1) / (n + 1))
    lo, hi = boot(lambda idx: np.nanmean(d[idx]))
    log(f"  {name}: mean {obs:+.4f} [{lo:+.4f}, {hi:+.4f}] sign-flip p {p:.4f} n {ok.sum()}")
    return dict(mean=float(obs), lo=lo, hi=hi, p=p, n=int(ok.sum()))


def gcounts(g, tm, prefix):
    if (g, tm) not in tgt.index:
        return np.zeros(8)
    return tgt.loc[(g, tm), [f"{prefix}{k}" for k in range(8)]].to_numpy(float)


def logo_ll(rows):
    """Leave-one-game-out log-loss per possession; rows = list of count vectors over a fixed category set."""
    M = np.array([r for r in rows if r.sum() > 0])
    if len(M) < 3:
        return np.nan
    tot = M.sum(0); K = M.shape[1]; ll = 0.0
    for r in M:
        q = tot - r
        P = 0.995 * q / q.sum() + 0.005 / K
        ll += -(r * np.log(P)).sum()
    return ll / M.sum()


def zone(sh):
    d = sh.dist.fillna(0).to_numpy(); v = sh.value.to_numpy(); y = sh.y.fillna(999).to_numpy()
    z = np.where(v == 3, np.where(y <= 92, 3, 4), np.where(d < 4, 0, np.where(d <= 14, 1, 2)))
    return z


shots["zone"] = zone(shots)
shot_zc = {k: np.bincount(d.zone, minlength=5).astype(float) for k, d in shots.groupby(["gid", "team"])}
MERGE = [0, 1, 1, 3, 4, 5, 6, 1]; keep = [0, 1, 3, 4, 5, 6]
Mt = np.zeros((8, 6))
for k, t in enumerate(MERGE):
    Mt[k, keep.index(t)] = 1


def ini_rows(games, tm, cats):
    out = []
    for g in games:
        d = ini_g.get((g, tm), {})
        v = np.zeros(len(cats) + 1)
        for p, n in d.items():
            v[cats.get(p, len(cats))] += n
        out.append(v)
    return out


# ================================================================== S1 predictability
log("S1: leave-one-game-out forecastability, pre (most recent L games) vs spell (first L games)")
rows = []
for i, s in enumerate(spells):
    tm = s["meta"]["team"]; L = min(len(s["spell"]), len(s["pre"]))
    pg, sg = s["pre"][-L:], s["spell"][:L]
    r = dict(L_games=L)
    for lab, pref, tf in [("all", "n", None), ("hi", "h", None), ("excl", "x", None), ("coll", "n", Mt)]:
        a = [gcounts(g, tm, pref) for g in pg]; b = [gcounts(g, tm, pref) for g in sg]
        if tf is not None:
            a = [v @ tf for v in a]; b = [v @ tf for v in b]
        r[f"dPred_{lab}"] = logo_ll(b) - logo_ll(a)
    r["dPred_zone"] = logo_ll([shot_zc.get((g, tm), np.zeros(5)) for g in sg]) - \
                      logo_ll([shot_zc.get((g, tm), np.zeros(5)) for g in pg])
    cats = {}
    for g in pg + sg:
        for p in ini_g.get((g, tm), {}):
            cats.setdefault(p, len(cats))
    r["dPred_ini"] = logo_ll(ini_rows(sg, tm, cats)) - logo_ll(ini_rows(pg, tm, cats))
    def desc(games):
        M = np.array([gcounts(g, tm, "n") for g in games]); tot = M.sum(0); P = tot / tot.sum()
        ent = -(P[P > 0] * np.log(P[P > 0])).sum()
        iv = np.zeros(0); hh = {}
        for g in games:
            for p, n in ini_g.get((g, tm), {}).items():
                hh[p] = hh.get(p, 0) + n
        h = np.array(list(hh.values()), float); hhi = ((h / h.sum()) ** 2).sum()
        js = []
        for a_, b_ in zip(M[:-1], M[1:]):
            if a_.sum() and b_.sum():
                pa, pb = a_ / a_.sum(), b_ / b_.sum(); mm = (pa + pb) / 2
                kl = lambda x, y: (x[x > 0] * np.log(x[x > 0] / y[x > 0])).sum()
                js.append(0.5 * kl(pa, mm) + 0.5 * kl(pb, mm))
        return ent, hhi, np.mean(js)
    e0, h0, j0 = desc(pg); e1, h1, j1 = desc(sg)
    r.update(d_entropy=e1 - e0, d_hhi=h1 - h0, d_js=j1 - j0)
    rows.append(r)
s1 = pd.DataFrame(rows)
ctrl = [X[:, 0], s1.L_games.to_numpy(float)]
R["S1"] = {}
R["S1"]["all"] = corr_test("S1 dPred (all labels)", s1.dPred_all.to_numpy(), ctrl)
for y in (22, 23, 24):
    R["S1"][f"season_{y}"] = corr_test(f"S1 dPred 20{y}-{y+1}", s1.dPred_all.to_numpy(), ctrl, mask=(yy == y))
R["S1"]["conf_ge_075"] = corr_test("S1 dPred conf >= 0.75", s1.dPred_hi.to_numpy(), ctrl)
R["S1"]["excl_035_048"] = corr_test("S1 dPred excluding conf 0.35/0.48", s1.dPred_excl.to_numpy(), ctrl)
R["S1"]["collapsed"] = corr_test("S1 dPred collapsed taxonomy", s1.dPred_coll.to_numpy(), ctrl)
R["S1"]["shot_zone"] = corr_test("S1 label-free: shot zones", s1.dPred_zone.to_numpy(), ctrl)
R["S1"]["initiator"] = corr_test("S1 label-free: initiator identity", s1.dPred_ini.to_numpy(), ctrl)
regc = [c for c in prim.columns if c.startswith("d_") and c not in ("d_P1", "d_P2")]
for c in regc:
    log(f"    regime {c}: rho with L_pre {stats.spearmanr(prim[c], Lpre)[0]:+.3f}")
R["S1"]["regime_adjusted"] = corr_test("S1 dPred with regime-shift covariates", s1.dPred_all.to_numpy(),
                                       ctrl + [prim[c].to_numpy(float) for c in regc])
for c in ["d_entropy", "d_hhi", "d_js"]:
    log(f"    descriptor {c}: mean {s1[c].mean():+.4f}, rho with L_pre {stats.spearmanr(s1[c], Lpre)[0]:+.3f}")
main = R["S1"]["all"]
sgn = np.sign(main["rho"])
passed = (main["lo"] > 0 or main["hi"] < 0) and main["p"] < 0.05 \
    and all(np.sign(R["S1"][f"season_{y}"]["rho"]) == sgn for y in (22, 23, 24)) \
    and np.sign(R["S1"]["collapsed"]["rho"]) == sgn \
    and (np.sign(R["S1"]["shot_zone"]["rho"]) == sgn or np.sign(R["S1"]["initiator"]["rho"]) == sgn)
R["S1"]["pass"] = bool(passed)
log(f"  S1 pass rule: {passed}")

# ================================================================== S2 early film
log("S2: Dirichlet updates with the first k = 1..5 spell games, scored on the same evaluation set")
Ne = np.array([sum(gcounts(g, s["meta"]["team"], "n") for g in s["eval"]) for s in spells])
Ek = np.array([[sum(gcounts(g, s["meta"]["team"], "n") for g in s["early"][:k]) for k in range(1, 6)] for s in spells])
KAP = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]


def ll_rows(P, Nn):
    return -(Nn * np.log(P)).sum(1) / Nn.sum(1)


def upd(F, k, kap):
    c = Ek[:, k - 1]
    return (kap * F + c) / (kap + c.sum(1, keepdims=True))


R["S2"] = {}
gains = {}
for prior in ["F2", "F3"]:
    F = PR[prior]; base = ll_rows(F, Ne)
    kap_s = np.zeros(S)
    for f in fr:
        tr = team != f
        best = min(KAP, key=lambda kp: np.mean([ll_rows(upd(F, k, kp), Ne)[tr].mean() for k in range(1, 6)]))
        kap_s[team == f] = best
    for k in range(1, 6):
        Uk = np.array([upd(F[i:i + 1], k, kap_s[i])[0] if False else
                       (kap_s[i] * F[i] + Ek[i, k - 1]) / (kap_s[i] + Ek[i, k - 1].sum()) for i in range(S)])
        gains[(prior, k)] = ll_rows(Uk, Ne)
        g = base - gains[(prior, k)]
        R["S2"][f"{prior}_k{k}"] = dict(mean_gain=float(g.mean()),
                                        rho_L=pspear(g, Lpre, Ek[:, k - 1].sum(1)))
        log(f"  prior {prior}, k={k}: kappa median {np.median(kap_s):.0f}, mean gain {g.mean():+.5f}, "
            f"partial rho(gain, L_pre | possessions seen) {R['S2'][f'{prior}_k{k}']['rho_L']:+.3f}")
for k in range(1, 6):
    R["S2"][f"F3_minus_F2_k{k}"] = mean_test(f"S2 LL(U_k from F2) - LL(U_k from F3), k={k}",
                                             gains[("F2", k)] - gains[("F3", k)], n=2000)
log("S2 T3: initiator distribution, prior = pre-absence initiator shares with the absent player removed")
t3 = np.zeros((S, 6)); t3_k = {}
pri = []
for s in spells:
    tm = s["meta"]["team"]; cats = {}
    for g in s["pre"] + s["spell"]:
        for p in ini_g.get((g, tm), {}):
            cats.setdefault(p, len(cats))
    pr = sum(ini_rows(s["pre"], tm, cats))
    pr[cats.get(s["meta"]["player_id"], len(cats))] = 0 if s["meta"]["player_id"] in cats else pr[len(cats)]
    K = len(pr); P0 = 0.995 * pr / pr.sum() + 0.005 / K
    ev = sum(ini_rows(s["eval"], tm, cats)); ek = [sum(ini_rows(s["early"][:k], tm, cats)) for k in range(1, 6)]
    pri.append((P0, ev, ek))
kap3 = np.zeros(S)
for f in fr:
    tr = np.where(team != f)[0]
    def tl(kp):
        return np.mean([-(ev * np.log((kp * P0 + ek[k]) / (kp + ek[k].sum()))).sum() / ev.sum()
                        for j in tr for (P0, ev, ek) in [pri[j]] for k in range(5)])
    kap3[team == f] = min(KAP, key=tl)
base3 = np.array([-(ev * np.log(P0)).sum() / ev.sum() for P0, ev, ek in pri])
for k in range(1, 6):
    llk = np.array([-(ev * np.log((kap3[j] * P0 + ek[k - 1]) / (kap3[j] + ek[k - 1].sum()))).sum() / ev.sum()
                    for j, (P0, ev, ek) in enumerate(pri)])
    g = base3 - llk
    R["S2"][f"T3_k{k}"] = dict(mean_gain=float(g.mean()), rho_L=pspear(g, Lpre, Ek[:, k - 1].sum(1)))
    log(f"  T3 k={k}: mean gain {g.mean():+.5f}, partial rho(gain, L_pre) {R['S2'][f'T3_k{k}']['rho_L']:+.3f}")

# ================================================================== S3 efficiency
log("S3: efficiency changes (label-free outcomes)")
gm = pd.read_parquet(os.path.join(TMP, "games.parquet"))
gm["d"] = pd.to_datetime(gm.date, errors="coerce"); gm = gm[gm.d.notna() & gm.gid.str.startswith("002")]
gm = gm.drop_duplicates("gid")
gm["yy"] = gm.gid.str[3:5].astype(int)
long = pd.concat([gm.assign(team=gm.home, opp=gm.away, home_=1), gm.assign(team=gm.away, opp=gm.home, home_=0)])
long = long[["gid", "d", "yy", "team", "opp", "home_"]].sort_values(["team", "d"])
long["rest"] = long.groupby(["team", "yy"]).d.diff().dt.days.clip(upper=4).fillna(4)
e2 = eff.reset_index().rename(columns={"off": "team"})
long = long.merge(e2[["gid", "team", "opp_poss", "opp_pts"]], on=["gid", "team"], how="left")
long = long.drop_duplicates(["gid", "team"]).sort_values(["team", "d"])
long["cum_pts"] = long.groupby(["team", "yy"]).opp_pts.transform(lambda s: s.fillna(0).cumsum().shift(1))
long["cum_pos"] = long.groupby(["team", "yy"]).opp_poss.transform(lambda s: s.fillna(0).cumsum().shift(1))
long["cum_n"] = long.groupby(["team", "yy"]).cumcount()
lg = (long.opp_pts.sum() / long.opp_poss.sum())
long["def_ppp_prior"] = np.where(long.cum_n >= 5, long.cum_pts / long.cum_pos.replace(0, np.nan), lg)
oppstr = long.set_index(["gid", "team"]).def_ppp_prior.to_dict()
ctx = long.set_index(["gid", "team"])[["opp", "home_", "rest"]].to_dict("index")
shots["season"] = shots.gid.str[3:5]
shots["dbin"] = pd.cut(shots.dist.fillna(0), [-1, 3, 9, 15, 22, 25, 29, 200], labels=False)
mk = shots.groupby(["season", "value", "dbin"]).made.mean().rename("pm").reset_index()
shots = shots.merge(mk, on=["season", "value", "dbin"], how="left")
shots["xpts"] = shots.pm * shots.value; shots["apts"] = shots.made * shots.value
shg = shots.groupby(["gid", "team"]).agg(n=("value", "size"), x=("xpts", "sum"), a=("apts", "sum")).to_dict("index")


def window_eff(games, tm):
    P = T = F = pts = 0; ns = xs = as_ = 0; op = hm = rs = []
    op, hm, rs = [], [], []
    for g in games:
        if (g, tm) in eff.index:
            e = eff.loc[(g, tm)]; P += e.poss; pts += e.pts; T += e.tov; F += e.ftp
        if (g, tm) in shg:
            ns += shg[(g, tm)]["n"]; xs += shg[(g, tm)]["x"]; as_ += shg[(g, tm)]["a"]
        c = ctx.get((g, tm))
        if c:
            op.append(oppstr.get((g, c["opp"]), lg)); hm.append(c["home_"]); rs.append(c["rest"])
    return dict(ppp=pts / P, tov=T / P, ftr=F / P, xps=xs / ns, resid=(as_ - xs) / ns,
                opp=np.mean(op), home=np.mean(hm), rest=np.mean(rs))


s3 = []
for s in spells:
    a, b = window_eff(s["pre"], s["meta"]["team"]), window_eff(s["eval"], s["meta"]["team"])
    s3.append({f"d_{k}": b[k] - a[k] for k in a})
s3 = pd.DataFrame(s3)
R["S3"] = {}
cov = [X[:, j] for j in range(X.shape[1])] + [s3.d_opp.to_numpy(), s3.d_home.to_numpy(), s3.d_rest.to_numpy()]
for o in ["d_ppp", "d_tov", "d_ftr", "d_xps", "d_resid"]:
    R["S3"][o] = corr_test(f"S3 {o} (partial on x_conv, opponent, home, rest)", s3[o].to_numpy(), cov)
    log(f"      raw mean change {s3[o].mean():+.4f}")
log("S3 robustness: player-season pool, present vs absent games (season L, look-ahead, not time-ordered)")
ts, names = load_data()
loads = pd.read_csv(SI_OUT + r"\fragility_full_loads.csv", dtype={"player_id": str})
loads["player_id"] = loads.player_id.str.replace(r"\.0$", "", regex=True)
loads = loads[loads.yy.isin([22, 23, 24])]
pr_rows = []
for r in loads.itertuples(index=False):
    t = ts.get((r.tri, int(r.yy)))
    if t is None:
        continue
    kn = [g for g in t["games"] if t["known"][g]]
    ab = [g for g in kn if r.player_id not in t["present"][g]]
    pr_ = [g for g in kn if r.player_id in t["present"][g]]
    if len(ab) < 15 or len(pr_) < 20:
        continue
    def bsum(gs):
        B = np.zeros((len(t["pids"]), 8))
        for g in gs:
            if g in t["G"]:
                B += t["G"][g]
        return B
    if not (inclusion_ok(bsum(ab)) and inclusion_ok(bsum(pr_))):
        continue
    ea, ep = window_eff(ab, r.tri), window_eff(pr_, r.tri)
    pr_rows.append(dict(team=r.tri, L=r.Lcos, d_ppp=ea["ppp"] - ep["ppp"], d_opp=ea["opp"] - ep["opp"]))
pp = pd.DataFrame(pr_rows)
rho_pool = pspear(pp.d_ppp.to_numpy(), pp.L.to_numpy(), pp.d_opp.to_numpy())
R["S3"]["pool"] = dict(n=len(pp), rho=rho_pool)
log(f"  pool N={len(pp)}: partial rho(L_season, dPPP | d_opp) {rho_pool:+.3f}")

# ================================================================== S4 attention
log("S4: defensive attention from matchup files")
mtg = mt.groupby(["gid", "off_team", "off_pid"]).agg(sec=("sec", "sum"), sw=("switches", "sum")).reset_index()
mtt = mtg.groupby(["gid", "off_team"]).sec.sum().to_dict()
mtp = {k: dict(zip(d.off_pid, d.sec)) for k, d in mtg.groupby(["gid", "off_team"])}


def att(games, tm):
    tot, per = 0.0, {}
    for g in games:
        tot += mtt.get((g, tm), 0)
        for p, v in mtp.get((g, tm), {}).items():
            per[p] = per.get(p, 0) + v
    return {p: v / tot for p, v in per.items()} if tot > 0 else {}


def ishare(s, games):
    B = np.zeros((len(s["pids"]), 8))
    for g in games:
        if g in s["G"]:
            B += s["G"][g]
    rs = B.sum(1)
    return rs / rs.sum(), rs


s4 = []
for s in spells:
    tm, p = s["meta"]["team"], s["meta"]["player_id"]
    a0, a1, ae = att(s["pre"], tm), att(s["eval"], tm), att(s["early"], tm)
    i0, r0 = ishare(s, s["pre"]); i1, r1 = ishare(s, s["eval"]); ie, _ = ishare(s, s["early"])
    tm8 = [k for k, q in enumerate(s["pids"]) if q != p and (r0[k] >= 20 or r1[k] >= 20)]
    if len(tm8) < 5 or not a0 or not a1:
        s4.append(dict(r_att=np.nan, r_conv=np.nan)); continue
    di = np.array([i1[k] - i0[k] for k in tm8])
    da = np.array([a1.get(s["pids"][k], 0) - a0.get(s["pids"][k], 0) for k in tm8])
    dae = np.array([ae.get(s["pids"][k], 0) - a0.get(s["pids"][k], 0) for k in tm8])
    s4.append(dict(r_att=stats.spearmanr(di, da)[0], r_conv=stats.spearmanr(dae, da)[0] if ae else np.nan,
                   n_tm=len(tm8)))
s4 = pd.DataFrame(s4)
R["S4"] = {}
R["S4"]["r_att"] = mean_test("S4 within-team rho(change in initiation share, change in attention share)", s4.r_att.to_numpy(), n=2000)
R["S4"]["r_conv"] = mean_test("S4 convergence: rho(attention change in games 1-5, games 6+)", s4.r_conv.to_numpy(), n=2000)
R["S4"]["mod_att"] = corr_test("S4 moderation: rho_att vs L_pre", s4.r_att.to_numpy(), [])
R["S4"]["mod_conv"] = corr_test("S4 moderation: convergence vs L_pre", s4.r_conv.to_numpy(), [])
ok = np.isfinite(s4.r_att.to_numpy())
R["S4"]["exploratory_ppp"] = float(stats.spearmanr(s4.r_att[ok], s3.d_ppp[ok])[0])
log(f"  exploratory (confounded): Spearman(rho_att, change in PPP) {R['S4']['exploratory_ppp']:+.3f}")

# ================================================================== D1
log("D1: which relationships change; predicted vs unexpected; within-spell stability")
has = np.array([g["Ueval"] is not None for g in geo])
Upre = np.array([g["Upre"] for g in geo]); Uloo = np.array([g["Uloo"] for g in geo])
Uev = np.array([g["Ueval"] if g["Ueval"] is not None else np.full(28, np.nan) for g in geo])
realized = Uev - Upre; pred = Uloo - Upre
med = np.median(Lpre[has])
hi_c = np.nanmean(np.abs(realized[has & (Lpre >= med)]), 0); lo_c = np.nanmean(np.abs(realized[has & (Lpre < med)]), 0)
cell = pd.DataFrame(dict(cell=CELL_NAMES, mean_abs_change_highL=hi_c, mean_abs_change_lowL=lo_c)).sort_values(
    "mean_abs_change_highL", ascending=False)
cell.to_csv(os.path.join(HERE, "d1_cells.csv"), index=False)
log("  largest mean absolute cell changes, high-L spells:\n" + cell.head(6).round(4).to_string(index=False))
cosrp = np.array([r @ q / (np.linalg.norm(r) * np.linalg.norm(q)) if h else np.nan for r, q, h in zip(realized, pred, has)])
unexp = 1 - cosrp ** 2
R["D1"] = dict(unexpected_share_median=float(np.nanmedian(unexp)), unexpected_share_mean=float(np.nanmean(unexp)),
               cos_pred_real_mean=float(np.nanmean(cosrp)),
               rho_unexpected_L=float(stats.spearmanr(unexp[has], Lpre[has])[0]),
               rho_cos_L=float(stats.spearmanr(cosrp[has], Lpre[has])[0]))
log(f"  unexpected share median {R['D1']['unexpected_share_median']:.3f}; mean cos(pred, realized) "
    f"{R['D1']['cos_pred_real_mean']:+.3f}; rho(unexpected, L_pre) {R['D1']['rho_unexpected_L']:+.3f}; "
    f"rho(cos, L_pre) {R['D1']['rho_cos_L']:+.3f}")
stab = []
for i, s in enumerate(spells):
    rng = np.random.default_rng([31, i])
    E = s["eval"]; h = len(E) // 2
    pw = s["pre"][-len(E):] if len(s["pre"]) >= len(E) else s["pre"]; hp = len(pw) // 2
    def A(gs):
        B = np.zeros((len(s["pids"]), 8))
        for g in gs:
            if g in s["G"]:
                B += s["G"][g]
        return std_A(B, rng, 100)
    stab.append(cos_dist(A(E[:h]), A(E[h:])) - cos_dist(A(pw[:hp]), A(pw[hp:])))
    if (i + 1) % 50 == 0:
        log(f"    stability {i+1}/{S}")
stab = np.array(stab)
R["D1"]["stability"] = mean_test("D1 within-spell instability (eval halves minus pre halves)", stab, n=2000)
R["D1"]["stability_rho_L"] = float(stats.spearmanr(stab[np.isfinite(stab)], Lpre[np.isfinite(stab)])[0])
log(f"  rho(instability, L_pre) {R['D1']['stability_rho_L']:+.3f}")

out = pd.concat([prim[["team", "yy", "player", "player_id", "L_pre"]], s1, s3, s4], axis=1)
out["unexpected_share"] = unexp; out["cos_pred_real"] = cosrp; out["instability"] = stab
out.to_csv(os.path.join(HERE, "secondary_spell_results.csv"), index=False)
json.dump(R, open(os.path.join(HERE, "secondary_results.json"), "w"), indent=1, default=float)
log("saved secondary_spell_results.csv and secondary_results.json")
