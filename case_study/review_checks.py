"""Reviewer checks for the pre-absence analysis (148 spells).

R1 paired bootstrap: rho(L_pre, D_real) - rho(L_season, D_real)
R2 mechanical floor: distance from m pre games to m other pre games with the player's row removed
R3 drift placebo: first half vs second half of the pre-absence window (player present throughout)
R4 top usage tercile, and usage as a control
R5 season-ending spells dropped
R6 absorber baselines: profile match, most minutes, highest initiation volume, same position
R7 minimum pre-absence window of 30 games
"""
import os, pickle, hashlib
import numpy as np
import pandas as pd
from scipy import stats
from case_common import std_A, cos_dist

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(os.environ["TEMP"], "supp_audit", "scout")
SI = r"C:\Users\lisas\OneDrive\Documents\Basketball\Published\Structural Influence\output"
REPS, NNULL = 20, 80

pool = pd.read_csv(os.path.join(HERE, "pool_outcomes_with_confounds.csv"), dtype={"player_id": str})
prim = pd.read_csv(os.path.join(HERE, "..", "opponent_scouting", "primary_spell_results.csv"), dtype={"player_id": str})
spells = pickle.load(open(os.path.join(TMP, "spells.pkl"), "rb"))["spells"]
key = lambda t, y, p: (t, int(y), str(p))
sp_by = {key(s["meta"]["team"], s["meta"]["yy"], s["meta"]["player_id"]): s for s in spells}
d = pool.merge(prim[["team", "yy", "player_id", "usage", "mpg"]], on=["team", "yy", "player_id"], how="left")
assert len(d) == 148 and d.usage.notna().all()


def rk(v):
    return pd.Series(v).rank().to_numpy()


def ps(x, y, *cs):
    x, y = np.asarray(x, float), np.asarray(y, float)
    X = np.column_stack([np.ones(len(x))] + [rk(c) for c in cs])
    e = lambda v: rk(v) - X @ np.linalg.lstsq(X, rk(v), rcond=None)[0]
    return float(stats.pearsonr(e(x), e(y))[0])


def boot(df, fn, n=2000, seed=39):
    rng = np.random.default_rng(seed); fr = df.team.unique()
    blocks = {f: df.index[df.team == f].to_numpy() for f in fr}; v = []
    for _ in range(n):
        idx = np.concatenate([blocks[fr[j]] for j in rng.integers(0, len(fr), len(fr))])
        v.append(fn(df.loc[idx].reset_index(drop=True)))
    return np.percentile(v, [2.5, 97.5])


def perm(df, fn, col, n=2000, seed=38):
    rng = np.random.default_rng(seed); obs = fn(df)
    blocks = [df.index[df.team == f].to_numpy() for f in df.team.unique()]; vals = df[col].to_numpy(); c = 0
    for _ in range(n):
        o = rng.permutation(len(blocks)); pv = np.concatenate([vals[blocks[k]] for k in o])
        new = np.empty(len(df)); pos = 0
        for b in blocks:
            new[b] = pv[pos:pos + len(b)]; pos += len(b)
        d2 = df.copy(); d2[col] = new; c += abs(fn(d2)) >= abs(obs)
    return (c + 1) / (n + 1)


def report(label, df, fn, col="D_real"):
    df = df.reset_index(drop=True)
    lo, hi = boot(df, fn)
    print(f"  {label:58s} n={len(df):3d} fr={df.team.nunique():2d}  {fn(df):+.3f} [{lo:+.3f}, {hi:+.3f}]  perm p={perm(df, fn, col):.4f}",
          flush=True)


size = lambda df: ps(df.L_pred_pre, df.D_real, df.n_spell, df.n_pre)

print("R1 paired comparison, raw Spearman with D_real", flush=True)
sp = lambda a, b: float(stats.spearmanr(a, b)[0])
diff = lambda df: sp(df.L_pred_pre, df.D_real) - sp(df.L_season_lookahead, df.D_real)
ok = d.L_season_lookahead.notna()
dd = d[ok].reset_index(drop=True)
lo, hi = boot(dd, diff)
print(f"  pre {sp(dd.L_pred_pre, dd.D_real):+.3f}, season {sp(dd.L_season_lookahead, dd.D_real):+.3f}, "
      f"difference {diff(dd):+.3f} [{lo:+.3f}, {hi:+.3f}]  n={len(dd)}", flush=True)
sdiff = lambda df: ps(df.L_pred_pre, df.D_real, df.n_spell, df.n_pre) - ps(df.L_season_lookahead, df.D_real, df.n_spell, df.n_pre)
lo, hi = boot(dd, sdiff)
print(f"  size-partial difference {sdiff(dd):+.3f} [{lo:+.3f}, {hi:+.3f}]", flush=True)

print("\nR4 usage", flush=True)
report("size-partial, all spells (reference)", d, size)
report("size-partial, also controlling usage", d, lambda df: ps(df.L_pred_pre, df.D_real, df.n_spell, df.n_pre, df.usage))
t3 = d.usage >= d.usage.quantile(2 / 3)
report("size-partial, top usage tercile", d[t3], size)
print(f"  usage cut {d.usage.quantile(2/3):.3f}; high-load (L_pre>=0.10) in top tercile: {(d[t3].L_pred_pre >= 0.10).sum()} of {(d.L_pred_pre >= 0.10).sum()}; "
      f"Spearman(usage, L_pre) {sp(d.usage, d.L_pred_pre):+.3f}", flush=True)

print("\nR5 season-ending spells", flush=True)
print(f"  season-ending: {int(d.ends_season.sum())} of 148 ({d.ends_season.mean():.0%})", flush=True)
report("size-partial, excluding season-ending spells", d[~d.ends_season.astype(bool)], size)

print("\nR7 pre-absence window length", flush=True)
report("size-partial, pre-absence window >= 30 games", d[d.n_pre >= 30], size)
report("size-partial, pre-absence window >= 40 games", d[d.n_pre >= 40], size)


def Bsum(s, games, drop=None):
    B = np.zeros((len(s["pids"]), 8))
    for g in games:
        if g in s["G"]:
            B += s["G"][g]
    if drop is not None:
        B[drop] = 0
    return B


print("\nR2 mechanical floor and R3 drift placebo (20 replicates each)", flush=True)
mech, drift, drift_null = [], [], []
for i, r in enumerate(d.itertuples(index=False)):
    s = sp_by[key(r.team, r.yy, r.player_id)]
    seed = int(hashlib.md5(f"{r.team}{r.yy}{r.player_id}rev".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng([43, seed])
    pre = np.array(s["pre"]); m = int(r.m); p = s["p_idx"]
    mv = []
    for _ in range(REPS):
        q = rng.permutation(pre)
        mv.append(cos_dist(std_A(Bsum(s, q[:m]), rng, NNULL), std_A(Bsum(s, q[m:2 * m], drop=p), rng, NNULL)))
    mech.append(np.nanmean(mv))
    h = len(pre) // 2; m2 = min(m, h)
    first, second = pre[:h], pre[h:]
    dv = []
    for _ in range(REPS):
        dv.append(cos_dist(std_A(Bsum(s, rng.choice(first, m2, replace=False)), rng, NNULL),
                           std_A(Bsum(s, rng.choice(second, m2, replace=False)), rng, NNULL)))
    drift.append(np.nanmean(dv))
    if (i + 1) % 25 == 0:
        print(f"    {i+1}/148", flush=True)
d["D_mech"] = mech; d["D_drift"] = drift
d["excess_mech"] = d.D_real - d.D_mech
hi_ = d.L_pred_pre >= 0.10
print(f"  mean D_real {d.D_real.mean():.3f}, mechanical floor {d.D_mech.mean():.3f}, drift {d.D_drift.mean():.3f}", flush=True)
print(f"  high-load: D_real {d[hi_].D_real.mean():.3f}, floor {d[hi_].D_mech.mean():.3f}, excess {d[hi_].excess_mech.mean():+.3f};  "
      f"low-load: D_real {d[~hi_].D_real.mean():.3f}, floor {d[~hi_].D_mech.mean():.3f}, excess {d[~hi_].excess_mech.mean():+.3f}", flush=True)
print(f"  share of spells with D_real above floor: {(d.excess_mech > 0).mean():.0%}", flush=True)
report("size-partial rho(L_pre, mechanical floor)", d, lambda df: ps(df.L_pred_pre, df.D_mech, df.n_spell, df.n_pre), "D_mech")
report("size-partial rho(L_pre, D_real minus mechanical floor)", d, lambda df: ps(df.L_pred_pre, df.excess_mech, df.n_spell, df.n_pre), "excess_mech")
report("size-partial rho(L_pre, drift placebo)", d, lambda df: ps(df.L_pred_pre, df.D_drift, df.n_spell, df.n_pre), "D_drift")
report("size-partial rho(L_pre, D_real) controlling drift placebo", d, lambda df: ps(df.L_pred_pre, df.D_real, df.n_spell, df.n_pre, df.D_drift))

print("\nR6 absorber baselines", flush=True)
pg = pd.read_parquet(os.path.join(TMP, "player_game.parquet"))
sec = pg.groupby(["gid", "team", "pid"]).sec.sum().to_dict()
pos = pd.read_csv(SI + r"\player_positions.csv")
loads = pd.read_csv(SI + r"\fragility_full_loads.csv", dtype={"player_id": str})
loads["player_id"] = loads.player_id.str.replace(r"\.0$", "", regex=True)
abbr = dict(zip(zip(loads.tri, loads.yy, loads.player_id), loads.player))
pos_map = {}
for t, y, a, ps_ in zip(pos.tri, pos.yy, pos.abbrev, pos.position):
    pos_map.setdefault((t, int(y), a), set()).add(str(ps_)[0].upper())
hits = {k: [] for k in ["profile", "minutes", "volume", "position"]}; chance = []; n_pos = 0
for r in d.itertuples(index=False):
    s = sp_by[key(r.team, r.yy, r.player_id)]
    p = s["p_idx"]; pre, spell = s["pre"], s["spell"]
    Bp = Bsum(s, pre); top2 = np.argsort(-Bp[p])[:2]
    last5 = set().union(*[s["present"][g] for g in pre[-5:]])
    cand = [k for k, q in enumerate(s["pids"]) if k != p and q in last5 and Bp[k].sum() >= 100]
    if len(cand) < 2:
        continue
    Bs = Bsum(s, spell)
    gain = {k: Bs[k, top2].sum() / len(spell) - Bp[k, top2].sum() / len(pre) for k in cand}
    target = max(gain, key=gain.get)
    v = Bp[p] / np.linalg.norm(Bp[p])
    prof = max(cand, key=lambda k: Bp[k] @ v / np.linalg.norm(Bp[k]))
    mins = {k: sum(sec.get((g, r.team, s["pids"][k]), 0) for g in pre) for k in cand}
    hits["profile"].append(prof == target)
    hits["minutes"].append(max(cand, key=mins.get) == target)
    hits["volume"].append(max(cand, key=lambda k: Bp[k].sum()) == target)
    my_pos = pos_map.get((r.team, int(r.yy), abbr.get((r.team, int(r.yy), r.player_id), "")), set())
    same = [k for k in cand if pos_map.get((r.team, int(r.yy), abbr.get((r.team, int(r.yy), s["pids"][k]), "")), set()) & my_pos]
    if same:
        n_pos += 1
    hits["position"].append(bool(same) and max(same, key=mins.get) == target)
    chance.append(1 / len(cand))
n = len(chance)
print(f"  spells with >= 2 candidates: {n}; mean candidates {np.mean([1/c for c in chance]):.1f}; chance hit rate {np.mean(chance):.0%}", flush=True)
for k, v in hits.items():
    print(f"  {k:9s} hit rate {np.mean(v):.0%} ({sum(v)}/{n})" + (f"  [same-position candidate found in {n_pos}]" if k == "position" else ""), flush=True)
d.to_csv(os.path.join(HERE, "review_checks.csv"), index=False)
print("saved review_checks.csv", flush=True)
