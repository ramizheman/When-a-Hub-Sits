"""Stage 3: co-absence and drift benchmarks (no new standardizations).

co_absence     = sum over teammates of (pre-window initiation share) x max(0, presence rate in pre window
                 minus presence rate in spell). The share of the pre-absence offense that also went missing.
low-load bench = distribution of excess displacement among pool spells with L_pred_pre < 0.10.
                 It contains within-season drift, roster churn, and window design, with no hub removed.
"""
import numpy as np
import pandas as pd
from scipy import stats
from case_common import load_data, B_of

OUT = r"C:\Users\lisas\OneDrive\Documents\Basketball\When a Hub Sits\case_study"
ts, names = load_data()
res = pd.read_csv(OUT + r"\pool_outcomes.csv", dtype={"player_id": str})

co, co_names = [], []
for r in res.itertuples(index=False):
    t = ts[(r.team, int(r.yy))]
    games = t["games"]
    first = pd.Timestamp(r.spell_first).date()
    k0 = next(k for k, g in enumerate(games) if t["date"][g] == first)
    spell = []
    for g in games[k0:]:
        if not t["known"][g]:
            continue
        if r.player_id in t["present"][g]:
            break
        spell.append(g)
    pre = [g for g in games[:k0] if t["known"][g] and r.player_id in t["present"][g]]
    B = B_of(t, pre).sum(axis=1).astype(float)
    p_i = t["pmap"][r.player_id]
    B[p_i] = 0
    share = B / B.sum()
    val, top = 0.0, []
    for j, pid in enumerate(t["pids"]):
        if share[j] == 0:
            continue
        rp = np.mean([pid in t["present"][g] for g in pre])
        rs = np.mean([pid in t["present"][g] for g in spell])
        d = share[j] * max(0.0, rp - rs)
        val += d
        if d >= 0.02:
            top.append(f"{names.get(pid, pid)} ({rp:.0%}->{rs:.0%})")
    co.append(val); co_names.append("; ".join(top))
res["co_absence"] = co
res["co_absent_major"] = co_names
res.to_csv(OUT + r"\pool_outcomes_with_confounds.csv", index=False)

rk = lambda v: pd.Series(v).rank().to_numpy()


def partial(x, y, *cs):
    X = np.column_stack([np.ones(len(x))] + [rk(c) for c in cs])
    e1 = rk(x) - X @ np.linalg.lstsq(X, rk(x), rcond=None)[0]
    e2 = rk(y) - X @ np.linalg.lstsq(X, rk(y), rcond=None)[0]
    return float(stats.pearsonr(e1, e2)[0])


def fr_boot(df, fn, n=2000, seed=39):
    rng = np.random.default_rng(seed)
    blocks = {tm: g.index.to_numpy() for tm, g in df.groupby("team")}
    fr = list(blocks); v = []
    for _ in range(n):
        idx = np.concatenate([blocks[fr[i]] for i in rng.integers(0, len(fr), len(fr))])
        v.append(fn(df.loc[idx].reset_index(drop=True)))
    return np.percentile(v, [2.5, 97.5])


d = res
print(f"co_absence: median {d.co_absence.median():.3f}, P90 {d.co_absence.quantile(.9):.3f}")
print(f"Spearman(co_absence, D_real) = {stats.spearmanr(d.co_absence, d.D_real)[0]:+.3f}")
print(f"Spearman(co_absence, L_pred_pre) = {stats.spearmanr(d.co_absence, d.L_pred_pre)[0]:+.3f}")
f = lambda x: partial(x.L_pred_pre, x.D_real, x.n_spell, x.n_pre, x.co_absence)
lo, hi = fr_boot(d, f)
print(f"partial Spearman(L_pred_pre, D_real | n_spell, n_pre, co_absence) = {f(d):+.3f}  franchise-boot 95% CI [{lo:+.3f}, {hi:+.3f}]")
clean = d[d.co_absence < 0.10].reset_index(drop=True)
g = lambda x: partial(x.L_pred_pre, x.D_real, x.n_spell, x.n_pre)
lo, hi = fr_boot(clean, g)
print(f"spells with co_absence < 0.10: n={len(clean)}, {clean.team.nunique()} franchises; size-partial rho = {g(clean):+.3f}  CI [{lo:+.3f}, {hi:+.3f}]")
low = d[d.L_pred_pre < 0.10]
print(f"low-load spells (L<0.10) n={len(low)}: excess median {low.excess.median():+.3f}, P90 {low.excess.quantile(.9):+.3f}, P95 {low.excess.quantile(.95):+.3f}")

cases = pd.concat([pd.read_csv(OUT + r"\selected_cases.csv", dtype={"player_id": str}).assign(set="primary"),
                   pd.read_csv(OUT + r"\supplementary_cases.csv", dtype={"player_id": str}).assign(set="supplementary")])
rows = []
for c in cases.itertuples(index=False):
    rr = d[(d.player_id == c.player_id) & (d.team == c.team) & (d.yy == c.yy)].iloc[0]
    ref = low[~((low.player_id == c.player_id) & (low.team == c.team) & (low.yy == c.yy))]
    rows.append(dict(player=c.player, team=c.team, season=c.season, L=round(rr.L_pred_pre, 3),
                     excess=round(rr.excess, 3), pctile_vs_low_load=round(float((ref.excess < rr.excess).mean()), 2),
                     co_absence=round(rr.co_absence, 3), co_absent=rr.co_absent_major))
out = pd.DataFrame(rows)
out.to_csv(OUT + r"\case_confounds.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
print(out.to_string(index=False))
