"""Stage 2: reveal the absence periods and compare with the pre-absence forecasts fixed in stage 1.

For every eligible spell (pool), balanced realized displacement per Amendment A1 of the registration:
  m       = min(n_spell, floor(n_pre / 2))
  D_real  = mean over reps of 1 - cos(A(m pre games), A(m spell games))
  null    = 1 - cos(A(m pre games), A(m other pre games)), disjoint draws from the pre window only
Every quantity uses only the pre window and the spell. Nothing after the spell is used.

For the selected and supplementary cases, a decomposition:
  predicted change  dpred = A_loo(pre) - A(pre)     (28 cells, pre-absence information)
  realized change   dreal = A(spell)   - A(pre)
  direction match   corr(dpred, dreal), with two benchmarks:
     sampling placebo: corr(dpred, A(pre subset) - A(pre complement))
     specificity:      corr(dreal, dpred of each teammate with >= 50 pre initiations)
  team play-type mix, initiator volume shifts, and a descriptive absorber check.
"""
import time, hashlib, json
import numpy as np
import pandas as pd
from scipy import stats
from case_common import (load_data, B_of, std_A, cos_dist, PT8, IU, CELL_NAMES, SI_OUT)

OUT = r"C:\Users\lisas\OneDrive\Documents\Basketball\When a Hub Sits\case_study"
N_REP, N_NULL_REP, N_NULL_FULL = 40, 80, 300

t0 = time.time()
ts, names = load_data()
pool = pd.read_csv(OUT + r"\eligible_pool_pre_absence.csv", dtype={"player_id": str})
sel = pd.read_csv(OUT + r"\selected_cases.csv", dtype={"player_id": str})
sup = pd.read_csv(OUT + r"\supplementary_cases.csv", dtype={"player_id": str})
print(f"loaded in {time.time()-t0:.1f}s; pool={len(pool)}", flush=True)


def windows(r):
    t = ts[(r.team, int(r.yy))]
    pid = r.player_id
    games = t["games"]
    spell, started = [], False
    first = pd.Timestamp(r.spell_first).date()
    k0 = next(k for k, g in enumerate(games) if t["date"][g] == first)
    for g in games[k0:]:
        if not t["known"][g]:
            continue
        if pid in t["present"][g]:
            break
        spell.append(g)
    pre = [g for g in games[:k0] if t["known"][g] and pid in t["present"][g]]
    return t, pre, spell


def rng_for(r, salt):
    s = int(hashlib.md5(f"{r.team}{r.yy}{r.player_id}{salt}".encode()).hexdigest()[:8], 16)
    return np.random.default_rng([17, s])


def sumB(t, games):
    return B_of(t, games)


# ---------------------------------------------------------------- pool outcomes
import os
POOL_CACHE = OUT + r"\pool_outcomes.csv"
recs = []
for k, r in enumerate(pool.itertuples(index=False) if not os.path.exists(POOL_CACHE) else []):
    t, pre, spell = windows(r)
    assert len(pre) == r.n_pre and len(spell) == r.n_spell, (r.player, len(pre), len(spell))
    rng = rng_for(r, "pool")
    m = min(len(spell), len(pre) // 2)
    pre_a, sp_a = np.array(pre), np.array(spell)
    real_v, null_v = [], []
    for _ in range(N_REP):
        sp_s = rng.choice(pre_a, m, replace=False)
        ss = rng.choice(sp_a, m, replace=False)
        real_v.append(cos_dist(std_A(sumB(t, sp_s), rng, N_NULL_REP), std_A(sumB(t, ss), rng, N_NULL_REP)))
        perm = rng.permutation(pre_a)
        null_v.append(cos_dist(std_A(sumB(t, perm[:m]), rng, N_NULL_REP), std_A(sumB(t, perm[m:2 * m]), rng, N_NULL_REP)))
    real_v, null_v = np.array(real_v, float), np.array(null_v, float)
    real_v, null_v = real_v[np.isfinite(real_v)], null_v[np.isfinite(null_v)]
    D = float(real_v.mean())
    recs.append(dict(player_id=r.player_id, team=r.team, yy=int(r.yy), m=m, D_real=D,
                     null_med=float(np.median(null_v)), null_p95=float(np.percentile(null_v, 95)),
                     null_pctile=float((null_v < D).mean()), excess=D - float(np.median(null_v))))
    if (k + 1) % 20 == 0:
        print(f"  pool {k+1}/{len(pool)} ({time.time()-t0:.0f}s)", flush=True)

if os.path.exists(POOL_CACHE):
    res = pd.read_csv(POOL_CACHE, dtype={"player_id": str})
    print("pool outcomes read from pool_outcomes.csv (delete it to recompute)", flush=True)
else:
    res = pool.merge(pd.DataFrame(recs), on=["player_id", "team", "yy"])
    res["above_p95"] = res.D_real > res.null_p95
    loads = pd.read_csv(SI_OUT + r"\fragility_full_loads.csv", dtype={"player_id": str})
    loads["player_id"] = loads.player_id.str.replace(r"\.0$", "", regex=True)
    res = res.merge(loads[["tri", "yy", "player_id", "Lcos"]].rename(columns={"tri": "team", "Lcos": "L_season_lookahead"}),
                    on=["team", "yy", "player_id"], how="left")
    panel = pd.read_csv(SI_OUT + r"\defensive_reorganizer_panel.csv", dtype={"player_id": str})
    res = res.merge(panel[["player_id", "team", "yy", "role"]].rename(columns={"role": "role_season_lookahead"}),
                    on=["player_id", "team", "yy"], how="left")
    res.to_csv(POOL_CACHE, index=False)


def spearman(x, y):
    return float(stats.spearmanr(x, y)[0])


def partial_spearman(x, y, *cs):
    rk = lambda v: pd.Series(v).rank().to_numpy()
    X = np.column_stack([np.ones(len(x))] + [rk(c) for c in cs])
    e1 = rk(x) - X @ np.linalg.lstsq(X, rk(x), rcond=None)[0]
    e2 = rk(y) - X @ np.linalg.lstsq(X, rk(y), rcond=None)[0]
    return float(stats.pearsonr(e1, e2)[0])


def fr_perm(df, fn, col, n, rng):
    obs = fn(df)
    blocks = [g.index.to_numpy() for _, g in df.groupby("team")]
    vals = df[col].to_numpy()
    cnt = 0
    for _ in range(n):
        order = rng.permutation(len(blocks))
        pool_v = np.concatenate([vals[blocks[o]] for o in order])
        newcol = np.empty(len(df)); pos = 0
        for b in blocks:
            newcol[b] = pool_v[pos:pos + len(b)]; pos += len(b)
        d2 = df.copy(); d2[col] = newcol
        cnt += fn(d2) >= obs
    return obs, (cnt + 1) / (n + 1)


def fr_boot(df, fn, n, rng):
    blocks = {tm: g.index.to_numpy() for tm, g in df.groupby("team")}
    fr = list(blocks); v = []
    for _ in range(n):
        idx = np.concatenate([blocks[fr[i]] for i in rng.integers(0, len(fr), len(fr))])
        v.append(fn(df.loc[idx].reset_index(drop=True)))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


print("\n================ POOL: pre-absence L_pred vs realized displacement ================")
d = res.reset_index(drop=True)
print(f"N={len(d)} spells, {d.team.nunique()} franchises; above own p95: {int(d.above_p95.sum())}/{len(d)} "
      f"({100*d.above_p95.mean():.1f}%), binom p={stats.binomtest(int(d.above_p95.sum()), len(d), 0.05, alternative='greater').pvalue:.2g}; "
      f"mean excess {d.excess.mean():+.4f}")
tests = {
    "raw Spearman(L_pred_pre, D_real)": lambda x: spearman(x.L_pred_pre, x.D_real),
    "size-partial (n_spell, n_pre)": lambda x: partial_spearman(x.L_pred_pre, x.D_real, x.n_spell, x.n_pre),
    "Spearman(L_pred_pre, excess)": lambda x: spearman(x.L_pred_pre, x.excess),
}
for lab, fn in (tests.items() if not os.environ.get("CASES_ONLY") else []):
    col = "D_real" if "excess" not in lab else "excess"
    o, p = fr_perm(d, fn, col, 2000, np.random.default_rng(38))
    lo, hi = fr_boot(d, fn, 2000, np.random.default_rng(39))
    print(f"  {lab:38s} rho={o:+.3f}  franchise perm p={p:.4f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
dd = d[d.L_season_lookahead.notna()].reset_index(drop=True)
print(f"  look-ahead comparison (n={len(dd)}): Spearman(L_season, D_real)={spearman(dd.L_season_lookahead, dd.D_real):+.3f} "
      f"vs Spearman(L_pred_pre, D_real)={spearman(dd.L_pred_pre, dd.D_real):+.3f}; "
      f"Spearman(L_pred_pre, L_season)={spearman(dd.L_pred_pre, dd.L_season_lookahead):+.3f}")
hi_ = d[d.L_pred_pre >= 0.10]; lo_ = d[d.L_pred_pre < 0.10]
print(f"  L_pred_pre>=0.10: n={len(hi_)}, above p95 {int(hi_.above_p95.sum())}/{len(hi_)}, mean excess {hi_.excess.mean():+.4f}")
print(f"  L_pred_pre< 0.10: n={len(lo_)}, above p95 {int(lo_.above_p95.sum())}/{len(lo_)}, mean excess {lo_.excess.mean():+.4f}", flush=True)


# ---------------------------------------------------------------- case decomposition
def team_rates(t, games):
    B = sumB(t, games)
    return B / max(len(games), 1)


cases = pd.concat([sel.assign(set="primary"), sup.assign(set="supplementary")], ignore_index=True)
case_out = []
for r in cases.itertuples(index=False):
    t, pre, spell = windows(r)
    rng = rng_for(r, "case")
    p_i = t["pmap"][r.player_id]
    B_pre, B_sp = sumB(t, pre), sumB(t, spell)
    B_loo = B_pre.copy(); B_loo[p_i] = 0
    A_pre = std_A(B_pre, rng, N_NULL_FULL)
    A_loo = std_A(B_loo, rng, N_NULL_FULL)
    A_sp = std_A(B_sp, rng, N_NULL_FULL)
    # Standardized cells scale with sqrt(sample size); every comparison uses unit-length 28-vectors,
    # the same normalization the cosine distance applies.
    u = lambda A: A[IU] / np.linalg.norm(A[IU])
    dpred = u(A_loo) - u(A_pre)
    dreal = u(A_sp) - u(A_pre)
    dir_corr = float(np.corrcoef(dpred, dreal)[0, 1])

    s = min(len(spell), len(pre) // 2)
    plac = []
    pre_a = np.array(pre)
    for _ in range(30):
        perm = rng.permutation(pre_a)
        Aa = std_A(sumB(t, perm[:s]), rng, 120); Ab = std_A(sumB(t, perm[s:]), rng, 120)
        if Aa is not None and Ab is not None:
            plac.append(float(np.corrcoef(dpred, u(Aa) - u(Ab))[0, 1]))
    plac = np.array(plac)

    mates = [j for j in range(len(t["pids"])) if j != p_i and B_pre[j].sum() >= 50]
    mate_corr = []
    for j in mates:
        Bj = B_pre.copy(); Bj[j] = 0
        Aj = std_A(Bj, rng, 150)
        mate_corr.append((names.get(t["pids"][j], t["pids"][j]), float(np.corrcoef(u(Aj) - u(A_pre), dreal)[0, 1])))
    mate_vals = np.array([c for _, c in mate_corr])
    spec_rank = int((mate_vals >= dir_corr).sum()) + 1

    sp_init = B_sp.sum(axis=1)
    pre_init = B_pre.sum(axis=1)
    gone = (sp_init == 0) & (pre_init > 0)
    gone[p_i] = False
    turnover_pre_share = float(pre_init[gone].sum() / pre_init.sum())
    gone_names = [names.get(t["pids"][j]) for j in np.argsort(-pre_init) if gone[j] and pre_init[j] / pre_init.sum() >= 0.03]
    newcomer_spell_share = float(sp_init[pre_init == 0].sum() / sp_init.sum())
    k0 = t["games"].index(spell[0])
    last5 = [g for g in t["games"][:k0] if t["known"][g]][-5:]
    on_roster = set().union(*[t["present"][g] for g in last5])

    cells = pd.DataFrame({"cell": CELL_NAMES, "A_pre": A_pre[IU], "A_loo": A_loo[IU], "A_spell": A_sp[IU],
                          "u_pre": u(A_pre), "u_loo": u(A_loo), "u_spell": u(A_sp),
                          "pred_change": dpred, "real_change": dreal})
    cells.to_csv(OUT + rf"\cells_{r.player.replace('. ', '_').replace(' ', '_')}_{r.team}{r.yy}.csv", index=False)

    mix_pre = B_pre.sum(axis=0) / B_pre.sum()
    mix_sp = B_sp.sum(axis=0) / B_sp.sum()
    own = B_pre[p_i]
    own_share_of_type = own / np.maximum(B_pre.sum(axis=0), 1)
    rp, rs = team_rates(t, pre), team_rates(t, spell)
    gain = rs - rp
    top_types = list(np.argsort(-own)[:2])
    mate_tab = []
    for j in range(len(t["pids"])):
        if j == p_i or (B_pre[j].sum() == 0 and B_sp[j].sum() == 0):
            continue
        mate_tab.append(dict(player=names.get(t["pids"][j], t["pids"][j]),
                             pre_per_game=float(rp[j].sum()), spell_per_game=float(rs[j].sum()),
                             gain_per_game=float(gain[j].sum()),
                             gain_top_types=float(gain[j, top_types].sum()),
                             in_pre=bool(B_pre[j].sum() > 0)))
    mate_df = pd.DataFrame(mate_tab).sort_values("gain_per_game", ascending=False)

    own_vec = own / own.sum()
    cand = []
    for j in range(len(t["pids"])):
        if j == p_i or B_pre[j].sum() < 100 or t["pids"][j] not in on_roster:
            continue
        v = B_pre[j] / B_pre[j].sum()
        cand.append((names.get(t["pids"][j]), float(own_vec @ v / (np.linalg.norm(own_vec) * np.linalg.norm(v))),
                     float(gain[j, top_types].sum())))
    cand.sort(key=lambda x: -x[1])
    real_absorber = mate_df.sort_values("gain_top_types", ascending=False).iloc[0]

    rr = res[(res.player_id == r.player_id) & (res.team == r.team) & (res.yy == r.yy)].iloc[0]
    out = dict(
        set=r.set, player=r.player, team=r.team, season=r.season, selection_reason=r.selection_reason,
        pre_first=r.pre_first, pre_last=r.pre_last, n_pre=len(pre), spell_first=r.spell_first,
        spell_last=r.spell_last, n_spell=len(spell), ends_season=bool(r.ends_season),
        unknown_in_spell=int(r.unknown_in_spell), in_july_core=bool(r.in_july_core),
        pre_player_init=int(own.sum()), pre_init_share=float(own.sum() / B_pre.sum()),
        spell_team_init=int(B_sp.sum()),
        L_pred_pre=float(r.L_pred_pre), L_pred_pool_pctile=float((pool.L_pred_pre <= r.L_pred_pre).mean()),
        L_season_lookahead=rr.L_season_lookahead, role_season_lookahead=rr.role_season_lookahead,
        m=int(rr.m), D_real=float(rr.D_real), null_med=float(rr.null_med), null_p95=float(rr.null_p95),
        null_pctile=float(rr.null_pctile), excess=float(rr.excess), above_p95=bool(rr.above_p95),
        excess_pool_pctile=float((res.excess <= rr.excess).mean()),
        D_full_unbalanced=cos_dist(A_pre, A_sp), L_pred_full_recomputed=cos_dist(A_pre, A_loo),
        dir_corr=dir_corr, placebo_mean=float(plac.mean()), placebo_p95=float(np.percentile(plac, 95)),
        dir_corr_vs_placebo_pctile=float((plac < dir_corr).mean()),
        specificity_rank=spec_rank, n_teammates_checked=len(mates),
        best_teammate_match=max(mate_corr, key=lambda x: x[1]) if mate_corr else None,
        own_mix={PT8[i]: round(float(own_vec[i]), 3) for i in range(8)},
        own_share_of_team_type={PT8[i]: round(float(own_share_of_type[i]), 3) for i in range(8)},
        team_mix_pre={PT8[i]: round(float(mix_pre[i]), 3) for i in range(8)},
        team_mix_spell={PT8[i]: round(float(mix_sp[i]), 3) for i in range(8)},
        top_types=[PT8[i] for i in top_types],
        turnover_pre_share=turnover_pre_share, departed_major=gone_names,
        newcomer_spell_share=newcomer_spell_share,
        pred_cells_top=cells.reindex(cells.pred_change.abs().sort_values(ascending=False).index).head(5)[
            ["cell", "u_pre", "pred_change", "real_change"]].round(3).values.tolist(),
        real_cells_top=cells.reindex(cells.real_change.abs().sort_values(ascending=False).index).head(5)[
            ["cell", "u_pre", "pred_change", "real_change"]].round(3).values.tolist(),
        top5_overlap=len(set(cells.reindex(cells.pred_change.abs().sort_values(ascending=False).index).head(5).cell)
                         & set(cells.reindex(cells.real_change.abs().sort_values(ascending=False).index).head(5).cell)),
        teammate_gainers=mate_df.head(5).round(2).values.tolist(),
        teammate_losers=mate_df.tail(3).round(2).values.tolist(),
        pre_absorber_candidates=[(a, round(b, 3), round(c, 2)) for a, b, c in cand[:3]],
        realized_top_type_absorber=(real_absorber.player, round(float(real_absorber.gain_top_types), 2),
                                    bool(real_absorber.in_pre)),
    )
    case_out.append(out)
    print(f"\n######## {r.set.upper()}: {r.player} {r.team} {r.season} ({time.time()-t0:.0f}s)")
    for kk, vv in out.items():
        print(f"  {kk}: {vv}")

with open(OUT + r"\case_results.json", "w") as f:
    json.dump(case_out, f, indent=1, default=str)
print(f"\ndone in {time.time()-t0:.1f}s", flush=True)
