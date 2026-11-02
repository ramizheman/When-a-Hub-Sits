"""Stage 1: build the eligible pool of pre-absence forecasts and fix the case selection.

No outcome from any absence period is computed here. The only use of absence-period data is
eligibility by sample size (spell length and the registered partition inclusion rule).

Eligibility (fixed before any outcome is computed):
  seasons 2022-23 to 2024-25, regular season
  spell     = maximal run of >= 15 consecutive known team games with the player ON_COURT-absent,
              after his first game for that team (registered |G_abs| >= 15)
  pre       = games the player played for that team earlier in the same season, >= 20 games
  player    >= 50 initiations in the pre window (registered Fragility floor, applied to the window)
  inclusion = both pre and spell partitions clear >= 300 initiations and >= 6 players with >= 20
  one spell per player-team-season: the earliest eligible spell

Selection of cases (fixed before any outcome is computed), distinct players:
  the 3 highest pre-absence L_pred spells, then the spells nearest the 90th, 75th, 50th, 25th
  and 10th percentiles of pre-absence L_pred in the eligible pool.
"""
import time, hashlib
import numpy as np
import pandas as pd
from case_common import (load_data, presence_index, find_spells, B_of, std_A, cos_dist,
                         inclusion_ok, PT8, JULY_ROWS)

N_NULL_L = 200
OUT = r"C:\Users\lisas\OneDrive\Documents\Basketball\When a Hub Sits\case_study"

t0 = time.time()
ts, names = load_data()
pidx = presence_index(ts)
print(f"loaded {len(ts)} team-seasons in {time.time()-t0:.1f}s", flush=True)

rows = []
for (team, yy), t in ts.items():
    for pid in t["pids"]:
        for sp in find_spells(ts, team, yy, pid, pidx):
            if len(sp["games"]) < 15:
                continue
            start = sp["games"][0]
            k0 = t["games"].index(start)
            pre = [g for g in t["games"][:k0] if t["known"][g] and pid in t["present"][g]]
            if len(pre) < 20:
                continue
            B_pre = B_of(t, pre)
            p_i = t["pmap"][pid]
            if B_pre[p_i].sum() < 50:
                continue
            if not inclusion_ok(B_pre) or not inclusion_ok(B_of(t, sp["games"])):
                continue
            seed = int(hashlib.md5(f"{team}{yy}{pid}".encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng([17, seed])
            A_pre = std_A(B_pre, rng, N_NULL_L)
            B_loo = B_pre.copy(); B_loo[p_i, :] = 0
            A_loo = std_A(B_loo, rng, N_NULL_L)
            team_init = B_pre.sum()
            own = B_pre[p_i]
            rows.append(dict(
                team=team, yy=yy, season=f"20{yy}-{yy+1}", player_id=pid, player=names.get(pid, pid),
                pre_first=t["date"][pre[0]], pre_last=t["date"][pre[-1]], n_pre=len(pre),
                spell_first=t["date"][sp["games"][0]], spell_last=t["date"][sp["games"][-1]],
                n_spell=len(sp["games"]), unknown_in_spell=sp["unknown"], ends_season=sp["ends_season"],
                pre_player_init=int(own.sum()), pre_team_init=int(team_init),
                pre_init_share=float(own.sum() / team_init),
                L_pred_pre=cos_dist(A_pre, A_loo),
                **{f"pre_mix_{p}": float(own[i] / own.sum()) for i, p in enumerate(PT8)},
            ))
            break   # earliest eligible spell only
print(f"eligible spells: {len(rows)} ({time.time()-t0:.1f}s)", flush=True)

pool = pd.DataFrame(rows).sort_values("L_pred_pre", ascending=False).reset_index(drop=True)

july = pd.read_csv(JULY_ROWS)
july_keys = set(zip(july.player, july.tri, july.yy))
pool["in_july_core"] = [(p, tm, y) in july_keys for p, tm, y in zip(pool.player, pool.team, pool.yy)]

chosen, used = [], set()
for i, r in pool.iterrows():
    if len(chosen) == 3:
        break
    if r.player_id not in used:
        chosen.append((i, "top-3 L_pred")); used.add(r.player_id)
for q in [90, 75, 50, 25, 10]:
    target = np.percentile(pool.L_pred_pre, q)
    order = (pool.L_pred_pre - target).abs().sort_values().index
    for i in order:
        if pool.loc[i, "player_id"] not in used:
            chosen.append((i, f"nearest P{q} L_pred")); used.add(pool.loc[i, "player_id"])
            break

sel = pool.loc[[i for i, _ in chosen]].copy()
sel["selection_reason"] = [why for _, why in chosen]
pool.to_csv(OUT + r"\eligible_pool_pre_absence.csv", index=False)
sel.to_csv(OUT + r"\selected_cases.csv", index=False)
print(f"pool L_pred_pre percentiles: " + ", ".join(
    f"P{q}={np.percentile(pool.L_pred_pre, q):.3f}" for q in [10, 25, 50, 75, 90]))
print(f"pool franchises: {pool.team.nunique()}, July-core overlap in pool: {int(pool.in_july_core.sum())}")
print(sel[["player", "team", "season", "n_pre", "spell_first", "n_spell", "ends_season",
           "pre_init_share", "L_pred_pre", "in_july_core", "selection_reason"]].to_string(index=False))
print(f"done in {time.time()-t0:.1f}s", flush=True)
