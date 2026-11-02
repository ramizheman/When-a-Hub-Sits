"""Case studies (ANALYSIS_PLAN_REVISED.md Section 9).
Rule fixed before outcomes: the two highest-L_pre spells not among the 11 earlier cases, plus the unused
spells nearest the 50th and 25th percentiles of L_pre."""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CASE = os.path.join(HERE, "..", "case_study")
P = pd.read_csv(os.path.join(HERE, "primary_spell_results.csv"), dtype={"player_id": str})
S = pd.read_csv(os.path.join(HERE, "secondary_spell_results.csv"), dtype={"player_id": str})
prior = pd.concat([pd.read_csv(os.path.join(CASE, f), dtype={"player_id": str})
                   for f in ("selected_cases.csv", "supplementary_cases.csv")])
used = set(zip(prior.team, prior.yy, prior.player_id))
P["key"] = list(zip(P.team, P.yy, P.player_id))
cand = P[~P.key.isin(used)].copy()
top2 = cand.sort_values("L_pre", ascending=False).head(2)
rest = cand.drop(top2.index)
picks = [(r, "highest L_pre not previously studied") for _, r in top2.iterrows()]
for q, lab in ((0.50, "nearest 50th percentile"), (0.25, "nearest 25th percentile")):
    target = P.L_pre.quantile(q)
    j = (rest.L_pre - target).abs().idxmin()
    picks.append((rest.loc[j], f"{lab} (L_pre target {target:.4f})"))
    rest = rest.drop(j)

cols_s = ["dPred_all", "dPred_coll", "dPred_zone", "dPred_ini", "d_ppp", "d_tov", "d_xps", "r_att", "r_conv",
          "unexpected_share", "cos_pred_real", "instability"]
rows = []
for r, why in picks:
    s = S[(S.team == r.team) & (S.yy == r.yy) & (S.player_id == r.player_id)].iloc[0]
    rows.append(dict(player=r.player, team=r.team, season=f"20{r.yy}-{r.yy+1}", rule=why, L_pre=r.L_pre,
                     eval_games=r.n_eval_games, eval_poss=r.n_eval_poss, init_share=r.init_share,
                     LL_F0=r.LL_F0, LL_F1=r.LL_F1, LL_F2=r.LL_F2, LL_F3=r.LL_F3, LL_oracle=r.LL_oracle,
                     d_P1=r.d_P1, dist_G0=r.dist_G0, dist_G1=r.dist_G1, d_P2=r.d_P2, noise=r.noise_med, Y1=r.Y1,
                     d_src_inf=r.d_src_inf, d_conf=r.d_conf_mean, d_untyped=r.d_untyped,
                     **{c: s[c] for c in cols_s}))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(HERE, "cases.csv"), index=False)
pd.set_option("display.width", 250)
print(out.T.to_string())
