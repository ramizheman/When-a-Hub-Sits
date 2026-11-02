"""Follow-ups to review_checks.py: intervals on the floor decomposition, and a test of the minutes explanation for absorption."""
import os, pickle
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(os.environ["TEMP"], "supp_audit", "scout")
d = pd.read_csv(os.path.join(HERE, "review_checks.csv"), dtype={"player_id": str})
hi = d.L_pred_pre >= 0.10


def boot(fn, n=2000, seed=39):
    rng = np.random.default_rng(seed); fr = d.team.unique()
    blocks = {f: d.index[d.team == f].to_numpy() for f in fr}
    v = [fn(d.loc[np.concatenate([blocks[fr[j]] for j in rng.integers(0, len(fr), len(fr))])]) for _ in range(n)]
    return np.nanpercentile(v, [2.5, 97.5])


print(f"mean null median {d.null_med.mean():.3f}; mean excess over own null {d.excess.mean():+.3f}")
for lab, col in [("D_real", "D_real"), ("floor", "D_mech"), ("D_real - floor", "excess_mech")]:
    f = lambda x, c=col: x.loc[x.L_pred_pre >= 0.10, c].mean() - x.loc[x.L_pred_pre < 0.10, c].mean()
    lo, up = boot(f)
    print(f"{lab:16s} high {d.loc[hi, col].mean():.3f}  low {d.loc[~hi, col].mean():.3f}  diff {f(d):+.3f} [{lo:+.3f}, {up:+.3f}]")
print(f"high-load spells above floor: {(d.loc[hi, 'excess_mech'] > 0).sum()} of {hi.sum()}; low-load: {(d.loc[~hi, 'excess_mech'] > 0).mean():.0%}")
share = (d.D_mech / d.D_real)
print(f"floor as share of D_real: median {share.median():.0%}, high-load {share[hi].median():.0%}")

spells = pickle.load(open(os.path.join(TMP, "spells.pkl"), "rb"))["spells"]
sp_by = {(s["meta"]["team"], int(s["meta"]["yy"]), str(s["meta"]["player_id"])): s for s in spells}
pg = pd.read_parquet(os.path.join(TMP, "player_game.parquet"))
sec = pg.groupby(["gid", "team", "pid"]).sec.sum().to_dict()


def Bsum(s, games):
    B = np.zeros((len(s["pids"]), 8))
    for g in games:
        if g in s["G"]:
            B += s["G"][g]
    return B


hit_gain, hit_gain_hi, chance = [], [], []
for r in d.itertuples(index=False):
    s = sp_by[(r.team, int(r.yy), r.player_id)]
    p = s["p_idx"]; pre, spell = s["pre"], s["spell"]
    Bp = Bsum(s, pre); top2 = np.argsort(-Bp[p])[:2]
    last5 = set().union(*[s["present"][g] for g in pre[-5:]])
    cand = [k for k, q in enumerate(s["pids"]) if k != p and q in last5 and Bp[k].sum() >= 100]
    Bs = Bsum(s, spell)
    gain = {k: Bs[k, top2].sum() / len(spell) - Bp[k, top2].sum() / len(pre) for k in cand}
    target = max(gain, key=gain.get)
    mpg = lambda k, games: sum(sec.get((g, r.team, s["pids"][k]), 0) for g in games) / 60 / len(games)
    dmin = {k: mpg(k, spell) - mpg(k, pre) for k in cand}
    h = max(dmin, key=dmin.get) == target
    hit_gain.append(h); chance.append(1 / len(cand))
    if r.L_pred_pre >= 0.10:
        hit_gain_hi.append(h)
print(f"\nlargest minutes gainer during spell = largest initiation gainer: {np.mean(hit_gain):.0%} ({sum(hit_gain)}/{len(hit_gain)}), "
      f"chance {np.mean(chance):.0%}; high-load {sum(hit_gain_hi)}/{len(hit_gain_hi)}")
