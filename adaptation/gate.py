"""Gating checks for a teammate-adaptation outcome on the 148 pre-absence spells.

Windows per spell (pre-absence games in date order):
  early = first n_pre - h games, late = last h games, h = n_pre // 2
  Real:    reference = late,  outcome = k spell games,  k = min(n_spell, h)
  Placebo: reference = early, outcome = k late games (player present; his row is deleted)
Fingerprints are unit vectors over the 28 cells:
  P = reference, everyone;  C = reference with the player's row deleted and each teammate's row scaled
  down by any drop in his availability from reference to outcome (never scaled up);  S = outcome.
  d = P - C (direction that undoes the deletion);  Delta = S - C (teammate response)
  Restoration R = <Delta, d> / |d|^2;  Reorganization O = |Delta - R d|
Gates
  G1 scaling: uniform scaling of teammates' rows should leave the unit fingerprint at Monte Carlo noise
  G2 placebo: real R and O against the placebo, paired, franchise bootstrap
  G3 reliability: R and O from odd vs even outcome games, Spearman with Spearman-Brown
"""
import os, sys, pickle, hashlib, time
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, r"C:\Users\lisas\OneDrive\Documents\Basketball\When a Hub Sits\case_study")
from case_common import std_A, IU

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(os.environ["TEMP"], "supp_audit", "scout")
REPS, N_REF, N_OUT = 12, 200, 80

spells = pickle.load(open(os.path.join(TMP, "spells.pkl"), "rb"))["spells"]
pool = pd.read_csv(r"C:\Users\lisas\OneDrive\Documents\Basketball\When a Hub Sits\case_study\pool_outcomes_with_confounds.csv",
                   dtype={"player_id": str})
keep = set(zip(pool.team, pool.yy.astype(int), pool.player_id))
spells = [s for s in spells if (s["meta"]["team"], int(s["meta"]["yy"]), str(s["meta"]["player_id"])) in keep]
assert len(spells) == 148


def unit(A):
    if A is None:
        return None
    v = A[IU].astype(float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else None


def Bsum(s, games):
    B = np.zeros((len(s["pids"]), 8))
    for g in games:
        B += s["G"].get(g, 0)
    return B


def avail(s, games):
    return np.array([sum(q in s["present"].get(g, ()) for g in games) / len(games) for q in s["pids"]])


def counterfactual(s, ref, out, p):
    B = Bsum(s, ref)
    a_ref, a_out = avail(s, ref), avail(s, out)
    f = np.where(a_ref > 0, np.minimum(1.0, a_out / np.maximum(a_ref, 1e-9)), 0.0)
    f[p] = 0.0
    return np.rint(B * f[:, None])


def decompose(uS, uP, uC):
    if uS is None or uP is None or uC is None:
        return np.nan, np.nan, np.nan
    d = uP - uC; D = uS - uC
    R = float(D @ d / (d @ d))
    return R, float(np.linalg.norm(D - R * d)), float(np.linalg.norm(d))


def one_side(s, ref, out_pool, k, p, rng, delete_p_in_outcome):
    uP = unit(std_A(Bsum(s, ref), rng, N_REF))
    Rs, Os = [], []
    for _ in range(REPS):
        out = list(rng.choice(out_pool, k, replace=False))
        uC = unit(std_A(counterfactual(s, ref, out, p), rng, N_REF // 2))
        BS = Bsum(s, out)
        if delete_p_in_outcome:
            BS[p] = 0
        R, O, dn = decompose(unit(std_A(BS, rng, N_OUT)), uP, uC)
        Rs.append(R); Os.append(O)
    halves = []
    for half in (out_pool[0::2], out_pool[1::2]):
        uC = unit(std_A(counterfactual(s, ref, half, p), rng, N_REF // 2))
        BS = Bsum(s, half)
        if delete_p_in_outcome:
            BS[p] = 0
        halves.append(decompose(unit(std_A(BS, rng, N_OUT)), uP, uC)[:2])
    return np.nanmean(Rs), np.nanmean(Os), dn, halves


rows, t0 = [], time.time()
for i, s in enumerate(spells):
    m = s["meta"]; p = s["p_idx"]
    seed = int(hashlib.md5(f"{m['team']}{m['yy']}{m['player_id']}adapt".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng([61, seed])
    pre, sp = list(s["pre"]), list(s["spell"])
    h = len(pre) // 2; early, late = pre[:len(pre) - h], pre[len(pre) - h:]
    k = min(len(sp), h)
    R, O, dn, hv = one_side(s, late, sp, k, p, rng, False)
    Rp, Op, dnp, hvp = one_side(s, early, late, k, p, rng, True)
    # G1: uniform scaling of teammates' rows in the late window, player deleted
    Bt = Bsum(s, late); Bt[p] = 0
    u0, u1 = unit(std_A(Bt, rng, N_REF)), unit(std_A(Bt, rng, N_REF))
    u2 = unit(std_A(np.rint(Bt * 1.25), rng, N_REF))
    g1_mc = 1 - float(u0 @ u1); g1_sc = 1 - float(u0 @ u2)
    rows.append(dict(team=m["team"], yy=int(m["yy"]), player_id=str(m["player_id"]), player=m["player"],
                     L_pre=m["L_pred_pre"], n_pre=len(pre), n_spell=len(sp), k=k, ends_season=m["ends_season"],
                     R=R, O=O, d_norm=dn, R_odd=hv[0][0], R_even=hv[1][0], O_odd=hv[0][1], O_even=hv[1][1],
                     Rp=Rp, Op=Op, d_norm_p=dnp, Rp_odd=hvp[0][0], Rp_even=hvp[1][0], Op_odd=hvp[0][1], Op_even=hvp[1][1],
                     g1_mc=g1_mc, g1_scale=g1_sc))
    if (i + 1) % 25 == 0:
        print(f"  {i+1}/148  {time.time()-t0:.0f}s", flush=True)

d = pd.DataFrame(rows)
d.to_csv(os.path.join(HERE, "gate_rows.csv"), index=False)


def boot(df, fn, n=2000, seed=39):
    rng = np.random.default_rng(seed); fr = df.team.unique()
    blocks = {f: df.index[df.team == f].to_numpy() for f in fr}
    v = [fn(df.loc[np.concatenate([blocks[fr[j]] for j in rng.integers(0, len(fr), len(fr))])]) for _ in range(n)]
    return np.nanpercentile(v, [2.5, 97.5])


def rel(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    r = stats.spearmanr(a[ok], b[ok])[0]
    return r, 2 * r / (1 + r) if r > -1 else np.nan


print("\nG1 scaling invariance (teammates' rows x1.25, cosine distance)")
print(f"  Monte Carlo noise median {d.g1_mc.median():.4f}, scaling median {d.g1_scale.median():.4f}, "
      f"95th pct {d.g1_scale.quantile(.95):.4f}; sampling null median for reference ~0.078")

for lab, sub in [("all spells", d), ("L_pre >= 0.02", d[d.L_pre >= 0.02]), ("L_pre >= 0.05", d[d.L_pre >= 0.05])]:
    sub = sub.reset_index(drop=True)
    print(f"\n{lab}: n={len(sub)}, franchises={sub.team.nunique()}, median |d| real {sub.d_norm.median():.3f} placebo {sub.d_norm_p.median():.3f}")
    for v, vp in [("R", "Rp"), ("O", "Op")]:
        f = lambda x, v=v, vp=vp: np.nanmean(x[v] - x[vp])
        lo, hi = boot(sub, f)
        print(f"  G2 {v}: real mean {sub[v].mean():+.3f} (median {sub[v].median():+.3f}), placebo mean {sub[vp].mean():+.3f}; "
              f"paired difference {f(sub):+.3f} [{lo:+.3f}, {hi:+.3f}]")
        r, sb = rel(sub[v + "_odd"].to_numpy(), sub[v + "_even"].to_numpy())
        rp, sbp = rel(sub[vp + "_odd"].to_numpy(), sub[vp + "_even"].to_numpy())
        print(f"  G3 {v}: split-half Spearman {r:+.3f} (Spearman-Brown {sb:+.3f}); placebo {rp:+.3f} ({sbp:+.3f})")
print(f"\ndone {time.time()-t0:.0f}s")
