"""Cross-fitted restoration, which removes the shared-noise bias found in gate.py.

Per replicate, the reference games are split at random into r1 and r2:
  d  = u(A(r1)) - u(A(C(r1)))   deletion direction, from r1 only
  C2 = u(A(C(r2)))              counterfactual, from r2 only
  R  = <u(S) - C2, d> / |d|^2   restoration;  T = 1 - <u(S), C2>  teammate response distance
Real:    reference = all pre-absence games, outcome = m random spell games, m = min(n_spell, n_pre // 2)
Placebo: reference = first n_pre - q pre games, outcome = last q pre games with the player deleted, q = n_pre // 3
Reliability: independent halves. Odd pre games with odd spell games versus even with even.
"""
import os, hashlib, time
import numpy as np
import pandas as pd
from adapt_common import std_A, unit, Bsum, counterfactual, load_spells, boot, rel

HERE = os.path.dirname(os.path.abspath(__file__))
REPS, N_REF, N_OUT = 8, 100, 80


def crossfit(s, ref, out, p, rng, reps, delete_p):
    BS = Bsum(s, out)
    if delete_p:
        BS[p] = 0
    uS = unit(std_A(BS, rng, N_OUT))
    Rs, Ts = [], []
    for _ in range(reps):
        q = list(rng.permutation(ref)); r1, r2 = q[:len(q) // 2], q[len(q) // 2:]
        uP1 = unit(std_A(Bsum(s, r1), rng, N_REF))
        uC1 = unit(std_A(counterfactual(s, r1, out, p), rng, N_REF))
        uC2 = unit(std_A(counterfactual(s, r2, out, p), rng, N_REF))
        if any(u is None for u in (uS, uP1, uC1, uC2)):
            continue
        dd = uP1 - uC1
        Rs.append(float((uS - uC2) @ dd / (dd @ dd))); Ts.append(1 - float(uS @ uC2))
    return (np.mean(Rs), np.mean(Ts)) if Rs else (np.nan, np.nan)


if __name__ == "__main__":
    spells = load_spells()
    rows, t0 = [], time.time()
    for i, s in enumerate(spells):
        m_ = s["meta"]; p = s["p_idx"]
        seed = int(hashlib.md5(f"{m_['team']}{m_['yy']}{m_['player_id']}cf".encode()).hexdigest()[:8], 16)
        rng = np.random.default_rng([62, seed])
        pre, sp = list(s["pre"]), list(s["spell"])
        m = min(len(sp), len(pre) // 2)
        R, T = crossfit(s, pre, list(rng.choice(sp, m, replace=False)), p, rng, REPS, False)
        q = len(pre) // 3
        Rp, Tp = crossfit(s, pre[:len(pre) - q], pre[len(pre) - q:], p, rng, REPS, True)
        Ro, To = crossfit(s, pre[0::2], sp[0::2], p, rng, REPS // 2, False)
        Re, Te = crossfit(s, pre[1::2], sp[1::2], p, rng, REPS // 2, False)
        rows.append(dict(team=m_["team"], yy=int(m_["yy"]), player_id=str(m_["player_id"]), player=m_["player"],
                         L_pre=m_["L_pred_pre"], n_pre=len(pre), n_spell=len(sp), m=m, ends_season=m_["ends_season"],
                         R=R, T=T, Rp=Rp, Tp=Tp, R_odd=Ro, R_even=Re, T_odd=To, T_even=Te))
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/148  {time.time()-t0:.0f}s", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(HERE, "gate2_rows.csv"), index=False)
    for lab, sub in [("all spells", d), ("L_pre >= 0.02", d[d.L_pre >= 0.02]), ("L_pre >= 0.05", d[d.L_pre >= 0.05])]:
        sub = sub.reset_index(drop=True)
        print(f"\n{lab}: n={len(sub)}, franchises={sub.team.nunique()}")
        for v, vp in [("R", "Rp"), ("T", "Tp")]:
            lo, hi = boot(sub, lambda x, v=v: np.nanmean(x[v]))
            plo, phi = boot(sub, lambda x, vp=vp: np.nanmean(x[vp]))
            f = lambda x, v=v, vp=vp: np.nanmean(x[v] - x[vp])
            dlo, dhi = boot(sub, f)
            r, sb = rel(sub[v + "_odd"].to_numpy(), sub[v + "_even"].to_numpy())
            print(f"  {v}: real {sub[v].mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  placebo {sub[vp].mean():+.3f} [{plo:+.3f}, {phi:+.3f}]  "
                  f"difference {f(sub):+.3f} [{dlo:+.3f}, {dhi:+.3f}]  independent split-half {r:+.3f} (SB {sb:+.3f})")
    print(f"\ndone {time.time()-t0:.0f}s")
