"""Three-way split of realized displacement per spell: sampling noise, deletion above noise, change beyond the floor."""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(HERE, "review_checks.csv"), dtype={"player_id": str})
d["noise"] = d.null_med
d["deletion"] = d.D_mech - d.null_med
d["beyond"] = d.D_real - d.D_mech
d["above_noise"] = d.D_real - d.null_med
hi = d.L_pred_pre >= 0.10


def boot(df, fn, n=2000, seed=39):
    rng = np.random.default_rng(seed); fr = df.team.unique()
    blocks = {f: df.index[df.team == f].to_numpy() for f in fr}
    v = [fn(df.loc[np.concatenate([blocks[fr[j]] for j in rng.integers(0, len(fr), len(fr))])]) for _ in range(n)]
    return np.percentile(v, [2.5, 97.5])


for lab, g in [("all", d), ("high-load", d[hi]), ("low-load", d[~hi])]:
    g = g.reset_index(drop=True)
    print(f"\n{lab} (n={len(g)})")
    print(f"  means: D_real {g.D_real.mean():.3f} = noise {g.noise.mean():.3f} + deletion {g.deletion.mean():.3f} + beyond {g.beyond.mean():.3f}")
    for c in ["noise", "deletion", "beyond"]:
        print(f"  share of D_real, {c:8s}: ratio of means {g[c].sum() / g.D_real.sum():.0%}, per-spell median {(g[c] / g.D_real).median():.0%}")
    pos = g[g.above_noise > 0]
    f = lambda x: x.deletion.sum() / x.above_noise.sum()
    ci = boot(g, f) if len(g.team.unique()) > 3 else [np.nan, np.nan]
    print(f"  deletion as share of above-noise displacement: ratio of means {f(g):.0%} [{ci[0]:.0%}, {ci[1]:.0%}], "
          f"per-spell median {(pos.deletion / pos.above_noise).median():.0%} (spells above noise: {len(pos)})")
    print(f"  deletion negative in {(g.deletion < 0).sum()} spells; beyond negative in {(g.beyond < 0).sum()}")
