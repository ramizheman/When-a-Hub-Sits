"""Reproduce the two feasibility statistics with exact definitions and franchise-level uncertainty.

Sample: the 148 pre-absence spells in case_study/pool_outcomes_with_confounds.csv (28 franchises).
  pre_init_share : player's initiations / team initiations, 8 play types, INITIATED edges,
                   over the pre-absence window (games the player played before the spell)
  L_pred_pre     : pre-absence Structural Influence (200-draw fingerprints)
  D_real         : balanced realized displacement, pre-absence window vs spell (40 reps x 80 draws)
Statistics:
  S1 = Spearman(pre_init_share, D_real)
  S2 = partial Spearman(L_pred_pre, D_real | pre_init_share, n_spell, n_pre)
       = Pearson correlation of the residuals of rank(L) and rank(D) after OLS on the ranks of the controls
Uncertainty: franchise cluster bootstrap (2,000), franchise-block permutation of the outcome (2,000).
"""
import numpy as np
import pandas as pd
from scipy import stats

d = pd.read_csv(r"C:\Users\lisas\OneDrive\Documents\Basketball\When a Hub Sits\case_study\pool_outcomes_with_confounds.csv")
rk = lambda v: pd.Series(np.asarray(v)).rank().to_numpy()


def partial(x, y, cs):
    X = np.column_stack([np.ones(len(x))] + [rk(c) for c in cs])
    e1 = rk(x) - X @ np.linalg.lstsq(X, rk(x), rcond=None)[0]
    e2 = rk(y) - X @ np.linalg.lstsq(X, rk(y), rcond=None)[0]
    return float(stats.pearsonr(e1, e2)[0])


S = {
    "S1 Spearman(pre_init_share, D_real)": lambda x: float(stats.spearmanr(x.pre_init_share, x.D_real)[0]),
    "S2 partial(L_pre, D_real | init_share, n_spell, n_pre)": lambda x: partial(x.L_pred_pre, x.D_real, [x.pre_init_share, x.n_spell, x.n_pre]),
    "S3 partial(init_share, D_real | L_pre, n_spell, n_pre)": lambda x: partial(x.pre_init_share, x.D_real, [x.L_pred_pre, x.n_spell, x.n_pre]),
    "S4 Spearman(pre_init_share, L_pre)": lambda x: float(stats.spearmanr(x.pre_init_share, x.L_pred_pre)[0]),
}


def boot(df, fn, n=2000, seed=39):
    rng = np.random.default_rng(seed)
    blocks = {t: g.index.to_numpy() for t, g in df.groupby("team")}
    fr = list(blocks)
    v = [fn(df.loc[np.concatenate([blocks[fr[i]] for i in rng.integers(0, len(fr), len(fr))])].reset_index(drop=True))
         for _ in range(n)]
    return np.percentile(v, [2.5, 97.5])


def perm(df, fn, n=2000, seed=38):
    rng = np.random.default_rng(seed)
    obs = fn(df)
    blocks = [g.index.to_numpy() for _, g in df.groupby("team")]
    y = df.D_real.to_numpy()
    cnt = 0
    for _ in range(n):
        order = rng.permutation(len(blocks))
        pool = np.concatenate([y[blocks[o]] for o in order])
        new = np.empty(len(df)); pos = 0
        for b in blocks:
            new[b] = pool[pos:pos + len(b)]; pos += len(b)
        d2 = df.copy(); d2["D_real"] = new
        cnt += abs(fn(d2)) >= abs(obs)
    return (cnt + 1) / (n + 1)


print(f"N = {len(d)} spells, {d.team.nunique()} franchises, {d.groupby(['team', 'yy']).ngroups} team-seasons")
for name, fn in S.items():
    lo, hi = boot(d, fn)
    p = perm(d, fn) if "D_real" in name else float("nan")
    print(f"{name:58s} {fn(d):+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  two-sided franchise-perm p = {p:.4f}")
