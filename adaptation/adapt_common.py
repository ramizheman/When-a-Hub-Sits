"""Shared helpers for the teammate-adaptation analysis (same definitions as gate.py)."""
import os, sys, pickle
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, r"C:\Users\lisas\OneDrive\Documents\Basketball\When a Hub Sits\case_study")
from case_common import std_A, IU  # noqa: E402

TMP = os.path.join(os.environ["TEMP"], "supp_audit", "scout")
HUB = r"C:\Users\lisas\OneDrive\Documents\Basketball\When a Hub Sits"


def load_spells():
    spells = pickle.load(open(os.path.join(TMP, "spells.pkl"), "rb"))["spells"]
    pool = pd.read_csv(os.path.join(HUB, "case_study", "pool_outcomes_with_confounds.csv"), dtype={"player_id": str})
    keep = set(zip(pool.team, pool.yy.astype(int), pool.player_id))
    spells = [s for s in spells if (s["meta"]["team"], int(s["meta"]["yy"]), str(s["meta"]["player_id"])) in keep]
    assert len(spells) == 148
    return spells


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
    """Reference rows with the player deleted and each teammate scaled down by any drop in availability."""
    B = Bsum(s, ref)
    a_ref, a_out = avail(s, ref), avail(s, out)
    f = np.where(a_ref > 0, np.minimum(1.0, a_out / np.maximum(a_ref, 1e-9)), 0.0)
    f[p] = 0.0
    return np.rint(B * f[:, None])


def rk(v):
    return pd.Series(v).rank().to_numpy()


def ps(x, y, *cs):
    x, y = np.asarray(x, float), np.asarray(y, float)
    X = np.column_stack([np.ones(len(x))] + [rk(c) for c in cs])
    e = lambda v: rk(v) - X @ np.linalg.lstsq(X, rk(v), rcond=None)[0]
    return float(stats.pearsonr(e(x), e(y))[0])


def boot(df, fn, n=2000, seed=39):
    rng = np.random.default_rng(seed); fr = df.team.unique()
    blocks = {f: df.index[df.team == f].to_numpy() for f in fr}
    v = [fn(df.loc[np.concatenate([blocks[fr[j]] for j in rng.integers(0, len(fr), len(fr))])]) for _ in range(n)]
    return np.nanpercentile(v, [2.5, 97.5])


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


def rel(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    r = stats.spearmanr(a[ok], b[ok])[0]
    return r, 2 * r / (1 + r) if r > -1 else np.nan
