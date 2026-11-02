"""Shared definitions for the pre-absence case study.

Structural Influence definitions follow Zheman (2026) and the absence pre-registration:
  B      initiation matrix (player x 8 play types) from INITIATED edges (full_edges.parquet)
  O      min-overlap association, O[i,j] = sum_p min(B[p,i], B[p,j])
  A      (O - E0) / sd0 under the fixed both-margins token shuffle, diagonal zero
  L      1 - cos(A_full, A_minus_p) on the 28 off-diagonal cells
  D      1 - cos(A_x, A_y) on the 28 off-diagonal cells
Presence is ON_COURT-verified: present in a game iff the player appears in any offensive
five-man lineup of his team in that game (twoway_possessions_by_id.parquet).
Partition inclusion (Paper 2 section 6): >= 300 initiations of the 8 types and >= 6 players with >= 20.
"""
import numpy as np
import pandas as pd

SI_OUT = r"C:\Users\lisas\OneDrive\Documents\Basketball\Published\Structural Influence\output"
GAMES = r"C:\Users\lisas\AppData\Local\Temp\supp_audit\games.parquet"
JULY_ROWS = r"C:\Users\lisas\OneDrive\Documents\Basketball\App\Strategy\paper2_output\absence_full_rows.csv"

PT8 = ["TRANSITION", "PNR", "DRIVE", "POST_UP", "SPOT_UP", "CUT", "PUTBACK", "PULL_UP"]
PT_IDX = {p: i for i, p in enumerate(PT8)}
IU = np.triu_indices(8, k=1)
CELL_NAMES = [f"{PT8[i]}~{PT8[j]}" for i, j in zip(*IU)]

MIN_INIT_PARTITION = 300
MIN_PLAYERS = 6
MIN_INIT_PER_PLAYER = 20
MIN_LINEUP_POSS = 40          # team-games with fewer lineup possessions are treated as unknown


def clean_id(s):
    s = str(s)
    return s[:-2] if s.endswith(".0") else s


def assoc_O(B):
    O = np.zeros((8, 8))
    for i in range(8):
        for j in range(i + 1, 8):
            O[i, j] = O[j, i] = np.minimum(B[:, i], B[:, j]).sum()
    return O


def null_ES(B, rng, n_null):
    """Fixed both-margins token shuffle: mean and sd of O under the null."""
    rs = B.sum(axis=1).astype(np.int64)
    cs = B.sum(axis=0).astype(np.int64)
    P = len(rs)
    ptok = np.repeat(np.arange(P), rs)
    ktok = np.repeat(np.arange(8), cs)
    T = ktok.size
    PT = ktok[np.argsort(rng.random((n_null, T)), axis=1)]
    kk = np.repeat(np.arange(n_null), T)
    flat = kk * (P * 8) + np.tile(ptok, n_null) * 8 + PT.ravel()
    Bs = np.bincount(flat, minlength=n_null * P * 8).reshape(n_null, P, 8).astype(float)
    Os = np.zeros((n_null, 8, 8))
    for i in range(8):
        for j in range(i + 1, 8):
            v = np.minimum(Bs[:, :, i], Bs[:, :, j]).sum(axis=1)
            Os[:, i, j] = Os[:, j, i] = v
    return Os.mean(axis=0), Os.std(axis=0, ddof=1)


def std_A(B, rng, n_null):
    B = B[B.sum(axis=1) > 0]
    if B.shape[0] < 3 or B.sum() < 150:
        return None
    O = assoc_O(B)
    E, sd = null_ES(B, rng, n_null)
    A = np.zeros((8, 8))
    ok = sd > 1e-9
    A[ok] = (O[ok] - E[ok]) / sd[ok]
    np.fill_diagonal(A, 0.0)
    return A


def cos_dist(A1, A2):
    if A1 is None or A2 is None:
        return np.nan
    v1, v2 = A1[IU], A2[IU]
    d = np.linalg.norm(v1) * np.linalg.norm(v2)
    return 1.0 - float(v1 @ v2 / d) if d > 1e-12 else np.nan


def inclusion_ok(B):
    return B.sum() >= MIN_INIT_PARTITION and int((B.sum(axis=1) >= MIN_INIT_PER_PLAYER).sum()) >= MIN_PLAYERS


def load_data():
    """Returns per team-season structures:
    ts[(team, yy)] = dict(games=[gid sorted by date], date={gid: date}, known={gid: bool},
                          present={gid: set(player_id)}, pids=[...], pmap={pid: idx},
                          G={gid: (n_players x 8) initiation counts})
    names[pid] = abbreviated name
    """
    fe = pd.read_parquet(SI_OUT + r"\full_edges.parquet")
    fe = fe[(fe.is_playoff == 0) & fe.season_yy.isin([22, 23, 24]) & fe.ptype.isin(PT8)].copy()
    fe["player_id"] = fe.player_id.map(clean_id)
    names = fe.drop_duplicates("player_id").set_index("player_id").player.to_dict()

    tw = pd.read_parquet(SI_OUT + r"\twoway_possessions_by_id.parquet",
                         columns=["game_id", "team", "yy"] + [f"opl{i}_id" for i in range(5)])
    tw = tw[tw.yy.isin([22, 23, 24])]
    npos = tw.groupby(["game_id", "team"]).size()
    lin = tw.melt(id_vars=["game_id", "team"], value_vars=[f"opl{i}_id" for i in range(5)], value_name="pid")
    lin["pid"] = lin.pid.map(clean_id)
    pres = lin.groupby(["game_id", "team"]).pid.agg(lambda s: set(s)).to_dict()

    gm = pd.read_parquet(GAMES)
    gm["d"] = pd.to_datetime(gm.date, errors="coerce")
    gm = gm[gm.d.notna()]
    gdate = dict(zip(gm.gid, gm.d.dt.date))
    gm = gm[gm.gid.str.startswith("002")]
    gm["yy"] = gm.gid.str[3:5].astype(int)
    gm = gm[gm.yy.isin([22, 23, 24])]

    ts = {}
    for (team, yy), _ in fe.groupby(["team", "season_yy"]):
        sched = gm[((gm.home == team) | (gm.away == team)) & (gm.yy == yy)]
        games = sorted(sched.gid.unique(), key=lambda g: (gdate.get(g), g))
        known = {g: ((g, team) in npos.index and npos[(g, team)] >= MIN_LINEUP_POSS) for g in games}
        present = {g: pres.get((g, team), set()) for g in games}
        sub = fe[(fe.team == team) & (fe.season_yy == yy)]
        pids = sorted(sub.player_id.unique())
        pmap = {p: i for i, p in enumerate(pids)}
        G = {}
        for g, gg in sub.groupby("game_id"):
            M = np.zeros((len(pids), 8), dtype=np.int64)
            np.add.at(M, (gg.player_id.map(pmap).to_numpy(), gg.ptype.map(PT_IDX).to_numpy()), gg.n.to_numpy())
            G[g] = M
        ts[(team, int(yy))] = dict(games=games, date={g: gdate.get(g) for g in games}, known=known,
                                   present=present, pids=pids, pmap=pmap, G=G)
    return ts, names


def B_of(t, games):
    n = len(t["pids"])
    B = np.zeros((n, 8), dtype=np.int64)
    for g in games:
        if g in t["G"]:
            B += t["G"][g]
    return B


def find_spells(ts, team, yy, pid, all_presence_by_pid):
    """Maximal runs of consecutive known team games where pid is absent, after his first present game.
    Unknown games (missing or low lineup coverage) are skipped and do not break a run; they are counted.
    A run that reaches the end of the season is kept only if the player never appears for another
    team later that season (rules out trades), and is flagged as season-ending."""
    t = ts[(team, yy)]
    seq = [g for g in t["games"]]
    first = None
    for k, g in enumerate(seq):
        if t["known"][g] and pid in t["present"][g]:
            first = k
            break
    if first is None:
        return []
    spells, cur, unknown_in = [], [], 0
    for k in range(first + 1, len(seq)):
        g = seq[k]
        if not t["known"][g]:
            if cur:
                unknown_in += 1
            continue
        if pid in t["present"][g]:
            if cur:
                spells.append(dict(games=cur, unknown=unknown_in, ends_season=False))
            cur, unknown_in = [], 0
        else:
            cur.append(g)
    if cur:
        last_date = t["date"][cur[0]]
        later_elsewhere = any(d is not None and d >= last_date and tm != team
                              for tm, d in all_presence_by_pid.get((pid, yy), []))
        if not later_elsewhere:
            spells.append(dict(games=cur, unknown=unknown_in, ends_season=True))
    return spells


def presence_index(ts):
    idx = {}
    for (team, yy), t in ts.items():
        for g in t["games"]:
            if not t["known"][g]:
                continue
            for p in t["present"][g]:
                idx.setdefault((p, yy), []).append((team, t["date"][g]))
    return idx
