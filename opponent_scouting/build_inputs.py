"""Step 0 and feature build for the opponent-scouting study (ANALYSIS_PLAN_REVISED.md + PLAN_ADDENDUM.md).

Integrity checks I1-I4, then compact team-game tables and per-spell conventional features.
Outputs (to %TEMP%\\supp_audit\\scout):
  spells.pkl        per-spell windows, matrices and features
  tg_types.parquet  team-game play-type counts (all, conf>=0.75, excluding conf 0.35/0.48) and label regime
  tg_ini.parquet    team-game initiator counts (all possessions, label-free)
  tg_eff.parquet    team-game possessions, points, turnovers, free-throw possessions
  shots.parquet     shot-level rows from pbp_v3
  match.parquet     offensive-player matchup seconds by game
  inact.parquet     post-game inactive records (pregame timing unverified)
"""
import os, sys, json, glob, time, pickle, hashlib
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "case_study"))
from case_common import load_data, PT8, PT_IDX

RAW = r"C:\Users\lisas\OneDrive\Documents\Basketball\App\Strategy\data\raw"
TMP = os.path.join(os.environ["TEMP"], "supp_audit")
OUT = os.path.join(TMP, "scout")
CASE = os.path.join(HERE, "..", "case_study")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:6.0f}s] {msg}", flush=True)


def clock_tenths(c):
    c = c[2:-1]
    m, s = c.split("M")
    return int(round((int(m) * 60 + float(s)) * 10))


def elapsed(period, c):
    if period <= 4:
        return (period - 1) * 7200 + 7200 - clock_tenths(c)
    return 28800 + (period - 5) * 3000 + 3000 - clock_tenths(c)


def parse_game(gid):
    """Returns player-game usage rows, shot rows, matchup rows, inactive rows for one game."""
    pg, shots, mt, ina = [], [], [], []
    try:
        acts = json.load(open(os.path.join(RAW, f"pbp_v3_{gid}.json")))["game"]["actions"]
        rot = json.load(open(os.path.join(RAW, f"rotation_{gid}.json")))
    except Exception:
        return gid, pg, shots, mt, ina, False
    tid2tri = {}
    use = {}
    for a in acts:
        tri = a.get("teamTricode") or ""
        if a.get("teamId"):
            tid2tri[str(a["teamId"])] = tri
        at = a.get("actionType")
        pid = str(a.get("personId") or 0)
        w = 0.0
        if a.get("isFieldGoal") == 1:
            w = 1.0
            x, y = a.get("xLegacy"), a.get("yLegacy")
            shots.append((gid, tri, int(a.get("shotValue") or 0), a.get("shotDistance"), x, y,
                          1 if a.get("shotResult") == "Made" else 0))
        elif at == "Free Throw":
            w = 0.44
        elif at == "Turnover" and pid != "0":
            w = 1.0
        if w > 0 and tri and pid != "0":
            try:
                t = elapsed(int(a["period"]), a["clock"])
            except Exception:
                continue
            use.setdefault(tri, []).append((t, w, pid))
    for tid, stints in rot.items():
        tri = tid2tri.get(str(tid))
        if not tri:
            continue
        ev = sorted(use.get(tri, []))
        times = np.array([e[0] for e in ev], float)
        cw = np.concatenate([[0.0], np.cumsum([e[1] for e in ev])])
        own = {}
        for t, w, p in ev:
            own[p] = own.get(p, 0.0) + w
        agg = {}
        for s in stints:
            p = str(s["player_id"])
            a0, a1 = float(s["in_time"]), float(s["out_time"])
            i0, i1 = np.searchsorted(times, a0, "right"), np.searchsorted(times, a1, "right")
            d = agg.setdefault(p, [0.0, 0.0, 0.0])
            d[0] += (a1 - a0) / 10.0
            d[1] += float(s.get("player_pts") or 0)
            d[2] += cw[i1] - cw[i0]
        for p, (sec, pts, team_on) in agg.items():
            pg.append((gid, tri, p, sec, pts, own.get(p, 0.0), team_on))
    try:
        for m in json.load(open(os.path.join(RAW, f"matchups_{gid}.json"))):
            mt.append((gid, m["off_team"], str(m["off_player_id"]), float(m["matchup_minutes_sort"] or 0),
                       float(m.get("switches_on") or 0)))
    except Exception:
        pass
    try:
        b = json.load(open(os.path.join(RAW, f"boxscore_{gid}.json")))
        rs = {r["name"]: r for r in b["resultSets"]}
        h = rs["InactivePlayers"]["headers"]
        for row in rs["InactivePlayers"]["rowSet"]:
            r = dict(zip(h, row))
            ina.append((gid, r["TEAM_ABBREVIATION"], str(r["PLAYER_ID"])))
    except Exception:
        pass
    return gid, pg, shots, mt, ina, True


def main():
    ts, names = load_data()
    log("loaded full_edges, lineups, games")
    pool = pd.read_csv(os.path.join(CASE, "pool_outcomes_with_confounds.csv"), dtype={"player_id": str})
    log(f"spells: {len(pool)}")

    spells = []
    for r in pool.itertuples(index=False):
        t = ts[(r.team, int(r.yy))]
        games = t["games"]
        first = pd.Timestamp(r.spell_first).date()
        k0 = next(k for k, g in enumerate(games) if t["date"][g] == first)
        spell = []
        for g in games[k0:]:
            if not t["known"][g]:
                continue
            if r.player_id in t["present"][g]:
                break
            spell.append(g)
        pre = [g for g in games[:k0] if t["known"][g] and r.player_id in t["present"][g]]
        assert len(pre) == r.n_pre and len(spell) == r.n_spell
        allg = pre + spell
        spells.append(dict(meta=r._asdict(), pre=pre, spell=spell, early=spell[:5], eval=spell[5:],
                           pids=t["pids"], p_idx=t["pmap"][r.player_id],
                           G={g: t["G"][g] for g in allg if g in t["G"]},
                           date={g: t["date"][g] for g in allg},
                           present={g: t["present"][g] for g in allg}))
    ev_hash = hashlib.sha256("|".join(f"{s['meta']['team']}{s['meta']['player_id']}:" + ",".join(s["eval"])
                                      for s in spells).encode()).hexdigest()
    log(f"evaluation set fixed: {sum(len(s['eval']) for s in spells)} team-games, sha256 {ev_hash[:16]}")

    # ------------------------------------------------ possession tables
    pa = pd.read_parquet(os.path.join(TMP, "poss_all.parquet"))
    pa = pa[pa.gid.str[:5].isin(["00222", "00223", "00224"])]
    pm = pd.read_parquet(os.path.join(TMP, "poss_meta.parquet"), columns=["pid", "pt", "src", "conf"])
    pa = pa.merge(pm, on="pid", how="left")
    pa["pt"] = pa.pt.astype(object).fillna("")
    pa["src"] = pa.src.astype(object).fillna("")
    real = pa.outcome.isin(["miss", "made_2", "made_3", "turnover", "free_throws"])
    pa = pa[real].copy()
    pa["typed"] = pa.pt.isin(PT8)
    log(f"possessions (regular season 2022-23..2024-25, real outcomes): {len(pa)}")

    ty = pa[pa.typed]
    ty = ty.assign(k=ty.pt.map(PT_IDX), hi=(ty.conf >= 0.75), excl=~ty.conf.round(2).isin([0.35, 0.48]))
    rows = []
    cached = os.path.exists(os.path.join(OUT, "tg_types.parquet"))
    for (g, o), d in ([] if cached else ty.groupby(["gid", "off"])):
        rows.append(dict(gid=g, off=o,
                         **{f"n{k}": int((d.k == k).sum()) for k in range(8)},
                         **{f"h{k}": int(((d.k == k) & d.hi).sum()) for k in range(8)},
                         **{f"x{k}": int(((d.k == k) & d.excl).sum()) for k in range(8)},
                         conf_mean=float(d.conf.mean()),
                         src_inf=float((d.src == "inferrer").mean()),
                         src_proxy=float((d.src == "proxy_calibrated").mean()),
                         src_foul=float((d.src == "foul_tendency").mean())))
    if cached:
        tg_types = pd.read_parquet(os.path.join(OUT, "tg_types.parquet"))
        log("tg_types, tg_ini, tg_eff read from cache")
    else:
        tg_types = pd.DataFrame(rows)
        allc = pa.groupby(["gid", "off"]).agg(n_all=("pid", "size"), n_typed=("typed", "sum")).reset_index()
        tg_types = allc.merge(tg_types, on=["gid", "off"], how="left")
        tg_types.to_parquet(os.path.join(OUT, "tg_types.parquet"))
        log(f"tg_types: {len(tg_types)} team-games")
        ini = pa[pa.ini.fillna("") != ""].groupby(["gid", "off", "ini"]).size().rename("n").reset_index()
        ini.to_parquet(os.path.join(OUT, "tg_ini.parquet"))
        eff = pa.groupby(["gid", "off"]).agg(poss=("pid", "size"), pts=("pts", "sum"),
                                             tov=("outcome", lambda s: (s == "turnover").sum()),
                                             ftp=("outcome", lambda s: (s == "free_throws").sum())).reset_index()
        eff = eff.merge(eff.rename(columns={"off": "def_", "poss": "opp_poss", "pts": "opp_pts"})[["gid", "def_", "opp_poss", "opp_pts"]],
                        on="gid")
        eff = eff[eff.off != eff.def_].drop(columns="def_")
        eff.to_parquet(os.path.join(OUT, "tg_eff.parquet"))
        log("tg_ini, tg_eff written")

    # I1: full_edges vs poss_meta initiations at team-game-player-type level, spell teams' pre+spell games
    need = {(g, s["meta"]["team"]) for s in spells for g in s["pre"] + s["spell"]}
    pm_cnt = ty.groupby(["gid", "off", "ini", "k"]).size()
    tot_fe = tot_min = tot_pm = 0
    for s in spells:
        tm = s["meta"]["team"]
        for g in s["pre"] + s["spell"]:
            M = s["G"].get(g)
            if M is None:
                continue
            try:
                sub = pm_cnt.loc[(g, tm)]
            except KeyError:
                sub = pd.Series(dtype=float)
            P = np.zeros_like(M)
            pmap = {p: i for i, p in enumerate(s["pids"])}
            for (ip, k), n in sub.items():
                if ip in pmap:
                    P[pmap[ip], k] += n
            tot_fe += M.sum(); tot_min += np.minimum(M, P).sum(); tot_pm += sub.sum()
    i1 = tot_min / tot_fe
    log(f"I1 label agreement full_edges vs poss_meta (spell games, spell-weighted by game): {i1:.4f}  "
        f"(full_edges {tot_fe}, poss_meta {tot_pm})  {'PASS' if i1 >= 0.95 else 'FAIL -> rebuild from poss_meta'}")

    # ------------------------------------------------ raw files (parallel)
    gids = sorted({g for g, _ in need} | set(tg_types.gid))
    if os.path.exists(os.path.join(OUT, "player_game.parquet")):
        pg = pd.read_parquet(os.path.join(OUT, "player_game.parquet"))
        mt = pd.read_parquet(os.path.join(OUT, "match.parquet"))
        log("raw-file tables read from cache")
    else:
        pg, shots, mt, ina = [], [], [], []
        with ProcessPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) - 1)) as ex:
            for i, (g, a, b, c, d, okk) in enumerate(ex.map(parse_game, gids, chunksize=20)):
                pg += a; shots += b; mt += c; ina += d
                if (i + 1) % 500 == 0:
                    log(f"  raw files {i+1}/{len(gids)}")
        pg = pd.DataFrame(pg, columns=["gid", "team", "pid", "sec", "pts", "own_use", "team_use_on"])
        shots = pd.DataFrame(shots, columns=["gid", "team", "value", "dist", "x", "y", "made"])
        mt = pd.DataFrame(mt, columns=["gid", "off_team", "off_pid", "sec", "switches"])
        ina = pd.DataFrame(ina, columns=["gid", "team", "pid"])
        shots.to_parquet(os.path.join(OUT, "shots.parquet")); mt.to_parquet(os.path.join(OUT, "match.parquet"))
        ina.to_parquet(os.path.join(OUT, "inact.parquet")); pg.to_parquet(os.path.join(OUT, "player_game.parquet"))
    pg_keys = set(zip(pg.gid, pg.team)); mt_keys = set(zip(mt.gid, mt.off_team))
    tg_keys = set(zip(tg_types.gid, tg_types.off))
    log(f"I2 coverage over spell team-games: pbp_v3+rotation {np.mean([k in pg_keys for k in need]):.3f}, "
        f"matchups {np.mean([k in mt_keys for k in need]):.3f}, poss_meta {np.mean([k in tg_keys for k in need]):.3f}")

    # I3: player_id joins
    pg_ids = set(pg.pid)
    i3 = np.mean([s["meta"]["player_id"] in pg_ids for s in spells])
    log(f"I3 absent-player ids found in rotation/pbp: {i3:.3f}")

    # ------------------------------------------------ conventional features (pre window only)
    lin = pd.read_parquet(os.path.join(TMP, "lineups.parquet"))
    lin_p = dict(zip(lin.lid, lin.pids.str.split("|").map(set)))
    pgi = pg.set_index(["gid", "team", "pid"]).sort_index()
    pa_by = pa.set_index("gid").sort_index()
    for i, s in enumerate(spells):
        m = s["meta"]; tm, p = m["team"], m["player_id"]
        rows = pgi.loc[pgi.index.isin(s["pre"], level=0) & (pgi.index.get_level_values(1) == tm)
                       & (pgi.index.get_level_values(2) == p)]
        sec, pts, own, ton = rows.sec.sum(), rows.pts.sum(), rows.own_use.sum(), rows.team_use_on.sum()
        d = pa_by.loc[pa_by.index.isin(s["pre"])]
        off = d[d.off == tm]; de = d[d["def"] == tm]
        on_o = off.olid.map(lambda l: p in lin_p.get(l, ()))
        on_d = de.dlid.map(lambda l: p in lin_p.get(l, ()))
        ppp = lambda x: x.pts.sum() / max(len(x), 1)
        oo = ppp(off[on_o]) - ppp(off[~on_o]) if (~on_o).sum() >= 50 else np.nan
        net_on = ppp(off[on_o]) - ppp(de[on_d]); net_off = ppp(off[~on_o]) - ppp(de[~on_d])
        s["x_conv"] = dict(init_share=m["pre_init_share"],
                           usage=own / ton if ton > 0 else np.nan,
                           mpg=sec / len(s["pre"]) / 60.0,
                           ppg=pts / len(s["pre"]),
                           onoff_off=oo,
                           onoff_net=(net_on - net_off) if (~on_d).sum() >= 50 and (~on_o).sum() >= 50 else np.nan,
                           log_npre=np.log(len(s["pre"])))
        if (i + 1) % 50 == 0:
            log(f"  features {i+1}/{len(spells)}")
    X = pd.DataFrame([dict(team=s["meta"]["team"], player=s["meta"]["player"], **s["x_conv"]) for s in spells])
    log("feature summary:\n" + X.describe().T[["count", "mean", "min", "max"]].round(3).to_string())
    pickle.dump(dict(spells=spells, i1=i1, ev_hash=ev_hash), open(os.path.join(OUT, "spells.pkl"), "wb"))
    log("done")


if __name__ == "__main__":
    main()
