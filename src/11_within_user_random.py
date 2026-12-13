"""Given a user's own rate, are random videos placed like independent coin flips across that user's pages?

Usage: python src/11_within_user_random.py --data 1k|27k [--exclude-1k] [--sims 20]
Inputs:  data/<data>/clean/pages/bNN.parquet
Outputs: runs/within_user_random_<data>[_excl1k].csv

Null: page i of user u has a random video with probability p(u, size_i) [x regime or x day, see --cell], the user's own rate for that page size
(size capped at 10), independently of every other page. Expected counts use p estimated from the data; the null
distribution of each statistic comes from simulating hits page by page under p, RE-ESTIMATING p from the simulated
hits, and recomputing the statistic (so estimation noise is in the null too).
Statistics (experiment period, tab-1 pages):
  disp_day / disp_session / disp_hour : Pearson dispersion of hits across user-days / sessions / user x hour of day.
  date_*        : O/E by calendar date (drift within users over the 17 days).
  since_pages_* : O/E by number of the user's pages since their previous random page (geometric under the null -> 1).
  since_min_*   : O/E by minutes since the user's previous random page.
  prev_hit_ratio: P(hit | previous page hit) / P(hit | previous page not hit), both relative to expected.
"""
import argparse

import numpy as np
import pandas as pd

from config import ROOT, paths

SIZE_CAP = 10
PAGE_BINS = [0, 1, 2, 3, 5, 10, 20, 50, 100, 200, 1e9]
MIN_BINS = [-1, 1, 2, 5, 10, 30, 60, 180, 720, 1440, 2880, 1e9]


def load(P, exclude_1k, cell):
    out, hm = [], []
    for f in sorted((P["clean"] / "pages").glob("b*.parquet")):
        p = pd.read_parquet(f, columns=["user_id", "time_ms", "date", "hourmin", "period", "n_tab1", "n_videos",
                                        "n_rand", "session_id"])
        if exclude_1k:
            p = p[p.user_id >= 1000]
        p = p[(p.period == 1) & (p.n_tab1 > 0)].sort_values(["user_id", "time_ms"])
        p = p[(p.date > 20220422) | (p.hourmin >= 1500)]  # random slots start Apr 22 ~14-15h (0 before 14h on 1K)
        out.append(pd.DataFrame({
            "user_id": p.user_id.to_numpy(), "time_ms": p.time_ms.to_numpy(), "date": p.date.to_numpy(),
            "hour": (p.hourmin.to_numpy() // 100).astype("int8"), "session_id": p.session_id.to_numpy(),
            "size": p.n_videos.clip(upper=SIZE_CAP).to_numpy().astype("int8"),
            "hit": (p.n_rand.to_numpy() > 0).astype("int8")}))
        hm.append(pd.Series(p.hourmin.to_numpy()))
    d = pd.concat(out, ignore_index=True)
    # Platform-wide step change: the per-page rate about doubles from May 2 ~14:00 (checked by hour on 1K).
    hm = pd.concat(hm, ignore_index=True)
    d["regime"] = ((d.date > 20220502) | ((d.date == 20220502) & (hm >= 1400))).astype("int8")
    keys = {"user": ["user_id", "size"], "user_regime": ["user_id", "size", "regime"],
            "user_day": ["user_id", "date", "size"]}[cell]
    d["cell"] = d.groupby(keys).ngroup().astype("int32")
    d["new_user"] = (d.user_id.diff() != 0).to_numpy()
    return d


def stats_for(d, hit):
    """All statistics for one vector of hits (observed or simulated)."""
    cell = d["cell"].to_numpy()
    n = np.bincount(cell)
    p = np.bincount(cell, weights=hit) / n
    e = p[cell]
    v = e * (1 - e)
    res = {}
    for name, key in [("disp_day", ["user_id", "date"]), ("disp_session", ["session_id"]),
                      ("disp_hour", ["user_id", "hour"])]:
        g = pd.DataFrame({"o": hit, "e": e, "v": v}).groupby([d[k] for k in key]).sum()
        g = g[g.v > 0]
        res[name] = float(((g.o - g.e) ** 2 / g.v).sum() / len(g))
    for k, g in pd.DataFrame({"o": hit, "e": e}).groupby(d["date"].to_numpy()).sum().iterrows():
        res[f"date_{k}"] = g.o / g.e

    # pages / minutes since this user's previous random page (only pages after the user's first random page)
    idx = np.arange(len(d))
    last = np.where(hit == 1, idx, -1)
    starts = np.flatnonzero(d["new_user"].to_numpy())
    last_prev = np.full(len(d), -1)
    for s, t in zip(starts, list(starts[1:]) + [len(d)]):
        m = np.maximum.accumulate(last[s:t])
        last_prev[s + 1:t] = m[:-1]
    has = last_prev >= 0
    tm = d["time_ms"].to_numpy()
    gp = pd.cut(idx[has] - last_prev[has], PAGE_BINS, right=True)
    gm = pd.cut((tm[has] - tm[last_prev[has]]) / 60000, MIN_BINS, right=True)
    for pre, b in [("since_pages", gp), ("since_min", gm)]:
        g = pd.DataFrame({"o": hit[has], "e": e[has]}).groupby(b, observed=True).sum()
        for k, r in g.iterrows():
            res[f"{pre}_{k}"] = r.o / r.e
    prev = np.r_[0, hit[:-1]].astype(bool) & ~d["new_user"].to_numpy()
    ok = ~d["new_user"].to_numpy()
    a = hit[ok & prev].sum() / e[ok & prev].sum()
    b = hit[ok & ~prev].sum() / e[ok & ~prev].sum()
    res["prev_hit_ratio"] = a / b
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["1k", "27k"], default="1k")
    ap.add_argument("--exclude-1k", action="store_true")
    ap.add_argument("--sims", type=int, default=20)
    ap.add_argument("--cell", choices=["user", "user_regime", "user_day"], default="user_regime",
                    help="whose rate is held fixed: user; user x before/after May 2 14:00; user x day")
    args = ap.parse_args()
    sfx = args.data + ("_excl1k" if args.exclude_1k else "") + f"_{args.cell}"
    d = load(paths(args.data), args.exclude_1k, args.cell)
    print(f"{len(d):,} pages, {d.user_id.nunique():,} users", flush=True)

    obs = stats_for(d, d["hit"].to_numpy().astype(float))
    cell = d["cell"].to_numpy()
    p = (np.bincount(cell, weights=d["hit"]) / np.bincount(cell))[cell]
    rng = np.random.default_rng(0)
    sims = []
    for s in range(args.sims):
        sims.append(stats_for(d, (rng.random(len(d)) < p).astype(float)))
        print(f"sim {s + 1}/{args.sims}", flush=True)
    S = pd.DataFrame(sims)
    res = pd.DataFrame({"observed": pd.Series(obs), "null_mean": S.mean(), "null_sd": S.std()})
    res["z"] = (res.observed - res.null_mean) / res.null_sd
    pd.set_option("display.width", 200, "display.max_rows", 200)
    print(res.round(3).to_string())
    res.to_csv(ROOT / f"runs/within_user_random_{sfx}.csv")


if __name__ == "__main__":
    main()
