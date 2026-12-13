"""Do random videos early in a session change how much the user watches AFTER them? (fixed-window design)

Usage: python src/12_session_window.py --data 1k|27k [--exclude-1k]
Unit: session (30-min gap) starting in the experiment period whose first W pages are complete, i.e. page W exists
(pages 0..W-1 = window; a session's last page is truncated, so the window must end before it). Window pages must each
contain tab-1 videos. Treatment: random videos in the window (as good as random within user x day; burst state controlled).
Outcomes (pages W onward = "remaining"): remaining videos (all tabs, tab 1), remaining watch minutes (summed play time),
total session watch minutes, window watch minutes (mechanical check: ~ -0.25 min per random), log(1 + minutes to next
session), returns within 2 hours. Controls: tab-1 and other videos in window, burst state at session start (time since
the user's previous random page), gap since previous session, start hour. FE: user x day (main) or user. SEs clustered by user.
Selection check: among sessions that have page W-1, does a random video on pages 0..W-2 change P(page W exists)?
"""
import argparse
import time

import numpy as np
import pandas as pd

from config import ROOT, EXP_START, paths

WINDOWS = [1, 2, 4]
OUTCOMES = ["rem_videos", "rem_tab1", "rem_watch_min", "total_watch_min", "win_watch_min", "log_gap_next", "ret_2h"]


def bins(x, edges, name):
    return pd.get_dummies(pd.cut(x, edges), prefix=name, drop_first=True).astype(np.float32)


def session_table(pg: pd.DataFrame, W: int) -> pd.DataFrame:
    pg = pg.sort_values(["user_id", "time_ms"]).reset_index(drop=True)
    # burst state: time of the user's most recent random page strictly before this page
    rt = pg.time_ms.where(pg.n_rand > 0)
    pg["last_rand_ms"] = rt.groupby(pg.user_id).transform(lambda s: s.ffill().shift(1))
    pg["prev_gap_min"] = pg.groupby("user_id").gap_to_next_min.shift(1)
    k = pg.page_in_session
    win = k < W
    pg["_win_rand"] = np.where(win, pg.n_rand, 0)
    pg["_win_t1"] = np.where(win, pg.n_tab1, 0)
    pg["_win_oth"] = np.where(win, pg.n_videos - pg.n_tab1, 0)
    pg["_win_watch"] = np.where(win, pg.play_s, 0)
    pg["_win_has_t1"] = np.where(win, (pg.n_tab1 > 0).astype(int), 0)
    pg["_rem_v"] = np.where(~win, pg.n_videos, 0)
    pg["_rem_t1"] = np.where(~win, pg.n_tab1, 0)
    pg["_rem_watch"] = np.where(~win, pg.play_s, 0)
    pg["_pre_rand"] = np.where(k < W - 1, pg.n_rand, 0)  # for the selection check
    g = pg.groupby("session_id", sort=False)
    s = g.agg(user_id=("user_id", "first"), date=("date", "first"), start_ms=("time_ms", "first"),
              hourmin=("hourmin", "first"), n_pages=("page_in_session", "size"),
              win_rand=("_win_rand", "sum"), win_t1=("_win_t1", "sum"), win_oth=("_win_oth", "sum"),
              win_watch=("_win_watch", "sum"), win_has_t1=("_win_has_t1", "sum"), pre_rand=("_pre_rand", "sum"),
              rem_videos=("_rem_v", "sum"), rem_tab1=("_rem_t1", "sum"), rem_watch=("_rem_watch", "sum"),
              total_watch=("play_s", "sum"), last_rand_ms=("last_rand_ms", "first"),
              prev_gap_min=("prev_gap_min", "first"), gap_next=("gap_to_next_min", "last"))
    s = s[s.date >= EXP_START]
    s["rem_watch_min"] = s.rem_watch / 60
    s["total_watch_min"] = s.total_watch / 60
    s["win_watch_min"] = s.win_watch / 60
    s["log_gap_next"] = np.log1p(s.gap_next.clip(upper=24 * 60))
    s["ret_2h"] = (s.gap_next <= 120).astype(float)
    s["burst_h"] = (s.start_ms - s.last_rand_ms) / 3.6e6
    return s


def design(s):
    X = pd.DataFrame({"win_t1": s.win_t1, "win_t1_sq": s.win_t1 ** 2 / 100, "win_oth": s.win_oth}, index=s.index).astype(np.float32)
    X = pd.concat([X, bins(s.burst_h.fillna(1e6), [-1, 2, 6, 24, 72, 1e5, 1e7], "burst"),
                   bins(s.prev_gap_min.fillna(1e6), [-1, 60, 180, 600, 1440, 1e7], "prevgap"),
                   bins(s.hourmin // 100, [-1, 5, 9, 12, 14, 18, 21, 24], "hr")], axis=1)
    return X


def fe_ols(df, ycols, X, fe, cluster):
    g = df[fe].to_numpy()
    codes = pd.factorize(g)[0]
    cnt = np.bincount(codes)

    def demean(M):
        M = np.asarray(M, np.float64)
        sums = np.zeros((cnt.size, M.shape[1]))
        np.add.at(sums, codes, M)
        return M - (sums / cnt[:, None])[codes]

    Xd = demean(X.to_numpy())
    keep = cnt[codes] > 1
    Xd = Xd[keep]
    XtX_inv = np.linalg.pinv(Xd.T @ Xd)
    cl = pd.factorize(df[cluster].to_numpy()[keep])[0]
    out = {}
    for y in ycols:
        yd = demean(df[[y]].to_numpy())[keep, 0]
        b = XtX_inv @ (Xd.T @ yd)
        e = yd - Xd @ b
        sc = np.zeros((cl.max() + 1, Xd.shape[1]))
        np.add.at(sc, cl, Xd * e[:, None])
        V = XtX_inv @ (sc.T @ sc) @ XtX_inv
        out[y] = (b[0], np.sqrt(V[0, 0]))
    return out, keep.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="1k")
    ap.add_argument("--exclude-1k", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    P = paths(args.data)
    cols = ["user_id", "date", "time_ms", "hourmin", "session_id", "page_in_session", "n_rand", "n_tab1", "n_videos",
            "play_s", "gap_to_next_min"]
    files = sorted((P["clean"] / "pages").glob("b*.parquet"))
    tabs = {W: [] for W in WINDOWS}
    for f in files:
        pg = pd.read_parquet(f, columns=cols, filters=[("date", ">=", 20220415)])
        if args.exclude_1k:
            pg = pg[pg.user_id >= 1000]
        for W in WINDOWS:
            tabs[W].append(session_table(pg, W))
        print(f"[{time.time() - t0:5.0f}s] {f.name}", flush=True)
    tag = args.data + ("_excl1k" if args.exclude_1k else "")
    rows = []
    for W in WINDOWS:
        s_all = pd.concat(tabs[W])
        s_all["uday"] = s_all.user_id.astype(np.int64) * 100_000_000 + s_all.date
        # selection check: sessions that have page W-1; treatment = randoms on pages 0..W-2
        if W >= 2:
            sel = s_all[s_all.n_pages >= W].copy()
            sel["reach"] = (sel.n_pages >= W + 1).astype(float)
            Xs = pd.concat([sel.pre_rand.rename("pre_rand").astype(np.float32), design(sel)], axis=1)
            r, n = fe_ols(sel, ["reach"], Xs, "uday", "user_id")
            rows.append({"W": W, "fe": "uday", "outcome": f"reach page {W} (selection check)", "coef": r["reach"][0],
                         "se": r["reach"][1], "mean": sel.reach.mean(), "n_sessions": n, "n_treated": int((sel.pre_rand > 0).sum())})
        s = s_all[(s_all.n_pages >= W + 1) & (s_all.win_has_t1 == W)]
        X = pd.concat([s.win_rand.rename("win_rand").astype(np.float32), design(s)], axis=1)
        for fe in (["uday", "user_id"] if W == 2 else ["uday"]):
            r, n = fe_ols(s, OUTCOMES, X, fe, "user_id")
            for y in OUTCOMES:
                rows.append({"W": W, "fe": fe, "outcome": y, "coef": r[y][0], "se": r[y][1], "mean": s[y].mean(),
                             "n_sessions": n, "n_treated": int((s.win_rand > 0).sum())})
        print(f"[{time.time() - t0:5.0f}s] W={W}: {len(s):,} sessions, {(s.win_rand > 0).mean():.2%} with a random video in the window", flush=True)
    res = pd.DataFrame(rows)
    res["t"] = res.coef / res.se
    res.to_csv(ROOT / f"runs/session_window_{tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print("\nEffect of ONE random video in the first W pages (per session):")
    print(res.round(4).to_string(index=False))
    with open(ROOT / "runs/log.csv", "a") as fh:
        m = res[(res.W == 2) & (res.fe == "uday")].set_index("outcome")
        fh.write(f"{pd.Timestamp.now():%Y-%m-%d %H:%M},{tag},session_window,\"fixed window W=1,2,4 pages; user x day FE\","
                 f"\"W=2: rem_videos {m.loc['rem_videos','coef']:+.2f} ({m.loc['rem_videos','se']:.2f}); rem_watch_min "
                 f"{m.loc['rem_watch_min','coef']:+.3f} ({m.loc['rem_watch_min','se']:.3f})\",\"runs/session_window_{tag}.csv\"\n")


if __name__ == "__main__":
    main()
