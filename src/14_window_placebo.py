"""Pre-treatment placebo for the session-window test (27K, 1K users excluded).

Usage: python src/14_window_placebo.py
If random videos in the first W pages of a session are luck within a user-day, they cannot "predict" things fixed BEFORE
the session started: the length of the user's previous session that day, or the gap since it. Same sessions, same
controls and user x day FE as src/12_session_window.py, restricted to sessions with an earlier session on the same day.
Apr 22 (random slots start mid-day) and May 2 (rate doubles at 14:00) are dropped so the within-day rate is constant.
Variant (b) also controls for random videos in the PREVIOUS session's first W pages: a user's rate drifts within a day,
so if random videos shorten sessions causally, s-1 would be shorter through its own random videos (not a confound).
"""
import importlib.util
import time

import numpy as np
import pandas as pd

from config import ROOT, paths

spec = importlib.util.spec_from_file_location("sw", ROOT / "src/12_session_window.py")
sw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sw)

WINDOWS = [1, 2]
MAIN = ["rem_videos", "rem_watch_min", "total_watch_min"]
PLACEBO = ["prev_videos", "prev_watch_min", "prev_pages", "log_prev_gap"]

t0 = time.time()
P = paths("27k")
cols = ["user_id", "date", "time_ms", "hourmin", "session_id", "page_in_session", "n_rand", "n_tab1", "n_videos",
        "play_s", "gap_to_next_min"]
tabs = {W: [] for W in WINDOWS}
for f in sorted((P["clean"] / "pages").glob("b*.parquet")):
    pg = pd.read_parquet(f, columns=cols, filters=[("date", ">=", 20220415)])
    pg = pg[pg.user_id >= 1000]
    for W in WINDOWS:
        tabs[W].append(sw.session_table(pg, W))
    print(f"[{time.time() - t0:5.0f}s] {f.name}", flush=True)


def placebo_design(s, drop_prevgap):
    X = sw.design(s)
    if drop_prevgap:
        X = X[[c for c in X.columns if not c.startswith("prevgap")]]
    return X


rows = []
for W in WINDOWS:
    s = pd.concat(tabs[W]).sort_values(["user_id", "start_ms"])
    s["videos"] = s.win_t1 + s.win_oth + s.rem_videos
    g = s.groupby("user_id")
    s["prev_date"] = g.date.shift(1)
    s["prev_videos"] = g.videos.shift(1)
    s["prev_watch_min"] = g.total_watch_min.shift(1)
    s["prev_pages"] = g.n_pages.shift(1)
    s["prev_win_rand"] = g.win_rand.shift(1)
    s["log_prev_gap"] = np.log1p(s.prev_gap_min.clip(upper=24 * 60))
    s = s[(s.prev_date == s.date) & ~s.date.isin([20220422, 20220502]) & (s.date >= 20220422)]
    s = s[(s.n_pages >= W + 1) & (s.win_has_t1 == W)].copy()
    s["uday"] = s.user_id.astype(np.int64) * 100_000_000 + s.date
    print(f"W={W}: {len(s):,} sessions with an earlier session the same day, {(s.win_rand > 0).mean():.2%} treated")
    for variant in ("a", "b"):
        extra = [s.win_rand.rename("win_rand").astype(np.float32)]
        if variant == "b":
            extra.append(s.prev_win_rand.rename("prev_win_rand").astype(np.float32))
        for ys, drop in ((MAIN + PLACEBO[:3], False), (["log_prev_gap"], True)):
            X = pd.concat(extra + [placebo_design(s, drop)], axis=1)
            r, n = sw.fe_ols(s, ys, X, "uday", "user_id")
            for y in ys:
                rows.append({"W": W, "variant": variant, "outcome": y, "kind": "placebo" if y in PLACEBO else "main",
                             "coef": r[y][0], "se": r[y][1], "mean": s[y].mean(), "n_sessions": n})
    print(f"[{time.time() - t0:5.0f}s] W={W} done", flush=True)

res = pd.DataFrame(rows)
res["t"] = res.coef / res.se
res["rel_pct"] = 100 * res.coef / res["mean"]
res.to_csv(ROOT / "runs/window_placebo_27k_excl1k.csv", index=False)
pd.set_option("display.width", 200)
print("\nPer random video in the first W pages; user x day FE; (a) base controls, (b) + random videos in s-1's window")
print(res.round(4).to_string(index=False))
