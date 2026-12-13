"""Does recent usage explain the session-window effect and its failed placebo? (27K, 1K users excluded)

Usage: python src/15_window_recent_activity.py
Follows src/14_window_placebo.py (session-window design, user x day FE, sessions with an earlier session that day,
Apr 22 and May 2 dropped). Story to test: the per-page random chance rises with recent usage, and users who have watched
a lot recently stop sooner. Adds controls for the user's watch minutes and videos in the 60 min, 60-180 min and
180-720 min before the session starts (all sessions, all tabs).
Variants: (a) base, (b) + random videos in s-1's window, (c) b + recent activity, (d) c + previous session's length and
the gap before this session (main outcomes only; d uses the placebo outcomes as controls).
If the heavy-use story is right, the main effect shrinks toward 0 in (c)/(d) along with the placebo.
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
LOOK = [(0, 60), (60, 180), (180, 720)]  # minutes before session start


def recent_activity(pg, s):
    """Watch minutes and videos of the user in [start - hi, start - lo) minutes, for each session start."""
    pg = pg.sort_values(["user_id", "time_ms"])
    key = pg.user_id.to_numpy(np.int64) * 10**13 + pg.time_ms.to_numpy(np.int64)
    cw = np.concatenate([[0.0], np.cumsum(pg.play_s.to_numpy(np.float64)) / 60])
    cv = np.concatenate([[0.0], np.cumsum(pg.n_videos.to_numpy(np.float64))])
    sk = s.user_id.to_numpy(np.int64) * 10**13 + s.start_ms.to_numpy(np.int64)
    out = {}
    for lo, hi in LOOK:
        a = np.searchsorted(key, sk - hi * 60000, side="left")
        b = np.searchsorted(key, sk - lo * 60000, side="left")
        out[f"w_{lo}_{hi}"] = cw[b] - cw[a]
        out[f"v_{lo}_{hi}"] = cv[b] - cv[a]
    return pd.DataFrame(out, index=s.index)


t0 = time.time()
P = paths("27k")
cols = ["user_id", "date", "time_ms", "hourmin", "session_id", "page_in_session", "n_rand", "n_tab1", "n_videos",
        "play_s", "gap_to_next_min"]
tabs = {W: [] for W in WINDOWS}
for f in sorted((P["clean"] / "pages").glob("b*.parquet")):
    pg = pd.read_parquet(f, columns=cols, filters=[("date", ">=", 20220415)])
    pg = pg[pg.user_id >= 1000]
    for W in WINDOWS:
        s = sw.session_table(pg, W)
        tabs[W].append(pd.concat([s, recent_activity(pg, s)], axis=1))
    print(f"[{time.time() - t0:5.0f}s] {f.name}", flush=True)


def activity_bins(s):
    edges = {(0, 60): [-1, 0, 5, 15, 30, 45, 1e9], (60, 180): [-1, 0, 10, 30, 60, 90, 1e9],
             (180, 720): [-1, 0, 15, 45, 90, 180, 1e9]}
    parts = []
    for (lo, hi), e in edges.items():
        parts.append(sw.bins(s[f"w_{lo}_{hi}"], e, f"w{lo}"))
        parts.append(pd.Series(np.log1p(s[f"w_{lo}_{hi}"]), name=f"logw{lo}").astype(np.float32))
        parts.append(pd.Series(np.log1p(s[f"v_{lo}_{hi}"]), name=f"logv{lo}").astype(np.float32))
    return pd.concat(parts, axis=1)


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
    print(f"W={W}: {len(s):,} sessions; treated {(s.win_rand > 0).mean():.2%}; "
          f"watch min in prior 60 min: treated {s.loc[s.win_rand > 0, 'w_0_60'].mean():.1f} vs "
          f"untreated {s.loc[s.win_rand == 0, 'w_0_60'].mean():.1f}", flush=True)
    treat = s.win_rand.rename("win_rand").astype(np.float32)
    prevr = s.prev_win_rand.rename("prev_win_rand").astype(np.float32)
    act = activity_bins(s)
    prev_len = pd.concat([pd.Series(np.log1p(s.prev_videos), name="log_prev_videos"),
                          pd.Series(np.log1p(s.prev_watch_min), name="log_prev_watch"),
                          s.log_prev_gap.rename("lpg")], axis=1).astype(np.float32)
    specs = {"a": [treat], "b": [treat, prevr], "c": [treat, prevr, act], "d": [treat, prevr, act, prev_len]}
    for v, parts in specs.items():
        for ys, drop in ((MAIN + PLACEBO[:3], False), (["log_prev_gap"], True)):
            if v == "d" and ys != MAIN + PLACEBO[:3]:
                continue
            ys_v = MAIN if v == "d" else ys
            X = sw.design(s)
            if drop or v == "d":
                X = X[[c for c in X.columns if not c.startswith("prevgap")]]
            X = pd.concat(parts + [X], axis=1)
            r, n = sw.fe_ols(s, ys_v, X, "uday", "user_id")
            for y in ys_v:
                rows.append({"W": W, "variant": v, "outcome": y, "kind": "placebo" if y in PLACEBO else "main",
                             "coef": r[y][0], "se": r[y][1], "mean": s[y].mean(), "n_sessions": n})
    print(f"[{time.time() - t0:5.0f}s] W={W} done", flush=True)

res = pd.DataFrame(rows)
res["t"] = res.coef / res.se
res["rel_pct"] = 100 * res.coef / res["mean"]
res.to_csv(ROOT / "runs/window_recent_activity_27k_excl1k.csv", index=False)
pd.set_option("display.width", 200)
print("\nPer random video in the first W pages; user x day FE. (a) base (b) + s-1 window randoms "
      "(c) + recent activity (d) + previous session length and gap")
print(res.pivot_table(index=["W", "kind", "outcome"], columns="variant", values="rel_pct").round(2).to_string())
print()
print(res.pivot_table(index=["W", "kind", "outcome"], columns="variant", values="t").round(1).to_string())
