"""Session-level: share of random videos vs number of videos in the session, user x day FE (27K, 1K users excluded).

Usage: python src/24_share_vs_length.py
Caveat: the share is computed from the session's own videos, so it is mechanically related to length (short sessions are
mostly entry pages, which carry more random videos; the last page is truncated). Spec 2 controls for the number of entry
pages (first page, after another tab, after a pause >= 3 min). Sessions starting in the experiment period, >= 1 tab-1 video.
"""
import duckdb
import numpy as np
import pandas as pd

from config import paths

P = paths("27k")
con = duckdb.connect()
con.execute("SET memory_limit='9GB'; SET preserve_insertion_order=false")
s = con.execute(f"""
with x as (
  select user_id, session_id, page_in_session, date, n_tab1, n_rand,
         lag(n_tab1) over w prev_t1, (time_ms - lag(time_ms) over w) / 60000.0 gap_prev_min, min(date) over (partition by session_id) d0
  from '{P["clean"]}/pages/*.parquet' where date >= 20220420 and user_id >= 1000
  window w as (partition by session_id order by page_in_session))
select user_id, d0 as date, session_id, sum(n_tab1)::double videos, sum(n_rand)::double n_rand, count(*) pages,
       sum((n_tab1 > 0 and (page_in_session = 0 or prev_t1 = 0 or gap_prev_min >= 3))::int)::double entry_pages
from x where d0 >= 20220422 group by 1, 2, 3 having sum(n_tab1) > 0""").df()
s["share_pct"] = 100 * s.n_rand / s.videos
s["log_videos"] = np.log(s.videos)
s["uday"] = s.user_id.astype(np.int64) * 100_000_000 + s.date
print(f"{len(s):,} sessions; mean share {s.share_pct.mean():.2f}%; sessions with any random {(s.n_rand > 0).mean():.1%}; "
      f"median videos {s.videos.median():.0f}")


def fe(df, y, xs, key="uday"):
    codes = pd.factorize(df[key])[0]; cnt = np.bincount(codes)
    M = df[[y] + xs].to_numpy(float); S = np.zeros((cnt.size, M.shape[1])); np.add.at(S, codes, M)
    D = (M - (S / cnt[:, None])[codes])[cnt[codes] > 1]
    X, yy = D[:, 1:], D[:, 0]; A = np.linalg.pinv(X.T @ X); b = A @ X.T @ yy; e = yy - X @ b
    cl = pd.factorize(df.user_id.to_numpy()[cnt[codes] > 1])[0]; sc = np.zeros((cl.max() + 1, X.shape[1])); np.add.at(sc, cl, X * e[:, None])
    V = A @ sc.T @ sc @ A
    return b, np.sqrt(np.diag(V)), len(D)


s["log_entry"] = np.log1p(s.entry_pages)
s["entry_share"] = s.entry_pages / s.pages
for lab, xs in [("user x day FE", ["share_pct"]), ("+ entry-page controls", ["share_pct", "log_entry", "entry_share"])]:
    for y in ["log_videos", "videos"]:
        b, se, n = fe(s, y, xs)
        unit = "% videos" if y == "log_videos" else "videos"
        val = 100 * b[0] if y == "log_videos" else b[0]
        print(f"{lab:24s} {y:10s}: per +1 pp random share {val:+.3f} {unit} (SE {100*se[0] if y=='log_videos' else se[0]:.3f}); n={n:,}")
# binned, within user x day: demeaned log videos by share bin
bins = pd.cut(s.share_pct, [-0.01, 0, 0.5, 1, 2, 5, 100], labels=["0", "0-0.5", "0.5-1", "1-2", "2-5", ">5"])
s["dm"] = s.log_videos - s.groupby("uday").log_videos.transform("mean")
print("\nSession length relative to the same user's other sessions that day, by random share:")
print(s.assign(b=bins).groupby("b", observed=True).agg(sessions=("dm", "size"), rel_length_pct=("dm", lambda x: 100 * (np.exp(x.mean()) - 1)),
                                                      median_videos=("videos", "median")).round(1).T.to_string())
