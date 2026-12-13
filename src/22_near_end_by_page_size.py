"""Is the near-end excess of random videos just a shift toward smaller pages? (27K, 1K users excluded)

Usage: python src/22_near_end_by_page_size.py
The chance that a page has a random video is per fetched page; small pages (1-5 videos reached) have a far higher
random rate PER VIDEO than full pages. If pages get smaller toward the end of a session, random videos per 100 videos
rise near the end even when the per-page chance is constant. Test: hold page size fixed (6-video pages) and compare
P(page has a random) by time to the session's end, pooled and within session (session-demeaned LPM).
Excludes first and last pages of the session, Apr 22 before 15:00, and splits at the May 2 14:00 rate doubling.
"""
import duckdb
import numpy as np

from config import paths

P = paths("27k")
con = duckdb.connect()
con.execute("SET memory_limit='9GB'; SET preserve_insertion_order=false")
con.execute(f"""create temp table p as
with x as (
  select session_id, page_in_session, n_tab1, n_rand, date, hourmin,
         (max(time_ms) over (partition by session_id) - time_ms) / 60000.0 to_end_min,
         max(page_in_session) over (partition by session_id) last_pg,
         min(date::bigint * 10000 + hourmin) over (partition by session_id) s0
  from '{P["clean"]}/pages/*.parquet' where date >= 20220422 and user_id >= 1000)
select session_id, n_tab1, (n_rand > 0)::int has_rand, n_rand,
       (date > 20220502 or (date = 20220502 and hourmin >= 1400))::int hi,
       case when to_end_min < 10 then 'a <10 min' when to_end_min < 30 then 'b 10-30 min' else 'c >30 min' end to_end
from x where s0 >= 202204221500 and n_tab1 > 0 and page_in_session > 0 and page_in_session < last_pg""")
q = lambda s: print(con.execute(s).df().to_string(index=False), "\n")

print("1) Page size by time to end: are pages near the end smaller?")
q("""select hi, to_end, count(*) pages, round(avg(n_tab1), 2) videos_per_page,
       round(100 * avg((n_tab1 <= 5)::int), 1) pct_small_pages, round(100 * avg((n_tab1 = 6)::int), 1) pct_6
     from p group by 1, 2 order by 1, 2""")

print("2) Random per 100 videos (old measure) vs P(page has random) holding page size fixed")
q("""select hi, to_end, round(100.0 * sum(n_rand) / sum(n_tab1), 3) rand_per_100_videos,
       round(100 * avg(case when n_tab1 = 6 then has_rand end), 2) pct_6vid_pages_w_rand,
       round(100 * avg(case when n_tab1 between 1 and 5 then has_rand end), 2) pct_small_pages_w_rand,
       round(100 * avg(case when n_tab1 >= 7 then has_rand end), 2) pct_7plus_pages_w_rand
     from p group by 1, 2 order by 1, 2""")

print("3) Within session, 6-video pages only: P(page has random), session-demeaned LPM, ref = >30 min to end")
for hi in (0, 1):
    d = con.execute(f"""
      with s as (select *, (to_end = 'a <10 min')::double d1, (to_end = 'b 10-30 min')::double d2 from p
                 where n_tab1 = 6 and hi = {hi}),
      m as (select session_id, has_rand - avg(has_rand) over w y, d1 - avg(d1) over w x1, d2 - avg(d2) over w x2,
                   count(*) over w n from s window w as (partition by session_id))
      select sum(x1*x1), sum(x1*x2), sum(x2*x2), sum(x1*y), sum(x2*y), count(*),
             avg(case when x1 = 0 and x2 = 0 then null end) from m where n > 1""").fetchone()
    XtX = np.array([[d[0], d[1]], [d[1], d[2]]]); Xty = np.array([d[3], d[4]])
    b = np.linalg.solve(XtX, Xty)
    base = con.execute(f"select avg(has_rand) from p where n_tab1 = 6 and hi = {hi} and to_end = 'c >30 min'").fetchone()[0]
    # cluster-robust SEs by session
    con.execute(f"""create or replace temp table r as
      with s as (select *, (to_end = 'a <10 min')::double d1, (to_end = 'b 10-30 min')::double d2 from p
                 where n_tab1 = 6 and hi = {hi}),
      m as (select session_id, has_rand - avg(has_rand) over w y, d1 - avg(d1) over w x1, d2 - avg(d2) over w x2,
                   count(*) over w n from s window w as (partition by session_id))
      select session_id, sum(x1 * (y - {b[0]} * x1 - {b[1]} * x2)) g1, sum(x2 * (y - {b[0]} * x1 - {b[1]} * x2)) g2
      from m where n > 1 group by 1""")
    g = con.execute("select sum(g1*g1), sum(g1*g2), sum(g2*g2), count(*) from r").fetchone()
    Inv = np.linalg.inv(XtX); V = Inv @ np.array([[g[0], g[1]], [g[1], g[2]]]) @ Inv
    se = np.sqrt(np.diag(V))
    print(f"regime {'after' if hi else 'before'} May 2 14:00: n pages {d[5]:,}, sessions {g[3]:,}, base (>30 min) {100*base:.2f}%")
    for name, bi, si in zip(["<10 min to end", "10-30 min to end"], b, se):
        print(f"   {name}: {100*bi:+.3f} pp (SE {100*si:.3f})  = {100*bi/base:+.1f}% rel.")
    print()
