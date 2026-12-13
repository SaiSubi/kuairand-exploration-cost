"""Descriptive numbers used in the report (Section 2, Section 4 "the problem is the match", Section 6 inputs).

Usage: python src/03_descriptives.py        (27K, 1K users excluded unless noted; reads data/27k/clean/interactions)
Output: runs/descriptives_27k.csv (one row per number) and the same table printed.

1. Sample size: users, views and feed (tab-1) views in the experiment period, random share of feed views.
2. Usage per active user-day: videos (all tabs), minutes watched (all tabs), feed videos, random videos.
   Apr 22 is left out: random slots only start that afternoon. These are the inputs of src/29_exploration_cost.py.
3. How much exploration users saw: each user's random share of feed videos (median, p90, max, share above 3% / 5%).
4. Same video, two ways of being shown (all 27K users): pool videos (videos that ever filled a random slot) with at
   least 20 organic (recommended) feed views in the experiment period; long-view rate and watch time when recommended
   vs when they filled a random slot, averaged over videos (each video counts once).
"""
import duckdb
import pandas as pd

from config import EXP_START, ROOT, paths

P = paths("27k")
con = duckdb.connect()
con.execute("SET memory_limit='9GB'; SET preserve_insertion_order=false")
con.execute(f"""create temp view v as
  select user_id, video_id, date, tab, is_rand, long_view, play_time_ms
  from '{P["clean"]}/interactions/*.parquet' where date >= {EXP_START}""")

rows = []


def add(group, name, value):
    rows.append({"group": group, "measure": name, "value": value})


# 1. Sample size (1K users excluded: they were used to build the model)
s = con.execute("""select count(distinct user_id) users, count(*) views, sum((tab = 1)::int) feed_views,
                          sum(is_rand) random_views, 100.0 * sum(is_rand) / sum((tab = 1)::int) random_pct_of_feed
                   from v where user_id >= 1000""").df().iloc[0]
for k, val in s.items():
    add("1 sample (experiment period, excl. 1K)", k, float(val))

# 2. Usage per active user-day
d = con.execute("""with ud as (
      select user_id, date, count(*) videos, sum(play_time_ms) / 60000.0 watch_min,
             sum((tab = 1)::int) feed_videos, sum(is_rand) random_videos
      from v where user_id >= 1000 and date > 20220422 group by 1, 2)
    select avg(videos) videos, avg(watch_min) watch_min, avg(feed_videos) feed_videos, avg(random_videos) random_videos,
           count(*) active_user_days from ud""").df().iloc[0]
for k, val in d.items():
    add("2 per active user-day", k, float(val))

# 3. Per-user random share of feed videos
u = con.execute("""select 100.0 * sum(is_rand) / count(*) pct from v
                   where user_id >= 1000 and tab = 1 group by user_id""").df()["pct"]
add("3 per-user random share of feed (%)", "median", float(u.median()))
add("3 per-user random share of feed (%)", "p90", float(u.quantile(0.9)))
add("3 per-user random share of feed (%)", "max", float(u.max()))
add("3 per-user random share of feed (%)", "pct_users_above_3", float(100 * (u > 3).mean()))
add("3 per-user random share of feed (%)", "pct_users_above_5", float(100 * (u > 5).mean()))

# 4. Same pool video: recommended vs random slot (all 27K users)
c = con.execute("""with pool as (select distinct video_id from v where is_rand = 1),
      org as (select video_id from v where tab = 1 and is_rand = 0 and video_id in (select video_id from pool)
              group by 1 having count(*) >= 20),
      per_video as (select video_id, is_rand, count(*) n, avg(long_view) lv, avg(play_time_ms) / 1000 w
                    from v where tab = 1 and video_id in (select video_id from org) group by 1, 2)
    select is_rand, count(*) videos, sum(n) views, 100 * avg(lv) long_view_pct, avg(w) watch_s
    from per_video group by 1 order by 1""").df()
for _, r in c.iterrows():
    slot = "random slot" if r["is_rand"] == 1 else "recommended"
    for k in ["videos", "views", "long_view_pct", "watch_s"]:
        add(f"4 same pool videos, {slot}", k, float(r[k]))

out = pd.DataFrame(rows)
out.to_csv(ROOT / "runs/descriptives_27k.csv", index=False)
pd.set_option("display.width", 200)
print(out.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
