"""Model 1, Version 1 features: one row per tab-1 view in the experiment period (1K users), recommended and random.

Usage: python src/04_features_v1.py
Output: data/1k/model1/views_v1.parquet

Blocks:
  baseline : user's pre-period long-view rate (log-odds, shrunk), activity
  quality  : video's track record on PRIOR DAYS (all 27K users, organic tab-1 views only, never random views),
             author's prior-day track record, reach, age at viewing, format (length bin, upload type, vertical, ad, music)
  taste    : user x video match scores from the user's PRE-PERIOD history only (tag affinity/familiarity, author,
             length bin, upload type, popularity tier)
  context  : depth in session (videos before this page), minutes since session start, hour, day, tab-6 items on page
Shrinkage: rates are pulled toward a prior with m pseudo-views: q = (lv + m * prior) / (n + m).
"""
import time

import duckdb

from config import ROOT

OUT = ROOT / "data/1k/model1"
OUT.mkdir(parents=True, exist_ok=True)
P1, P27 = ROOT / "data/1k", ROOT / "data/27k"
DUR_EDGES = [7, 12, 18, 30, 60, 120, 300]  # seconds; 8 bins
M_USER, M_CELL, M_AUTHOR_CELL, M_VIDEO, M_AUTHOR = 50, 20, 5, 20, 50


def dur_bin(col):
    return "(" + " + ".join(f"({col} >= {e * 1000})::int" for e in DUR_EDGES) + ")"


def logit(x):
    return f"ln(({x}) / (1 - ({x})))"


def main():
    t0 = time.time()
    con = duckdb.connect(str(OUT / "work.duckdb"))
    con.execute("SET memory_limit='10GB'; SET preserve_insertion_order=false")
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)

    # ---------- 1. video and author track records from 27K organic tab-1 logs, by day ----------
    con.execute(f"""create or replace table vd as
        select video_id, date, count(*)::int n, sum(long_view)::int lv, avg(duration_ms) dur
        from read_parquet(['{P27}/parquet/log_std_pre/*.parquet', '{P27}/parquet/log_std_exp/*.parquet'])
        where tab = 1 group by 1, 2""")
    log(f"vd (video x day): {con.execute('select count(*) from vd').fetchone()[0]:,} rows")
    con.execute(f"""create or replace table va as
        select video_id, author_id from '{P27}/parquet/video_features_basic.parquet'""")
    con.execute("""create or replace table ad as
        select va.author_id, vd.date, sum(vd.n)::bigint n, sum(vd.lv)::bigint lv from vd join va using(video_id) group by 1, 2""")
    # long-view base rate by length bin (pre-period, organic): the prior for video and author shrinkage
    con.execute(f"""create or replace table p0 as
        select {dur_bin('duration_ms')} db, avg(long_view) p0, count(*) n
        from '{P27}/parquet/log_std_pre/*.parquet' where tab = 1 group by 1""")
    log("p0 by length bin:\n" + con.execute("select * from p0 order by db").df().to_string(index=False))

    # ---------- 2. 1K tab-1 views (pre + exp; recommended + random) with video attributes ----------
    con.execute(f"""create or replace table v1k as
        select i.user_id, i.video_id, i.date, i.hourmin, i.time_ms, i.page_id, i.session_id, i.is_rand, i.period,
               i.long_view, i.is_like, i.is_hate, i.is_click, i.play_time_ms, i.duration_ms,
               {dur_bin('i.duration_ms')} db, b.author_id, b.upload_type, b.upload_dt, b.video_type, b.music_type,
               (b.server_height > b.server_width)::int vertical, coalesce(b.tag, '') tag
        from '{P1}/clean/interactions/*.parquet' i left join '{P1}/parquet/video_features_basic.parquet' b using(video_id)
        where i.tab = 1""")
    log(f"1K tab-1 views: {con.execute('select count(*) from v1k').fetchone()[0]:,}")

    # as-of (prior days) video and author records for every (video, date) / (author, date) in the 1K views
    con.execute("""create or replace table v_asof as
        with t as (select distinct video_id, date from v1k)
        select t.video_id, t.date, coalesce(sum(vd.n), 0) n_prior, coalesce(sum(vd.lv), 0) lv_prior
        from t left join vd on vd.video_id = t.video_id and vd.date < t.date group by 1, 2""")
    con.execute("""create or replace table a_asof as
        with t as (select distinct author_id, date from v1k where author_id is not null)
        select t.author_id, t.date, coalesce(sum(ad.n), 0) n_prior, coalesce(sum(ad.lv), 0) lv_prior
        from t left join ad on ad.author_id = t.author_id and ad.date < t.date group by 1, 2""")
    log("as-of video and author records done")

    # reach tier cutpoints (log1p prior views), from pre-period 1K views
    con.execute("""create or replace table v1k2 as
        select v.*, va.n_prior v_n, va.lv_prior v_lv, coalesce(aa.n_prior, 0) a_n, coalesce(aa.lv_prior, 0) a_lv, p0.p0
        from v1k v join v_asof va using(video_id, date) left join a_asof aa using(author_id, date) join p0 using(db)""")
    q = con.execute("select quantile_cont(ln(1 + v_n), [1/3, 2/3]) from v1k2 where period = 0 and is_rand = 0").fetchone()[0]
    con.execute(f"create or replace macro reach_tier(n) as (ln(1 + n) > {q[0]})::int + (ln(1 + n) >= {q[1]})::int")
    log(f"reach tier cutpoints (log1p prior views): {q}; tier 0 = no prior views, 1 = some, 2 = many")

    # ---------- 3. user baseline and taste profiles: PRE-PERIOD, recommended tab-1 views only ----------
    con.execute("create or replace table pre as select * from v1k2 where period = 0 and is_rand = 0")
    pg = f"{con.execute('select avg(long_view) from pre').fetchone()[0]:.10f}::double"
    con.execute(f"""create or replace table ub as
        select user_id, count(*) n_u, sum(long_view) lv_u, ({'(sum(long_view) + ' + str(M_USER) + ' * ' + str(pg) + ') / (count(*) + ' + str(M_USER) + ')'}) p_u,
               count(*) / count(distinct date)::double videos_per_day
        from pre group by 1""")

    def cell_aff(name, cell_expr, m, extra=""):
        con.execute(f"""create or replace table {name} as
            select p.user_id, {cell_expr} cell, count(*) n, sum(long_view) lv,
                   {logit(f'(sum(long_view) + {m} * any_value(ub.p_u)) / (count(*) + {m})')} - {logit('any_value(ub.p_u)')} aff,
                   count(*) / any_value(ub.n_u)::double fam {extra}
            from pre p join ub using(user_id) group by 1, 2""")

    cell_aff("u_dur", "db", M_CELL)
    cell_aff("u_fmt", "upload_type", M_CELL)
    cell_aff("u_reach", "reach_tier(v_n)", M_CELL)
    cell_aff("u_auth", "author_id", M_AUTHOR_CELL)
    con.execute(f"""create or replace table pre_tag as
        select user_id, unnest(string_split(tag, ',')) t, long_view from pre where tag <> ''""")
    con.execute(f"""create or replace table u_tag as
        select p.user_id, t cell, count(*) n,
               {logit(f'(sum(long_view) + {M_CELL} * any_value(ub.p_u)) / (count(*) + {M_CELL})')} - {logit('any_value(ub.p_u)')} aff,
               count(*) / any_value(ub.n_u)::double fam
        from pre_tag p join ub using(user_id) group by 1, 2""")
    log("user profiles done: " + ", ".join(f"{t} {con.execute(f'select count(*) from {t}').fetchone()[0]:,}"
                                           for t in ["ub", "u_dur", "u_fmt", "u_reach", "u_auth", "u_tag"]))

    # ---------- 4. experiment-period views + context ----------
    con.execute(f"""create or replace table pg as
        with p as (select * from '{P1}/clean/pages/*.parquet'),
             t6 as (select page_id, sum((tab = 6)::int) n_tab6 from '{P1}/clean/interactions/*.parquet' group by 1)
        select p.page_id, p.page_in_session, p.n_rand page_n_rand, p.mixed_tabs, p.n_videos page_n_videos, t6.n_tab6,
               coalesce(sum(p.n_tab1) over (partition by p.session_id order by p.time_ms rows between unbounded preceding and 1 preceding), 0) videos_before,
               (p.time_ms - min(p.time_ms) over (partition by p.session_id)) / 60000.0 min_in_session
        from p join t6 using(page_id)""")
    con.execute("create or replace table ex as select * from v1k2 where period = 1")
    con.execute("""create or replace table ex_tag as
        select e.user_id, e.video_id, e.time_ms, avg(coalesce(ut.aff, 0)) tag_aff, avg(coalesce(ut.fam, 0)) tag_fam,
               count(*) n_tags
        from (select distinct user_id, video_id, time_ms, tag from ex where tag <> '') e,
             unnest(string_split(e.tag, ',')) as s(t)
        left join u_tag ut on ut.user_id = e.user_id and ut.cell = s.t
        group by 1, 2, 3""")
    log("tag matches done")
    con.execute(f"""create or replace table views as
        select e.user_id, e.video_id, e.date, e.time_ms, e.page_id, e.is_rand,
               e.long_view, e.is_like, e.is_hate, e.is_click, e.play_time_ms, e.duration_ms,
               -- baseline
               {logit('ub.p_u')} u_base, ln(ub.videos_per_day) u_logact,
               -- quality
               {logit(f'(e.v_lv + {M_VIDEO} * e.p0) / (e.v_n + {M_VIDEO})')} - {logit('e.p0')} v_qual,
               ln(1 + e.v_n) v_reach, (e.v_n = 0)::int v_new,
               {logit(f'(e.a_lv + {M_AUTHOR} * e.p0) / (e.a_n + {M_AUTHOR})')} - {logit('e.p0')} a_qual,
               ln(1 + e.a_n) a_reach,
               greatest(date_diff('day', e.upload_dt, strptime(e.date::varchar, '%Y%m%d')::date), 0) age_days,
               e.db, e.upload_type, e.vertical, (e.video_type = 'AD')::int is_ad, coalesce(e.music_type, -1)::int music_type,
               -- taste (pre-period profile x this video)
               coalesce(t.tag_aff, 0) tag_aff, ln(0.001 + coalesce(t.tag_fam, 0)) tag_fam, (t.n_tags is null)::int no_tag,
               coalesce(ua.aff, 0) auth_aff, ln(1 + coalesce(ua.n, 0)) auth_seen,
               coalesce(ud.aff, 0) dur_aff, coalesce(uf.aff, 0) fmt_aff, coalesce(ur.aff, 0) reach_aff,
               -- context
               g.videos_before, g.min_in_session, e.hourmin // 100 hr, g.n_tab6, g.page_in_session,
               g.page_n_rand, g.mixed_tabs, g.page_n_videos
        from ex e join ub using(user_id) join pg g using(page_id)
        left join ex_tag t on t.user_id = e.user_id and t.video_id = e.video_id and t.time_ms = e.time_ms
        left join u_auth ua on ua.user_id = e.user_id and ua.cell = e.author_id
        left join u_dur ud on ud.user_id = e.user_id and ud.cell = e.db
        left join u_fmt uf on uf.user_id = e.user_id and uf.cell = e.upload_type
        left join u_reach ur on ur.user_id = e.user_id and ur.cell = reach_tier(e.v_n)""")
    n = con.execute("select count(*), sum(is_rand) from views").fetchone()
    log(f"views: {n[0]:,} rows ({n[1]:,} random)")
    con.execute(f"copy views to '{OUT / 'views_v1.parquet'}' (format parquet, compression zstd)")
    print(con.execute("""select is_rand, count(*) n, round(avg(long_view),4) lv, round(avg(v_qual),3) v_qual, round(avg(v_new),3) v_new,
        round(avg(a_qual),3) a_qual, round(median(age_days),1) med_age, round(avg(tag_aff),3) tag_aff, round(avg(tag_fam),2) tag_fam,
        round(avg(auth_seen),3) auth_seen, round(avg(dur_aff),3) dur_aff, round(avg(fmt_aff),3) fmt_aff, round(avg(reach_aff),3) reach_aff,
        round(avg(no_tag),3) no_tag from views group by 1""").df().T.to_string(header=False))
    log("done")


if __name__ == "__main__":
    main()
