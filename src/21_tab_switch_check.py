"""Why are random videos more common in the last ~30 min of a session? Tab-switch / pause check (27K, 1K users excluded).

Usage: python src/21_tab_switch_check.py
Tab-1 pages of experiment-period sessions are typed by how the user arrived: first page of the session; right after a page
in ANOTHER tab (returning from tab 0/2/4 likely triggers a new list request); after a pause (previous tab-1 page fetched
>= 3 min earlier); plain continuation (< 3 min). If request-generating navigation explains the near-end excess, then
(1) such pages have higher random rates, (2) they become more common near the end, and (3) within page types the near-end
excess shrinks. Rates are random videos per 100 tab-1 videos.
"""
import duckdb

from config import paths

P = paths("27k")
con = duckdb.connect()
con.execute("SET memory_limit='9GB'; SET preserve_insertion_order=false")
con.execute(f"""create temp table p as
with x as (
  select user_id, session_id, page_in_session, time_ms, n_tab1, n_rand, date,
         lag(n_tab1) over w prev_t1, (time_ms - lag(time_ms) over w) / 60000.0 gap_prev_min,
         (max(time_ms) over (partition by session_id) - time_ms) / 60000.0 to_end_min,
         (time_ms - min(time_ms) over (partition by session_id)) / 60000.0 since_start_min,
         min(date) over (partition by session_id) d0
  from '{P["clean"]}/pages/*.parquet' where date >= 20220420 and user_id >= 1000
  window w as (partition by session_id order by page_in_session))
select *, case when page_in_session = 0 then '1 first page'
               when prev_t1 = 0 then '2 after other tab'
               when gap_prev_min >= 3 then '3 after pause >= 3 min'
               else '4 continuation' end ptype,
          case when to_end_min = 0 then 'last page' when to_end_min < 10 then '<10 min' when to_end_min < 30 then '10-30 min'
               else '>30 min' end to_end
from x where d0 >= 20220422 and n_tab1 > 0""")
q = lambda s: print(con.execute(s).df().to_string(index=False), "\n")
print("1) Random rate by how the user arrived at the page")
q("""select ptype, count(*) pages, round(100.0 * count(*) / sum(count(*)) over (), 1) pct_pages,
       round(100.0 * sum(n_rand) / sum(n_tab1), 3) rand_per_100, round(avg(n_tab1), 2) videos_per_page
     from p group by 1 order by 1""")
print("2) Mix of page types by time to the end of the session (% of pages in each row), excluding the last page")
q("""pivot (select to_end, ptype, count(*) n from p where to_end <> 'last page' group by 1, 2) on ptype using sum(n)""")
q("""with t as (select to_end, ptype, count(*) n from p where to_end <> 'last page' and ptype <> '1 first page' group by 1, 2)
     select to_end, ptype, round(100.0 * n / sum(n) over (partition by to_end), 1) pct from t order by to_end, ptype""")
print("3) Random rate by time to end, WITHIN page types (excluding first and last pages)")
q("""pivot (select to_end, ptype, round(100.0 * sum(n_rand) / sum(n_tab1), 3) r from p
            where to_end <> 'last page' and ptype <> '1 first page' group by 1, 2) on ptype using first(r) order by to_end""")
print("4) Same, continuation pages only, by time since start x time to end")
q("""select case when since_start_min < 5 then 'a <5' when since_start_min < 20 then 'b 5-20' when since_start_min < 60 then 'c 20-60' else 'd >60' end since_start,
       to_end, count(*) pages, round(100.0 * sum(n_rand) / sum(n_tab1), 3) rand_per_100
     from p where ptype = '4 continuation' and to_end <> 'last page' group by 1, 2 order by 1, 2""")
