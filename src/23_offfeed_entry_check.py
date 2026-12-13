"""Does time away from the feed explain the near-end excess of random videos? And is the entry-page excess fixed in pp?
(27K, 1K users excluded)

Usage: python src/23_offfeed_entry_check.py
Unlogged navigation (comments, profiles, notifications, live, app in background) may trigger fresh, entry-like list
requests with a higher random chance, and may be more common near the end of sessions. Proxies, all measured BEFORE
page k is shown (so they cannot be caused by a random video on page k):
  - arrival type of page k: first page / after another tab / after a pause >= 3 min / continuation
  - off-feed time = gap between fetches of k-1 and k minus watch time on page k-1 (continuation pages only)
  - comments opened / author profile entered on page k-1; page k-1 had a random video; size of page k-1
Test A: 6-video pages, session FE LPM, P(page has random) ~ time-to-end bins, without and with these controls.
Test B: is the extra random chance on entry pages (and after off-feed time) the same in pp across the May 2 14:00 rate
doubling (as the near-end excess is) or the same in relative terms (as a scaled-up per-request chance would be)?
"""
import duckdb
import numpy as np
import pandas as pd

from config import paths

P = paths("27k")
OUT = P["clean"].parent / "derived"
OUT.mkdir(exist_ok=True)
F = OUT / "offfeed_pages.parquet"

if not F.exists():
    con = duckdb.connect()
    con.execute("SET memory_limit='9GB'; SET preserve_insertion_order=false")
    parts = []
    for b in range(P["n_buckets"]):
        pg, it = f"{P['clean']}/pages/b{b:02d}.parquet", f"{P['clean']}/interactions/b{b:02d}.parquet"
        df = con.execute(f"""
        with nav as (select page_id, max((comment_stay_time > 0)::int) ce, max(is_profile_enter) pe
                     from '{it}' where period = 1 and user_id >= 1000 group by 1),
        s as (select p.*, coalesce(nav.ce, 0) ce, coalesce(nav.pe, 0) pe,
                     min(date::bigint * 10000 + hourmin) over (partition by session_id) s0
              from '{pg}' p left join nav using (page_id) where p.date >= 20220422 and p.user_id >= 1000),
        x as (select *, (time_ms - lag(time_ms) over w) / 1000.0 gap_s, lag(play_s) over w play_prev,
                     lag(n_tab1) over w t1_prev, lag(n_videos) over w nv_prev, lag(n_rand) over w nr_prev,
                     lag(ce) over w ce_prev, lag(pe) over w pe_prev,
                     (max(time_ms) over (partition by session_id) - time_ms) / 60000.0 to_end_min,
                     max(page_in_session) over (partition by session_id) last_pg
              from s where s0 >= 202204221500 window w as (partition by session_id order by page_in_session))
        select user_id, session_id, (n_rand > 0)::int8 has_rand,
               (date > 20220502 or (date = 20220502 and hourmin >= 1400))::int8 hi,
               (page_in_session = 0)::int8 first_pg, (page_in_session = last_pg)::int8 last_pg,
               case when to_end_min < 10 then 0 when to_end_min < 30 then 1 else 2 end::int8 to_end,
               case when page_in_session = 0 then 0 when t1_prev = 0 then 1 when gap_s >= 180 then 2 else 3 end::int8 arrival,
               case when page_in_session = 0 or t1_prev = 0 or gap_s >= 180 then -1
                    when gap_s - play_prev < -10 then 0 when gap_s - play_prev < 10 then 1
                    when gap_s - play_prev < 30 then 2 when gap_s - play_prev < 60 then 3 else 4 end::int8 off_bin,
               coalesce(ce_prev, 0)::int8 ce_prev, coalesce(pe_prev, 0)::int8 pe_prev,
               coalesce((nr_prev > 0)::int, 0)::int8 rand_prev,
               case when nv_prev is null then 0 when nv_prev <= 5 then 1 when nv_prev = 6 then 2 else 3 end::int8 size_prev
        from x where n_tab1 = 6""").df()
        parts.append(df)
        print(f"bucket {b}: {len(df):,} 6-video pages", flush=True)
    pd.concat(parts, ignore_index=True).to_parquet(F)

d = pd.read_parquet(F)
for c in d.columns:
    if d[c].dtype == np.int64 and c not in ("session_id",):
        d[c] = d[c].astype(np.int32)
print(f"\n6-video tab-1 pages: {len(d):,}")

OFF = ["off <-10s", "off -10..10s", "off 10-30s", "off 30-60s", "off 60-180s"]
ARR = ["first page", "after other tab", "after pause >=3m", "continuation"]


def design(x, controls):
    cols = {"<10 min to end": (x.to_end == 0), "10-30 min to end": (x.to_end == 1)}
    if controls:
        cols["after other tab"] = x.arrival == 1
        cols["after pause >=3m"] = x.arrival == 2
        for k in (0, 2, 3, 4):  # ref: continuation with off-feed -10..10 s
            cols[OFF[k]] = x.off_bin == k
        cols["comments opened prev page"] = x.ce_prev == 1
        cols["profile entered prev page"] = x.pe_prev == 1
        cols["random on prev page"] = x.rand_prev == 1
        cols["prev page 1-5 videos"] = x.size_prev == 1
        cols["prev page 7+ videos"] = x.size_prev == 3
    return pd.DataFrame({k: v.astype(np.float32) for k, v in cols.items()})


def fe_lpm(x, X, fe):
    """y on X with fixed effects `fe` (demeaned), SEs clustered by fe."""
    g = x[fe].values
    codes, uniq = pd.factorize(g)
    def dm(a):
        a = np.asarray(a, dtype=np.float64)
        s = np.bincount(codes, weights=a) / np.bincount(codes)
        return a - s[codes]
    y = dm(x.has_rand.values)
    Xd = np.column_stack([dm(X[c].values) for c in X.columns])
    XtX = Xd.T @ Xd
    b = np.linalg.solve(XtX, Xd.T @ y)
    e = y - Xd @ b
    S = np.column_stack([np.bincount(codes, weights=Xd[:, j] * e) for j in range(Xd.shape[1])])
    Inv = np.linalg.inv(XtX)
    se = np.sqrt(np.diag(Inv @ (S.T @ S) @ Inv))
    return pd.DataFrame({"coef_pp": 100 * b, "se_pp": 100 * se}, index=X.columns)


rows = []
print("\n===== Test A: near-end excess on 6-video pages, session FE (first and last pages dropped) =====")
for hi in (0, 1):
    x = d[(d.hi == hi) & (d.first_pg == 0) & (d.last_pg == 0)].reset_index(drop=True)
    base = x.loc[x.to_end == 2, "has_rand"].mean()
    print(f"\nregime {'after' if hi else 'before'} May 2 14:00: {len(x):,} pages, base (>30 min to end) {100*base:.2f}%")
    print("pooled P(random) by off-feed time (continuation pages):")
    t = x[x.arrival == 3].groupby("off_bin").agg(pages=("has_rand", "size"), pct=("has_rand", "mean"))
    t.index = [OFF[i] for i in t.index]; t["pct"] = (100 * t.pct).round(2)
    print(t.to_string())
    print("share of pages with off-feed >= 30 s or comments/profile on prev page, by time to end:")
    print(x.assign(away=((x.off_bin >= 3) | (x.ce_prev == 1) | (x.pe_prev == 1)).astype(int))
           .groupby("to_end").away.mean().mul(100).round(1).rename(index={0: "<10", 1: "10-30", 2: ">30"}).to_string())
    for ctl in (False, True):
        r = fe_lpm(x, design(x, ctl), "session_id")
        r["rel_pct"] = (r.coef_pp / (100 * base) * 100).round(1)
        print(f"\n  {'WITH' if ctl else 'without'} navigation controls:")
        print(r.round(3).to_string())
        r = r.reset_index().rename(columns={"index": "term"}); r["test"] = "A"; r["regime"] = hi; r["controls"] = int(ctl)
        r["base_pct"] = 100 * base
        rows.append(r)

print("\n===== Test B: entry pages across the May 2 doubling (6-video pages incl. first pages, user FE) =====")
for hi in (0, 1):
    x = d[(d.hi == hi) & (d.last_pg == 0)].reset_index(drop=True)
    t = x.groupby("arrival").has_rand.agg(["size", "mean"])
    t.index = [ARR[i] for i in t.index]; t["mean"] = (100 * t["mean"]).round(2)
    base = x.loc[(x.arrival == 3) & (x.off_bin == 1), "has_rand"].mean()
    print(f"\nregime {'after' if hi else 'before'}: pooled P(random) by arrival\n{t.to_string()}")
    X = pd.DataFrame({"first page": (x.arrival == 0), "after other tab": (x.arrival == 1),
                      "after pause >=3m": (x.arrival == 2),
                      **{OFF[k]: (x.off_bin == k) for k in (0, 2, 3, 4)}}).astype(np.float32)
    r = fe_lpm(x, X, "user_id")
    r["rel_pct"] = (r.coef_pp / (100 * base) * 100).round(1)
    print(f"user FE, ref = continuation with off-feed -10..10 s (base {100*base:.2f}%):\n{r.round(3).to_string()}")
    r = r.reset_index().rename(columns={"index": "term"}); r["test"] = "B"; r["regime"] = hi; r["controls"] = 0
    r["base_pct"] = 100 * base
    rows.append(r)

out = pd.concat(rows, ignore_index=True)
out.to_csv(P["clean"].parents[2] / "runs/offfeed_entry_27k_excl1k.csv", index=False)
print("\nwrote runs/offfeed_entry_27k_excl1k.csv")
