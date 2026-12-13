"""Do BAD random draws end sessions more than GOOD ones? (separates a causal effect from a non-causal pattern)

Usage: python src/16_random_quality_leaving.py   (27K, 1K users excluded)
Which pool video fills a random slot is a uniform draw, independent of the user's state. If random videos cause leaving,
draws most people dislike should raise leaving more than draws people like. If the association of random videos with
session ends is non-causal (more random slots late in sessions for some other reason), good and bad draws show the SAME
association.
Draw quality: the pool video's long-view rate in random slots among OTHER 27K users (leave-this-user-out, shrunk with
m = 20 toward the pool mean). "Good" = at or above the view-weighted median, "bad" = below. Second split: popularity
(pre-period organic tab-1 views, above vs below median).
Design: as src/20_within_session.py (session FE LPM; end at page k ~ random videos on complete earlier pages, by lag
group 1-3, 4-10, 11-20; pages k >= 20, plus a short spec with lags 1-3 and k >= 3), now split into good and bad draws,
with page-hour controls (6 bins). SEs clustered by user.
"""
import time

import duckdb
import numpy as np
import pandas as pd

from config import ROOT, EXP_START, paths

P = paths("27k")
M = 20
HOURS = [-1, 5, 9, 13, 17, 21, 24]


def draw_quality():
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB'")
    q = con.execute(f"""
        with r as (select user_id, video_id, long_view from '{P["parquet"]}/log_rand/*.parquet' where user_id >= 1000),
             v as (select video_id, count(*) n, sum(long_view) lv from r group by 1),
             uv as (select user_id, video_id, count(*) n_uv, sum(long_view) lv_uv from r group by 1, 2),
             g as (select avg(long_view) p from r),
             pop as (select video_id, count(*) pre_views from '{P["parquet"]}/log_std_pre/*.parquet'
                     where tab = 1 and video_id in (select video_id from v) group by 1)
        select uv.user_id, uv.video_id, uv.n_uv,
               (v.lv - uv.lv_uv + {M} * g.p) / (v.n - uv.n_uv + {M}) q, coalesce(pop.pre_views, 0) pre_views
        from uv join v using(video_id) cross join g left join pop using(video_id)""").df()
    qm = np.average(q.q, weights=q.n_uv)
    pm = np.median(np.repeat(q.pre_views.to_numpy(), q.n_uv.to_numpy()))
    q["good"] = (q.q >= qm).astype(np.int8)
    q["popular"] = (q.pre_views >= pm).astype(np.int8)
    print(f"draw quality: {len(q):,} user x video pairs; median q {qm:.3f}; LV of good vs bad draws (others): "
          f"{q.loc[q.good == 1, 'q'].mean():.3f} vs {q.loc[q.good == 0, 'q'].mean():.3f}; popularity median {pm:.0f} pre views")
    return q[["user_id", "video_id", "good", "popular"]]


def main():
    t0 = time.time()
    q = draw_quality()
    specs = {"far": (20, {"1_3": range(1, 4), "4_10": range(4, 11), "11_20": range(11, 21)}),
             "short": (3, {"1_3": range(1, 4)})}
    acc = {(sp, split): {"XtX": 0, "Xty": 0, "parts": []} for sp in specs for split in ["good", "popular"]}
    cols = ["user_id", "date", "hourmin", "session_id", "page_id", "page_in_session", "n_rand", "n_tab1", "n_videos", "session_end"]
    for f in sorted((P["clean"] / "pages").glob("b*.parquet")):
        pg = pd.read_parquet(f, columns=cols, filters=[("date", ">=", 20220420)])
        pg = pg[pg.user_id >= 1000]
        ri = pd.read_parquet(P["clean"] / "interactions" / f.name, columns=["user_id", "video_id", "page_id", "is_rand"],
                             filters=[("is_rand", "==", 1), ("date", ">=", 20220420)])
        ri = ri.merge(q, on=["user_id", "video_id"], how="left")
        for split in ["good", "popular"]:
            k = ri.groupby("page_id")[split].agg(["sum", "count"])
            pg[f"{split}_1"] = pg.page_id.map(k["sum"]).fillna(0)
            pg[f"{split}_0"] = pg.page_id.map(k["count"] - k["sum"]).fillna(0)
        pg = pg.sort_values(["session_id", "page_in_session"])
        pg = pg[pg.groupby("session_id").date.transform("first") >= EXP_START]
        g = pg.groupby("session_id", sort=False)
        lag = {c: {j: g[c].shift(j).fillna(0).to_numpy(np.float32) for j in range(1, 21)}
               for c in ["good_1", "good_0", "popular_1", "popular_0", "n_tab1"]}
        one = {j: (g.n_videos.shift(j) == 1).to_numpy(np.float32) for j in (1, 2)}
        hr = pd.get_dummies(pd.cut(pg.hourmin // 100, HOURS), drop_first=True).to_numpy(np.float32)
        for sp, (L, groups) in specs.items():
            keep = pg.page_in_session.to_numpy() >= L
            sid = pg.session_id.to_numpy()[keep]
            codes = pd.factorize(sid)[0]
            cnt = np.bincount(codes)
            for split in ["good", "popular"]:
                cols_x, names = [], []
                for gname, rg in groups.items():
                    for lev in (1, 0):
                        cols_x.append(sum(lag[f"{split}_{lev}"][j] for j in rg)); names.append(f"{gname}_{split}{lev}")
                for gname, rg in groups.items():
                    cols_x.append(sum(lag["n_tab1"][j] for j in rg)); names.append(f"vids_{gname}")
                cols_x += [one[1], one[2]]
                X = np.column_stack(cols_x + [hr])[keep].astype(np.float64)
                y = pg.session_end.to_numpy(np.float64)[keep]
                Z = np.column_stack([y, X])
                s = np.zeros((cnt.size, Z.shape[1]))
                np.add.at(s, codes, Z)
                Zd = (Z - (s / cnt[:, None])[codes])[cnt[codes] > 1]
                a = acc[(sp, split)]
                a["XtX"] = a["XtX"] + Zd[:, 1:].T @ Zd[:, 1:]
                a["Xty"] = a["Xty"] + Zd[:, 1:].T @ Zd[:, 0]
                a["parts"].append((Zd.astype(np.float32), pg.user_id.to_numpy()[keep][cnt[codes] > 1]))
                a["names"] = names
                a["n"] = a.get("n", 0) + len(Zd); a["ends"] = a.get("ends", 0) + y[cnt[codes] > 1].sum()
        print(f"[{time.time() - t0:5.0f}s] {f.name}", flush=True)
    rows = []
    for (sp, split), a in acc.items():
        A = np.linalg.pinv(a["XtX"]); b = A @ a["Xty"]
        meat = np.zeros_like(a["XtX"])
        for Zd, U in a["parts"]:
            e = Zd[:, 0].astype(np.float64) - Zd[:, 1:].astype(np.float64) @ b
            cl = pd.factorize(U)[0]
            sc = np.zeros((cl.max() + 1, len(b)))
            np.add.at(sc, cl, Zd[:, 1:].astype(np.float64) * e[:, None])
            meat += sc.T @ sc
        V = A @ meat @ A
        base = a["ends"] / a["n"]
        names = a["names"]
        for gname in specs[sp][1]:
            i1, i0 = names.index(f"{gname}_{split}1"), names.index(f"{gname}_{split}0")
            d = b[i0] - b[i1]; sd = np.sqrt(V[i0, i0] + V[i1, i1] - 2 * V[i0, i1])
            rows.append({"spec": sp, "split": split, "lags": gname, "base_pp": 100 * base,
                         "coef_good/popular": 100 * b[i1], "se_1": 100 * np.sqrt(V[i1, i1]),
                         "coef_bad/unpopular": 100 * b[i0], "se_0": 100 * np.sqrt(V[i0, i0]),
                         "bad_minus_good_pp": 100 * d, "se_diff": 100 * sd, "t_diff": d / sd})
        a["parts"] = None
    r = pd.DataFrame(rows)
    r.to_csv(ROOT / "runs/random_quality_leaving_27k_excl1k.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nEffect of ONE random video on P(session ends at this page), pp, within session; split by the drawn video:")
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
