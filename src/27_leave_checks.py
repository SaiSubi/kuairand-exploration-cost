"""Model-free checks: do random videos make users end sessions? Within-user (fixed-effect) linear probability models.

Usage: python src/27_leave_checks.py --data 1k|27k [--exclude-1k]
Runs bucket by bucket: users never cross buckets, so within-user demeaning is done per bucket and X'X, X'y and the
user-clustered "meat" are summed across buckets (exact, two passes). Writes runs/leave_checks_<data>.csv.

Specs (outcome: the session ends after this page; experiment period; tab-1 pages):
  page_*   : any random video on this page, holding page size fixed (+ depth, hour, [burst state])
  share_*  : share of random among tab-1 videos seen EARLIER in the session (pages with >= 6 videos seen before)
  last3_*  : number of random videos on the previous 3 pages, holding videos on them fixed
Burst state = minutes since the user's previous random video (from earlier pages only). For share/last3 it is
measured before the session starts, so it cannot absorb the treatment.
"""
import argparse
import time

import numpy as np
import pandas as pd

from config import EXP_START, ROOT, paths

DEPTH_PAGE = [-1, 0, 1, 2, 4, 8, 16, 32, 64, 1e9]
DEPTH_SHARE = [0, 1, 2, 4, 8, 16, 32, 64, 1e9]
BURST = [0, 2, 10, 30, 120, 1440, 1e9]
PRE_BURST = [-1, 10, 60, 240, 1440, 1e9]


def cat(s, cats):
    """Dummies with a fixed category list (same columns in every bucket); first category dropped."""
    c = pd.Categorical(s.astype(str), categories=cats)
    return pd.get_dummies(c, drop_first=True).astype(float).set_axis(s.index)


def cut_labels(bins):
    return [str(i) for i in pd.IntervalIndex.from_breaks(bins)] + ["nan"]


def prepare(pages: pd.DataFrame) -> dict:
    """Return {spec: (df with y, user_id, fe key, design matrix)} for one bucket."""
    p = pages[pages.n_tab1 > 0].sort_values(["user_id", "time_ms"]).copy()
    p["s_start"] = p.groupby("session_id").date.transform("min")
    p = p[p.s_start >= EXP_START]
    p["y"] = p.session_end.astype(float)
    p["any_rand"] = (p.n_rand > 0).astype(float)
    p["n"] = p.n_videos.clip(upper=8)
    p["hr"] = p.hourmin // 100
    # burst state: minutes since the user's previous random page (earlier pages only)
    rt = p.time_ms.where(p.n_rand > 0)
    last_r = rt.groupby(p.user_id).transform(lambda s: s.ffill().shift(1))
    p["burst"] = pd.cut((p.time_ms - last_r) / 60000, BURST).astype(str)
    # session history
    g = p.groupby("session_id")
    p["seen_before"] = g.n_tab1.cumsum() - p.n_tab1
    p["rand_before"] = g.n_rand.cumsum() - p.n_rand
    p["rand_last3"] = sum(g.n_rand.shift(j).fillna(0) for j in (1, 2, 3))
    p["vid_last3"] = sum(g.n_tab1.shift(j).fillna(0) for j in (1, 2, 3))
    first = g.cumcount() == 0
    pre = pd.Series(np.where(first, (p.time_ms - last_r) / 60000, np.nan), index=p.index)
    p["pre_burst"] = pd.cut(pre.groupby(p.session_id).transform("first"), PRE_BURST).astype(str)

    out = {}
    hrs = [str(h) for h in range(24)]
    ns = [str(i) for i in range(1, 9)]
    # page-level specs: pure tab-1 pages
    a = p[(p.tab == 1) & (p.mixed_tabs == 0)]
    dep = pd.cut(a.page_in_session, DEPTH_PAGE).astype(str)
    base = pd.concat([cat(a.n, ns), cat(dep, cut_labels(DEPTH_PAGE)), cat(a.hr, hrs)], axis=1)
    out["page_userFE"] = (a, "user", pd.concat([a[["any_rand"]], base], axis=1))
    out["page_userFE_burst"] = (a, "user", pd.concat([a[["any_rand"]], base, cat(a.burst, cut_labels(BURST))], axis=1))
    out["page_userdayFE_burst"] = (a, "userday", pd.concat([a[["any_rand"]], base, cat(a.burst, cut_labels(BURST))], axis=1))
    o = a[a.n == 1]
    dep1 = pd.cut(o.page_in_session, DEPTH_PAGE).astype(str)
    out["page1video_userFE_burst"] = (o, "user", pd.concat(
        [o[["any_rand"]], cat(dep1, cut_labels(DEPTH_PAGE)), cat(o.hr, hrs), cat(o.burst, cut_labels(BURST))], axis=1))
    # session-history specs
    h = p[p.seen_before >= 6].copy()
    h["share_before"] = h.rand_before / h.seen_before
    dep2 = pd.cut(h.page_in_session, DEPTH_SHARE).astype(str)
    ctrl = pd.concat([cat(dep2, cut_labels(DEPTH_SHARE)), cat(h.hr, hrs), cat(h.n, ns),
                      np.log(h.seen_before).rename("log_seen")], axis=1)
    pb = cat(h.pre_burst, cut_labels(PRE_BURST))
    out["share_userFE"] = (h, "user", pd.concat([h[["share_before"]], ctrl], axis=1))
    out["share_userFE_preburst"] = (h, "user", pd.concat([h[["share_before"]], ctrl, pb], axis=1))
    out["share_userdayFE_preburst"] = (h, "userday", pd.concat([h[["share_before"]], ctrl, pb], axis=1))
    out["last3_userFE_preburst"] = (h, "user", pd.concat(
        [h[["rand_last3"]], ctrl, pb, np.log1p(h.vid_last3).rename("log_v3")], axis=1))
    out["last3_userdayFE_preburst"] = (h, "userday", pd.concat(
        [h[["rand_last3"]], ctrl, pb, np.log1p(h.vid_last3).rename("log_v3")], axis=1))
    return out


def demean(df, fe, X):
    key = df.user_id if fe == "user" else df.user_id.astype(np.int64) * 100000000 + df.date
    Xd = (X - X.groupby(key.values).transform("mean")).values
    yd = (df.y - df.y.groupby(key.values).transform("mean")).values
    return Xd, yd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["1k", "27k"], default="1k")
    ap.add_argument("--exclude-1k", action="store_true", help="drop the 1K users (ids 0-999) from 27K")
    args = ap.parse_args()
    P = paths(args.data)
    files = sorted((P["clean"] / "pages").glob("b*.parquet"))
    cols = ["user_id", "date", "hourmin", "time_ms", "tab", "mixed_tabs", "n_videos", "n_tab1", "n_rand",
            "session_id", "page_in_session", "session_end"]

    def load(f):
        pg = pd.read_parquet(f, columns=cols)
        pg = pg[pg.date >= 20220415]  # a week of history is enough for burst state; sessions filtered to exp start
        if args.exclude_1k:
            pg = pg[pg.user_id >= 1000]
        return pg

    acc = {}
    t = time.time()
    for f in files:  # pass 1: X'X, X'y
        for spec, (df, fe, X) in prepare(load(f)).items():
            Xd, yd = demean(df, fe, X)
            a = acc.setdefault(spec, {"XtX": 0, "Xty": 0, "n": 0, "ysum": 0, "users": set(), "names": list(X.columns)})
            a["XtX"] = a["XtX"] + Xd.T @ Xd
            a["Xty"] = a["Xty"] + Xd.T @ yd
            a["n"] += len(yd); a["ysum"] += df.y.sum(); a["users"] |= set(df.user_id.unique())
            a["xmean"] = a.get("xmean", 0) + df[X.columns[0]].sum()
    print(f"pass 1 done ({time.time() - t:.0f}s)", flush=True)
    for a in acc.values():
        a["beta"] = np.linalg.pinv(a["XtX"]) @ a["Xty"]
        a["meat"] = 0
    for f in files:  # pass 2: user-clustered meat
        for spec, (df, fe, X) in prepare(load(f)).items():
            a = acc[spec]
            Xd, yd = demean(df, fe, X)
            u = Xd * (yd - Xd @ a["beta"])[:, None]
            G = pd.DataFrame(u).groupby(df.user_id.values).sum().values
            a["meat"] = a["meat"] + G.T @ G
    print(f"pass 2 done ({time.time() - t:.0f}s)\n", flush=True)

    rows = []
    for spec, a in acc.items():
        Xi = np.linalg.pinv(a["XtX"])
        se = np.sqrt((Xi @ a["meat"] @ Xi)[0, 0])
        b = a["beta"][0]
        base = a["ysum"] / a["n"]
        rows.append({"spec": spec, "treatment": a["names"][0], "coef": b, "se": se, "t": b / se,
                     "base_rate": base, "pages": a["n"], "users": len(a["users"]), "mean_treatment": a["xmean"] / a["n"]})
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    show = res.assign(coef_pp=100 * res.coef, se_pp=100 * res.se, base_pct=100 * res.base_rate)
    print(show[["spec", "coef_pp", "se_pp", "t", "base_pct", "pages", "users", "mean_treatment"]].round(4).to_string(index=False))
    sh = res[res.treatment == "share_before"]
    for _, r in sh.iterrows():
        print(f"  {r.spec}: at a 10% random share -> {100 * r.coef * 0.10:+.3f} pp (95% CI +-{100 * 1.96 * r.se * 0.10:.3f}) "
              f"= {100 * r.coef * 0.10 / (100 * r.base_rate) * 100:+.1f}% relative")
    tag = args.data + ("_excl1k" if args.exclude_1k else "")
    res.to_csv(ROOT / f"runs/leave_checks_{tag}.csv", index=False)


if __name__ == "__main__":
    main()
