"""Clean downstream tests from the random DRAW: do worse random videos hurt later engagement or next-day return?

Usage: python src/17_draw_quality_effects.py   (27K, 1K users excluded)
The number of random slots a user gets is not cleanly random (varies with unobserved list requests), but WHICH pool video
fills a slot is a uniform draw. Draw quality (good/bad) as in src/16_random_quality_leaving.py: the pool video's long-view
rate in random slots among OTHER users. The viewer's own long view: good 13.5% vs bad 5.1%.

A) Spillover. Unit: tab-1 page k of an experiment-period session (k >= 3) with recommended tab-1 videos. Outcomes: mean
   long view and mean watch seconds (capped 300) of the RECOMMENDED videos on page k. Treatments: good and bad random
   videos on pages k-1, k-2, k-3, k-4..k-10 and on page k itself (order within page unknown). Session FE, page-hour
   bins, tab-1 videos on lag pages. Key number: bad minus good.
B) Next-day return. Unit: user-day d (experiment period, user active on d, d <= May 7). Given the number of random draws
   that day, the number of BAD draws is a coin flip. Outcomes on d+1: active, tab-1 videos, watch minutes, sessions.
   Placebo: the same outcomes on d-1. NOTE: part B here caps draw-count dummies at 10+, which confounds bad draws with
   activity (placebo fails); use src/18_next_day_draws.py (exact draw-count controls) for the next-day result.
   Regressors: bad draws; controls: number of random draws (dummies 0..9, 10+),
   calendar-day dummies; user FE. SEs clustered by user.
"""
import importlib.util
import time

import numpy as np
import pandas as pd

from config import ROOT, EXP_START, paths

P = paths("27k")
HOURS = [-1, 5, 9, 13, 17, 21, 24]
_s = importlib.util.spec_from_file_location("m15", ROOT / "src/16_random_quality_leaving.py")
m15 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m15)


def fe_fit(parts, names, ycols):
    """parts: list of (Zd float32 [y..., X...], user ids); Zd already demeaned within FE groups."""
    ny = len(ycols)
    XtX = sum(Z[:, ny:].astype(np.float64).T @ Z[:, ny:].astype(np.float64) for Z, _ in parts)
    A = np.linalg.pinv(XtX)
    out = {}
    for j, y in enumerate(ycols):
        Xty = sum(Z[:, ny:].astype(np.float64).T @ Z[:, j].astype(np.float64) for Z, _ in parts)
        b = A @ Xty
        meat = np.zeros_like(XtX)
        for Z, U in parts:
            X = Z[:, ny:].astype(np.float64)
            e = Z[:, j].astype(np.float64) - X @ b
            cl = pd.factorize(U)[0]
            sc = np.zeros((cl.max() + 1, X.shape[1]))
            np.add.at(sc, cl, X * e[:, None])
            meat += sc.T @ sc
        out[y] = (pd.Series(b, index=names), pd.DataFrame(A @ meat @ A, index=names, columns=names))
    return out


def demean(M, keys):
    codes = pd.factorize(keys)[0]
    cnt = np.bincount(codes)
    s = np.zeros((cnt.size, M.shape[1]))
    np.add.at(s, codes, M)
    keep = cnt[codes] > 1
    return (M - (s / cnt[:, None])[codes])[keep].astype(np.float32), keep


def diff(b, V, bad, good):
    d = b[bad] - b[good]
    return d, np.sqrt(V.loc[bad, bad] + V.loc[good, good] - 2 * V.loc[bad, good])


def main():
    t0 = time.time()
    q = m15.draw_quality()[["user_id", "video_id", "good"]]
    lag_groups = {"l1": [1], "l2": [2], "l3": [3], "l4_10": list(range(4, 11))}
    A_parts, ud_rows = [], []
    for f in sorted((P["clean"] / "pages").glob("b*.parquet")):
        pg = pd.read_parquet(f, columns=["user_id", "date", "hourmin", "session_id", "page_id", "page_in_session", "n_tab1",
                                         "n_videos", "play_s"], filters=[("date", ">=", 20220420)])
        pg = pg[pg.user_id >= 1000]
        it = pd.read_parquet(P["clean"] / "interactions" / f.name,
                             columns=["user_id", "video_id", "page_id", "is_rand", "tab", "long_view", "play_time_ms", "date"],
                             filters=[("date", ">=", 20220420), ("tab", "==", 1)])
        it = it[it.user_id >= 1000]
        rec = it[it.is_rand == 0]
        ra = it[it.is_rand == 1].merge(q, on=["user_id", "video_id"], how="left")
        ra["good"] = ra.good.fillna(0)
        r_page = rec.assign(w=np.minimum(rec.play_time_ms, 300_000) / 1000).groupby("page_id").agg(
            n_rec=("long_view", "size"), lv=("long_view", "mean"), watch=("w", "mean"))
        g_page = ra.groupby("page_id").good.agg(["sum", "count"])
        pg["good"] = pg.page_id.map(g_page["sum"]).fillna(0)
        pg["bad"] = pg.page_id.map(g_page["count"] - g_page["sum"]).fillna(0)
        pg = pg.join(r_page, on="page_id")

        # ---------- A) spillover ----------
        s = pg.sort_values(["session_id", "page_in_session"])
        s = s[s.groupby("session_id").date.transform("first") >= EXP_START]
        gs = s.groupby("session_id", sort=False)
        cols, names = [], []
        for nm, js in lag_groups.items():
            for c in ["good", "bad"]:
                cols.append(sum(gs[c].shift(j).fillna(0).to_numpy(np.float64) for j in js)); names.append(f"{c}_{nm}")
            cols.append(sum(gs.n_tab1.shift(j).fillna(0).to_numpy(np.float64) for j in js)); names.append(f"vids_{nm}")
        cols += [s.good.to_numpy(np.float64), s.bad.to_numpy(np.float64), s.n_tab1.to_numpy(np.float64),
                 (gs.n_videos.shift(1) == 1).to_numpy(np.float64)]
        names += ["good_same", "bad_same", "vids_same", "onevid_l1"]
        hr = pd.get_dummies(pd.cut(s.hourmin // 100, HOURS), drop_first=True).to_numpy(np.float64)
        names += [f"hr{i}" for i in range(hr.shape[1])]
        X = np.column_stack(cols + [hr])
        ok = (s.page_in_session.to_numpy() >= 3) & (s.n_rec.fillna(0).to_numpy() > 0)
        Z = np.column_stack([s.lv.to_numpy(np.float64), s.watch.to_numpy(np.float64), X])[ok]
        Zd, keep = demean(Z, s.session_id.to_numpy()[ok])
        A_parts.append((Zd, s.user_id.to_numpy()[ok][keep]))

        # ---------- B) user-day table ----------
        ud = pg.groupby(["user_id", "date"]).agg(videos=("n_tab1", "sum"), minutes=("play_s", "sum"),
                                                 sessions=("session_id", "nunique"), n_good=("good", "sum"), n_bad=("bad", "sum"))
        ud_rows.append(ud.reset_index())
        print(f"[{time.time() - t0:5.0f}s] {f.name}", flush=True)
    A_names = names
    resA = fe_fit(A_parts, A_names, ["lv", "watch"])
    del A_parts

    # ---------- B) next-day ----------
    ud = pd.concat(ud_rows, ignore_index=True)
    ud["minutes"] = ud.minutes / 60
    days = sorted(d for d in ud.date.unique() if d >= 20220421)
    nxt = {d: days[i + 1] for i, d in enumerate(days[:-1])}
    prv = {d: days[i - 1] for i, d in enumerate(days) if i > 0}
    base = ud.set_index(["user_id", "date"])[["videos", "minutes", "sessions"]]
    t = ud[(ud.date >= EXP_START) & (ud.date < max(days))].copy()
    for lab, mp in [("next", nxt), ("prev", prv)]:
        key = pd.MultiIndex.from_arrays([t.user_id, t.date.map(mp)])
        o = base.reindex(key)
        t[f"{lab}_active"] = o.videos.notna().to_numpy().astype(float)
        for c in ["videos", "minutes", "sessions"]:
            t[f"{lab}_{c}"] = o[c].fillna(0).to_numpy()
    t["n_rand"] = t.n_good + t.n_bad
    nr = pd.get_dummies(pd.Categorical(t.n_rand.clip(upper=10).astype(int)), prefix="nr", drop_first=True).astype(float)
    dd = pd.get_dummies(pd.Categorical(t.date), prefix="d", drop_first=True).astype(float)
    Xb = pd.concat([t[["n_bad"]].reset_index(drop=True), nr.reset_index(drop=True), dd.reset_index(drop=True)], axis=1)
    ycols = [f"{lab}_{c}" for lab in ["next", "prev"] for c in ["active", "videos", "minutes", "sessions"]]
    Zb = np.column_stack([t[ycols].to_numpy(np.float64), Xb.to_numpy(np.float64)])
    Zbd, keep = demean(Zb, t.user_id.to_numpy())
    resB = fe_fit([(Zbd, t.user_id.to_numpy()[keep])], list(Xb.columns), ycols)

    # ---------- report ----------
    rows = []
    print("\nA) Spillover onto RECOMMENDED videos on page k (session FE): effect of one good vs one bad random video")
    for y, (b, V) in resA.items():
        for nm in list(lag_groups) + ["same"]:
            d, sd = diff(b, V, f"bad_{nm}", f"good_{nm}")
            rows.append({"test": "spillover", "outcome": y, "where": nm, "good": b[f"good_{nm}"], "se_good": np.sqrt(V.loc[f"good_{nm}", f"good_{nm}"]),
                         "bad": b[f"bad_{nm}"], "se_bad": np.sqrt(V.loc[f"bad_{nm}", f"bad_{nm}"]), "bad_minus_good": d, "se_diff": sd})
    print("\nB) Next-day return (user FE + calendar day + number of draws): effect of ONE more bad draw (instead of good)")
    for y, (b, V) in resB.items():
        rows.append({"test": "next_day" if y.startswith("next") else "placebo_prev_day", "outcome": y, "where": "day",
                     "bad_minus_good": b["n_bad"], "se_diff": np.sqrt(V.loc["n_bad", "n_bad"]), "mean": t[y].mean()})
    r = pd.DataFrame(rows)
    r["t"] = r.bad_minus_good / r.se_diff
    r.to_csv(ROOT / "runs/draw_quality_effects_27k_excl1k.csv", index=False)
    pd.set_option("display.width", 220)
    print(r.round(5).to_string(index=False))
    print(f"\nuser-days {len(t):,}; with >= 1 random draw {(t.n_rand > 0).mean():.1%}; mean draws {t.n_rand.mean():.2f}; "
          f"mean rec LV on pages {np.nanmean([0]):.0f}")


if __name__ == "__main__":
    main()
