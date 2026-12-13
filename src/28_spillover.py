"""Spillover check: does a random video lower engagement on the RECOMMENDED videos that follow it in the session?

Usage: python src/28_spillover.py            (1K; uses Model 1 V2 out-of-fold predictions)
Unit: recommended tab-1 view in the experiment period. Treatments: random videos on the previous 1, 2, 3 pages of the
same session, on the same page (order within page unknown), and on the NEXT page (placebo: should be ~0).
Controls: videos on those pages, whether those pages exist, depth bins, minutes-in-session bins. Fixed effects: session
(main; placement passed the balance test within session) or user x day. SEs clustered by user.
Outcomes: long view; watch seconds (capped 300); predicted long view from Model 1 (= recommender channel: did the
next videos change?); long view minus predicted (= user channel: same kind of video, watched less?).
"""
import time

import numpy as np
import pandas as pd

from config import ROOT, EXP_START

D = ROOT / "data/1k"
LAGS = [1, 2, 3]


def fe_ols(df, ycols, xcols, fe, cluster):
    """OLS with one absorbed fixed effect (within transform) and cluster-robust SEs."""
    g = df.groupby(fe, sort=False)
    cols = ycols + xcols
    W = df[cols].to_numpy(np.float64) - g[cols].transform("mean").to_numpy(np.float64)
    X, Ys = W[:, len(ycols):], W[:, :len(ycols)]
    XtX_inv = np.linalg.pinv(X.T @ X)
    codes = pd.factorize(df[cluster])[0]
    out = {}
    for j, yc in enumerate(ycols):
        b = XtX_inv @ (X.T @ Ys[:, j])
        e = Ys[:, j] - X @ b
        S = np.zeros((X.shape[1], X.shape[1]))
        sc = np.zeros((codes.max() + 1, X.shape[1]))
        np.add.at(sc, codes, X * e[:, None])
        S = sc.T @ sc
        V = XtX_inv @ S @ XtX_inv
        out[yc] = pd.DataFrame({"coef": b, "se": np.sqrt(np.diag(V))}, index=xcols)
    return out


def main():
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)
    pg = pd.read_parquet(D / "clean/pages", columns=["page_id", "user_id", "date", "session_id", "page_in_session", "n_rand", "n_tab1"])
    pg = pg.sort_values(["session_id", "page_in_session"]).reset_index(drop=True)
    s = pg.groupby("session_id", sort=False)
    for L in LAGS:
        pg[f"rand_l{L}"] = s.n_rand.shift(L).fillna(0)
        pg[f"vids_l{L}"] = s.n_tab1.shift(L).fillna(0)
        pg[f"has_l{L}"] = (pg.page_in_session >= L).astype(float)
    pg["rand_lead1"] = s.n_rand.shift(-1).fillna(0)
    pg["vids_lead1"] = s.n_tab1.shift(-1).fillna(0)
    pg["has_lead1"] = s.n_rand.shift(-1).notna().astype(float)
    pg["rand_same"] = pg.n_rand

    o = pd.read_parquet(D / "model1/oof_v2.parquet", columns=["user_id", "page_id", "date", "is_rand", "long_view", "play_time_ms", "p1"])
    ctx = pd.read_parquet(D / "model1/views_v1.parquet", columns=["videos_before", "min_in_session"])
    o = pd.concat([o, ctx], axis=1)
    o = o[(o.is_rand == 0) & (o.date >= EXP_START)].merge(pg.drop(columns=["user_id", "date"]), on="page_id")
    o["watch_s"] = np.minimum(o.play_time_ms, 300_000) / 1000
    o["pred"] = o.p1
    o["resid"] = o.long_view - o.p1
    o["uday"] = o.user_id.astype(np.int64) * 100_000_000 + o.date
    depth = pd.get_dummies(pd.cut(o.videos_before, [-1, 0, 6, 24, 60, 150, 400, 1e9]), prefix="depth", drop_first=True).astype(float)
    mins = pd.get_dummies(pd.cut(o.min_in_session, [-1, 1, 5, 15, 30, 60, 120, 1e9]), prefix="min", drop_first=True).astype(float)
    depth.columns = [f"depth{i}" for i in range(depth.shape[1])]
    mins.columns = [f"min{i}" for i in range(mins.shape[1])]
    o = pd.concat([o.reset_index(drop=True), depth.reset_index(drop=True), mins.reset_index(drop=True)], axis=1)
    treat = [f"rand_l{L}" for L in LAGS] + ["rand_same", "rand_lead1"]
    ctrl = [f"vids_l{L}" for L in LAGS] + [f"has_l{L}" for L in LAGS] + ["vids_lead1", "has_lead1"] + list(depth.columns) + list(mins.columns)
    ys = ["long_view", "watch_s", "pred", "resid"]
    log(f"{len(o):,} recommended views, {o.session_id.nunique():,} sessions; share with a random video on previous page "
        f"{(o.rand_l1 > 0).mean():.2%}")
    print("\nMeans:", o[ys].mean().round(4).to_dict())
    rows = []
    for fe in ["session_id", "uday"]:
        res = fe_ols(o, ys, treat + ctrl, fe, "user_id")
        for y in ys:
            for t in treat:
                rows.append({"fe": fe, "outcome": y, "treatment": t, "coef": res[y].loc[t, "coef"], "se": res[y].loc[t, "se"]})
        log(f"{fe} FE done")
    r = pd.DataFrame(rows)
    r["t"] = r.coef / r.se
    r.to_csv(ROOT / "runs/spillover_1k.csv", index=False)
    for fe in ["session_id", "uday"]:
        print(f"\nFE = {fe}: effect of ONE random video (rows: where it was; columns: outcome on later recommended videos)")
        w = r[r.fe == fe].pivot(index="treatment", columns="outcome", values="coef").loc[treat, ys]
        se = r[r.fe == fe].pivot(index="treatment", columns="outcome", values="se").loc[treat, ys]
        print(pd.DataFrame({c: [f"{w.loc[i, c]:+.4f} ({se.loc[i, c]:.4f})" for i in treat] for c in ys}, index=treat).to_string())


if __name__ == "__main__":
    main()
