"""Simple structural model: U = user baseline + video quality + context (fit on recommended views, 5-fold user cross-fit;
spec "M2 +quality" of 05_model1_v1.py, no taste terms) + delta * 1[slot was random]. How does delta vary?

Usage: python src/09_delta.py [--final-test]
Delta is estimated on random views of DEV-half users (even user_id): logit(LV) = U_hat + delta(x), U_hat as offset.
  x: video popularity (prior organic 27K views), user activity (pre-period videos/day quintile), session depth
     (videos before this page), minutes into session, video length, hour.
Reports: one-way delta by group (log-odds and long-view points lost per random slot), a joint model, and 5-fold CV
within dev users (constant vs heterogeneous delta). TEST half untouched unless --final-test.
Model-free check: tab-1 pages with exactly one random video, random vs recommended on the same pages, by user group
and depth (long view and watch time).
"""
import argparse

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from config import ROOT

D = ROOT / "data/1k/model1"
lg = lambda p: np.log(p / (1 - p))
sig = lambda z: 1 / (1 + np.exp(-z))


def groups(v):
    g = pd.DataFrame(index=v.index)
    g["popularity"] = pd.cut(np.expm1(v.v_reach), [-1, 0, 20, 100, 1000, 1e12],
                             labels=["0 (new)", "1-20", "21-100", "101-1000", ">1000"])
    g["user_activity"] = v.user_activity
    g["depth"] = pd.cut(v.videos_before, [-1, 0, 6, 24, 60, 150, 1e9],
                        labels=["first page", "1-6", "7-24", "25-60", "61-150", ">150"])
    g["min_in_session"] = pd.cut(v.min_in_session, [-1, 1, 5, 15, 30, 60, 1e9],
                                 labels=["<1", "1-5", "5-15", "15-30", "30-60", ">60"])
    g["length"] = pd.cut(v.duration_ms / 1000, [0, 12, 30, 60, 120, 1e9], labels=["<12s", "12-30s", "30-60s", "1-2m", ">2m"])
    g["hour"] = pd.cut(v.hr, [-1, 5, 11, 17, 21, 24], labels=["0-5", "6-11", "12-17", "18-21", "22-23"])
    return g


def fit_delta(df, cols):
    """Logit with offset U_hat; cols = categorical columns (first level of each = reference). Cluster SE by user."""
    X = pd.get_dummies(df[cols], drop_first=True).astype(float) if cols else pd.DataFrame(index=df.index)
    X = sm.add_constant(X, has_constant="add")
    m = sm.GLM(df.long_view, X, family=sm.families.Binomial(), offset=df.U).fit(
        cov_type="cluster", cov_kwds={"groups": df.user_id.to_numpy()})
    return m, X.columns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-test", action="store_true")
    args = ap.parse_args()
    o = pd.read_parquet(D / "oof_v1.parquet", columns=["user_id", "is_rand", "long_view", "p_M2", "page_n_rand",
                                                       "mixed_tabs", "play_time_ms", "duration_ms", "dev", "page_id"])
    v = pd.read_parquet(D / "views_v1.parquet", columns=["v_reach", "u_logact", "videos_before", "min_in_session", "hr"])
    o = pd.concat([o, v], axis=1)
    uq = o.groupby("user_id").u_logact.first()
    labs = ["lightest", "light", "middle", "heavy", "heaviest"]
    o["user_activity"] = o.user_id.map(pd.qcut(uq, 5, labels=labs)).astype(pd.CategoricalDtype(labs, ordered=True))
    o["U"] = lg(o.p_M2.clip(1e-6, 1 - 1e-6))
    o["watch_s"] = np.minimum(o.play_time_ms, 300_000) / 1000
    G = groups(o)
    o = pd.concat([o.drop(columns=[c for c in G.columns if c in o.columns]), G], axis=1)
    dims = list(G.columns)
    rr = o[(o.is_rand == 1) & (o.dev == 1)].copy()
    print(f"Base model (user + quality + context, no taste), random views of DEV users: {len(rr):,} views, {rr.user_id.nunique()} users")
    m0, _ = fit_delta(rr, [])
    d0 = m0.params["const"]
    print(f"Constant delta: {d0:+.3f} (SE {m0.bse['const']:.3f}); predicted-as-recommended {100*rr.p_M2.mean():.1f}% vs actual {100*rr.long_view.mean():.1f}%")

    # ---- one-way heterogeneity ----
    rows = []
    for dim in dims:
        for lev, h in rr.groupby(dim, observed=True):
            m, _ = fit_delta(h, [])
            rows.append({"dimension": dim, "group": lev, "n_random": len(h), "users": h.user_id.nunique(),
                         "as_if_recommended_lv": h.p_M2.mean(), "actual_lv": h.long_view.mean(),
                         "lv_points_lost": h.p_M2.mean() - h.long_view.mean(),
                         "delta": m.params["const"], "se": m.bse["const"]})
    one = pd.DataFrame(rows)
    one.to_csv(ROOT / "runs/delta_oneway_dev.csv", index=False)
    pd.set_option("display.width", 200)
    for dim in dims:
        t = one[one.dimension == dim].drop(columns="dimension").copy()
        for c in ["as_if_recommended_lv", "actual_lv", "lv_points_lost"]:
            t[c] = (100 * t[c]).round(1)
        print(f"\n== {dim} ==\n" + t.round(3).to_string(index=False))

    # ---- joint model ----
    main_dims = ["popularity", "user_activity", "depth", "length"]
    mj, cols = fit_delta(rr, main_dims)
    tab = pd.DataFrame({"coef": mj.params, "se": mj.bse}).round(3)
    print("\n== Joint model: delta = const + group shifts (reference: first level of each; log-odds) ==\n" + tab.to_string())
    tab.to_csv(ROOT / "runs/delta_joint_dev.csv")

    # ---- out-of-sample check within DEV users: constant vs heterogeneous ----
    res = {"constant": [], "joint (pop+user+depth+length)": [], "popularity only": [], "user only": [], "depth only": []}
    specs = {"constant": [], "joint (pop+user+depth+length)": main_dims, "popularity only": ["popularity"],
             "user only": ["user_activity"], "depth only": ["depth"]}
    pred = {k: np.zeros(len(rr)) for k in specs}
    for tr, te in GroupKFold(5).split(rr, groups=rr.user_id):
        a, b = rr.iloc[tr], rr.iloc[te]
        for k, cs in specs.items():
            m, c = fit_delta(a, cs)
            Xb = sm.add_constant(pd.get_dummies(b[cs], drop_first=True).astype(float), has_constant="add") if cs else sm.add_constant(pd.DataFrame(index=b.index), has_constant="add")
            Xb = Xb.reindex(columns=c, fill_value=0)
            pred[k][te] = sig(b.U.to_numpy() + Xb.to_numpy() @ m.params.to_numpy())
    print("\n== 5-fold CV across DEV users (log loss on random views; lower is better) ==")
    print(f"   no delta (model as fit on recommended): {log_loss(rr.long_view, rr.p_M2):.4f}")
    for k in specs:
        print(f"   {k:32s} {log_loss(rr.long_view, pred[k]):.4f}")

    # ---- model-free: same pages ----
    pg = o[(o.page_n_rand == 1) & (o.mixed_tabs == 0) & (o.dev == 1)]
    print("\n== Model-free, same pages (tab-1 pages with exactly one random video, DEV users) ==")
    for dim in ["user_activity", "depth"]:
        t = pg.groupby([dim, "is_rand"], observed=True).agg(lv=("long_view", "mean"), watch=("watch_s", "mean")).unstack()
        out = pd.DataFrame({"lv_rec": 100 * t[("lv", 0)], "lv_rand": 100 * t[("lv", 1)],
                            "lv_points_lost": 100 * (t[("lv", 0)] - t[("lv", 1)]),
                            "watch_rec_s": t[("watch", 0)], "watch_rand_s": t[("watch", 1)],
                            "watch_lost_pct": 100 * (1 - t[("watch", 1)] / t[("watch", 0)])})
        print(f"\n{dim}:\n" + out.round(1).to_string())

    if args.final_test:
        te = o[(o.is_rand == 1) & (o.dev == 0)]
        X = sm.add_constant(pd.get_dummies(te[main_dims], drop_first=True).astype(float), has_constant="add").reindex(columns=cols, fill_value=0)
        p_het = sig(te.U.to_numpy() + X.to_numpy() @ mj.params.to_numpy())
        p_con = sig(te.U.to_numpy() + d0)
        print(f"\n== TEST half ({len(te):,} random views): log loss no delta {log_loss(te.long_view, te.p_M2):.4f}, "
              f"constant {log_loss(te.long_view, p_con):.4f}, heterogeneous {log_loss(te.long_view, p_het):.4f}")
        te = te.assign(p_het=p_het)
        for dim in main_dims:
            print(te.groupby(dim, observed=True).agg(actual=("long_view", "mean"), pred=("p_het", "mean"), n=("long_view", "size")).round(3).T.to_string())


if __name__ == "__main__":
    main()
