"""Model 1, Version 1: logit of long view on baseline + quality + taste + context; cross-fit by user; validate on random.

Usage: python src/05_model1_v1.py [--final-test]
Input:  data/1k/model1/views_v1.parquet (from 04_features_v1.py)
Output: data/1k/model1/oof_v1.parquet (out-of-fold predictions and block contributions), runs/model1_v1_*.csv

Rules: train ONLY on recommended views; every prediction is for users held out of the fit (5-fold GroupKFold).
Random videos: users with even id = "dev" half (used here); odd id = "test" half, reported only with --final-test.
U = intercept + baseline + quality + taste + context (log-odds of long view); P = exp(U) / (1 + exp(U)).
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from config import ROOT

DIR = ROOT / "data/1k/model1"
SEED = 0
TRAIN_ROWS_PER_FOLD = 1_500_000

BASE_NUM = ["u_base", "u_logact"]
QUAL_NUM = ["v_qual", "v_reach", "v_new", "a_qual", "a_reach", "vertical", "is_ad"]
TASTE_NUM = ["tag_aff", "tag_fam", "no_tag", "auth_aff", "auth_seen", "dur_aff", "fmt_aff", "reach_aff"]


def bins(s, edges, name):
    return pd.Series(pd.cut(s, edges, right=False).astype(str), index=s.index, name=name)


def design(v: pd.DataFrame, top_fmt) -> dict:
    """Return {block: DataFrame} with fixed columns (same in every fold)."""
    cat = lambda s, cats: pd.get_dummies(pd.Categorical(s.astype(str), categories=cats), drop_first=True).astype(np.float32).set_axis(v.index).add_prefix(s.name + "=")
    fmt = v.upload_type.where(v.upload_type.isin(top_fmt), "other").rename("fmt")
    age = bins(v.age_days, [0, 1, 2, 4, 8, 15, 31, 91, 1e9], "age")
    depth = bins(v.videos_before, [0, 1, 7, 25, 61, 151, 401, 1e9], "depth")
    mins = bins(v.min_in_session, [0, 1, 5, 15, 30, 60, 120, 1e9], "min_in_sess")
    tab6 = v.n_tab6.clip(upper=2).rename("tab6")
    q = pd.concat([v[QUAL_NUM].astype(np.float32),
                   cat(v.db.rename("len_bin"), [str(i) for i in range(8)]),
                   cat(fmt, ["other"] + list(top_fmt)),
                   cat(v.music_type.rename("music"), [str(m) for m in [-1, 1, 4, 7, 8, 9, 11]]),
                   cat(age, sorted(age.unique()))], axis=1)
    c = pd.concat([cat(depth, sorted(depth.unique())), cat(mins, sorted(mins.unique())),
                   cat(v.hr.rename("hr"), [str(h) for h in range(24)]),
                   cat(v.date.rename("day"), sorted(v.date.astype(str).unique())),
                   cat(tab6, ["0", "1", "2"])], axis=1)
    return {"baseline": v[BASE_NUM].astype(np.float32), "quality": q, "taste": v[TASTE_NUM].astype(np.float32), "context": c}


SPECS = {  # nested specs for the ablation
    "M1 baseline+context": ["baseline", "context"],
    "M2 +quality": ["baseline", "context", "quality"],
    "M3 +taste (full)": ["baseline", "context", "quality", "taste"],
    "M3b taste, no quality": ["baseline", "context", "taste"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-test", action="store_true", help="also report the held-back random-test half (look ONCE)")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)

    v = pd.read_parquet(DIR / "views_v1.parquet")
    v = v.reset_index(drop=True)
    top_fmt = v.loc[v.is_rand == 0, "upload_type"].value_counts().index[:14].tolist()
    blocks = design(v, top_fmt)
    num_cols = BASE_NUM + QUAL_NUM + TASTE_NUM
    rec = v.is_rand.to_numpy() == 0
    # standardize numeric columns with recommended-view stats (so coefficients are per 1 SD)
    mu = {c: v.loc[rec, c].mean() for c in num_cols}
    sd = {c: v.loc[rec, c].std() for c in num_cols}
    for b in blocks.values():
        for c in b.columns:
            if c in mu:
                b[c] = ((b[c] - mu[c]) / sd[c]).astype(np.float32)
    y = v.long_view.to_numpy()
    users = v.user_id.to_numpy()
    log(f"rows {len(v):,} (recommended {rec.sum():,}, random {(~rec).sum():,}); columns per block: "
        + ", ".join(f"{k} {b.shape[1]}" for k, b in blocks.items()))

    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(np.zeros(len(v)), groups=users))
    rng = np.random.default_rng(SEED)
    oof = {s: np.full(len(v), np.nan) for s in SPECS}
    contrib = {b: np.full(len(v), np.nan) for b in blocks}
    intercept = np.full(len(v), np.nan)
    coefs = []
    for spec, blist in SPECS.items():
        X = np.hstack([blocks[b].to_numpy(np.float32) for b in blist])
        cols = sum([list(blocks[b].columns) for b in blist], [])
        for k, (tr, te) in enumerate(folds):
            tr = tr[rec[tr]]
            if len(tr) > TRAIN_ROWS_PER_FOLD:
                tr = rng.choice(tr, TRAIN_ROWS_PER_FOLD, replace=False)
            m = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs").fit(X[tr], y[tr])
            oof[spec][te] = m.predict_proba(X[te])[:, 1]
            if spec == "M3 +taste (full)":
                coefs.append(pd.Series(m.coef_[0], index=cols))
                intercept[te] = m.intercept_[0]
                j = 0
                for b in blist:
                    nb = blocks[b].shape[1]
                    contrib[b][te] = X[te, j:j + nb] @ m.coef_[0][j:j + nb]
                    j += nb
        log(f"{spec} fitted")

    out = v[["user_id", "video_id", "date", "page_id", "is_rand", "long_view", "is_like", "is_hate", "is_click",
             "play_time_ms", "duration_ms", "page_n_rand", "mixed_tabs", "db"]].copy()
    for s in SPECS:
        out["p_" + s.split()[0]] = oof[s]
    for b in blocks:
        out["c_" + b] = contrib[b]
    out["U"] = intercept + sum(contrib[b] for b in blocks)
    out["dev"] = (out.user_id % 2 == 0).astype(int)
    out.to_parquet(DIR / "oof_v1.parquet", index=False)

    # ---------------- 1. fit on held-out users' RECOMMENDED views ----------------
    r = out[out.is_rand == 0]
    rows = [{"spec": "M0 constant", "log_loss": log_loss(r.long_view, np.full(len(r), r.long_view.mean())), "auc": 0.5}]
    for s in SPECS:
        p = r["p_" + s.split()[0]]
        rows.append({"spec": s, "log_loss": log_loss(r.long_view, p), "auc": roc_auc_score(r.long_view, p)})
    fit = pd.DataFrame(rows)
    print("\n1) Held-out users, recommended views (5-fold cross-fit by user):")
    print(fit.round(4).to_string(index=False))
    cal = r.assign(dec=pd.qcut(r.p_M3, 10, labels=False)).groupby("dec").agg(pred=("p_M3", "mean"), actual=("long_view", "mean"))
    print("\n   calibration, full model (deciles of predicted):\n" + cal.T.round(3).to_string())

    # ---------------- 2. sanity checks ----------------
    cf = pd.concat(coefs, axis=1)
    cm = pd.DataFrame({"coef": cf.mean(axis=1), "sd_across_folds": cf.std(axis=1)})
    print("\n2) Coefficients, full model (numeric: per 1 SD; mean over 5 folds)")
    print(cm.loc[num_cols].round(3).to_string())
    print("\n   length bins (vs < 7s):", cm.loc[[c for c in cm.index if c.startswith("len_bin")], "coef"].round(2).to_dict())
    print("   age bins:", cm.loc[[c for c in cm.index if c.startswith("age=")], "coef"].round(2).to_dict())
    dec = r.assign(dec=pd.qcut(r.U, 10, labels=False)).groupby("dec").agg(
        long_view=("long_view", "mean"), like_pct=("is_like", lambda s: 100 * s.mean()), hate_per_1000=("is_hate", lambda s: 1000 * s.mean()))
    print("\n   by decile of predicted utility U (recommended, held-out users):\n" + dec.T.round(3).to_string())
    cm.to_csv(ROOT / "runs/model1_v1_coefs.csv")

    # ---------------- 3. random videos (dev half only unless --final-test) ----------------
    halves = [("DEV", 1)] + ([("TEST", 0)] if args.final_test else [])
    for lab, dv in halves:
        h = out[out.dev == dv]
        rr = h[h.is_rand == 1]
        print(f"\n3) Random videos, {lab} half ({rr.user_id.nunique()} users, {len(rr):,} random views; never used in training)")
        for s in SPECS:
            p = rr["p_" + s.split()[0]]
            print(f"   {s:24s} predicted LV {100*p.mean():5.2f}% vs actual {100*rr.long_view.mean():5.2f}% | "
                  f"AUC within random {roc_auc_score(rr.long_view, p):.3f} | log loss {log_loss(rr.long_view, p):.4f}")
        pg = h[(h.page_n_rand == 1) & (h.mixed_tabs == 0)]
        g = pg.groupby("is_rand").agg(n=("long_view", "size"), actual=("long_view", "mean"),
                                      **{f"pred_{s.split()[0]}": ("p_" + s.split()[0], "mean") for s in SPECS},
                                      **{f"U_{b}": ("c_" + b, "mean") for b in blocks}, U=("U", "mean"))
        g.index = g.index.map({0: "recommended", 1: "random"})
        print(f"\n   Same pages (tab-1 pages with exactly one random video): long view, actual vs predicted")
        print(g[["n", "actual"] + [f"pred_{s.split()[0]}" for s in SPECS]].round(4).to_string())
        act_gap = g.loc["random", "actual"] / g.loc["recommended", "actual"] - 1
        for s in SPECS:
            k = f"pred_{s.split()[0]}"
            print(f"   {s:24s} predicted gap {g.loc['random', k] / g.loc['recommended', k] - 1:+.1%} (actual {act_gap:+.1%})")
        d = g.loc["random", [f"U_{b}" for b in blocks] + ["U"]] - g.loc["recommended", [f"U_{b}" for b in blocks] + ["U"]]
        print("\n   Where the predicted utility gap comes from (random minus recommended, log-odds, full model):")
        print("   " + "  ".join(f"{k[2:] if k != 'U' else 'TOTAL'}: {val:+.3f}" for k, val in d.items()))
        cal_r = rr.assign(q=pd.qcut(rr.p_M3, 5, labels=False, duplicates="drop")).groupby("q").agg(pred=("p_M3", "mean"), actual=("long_view", "mean"), n=("long_view", "size"))
        print("\n   Calibration on random views (quintiles of predicted):\n" + cal_r.T.round(3).to_string())

    with open(ROOT / "runs/log.csv", "a") as f:
        m3 = fit[fit.spec.str.startswith("M3 ")].iloc[0]
        f.write(f"{pd.Timestamp.now():%Y-%m-%d %H:%M},1k,model1_v1,\"logit long view; baseline+quality+taste+context; 5-fold user cross-fit; "
                f"{TRAIN_ROWS_PER_FOLD:,} train rows/fold\",\"rec held-out log loss {m3.log_loss:.4f} AUC {m3.auc:.4f}\",\"see runs/model1_v1_coefs.csv\"\n")


if __name__ == "__main__":
    main()
