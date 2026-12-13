"""Is Model 1 limited by the amount of training data? Learning curves over the number of training users.

Usage: python src/06_learning_curve.py [--version v1|v2]
For each of 5 user folds, train the full model on random subsets of the other folds' users (25 ... all) and score the
held-out fold: recommended views (log loss, AUC) and random views of DEV-half users (AUC within random, best offset).
Also reports in-sample vs out-of-sample log loss for the largest fit (overfitting check).
"""
import argparse
import importlib.util
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from config import ROOT

DIR = ROOT / "data/1k/model1"
SIZES = [25, 50, 100, 200, 400, 10_000]  # 10_000 = all training users of the fold


def load_module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"src/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def best_offset(U, y):
    grid = np.arange(-4, 1.001, 0.01)
    ll = [log_loss(y, 1 / (1 + np.exp(-(U + d))), labels=[0, 1]) for d in grid]
    return grid[int(np.argmin(ll))], min(ll)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1", choices=["v1", "v2"])
    args = ap.parse_args()
    t0 = time.time()
    if args.version == "v1":
        m5 = load_module("05_model1_v1")
        v = pd.read_parquet(DIR / "views_v1.parquet").reset_index(drop=True)
        top_fmt = v.loc[v.is_rand == 0, "upload_type"].value_counts().index[:14].tolist()
        blocks = m5.design(v, top_fmt)
        num_cols = m5.BASE_NUM + m5.QUAL_NUM + m5.TASTE_NUM
    else:
        m7 = load_module("08_model1_v2")
        v, blocks, num_cols = m7.load_design()
    rec = v.is_rand.to_numpy() == 0
    for b in blocks.values():
        for c in b.columns:
            if c in num_cols:
                b[c] = ((b[c] - v.loc[rec, c].mean()) / v.loc[rec, c].std()).astype(np.float32)
    X = np.hstack([b.to_numpy(np.float32) for b in blocks.values()])
    y = v.long_view.to_numpy()
    users = v.user_id.to_numpy()
    dev = (users % 2 == 0)
    rng = np.random.default_rng(0)
    rows = []
    for k, (tr_all, te) in enumerate(GroupKFold(5).split(X, groups=users)):
        tr_users = np.unique(users[tr_all])
        te_rec = te[rec[te]]
        te_rand = te[(~rec[te]) & dev[te]]
        for n in SIZES:
            pick = rng.choice(tr_users, min(n, len(tr_users)), replace=False)
            tr = tr_all[np.isin(users[tr_all], pick) & rec[tr_all]]
            if len(tr) > 1_500_000:
                tr = rng.choice(tr, 1_500_000, replace=False)
            m = LogisticRegression(C=1.0, max_iter=500).fit(X[tr], y[tr])
            p_rec = m.predict_proba(X[te_rec])[:, 1]
            U_rand = m.decision_function(X[te_rand])
            d, ll_off = best_offset(U_rand, y[te_rand])
            row = {"fold": k, "train_users": len(pick), "train_rows": len(tr),
                   "rec_logloss": log_loss(y[te_rec], p_rec), "rec_auc": roc_auc_score(y[te_rec], p_rec),
                   "rand_auc": roc_auc_score(y[te_rand], U_rand), "rand_offset": d, "rand_logloss_offset": ll_off}
            if n == SIZES[-1]:
                row["train_logloss_insample"] = log_loss(y[tr], m.predict_proba(X[tr])[:, 1])
            rows.append(row)
        print(f"[{time.time() - t0:5.0f}s] fold {k} done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(ROOT / f"runs/learning_curve_{args.version}.csv", index=False)
    g = r.assign(size=r.train_users.where(r.train_users < 500, -1)).groupby("size").agg(
        train_users=("train_users", "mean"), train_rows=("train_rows", "mean"), rec_logloss=("rec_logloss", "mean"),
        rec_auc=("rec_auc", "mean"), rand_auc=("rand_auc", "mean"), rand_offset=("rand_offset", "mean"),
        rand_logloss_offset=("rand_logloss_offset", "mean"))
    print(f"\nLearning curve ({args.version}; mean over 5 held-out folds):")
    print(g.sort_values("train_users").round(4).to_string(index=False))
    full = r[r.train_users > 500]
    print(f"\nLargest fit: in-sample log loss {full.train_logloss_insample.mean():.4f} vs held-out {full.rec_logloss.mean():.4f}")


if __name__ == "__main__":
    main()
