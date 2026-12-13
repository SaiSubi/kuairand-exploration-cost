"""Model 1, Version 2: V1 + collaborative taste block (audience match from 27K co-viewing). Same cross-fit and checks.

Usage: python src/08_model1_v2.py [--final-test]
Input:  data/1k/model1/views_v2.parquet (from 07_features_v2.py)
Output: data/1k/model1/oof_v2.parquet, runs/model1_v2_coefs.csv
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
_spec = importlib.util.spec_from_file_location("m5", ROOT / "src/05_model1_v1.py")
m5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m5)

COLLAB_NUM = ["v_aud", "v_lvdir", "a_aud", "a_lvdir"]
SPECS = {
    "V1 full (refit)": ["baseline", "context", "quality", "taste"],
    "V2 = V1 + collab": ["baseline", "context", "quality", "taste", "collab"],
    "V2b collab, no hand taste": ["baseline", "context", "quality", "collab"],
}
FULL = "V2 = V1 + collab"


def load_design():
    v = pd.read_parquet(DIR / "views_v2.parquet").reset_index(drop=True)
    top_fmt = v.loc[v.is_rand == 0, "upload_type"].value_counts().index[:14].tolist()
    blocks = m5.design(v, top_fmt)
    blocks["baseline"] = pd.concat([blocks["baseline"], v[["u_typ"]].astype(np.float32)], axis=1)
    blocks["collab"] = v[COLLAB_NUM].astype(np.float32)
    num_cols = m5.BASE_NUM + ["u_typ"] + m5.QUAL_NUM + m5.TASTE_NUM + COLLAB_NUM
    return v, blocks, num_cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-test", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)
    v, blocks, num_cols = load_design()
    rec = v.is_rand.to_numpy() == 0
    for b in blocks.values():
        for c in b.columns:
            if c in num_cols:
                b[c] = ((b[c] - v.loc[rec, c].mean()) / v.loc[rec, c].std()).astype(np.float32)
    y, users = v.long_view.to_numpy(), v.user_id.to_numpy()
    folds = list(GroupKFold(5).split(np.zeros(len(v)), groups=users))
    rng = np.random.default_rng(0)
    oof = {s: np.full(len(v), np.nan) for s in SPECS}
    contrib = {b: np.full(len(v), np.nan) for b in blocks}
    intercept = np.full(len(v), np.nan)
    coefs = []
    for spec, blist in SPECS.items():
        X = np.hstack([blocks[b].to_numpy(np.float32) for b in blist])
        cols = sum([list(blocks[b].columns) for b in blist], [])
        for tr, te in folds:
            tr = tr[rec[tr]]
            if len(tr) > m5.TRAIN_ROWS_PER_FOLD:
                tr = rng.choice(tr, m5.TRAIN_ROWS_PER_FOLD, replace=False)
            m = LogisticRegression(C=1.0, max_iter=500).fit(X[tr], y[tr])
            oof[spec][te] = m.predict_proba(X[te])[:, 1]
            if spec == FULL:
                coefs.append(pd.Series(m.coef_[0], index=cols))
                intercept[te] = m.intercept_[0]
                j = 0
                for b in blist:
                    nb = blocks[b].shape[1]
                    contrib[b][te] = X[te, j:j + nb] @ m.coef_[0][j:j + nb]
                    j += nb
        log(f"{spec} fitted")

    key = {s: "p" + str(i) for i, s in enumerate(SPECS)}
    out = v[["user_id", "video_id", "date", "page_id", "is_rand", "long_view", "is_like", "is_hate", "play_time_ms",
             "duration_ms", "page_n_rand", "mixed_tabs", "db", "v_n", "a_n"] if "v_n" in v else
            ["user_id", "video_id", "date", "page_id", "is_rand", "long_view", "is_like", "is_hate", "play_time_ms",
             "duration_ms", "page_n_rand", "mixed_tabs", "db", "v_reach"]].copy()
    for s in SPECS:
        out[key[s]] = oof[s]
    for b in blocks:
        out["c_" + b] = contrib[b]
    out["U"] = intercept + sum(contrib[b] for b in blocks)
    out["dev"] = (out.user_id % 2 == 0).astype(int)
    out.to_parquet(DIR / "oof_v2.parquet", index=False)

    r = out[out.is_rand == 0]
    print("\n1) Held-out users, recommended views:")
    print(f"   {'constant':28s} log loss {log_loss(r.long_view, np.full(len(r), r.long_view.mean())):.4f}")
    for s in SPECS:
        print(f"   {s:28s} log loss {log_loss(r.long_view, r[key[s]]):.4f}  AUC {roc_auc_score(r.long_view, r[key[s]]):.4f}")

    cf = pd.concat(coefs, axis=1)
    cm = pd.DataFrame({"coef": cf.mean(axis=1), "sd_across_folds": cf.std(axis=1)})
    cm.to_csv(ROOT / "runs/model1_v2_coefs.csv")
    print("\n2) Coefficients, V2 (per 1 SD):\n" + cm.loc[num_cols].round(3).to_string())
    t = r.assign(d=pd.qcut(r.c_collab, 10, labels=False)).groupby("d").agg(
        long_view=("long_view", "mean"), like_pct=("is_like", lambda s: 100 * s.mean()), hate_per_1000=("is_hate", lambda s: 1000 * s.mean()))
    print("\n   by decile of the collab part (recommended):\n" + t.T.round(3).to_string())

    for lab, dv in [("DEV", 1)] + ([("TEST", 0)] if args.final_test else []):
        h = out[out.dev == dv]
        rr = h[h.is_rand == 1]
        print(f"\n3) Random videos, {lab} half ({rr.user_id.nunique()} users, {len(rr):,} views)")
        for s in SPECS:
            p = rr[key[s]].clip(1e-6, 1 - 1e-6)
            U = np.log(p / (1 - p)).to_numpy()
            d = m5_offset(U, rr.long_view.to_numpy())
            print(f"   {s:28s} predicted {100 * p.mean():5.2f}% vs actual {100 * rr.long_view.mean():5.2f}% | AUC {roc_auc_score(rr.long_view, p):.3f} | best offset {d:+.2f}")
        pg = h[(h.page_n_rand == 1) & (h.mixed_tabs == 0)]
        g = pg.groupby("is_rand")[[f"c_{b}" for b in blocks] + ["U", "long_view"]].mean()
        dd = g.loc[1] - g.loc[0]
        print("   same pages, random minus recommended (log-odds, V2): " + "  ".join(f"{k}: {x:+.3f}" for k, x in dd.items() if k != "long_view"))
        print(f"   actual long view: recommended {g.loc[0, 'long_view']:.4f}, random {g.loc[1, 'long_view']:.4f} "
              f"(log-odds gap {np.log(g.loc[1,'long_view']/(1-g.loc[1,'long_view'])) - np.log(g.loc[0,'long_view']/(1-g.loc[0,'long_view'])):+.3f})")

    with open(ROOT / "runs/log.csv", "a") as f:
        f.write(f"{pd.Timestamp.now():%Y-%m-%d %H:%M},1k,model1_v2,\"V1 + collab audience features (27K SVD k=32)\","
                f"\"rec held-out log loss {log_loss(r.long_view, r[key[FULL]]):.4f} AUC {roc_auc_score(r.long_view, r[key[FULL]]):.4f}\",\"see runs/logs/model1_v2.log\"\n")


def m5_offset(U, y):
    grid = np.arange(-4, 1.001, 0.01)
    return grid[int(np.argmin([log_loss(y, 1 / (1 + np.exp(-(U + d))), labels=[0, 1]) for d in grid]))]


if __name__ == "__main__":
    main()
