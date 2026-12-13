"""Within-session leaving test: does a session end more often in the pages right AFTER a random video?

Usage: python src/20_within_session.py --data 1k|27k [--exclude-1k]
Rows: pages k of sessions that start in the experiment period. Outcome: session ends at page k (k = last page).
Treatment: random videos on page k-j (j = 1..L), i.e. on COMPLETE earlier pages (the last page is truncated, so its own
content is never used). Session fixed effects: every comparison is within one session, where random placement passed the
balance test. Only LOCAL lag indicators are used (anything that grows with depth would be mechanically tied to the last
page). Sample: pages k >= L so every lag page exists. Controls: tab-1 videos on each lag page, 1-video lag pages.
Specs: A) L = 3 (pages k >= 3); B) L = 8 (pages k >= 8) to see whether the effect fades. LPM, SEs clustered by user.
Under no effect and placement independent of depth, the coefficients are 0.
"""
import argparse
import time

import numpy as np
import pandas as pd

from config import ROOT, EXP_START, paths


GROUPS = {"6_10": range(6, 11), "11_20": range(11, 21)}


def build(pg, L):
    pg = pg.sort_values(["session_id", "page_in_session"])
    first_date = pg.groupby("session_id").date.transform("first")
    pg = pg[first_date >= EXP_START]
    g = pg.groupby("session_id", sort=False)
    X = {}
    for j in range(1, L + 1):
        X[f"rand_l{j}"] = g.n_rand.shift(j)
        X[f"vids_l{j}"] = g.n_tab1.shift(j)
        if j <= 2:
            X[f"onevid_l{j}"] = (g.n_videos.shift(j) == 1).astype(float)
    X = pd.DataFrame(X)
    if L == 20:
        for k_, rg in GROUPS.items():
            X[f"rand_{k_}"] = sum(X[f"rand_l{j}"] for j in rg)
            X[f"vids_{k_}"] = sum(X[f"vids_l{j}"] for j in rg)
    keep = pg.page_in_session.to_numpy() >= L
    d = pd.concat([pg[["user_id", "session_id", "session_end"]], X], axis=1)[keep]
    return d


def demean_by(d, cols, key):
    codes = pd.factorize(d[key])[0]
    cnt = np.bincount(codes)
    M = d[cols].to_numpy(np.float64)
    s = np.zeros((cnt.size, M.shape[1]))
    np.add.at(s, codes, M)
    out = M - (s / cnt[:, None])[codes]
    return out[cnt[codes] > 1].astype(np.float32), d.user_id.to_numpy()[cnt[codes] > 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="1k")
    ap.add_argument("--exclude-1k", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    P = paths(args.data)
    cols = ["user_id", "date", "session_id", "page_in_session", "n_rand", "n_tab1", "n_videos", "session_end"]
    tag = args.data + ("_excl1k" if args.exclude_1k else "")
    rows = []
    for L in [3, 8, 20]:
        if L == 20:
            near = range(1, 6)
            tr = [f"rand_l{j}" for j in near] + [f"rand_{k_}" for k_ in GROUPS]
            xcols = tr + [f"vids_l{j}" for j in near] + [f"vids_{k_}" for k_ in GROUPS] + ["onevid_l1", "onevid_l2"]
        else:
            tr = [f"rand_l{j}" for j in range(1, L + 1)]
            xcols = tr + [f"vids_l{j}" for j in range(1, L + 1)] + ["onevid_l1", "onevid_l2"]
        Ms, Us, base, npages, nsess = [], [], [], 0, 0
        for f in sorted((P["clean"] / "pages").glob("b*.parquet")):
            pg = pd.read_parquet(f, columns=cols, filters=[("date", ">=", 20220420)])
            if args.exclude_1k:
                pg = pg[pg.user_id >= 1000]
            d = build(pg, L)
            base.append((d.session_end.sum(), len(d), (d.rand_l1 > 0).sum()))
            M, U = demean_by(d, ["session_end"] + xcols, "session_id")
            Ms.append(M); Us.append(U)
            nsess += d.session_id.nunique()
        M = np.vstack(Ms); U = np.concatenate(Us); del Ms
        y, X = M[:, 0].astype(np.float64), M[:, 1:].astype(np.float64)
        A = np.linalg.pinv(X.T @ X)
        b = A @ (X.T @ y)
        e = y - X @ b
        cl = pd.factorize(U)[0]
        sc = np.zeros((cl.max() + 1, X.shape[1]))
        np.add.at(sc, cl, X * e[:, None])
        V = A @ (sc.T @ sc) @ A
        ends, n, n_l1 = map(sum, zip(*base))
        hz = ends / n
        print(f"[{time.time() - t0:5.0f}s] L={L}: {n:,} page rows, {nsess:,} sessions, base P(end) {hz:.2%}, "
              f"{n_l1:,} rows with a random on the previous page", flush=True)
        for t_ in tr:
            i = xcols.index(t_)
            rows.append({"L": L, "lag_pages": t_.replace("rand_", "").replace("l", ""), "coef_pp": 100 * b[i], "se_pp": 100 * np.sqrt(V[i, i]),
                         "base_pp": 100 * hz, "rel": b[i] / hz})
    r = pd.DataFrame(rows)
    r["t"] = r.coef_pp / r.se_pp
    r.to_csv(ROOT / f"runs/within_session_{tag}.csv", index=False)
    print("\nEffect of ONE random video j pages earlier on P(session ends at this page), within session:")
    print(r.round(4).to_string(index=False))
    a = r[r.L == 3]
    with open(ROOT / "runs/log.csv", "a") as fh:
        fh.write(f"{pd.Timestamp.now():%Y-%m-%d %H:%M},{tag},within_session,\"session FE LPM; end at k ~ random on pages k-1..k-L\","
                 f"\"L=3: lag1 {a.coef_pp.iloc[0]:+.3f}pp ({a.se_pp.iloc[0]:.3f}), lag2 {a.coef_pp.iloc[1]:+.3f} ({a.se_pp.iloc[1]:.3f}), "
                 f"lag3 {a.coef_pp.iloc[2]:+.3f} ({a.se_pp.iloc[2]:.3f})\",\"runs/within_session_{tag}.csv\"\n")


if __name__ == "__main__":
    main()
