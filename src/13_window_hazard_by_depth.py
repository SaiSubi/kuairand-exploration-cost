"""Does the session-window "effect" have a plausible shape over the session? (27K, 1K users excluded)

Usage: python src/13_window_hazard_by_depth.py      (uses the session table and helpers of src/12_session_window.py)
Sessions whose first W = 2 pages are complete. Outcome: the session ends at page k, given it reached page k. Treatment:
random videos in pages 0-1, interacted with depth bins of k. User x day FE, SEs clustered by user.
A causal effect of an early random video should fade with depth; instead the estimate flips from about -18% (pages 0-2)
to +33% (60+ pages): sessions that start with a random video are a different kind of session, so the window design
is confounded (see src/14_window_placebo.py).
"""
import importlib.util, time
import numpy as np, pandas as pd
from config import ROOT, paths
spec = importlib.util.spec_from_file_location("sw", ROOT / "src/12_session_window.py"); sw = importlib.util.module_from_spec(spec); spec.loader.exec_module(sw)
t0 = time.time(); W = 2
cols = ["user_id","date","time_ms","hourmin","session_id","page_in_session","n_rand","n_tab1","n_videos","play_s","gap_to_next_min"]
D = [(0,2),(3,5),(6,11),(12,23),(24,59),(60,10**6)]
parts = []
for f in sorted((paths("27k")["clean"] / "pages").glob("b*.parquet")):
    pg = pd.read_parquet(f, columns=cols, filters=[("date", ">=", 20220415)]); pg = pg[pg.user_id >= 1000]
    s = sw.session_table(pg, W)
    s = s[(s.n_pages >= W + 1) & (s.win_has_t1 == W)]
    X = sw.design(s)
    p = pg[pg.session_id.isin(s.index) & (pg.page_in_session >= W)][["session_id","page_in_session"]].copy()
    p["end"] = (p.page_in_session == p.session_id.map(s.n_pages) - 1).astype(np.float32)
    p = p.join(s[["user_id","date","win_rand"]], on="session_id")
    p = p.join(X, on="session_id")
    for lo, hi in D:
        p[f"r_{lo}_{hi}"] = (p.win_rand * ((p.page_in_session >= lo) & (p.page_in_session <= hi))).astype(np.float32)
        p[f"d_{lo}_{hi}"] = ((p.page_in_session >= lo) & (p.page_in_session <= hi)).astype(np.float32)
    parts.append(p.drop(columns=["win_rand", "session_id"]))
    print(f"[{time.time()-t0:4.0f}s] {f.name} {len(p):,}", flush=True)
p = pd.concat(parts, ignore_index=True); del parts
p["uday"] = p.user_id.astype(np.int64) * 100_000_000 + p.date
tr = [f"r_{lo}_{hi}" for lo, hi in D]
ctrl = [c for c in p.columns if c.startswith("d_")][1:] + list(X.columns)
r, n = sw.fe_ols(p, ["end"], p[tr + ctrl], "uday", "user_id")  # fe_ols returns only first coef; recompute all below
# full coefficient vector
codes = pd.factorize(p.uday)[0]; cnt = np.bincount(codes)
def dm(M):
    M = np.asarray(M, np.float64); s_ = np.zeros((cnt.size, M.shape[1])); np.add.at(s_, codes, M); return M - (s_/cnt[:,None])[codes]
Xd = dm(p[tr + ctrl].to_numpy()); yd = dm(p[["end"]].to_numpy())[:, 0]
A = np.linalg.pinv(Xd.T @ Xd); b = A @ (Xd.T @ yd); e = yd - Xd @ b
cl = pd.factorize(p.user_id)[0]; sc = np.zeros((cl.max()+1, Xd.shape[1])); np.add.at(sc, cl, Xd * e[:, None]); V = A @ (sc.T @ sc) @ A
print(f"\nP(session ends at page k | reached k), sessions with >= 3 pages, {len(p):,} page rows; effect of ONE random in pages 0-1:")
for i, (lo, hi) in enumerate(D):
    base = p.loc[p[f"d_{lo}_{hi}"] == 1, "end"].mean()
    print(f"   pages {lo:>2}-{hi if hi < 10**6 else 'end':>3}: {100*b[i]:+.3f} pp (SE {100*np.sqrt(V[i,i]):.3f}) on base {100*base:.2f}%  ({b[i]/base:+.1%} rel.)")
