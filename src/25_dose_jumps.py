"""Use the two platform-wide jumps in the random rate (Apr 22 ~15:00: 0 -> ~0.66% of tab-1 videos; May 2 ~14:00: ->
~1.42%) as dose-response experiments for daily activity and return.

Usage: python src/25_dose_jumps.py --data 1k|27k [--exclude-1k]
Inputs:  data/<data>/clean/pages/bNN.parquet
Outputs: runs/dose_jumps_event_<sfx>.csv   event study: beta by date (ref Apr 21), per pp of the user's random share
         runs/dose_jumps_iv_<sfx>.csv      2SLS effects per pp of random share, first stages, regime averages
         runs/dose_jumps_panel_<sfx>.parquet user-day panel

Why doses: each jump adds only ~0.4 random videos per session on average, and both dates are unusual (Apr 22 is a
Friday afternoon; May 2 is inside the May Day holiday), so a plain before/after has no counterfactual. But users get
very different doses (their random share is a stable user trait), so compare users with big vs small jumps.

Panel: every user x calendar day Apr 8 - May 8 (inactive days = 0). FE: user + (pre-period activity bin x date), so
holiday and weekday effects may differ by how heavy a user is; the dose effect is identified from users with the same
pre-period activity but different random rates.
Dose: T_low = user's random share (pp of tab-1 videos) Apr 22 15:00 - May 2 14:00; T_high = same after May 2 14:00.
Event study: Y_ud = a_u + g_bin,d + sum_d b_d * T_u * 1[d] (ref Apr 21). Under no effect and parallel trends, b_d = 0
everywhere; with an effect, b_d steps at Apr 22 and steps again (x ~2) at May 2. Pre-period b_d test parallel trends.
2SLS (effect per pp of random share): A = pre + low days, S = T_low * low, instrument T_high * low (measured on days
outside the sample, so no mechanical link with the outcomes); B = pre + high days, S = T_high * high, instrument
T_low * high. Transition days (Apr 22, May 2) are dropped from A and B.
"""
import argparse

import numpy as np
import pandas as pd

from config import ROOT, paths

D0, D1 = pd.Timestamp("2022-04-08"), pd.Timestamp("2022-05-08")
REF = 20220421
N_BINS = 20


def regime(date, hm):
    low_start = (date > 20220422) | ((date == 20220422) & (hm >= 1500))
    high_start = (date > 20220502) | ((date == 20220502) & (hm >= 1400))
    return np.where(high_start, 2, np.where(low_start, 1, 0)).astype("int8")


def build(P, exclude_1k):
    dates = [int(d.strftime("%Y%m%d")) for d in pd.date_range(D0, D1)]
    panels, users = [], []
    for f in sorted((P["clean"] / "pages").glob("b*.parquet")):
        p = pd.read_parquet(f, columns=["user_id", "date", "hourmin", "n_tab1", "n_videos", "n_rand", "play_s",
                                        "session_id", "page_in_session"])
        if exclude_1k:
            p = p[p.user_id >= 1000]
        p = p.astype({"n_tab1": "int64", "n_videos": "int64", "n_rand": "int64", "play_s": "float64"})
        p["reg"] = regime(p.date.to_numpy(), p.hourmin.to_numpy())

        # doses: random share of tab-1 videos in each regime (tab-1 pages only)
        t1 = p[p.n_tab1 > 0]
        g = t1.groupby(["user_id", "reg"])[["n_rand", "n_tab1"]].sum().unstack(fill_value=0)
        u = pd.DataFrame({"T_low": 100 * g[("n_rand", 1)] / g[("n_tab1", 1)],
                          "T_high": 100 * g[("n_rand", 2)] / g[("n_tab1", 2)],
                          "pre_videos": g[("n_tab1", 0)]})
        users.append(u)

        # user-day outcomes (all tabs)
        ud = p.groupby(["user_id", "date"]).agg(videos=("n_videos", "sum"), minutes=("play_s", "sum"))
        ud["minutes"] /= 60
        s = p.groupby("session_id").agg(user_id=("user_id", "first"), date=("date", "first"),
                                        s_videos=("n_videos", "sum"), s_min=("play_s", "sum"))
        s["s_min"] /= 60
        sd = s.groupby(["user_id", "date"]).agg(sessions=("s_videos", "size"), v_per_s=("s_videos", "mean"),
                                                m_per_s=("s_min", "mean"))
        ud = ud.join(sd)
        idx = pd.MultiIndex.from_product([u.index, dates], names=["user_id", "date"])
        ud = ud.reindex(idx)
        ud["active"] = ud.videos.notna().astype("int8")
        for c in ["videos", "minutes", "sessions"]:
            ud[c] = ud[c].fillna(0)
        ud = ud.reset_index()
        nxt = ud.groupby("user_id")["active"].shift(-1)
        ud["return_next"] = np.where((ud.active == 1) & nxt.notna(), nxt, np.nan)
        panels.append(ud)
        print(f"{f.name}: {len(u):,} users", flush=True)

    ud = pd.concat(panels, ignore_index=True)
    u = pd.concat(users)
    u = u[(u.pre_videos > 0) & u.T_low.notna() & u.T_high.notna()]
    for c in ["T_low", "T_high"]:  # winsorize the far tail
        u[c] = u[c].clip(upper=u[c].quantile(0.995))
    pre_rate = np.log(u.pre_videos / 14)
    u["bin"] = pd.qcut(pre_rate, N_BINS, labels=False)
    ud = ud[ud.user_id.isin(u.index)].merge(u[["T_low", "T_high", "bin"]], left_on="user_id", right_index=True)
    ud["reg"] = np.select([ud.date < 20220422, ud.date == 20220422, ud.date < 20220502, ud.date == 20220502],
                          [0, -1, 1, -1], 2)  # -1 = transition day
    ud["log_minutes"] = np.log1p(ud.minutes)
    ud["log_videos"] = np.log1p(ud.videos)
    ud["log_min_active"] = np.where(ud.active == 1, np.log(ud.minutes.clip(lower=1 / 60)), np.nan)
    ud["log_v_per_s"] = np.log(ud.v_per_s)
    ud["log_m_per_s"] = np.log(ud.m_per_s.clip(lower=1 / 60))
    return ud.reset_index(drop=True), u


def demean(cols, groups, tol=1e-9, max_iter=200):
    """Alternating projections: remove the FE in `groups` (list of int codes) from every column of `cols`."""
    X = cols.copy()
    counts = [np.bincount(g) for g in groups]
    for _ in range(max_iter):
        delta = 0.0
        for g, n in zip(groups, counts):
            for j in range(X.shape[1]):
                m = np.bincount(g, weights=X[:, j], minlength=len(n)) / np.maximum(n, 1)
                X[:, j] -= m[g]
                delta = max(delta, np.abs(m).max())
        if delta < tol:
            break
    return X


def codes(df):
    return [df.user_id.astype("category").cat.codes.to_numpy(),
            (df["bin"].astype(int) * 100000000 + df.date).astype("category").cat.codes.to_numpy()]


def cluster_cov(X, e, cl):
    bread = np.linalg.inv(X.T @ X)
    G = np.zeros((cl.max() + 1, X.shape[1]))
    np.add.at(G, cl, X * e[:, None])
    n_cl = len(np.unique(cl))
    return n_cl / (n_cl - 1) * bread @ (G.T @ G) @ bread


OUTCOMES = ["active", "log_minutes", "log_videos", "sessions", "log_min_active", "log_v_per_s", "log_m_per_s",
            "return_next"]


def event_study(ud, y, dose):
    d = ud[ud[y].notna()]
    dates = sorted(d.date.unique())
    cols = [dt for dt in dates if dt != REF]
    X = np.column_stack([d[dose].to_numpy() * (d.date.to_numpy() == dt) for dt in cols])
    M = demean(np.column_stack([d[y].to_numpy(), X]), codes(d))
    yy, XX = M[:, 0], M[:, 1:]
    b = np.linalg.lstsq(XX, yy, rcond=None)[0]
    V = cluster_cov(XX, yy - XX @ b, codes(d)[0])
    out = pd.DataFrame({"outcome": y, "dose": dose, "date": cols, "beta": b, "se": np.sqrt(np.diag(V))})
    # regime averages of b_d (excluding transition days), with SEs
    rows = []
    for name, sel in [("pre", lambda x: x < REF), ("low", lambda x: (x > 20220422) & (x < 20220502)),
                      ("high", lambda x: x > 20220502)]:
        w = np.array([1.0 if sel(dt) else 0.0 for dt in cols])
        w /= w.sum()
        rows.append({"outcome": y, "dose": dose, "date": f"avg_{name}", "beta": w @ b, "se": np.sqrt(w @ V @ w)})
    return pd.concat([out, pd.DataFrame(rows)])


def iv(ud, y, regimes, s_col, z_col, label):
    d = ud[ud[y].notna() & ud.reg.isin(regimes)]
    post = (d.reg == regimes[1]).to_numpy()
    S = d[s_col].to_numpy() * post
    Z = d[z_col].to_numpy() * post
    M = demean(np.column_stack([d[y].to_numpy(), S, Z]), codes(d))
    yy, ss, zz = M[:, 0], M[:, 1], M[:, 2]
    cl = codes(d)[0]
    beta = (zz @ yy) / (zz @ ss)
    e = yy - ss * beta
    se = np.sqrt(cluster_cov(zz[:, None], e, cl)[0, 0] * (zz @ zz) ** 2 / (zz @ ss) ** 2)
    fs = (zz @ ss) / (zz @ zz)
    fs_se = np.sqrt(cluster_cov(zz[:, None], ss - zz * fs, cl)[0, 0])
    ols = (ss @ yy) / (ss @ ss)
    ols_se = np.sqrt(cluster_cov(ss[:, None], yy - ss * ols, cl)[0, 0])
    base = d.loc[d.reg == regimes[0], y].mean()
    return {"outcome": y, "design": label, "beta_per_pp": beta, "se": se, "first_stage": fs, "fs_t": fs / fs_se,
            "ols_per_pp": ols, "ols_se": ols_se, "pre_mean": base, "n": len(d), "users": d.user_id.nunique()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["1k", "27k"], default="1k")
    ap.add_argument("--exclude-1k", action="store_true")
    args = ap.parse_args()
    sfx = args.data + ("_excl1k" if args.exclude_1k else "")
    ud, u = build(paths(args.data), args.exclude_1k)
    ud.to_parquet(ROOT / f"runs/dose_jumps_panel_{sfx}.parquet", index=False)
    print(f"panel: {len(ud):,} user-days, {ud.user_id.nunique():,} users")

    # first stage across users: does the May 2 jump scale each user's own rate?
    k = u.T_high.mean() / u.T_low.mean()
    within = u.groupby("bin")[["T_low", "T_high"]].transform(lambda x: x - x.mean())
    slope = (within.T_low @ within.T_high) / (within.T_low @ within.T_low)
    corr = np.corrcoef(u.T_low, u.T_high)[0, 1]
    sd_within = within.T_low.std()
    print(f"T_low mean {u.T_low.mean():.3f} pp, T_high mean {u.T_high.mean():.3f} pp, ratio {k:.2f}; "
          f"slope T_high on T_low within bins {slope:.2f}; corr {corr:.2f}; SD of T_low within bins {sd_within:.2f} pp")

    ev = pd.concat([event_study(ud, y, dose) for y in OUTCOMES for dose in ["T_low", "T_high"]])
    ev.to_csv(ROOT / f"runs/dose_jumps_event_{sfx}.csv", index=False)
    rows = []
    for y in OUTCOMES:
        rows.append(iv(ud, y, [0, 1], "T_low", "T_high", "A: Apr 22 (pre vs low), S=T_low, Z=T_high"))
        rows.append(iv(ud, y, [0, 2], "T_high", "T_low", "B: May 2 (pre vs high), S=T_high, Z=T_low"))
    res = pd.DataFrame(rows)
    res["first_stage_note"] = f"ratio of means {k:.2f}; within-bin slope {slope:.2f}"
    res.to_csv(ROOT / f"runs/dose_jumps_iv_{sfx}.csv", index=False)

    pd.set_option("display.width", 250, "display.max_rows", 300)
    print(res.drop(columns=["first_stage_note"]).round(4).to_string(index=False))
    avg = ev[ev.date.astype(str).str.startswith("avg_")].pivot_table(index=["outcome", "dose"], columns="date",
                                                                       values=["beta", "se"])
    print(avg.round(4).to_string())


if __name__ == "__main__":
    main()
