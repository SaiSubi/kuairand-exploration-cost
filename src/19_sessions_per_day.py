"""Sessions per day vs the quality of random draws (27K, 1K users excluded). Clean design: given how many random draws a
session / day got, how many were BAD is a coin flip (P(good) flat over history and activity; checked in src/18_next_day_draws.py).

Usage: python src/19_sessions_per_day.py
A) Same day. Unit: session (30-min gap) starting in the experiment period, not on the last day. Treatment: bad draws in
   the session; controls: exact number of draws in the session (dummies + linear + square), order of the session within
   the day, start-hour bins, calendar day; user FE. Outcomes: another session later the same day; number of later
   sessions that day; log(1 + minutes until the next session, capped at 24 h). Placebo: log(1 + minutes since the previous
   session) and number of EARLIER sessions that day.
B) Next day. Unit: user-day (as src/18_next_day_draws.py). Outcomes: sessions on d+1 (and d-1, d-2 as placebos).
SEs clustered by user.
"""
import importlib.util
import time

import numpy as np
import pandas as pd

from config import ROOT, EXP_START, paths

P = paths("27k")
_s = importlib.util.spec_from_file_location("m16", ROOT / "src/17_draw_quality_effects.py")
m16 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m16)


def count_controls(n, cap=40, prefix="nr"):
    d = pd.get_dummies(pd.Categorical(n.clip(upper=cap).astype(int)), prefix=prefix, drop_first=True).astype(float)
    d[f"{prefix}_lin"] = n.to_numpy(float)
    d[f"{prefix}_sq"] = n.to_numpy(float) ** 2 / 100
    return d


def run(df, treat, controls, ys, fe):
    X = pd.concat([df[[treat]].reset_index(drop=True)] + [c.reset_index(drop=True) for c in controls], axis=1)
    Z = np.column_stack([df[ys].to_numpy(float), X.to_numpy(float)])
    Zd, keep = m16.demean(Z, df[fe].to_numpy())
    res = m16.fe_fit([(Zd, df[fe].to_numpy()[keep])], list(X.columns), ys)
    return {y: (res[y][0][treat], np.sqrt(res[y][1].loc[treat, treat]), df[y].mean()) for y in ys}


def main():
    t0 = time.time()
    q = m16.m15.draw_quality()[["user_id", "video_id", "good"]]
    S, U = [], []
    for f in sorted((P["clean"] / "pages").glob("b*.parquet")):
        pg = pd.read_parquet(f, columns=["user_id", "date", "time_ms", "hourmin", "session_id", "n_tab1", "gap_to_next_min"],
                             filters=[("date", ">=", 20220408)])
        pg = pg[pg.user_id >= 1000].sort_values(["user_id", "time_ms"])
        ra = pd.read_parquet(P["clean"] / "interactions" / f.name, columns=["user_id", "video_id", "session_id", "is_rand"],
                             filters=[("is_rand", "==", 1)])
        ra = ra[ra.user_id >= 1000].merge(q, on=["user_id", "video_id"], how="left")
        ra["good"] = ra.good.fillna(0)
        dr = ra.groupby("session_id").good.agg(["sum", "count"])
        s = pg.groupby("session_id", sort=False).agg(user_id=("user_id", "first"), date=("date", "first"),
                                                       start=("time_ms", "first"), hourmin=("hourmin", "first"),
                                                       videos=("n_tab1", "sum"), gap_next=("gap_to_next_min", "last"))
        s["n_rand"] = s.index.map(dr["count"]).fillna(0)
        s["n_bad"] = s.n_rand - s.index.map(dr["sum"]).fillna(0)
        s = s.sort_values(["user_id", "start"])
        s["gap_prev"] = s.groupby("user_id").gap_next.shift(1)
        s["order"] = s.groupby(["user_id", "date"]).cumcount()
        s["n_in_day"] = s.groupby(["user_id", "date"]).start.transform("size")
        S.append(s)
        U.append(s.groupby(["user_id", "date"]).agg(sessions=("start", "size"), n_rand=("n_rand", "sum"),
                                                    n_bad=("n_bad", "sum")).reset_index())
        print(f"[{time.time() - t0:5.0f}s] {f.name}", flush=True)
    s = pd.concat(S)
    last_day = s.date.max()
    s = s[(s.date >= EXP_START) & (s.date < last_day)].copy()
    s["later_same_day"] = (s.order < s.n_in_day - 1).astype(float)
    s["n_later"] = (s.n_in_day - 1 - s.order).astype(float)
    s["n_earlier"] = s.order.astype(float)
    s["log_gap_next"] = np.log1p(s.gap_next.clip(upper=1440).fillna(1440))
    s["log_gap_prev"] = np.log1p(s.gap_prev.clip(upper=1440).fillna(1440))
    ctrl = [count_controls(s.n_rand),
            pd.get_dummies(pd.Categorical(s.order.clip(upper=15)), prefix="ord", drop_first=True).astype(float),
            pd.get_dummies(pd.cut(s.hourmin // 100, [-1, 5, 9, 13, 17, 21, 24]), prefix="hr", drop_first=True).astype(float),
            pd.get_dummies(pd.Categorical(s.date), prefix="d", drop_first=True).astype(float)]
    # order dummies make n_earlier mechanical; run the placebo on gap_prev only, and n_earlier without order dummies
    A = run(s, "n_bad", ctrl, ["later_same_day", "n_later", "log_gap_next", "log_gap_prev"], "user_id")
    A_pl = run(s, "n_bad", [ctrl[0], ctrl[2], ctrl[3]], ["n_earlier"], "user_id")
    print(f"[{time.time() - t0:5.0f}s] same-day done ({len(s):,} sessions; {(s.n_rand > 0).mean():.1%} with a draw)", flush=True)

    u = pd.concat(U, ignore_index=True)
    days = sorted(u.date.unique())
    idx = {d: i for i, d in enumerate(days)}
    base = u.set_index(["user_id", "date"]).sessions
    t = u[(u.date >= EXP_START) & (u.date < max(days))].copy()
    for lab, off in [("next", 1), ("prev", -1), ("prev2", -2)]:
        key = pd.MultiIndex.from_arrays([t.user_id, t.date.map(lambda d: days[idx[d] + off] if 0 <= idx[d] + off < len(days) else -1)])
        t[f"{lab}_sessions"] = base.reindex(key).fillna(0).to_numpy()
    B = run(t, "n_bad", [count_controls(t.n_rand), pd.get_dummies(pd.Categorical(t.date), prefix="d", drop_first=True).astype(float)],
            ["next_sessions", "prev_sessions", "prev2_sessions"], "user_id")

    rows = [{"test": "same_day", "outcome": y, "per_bad_draw": b, "se": se, "mean": m} for y, (b, se, m) in {**A, **A_pl}.items()]
    rows += [{"test": "next_day", "outcome": y, "per_bad_draw": b, "se": se, "mean": m} for y, (b, se, m) in B.items()]
    r = pd.DataFrame(rows)
    r["t"] = r.per_bad_draw / r.se
    r["placebo"] = r.outcome.isin(["log_gap_prev", "n_earlier", "prev_sessions", "prev2_sessions"])
    r.to_csv(ROOT / "runs/sessions_per_day_27k_excl1k.csv", index=False)
    print("\nEffect of ONE more BAD random draw (instead of good), user FE + day FE + exact draw-count controls:")
    print(r.round(5).to_string(index=False))
    with open(ROOT / "runs/log.csv", "a") as fh:
        a, b = r.set_index("outcome").loc["later_same_day"], r.set_index("outcome").loc["next_sessions"]
        fh.write(f"{pd.Timestamp.now():%Y-%m-%d %H:%M},27k_excl1k,sessions_per_day,\"bad vs good draws; same-day later sessions and next-day sessions\","
                 f"\"later same day {a.per_bad_draw:+.4f} ({a.se:.4f}); next-day sessions {b.per_bad_draw:+.4f} ({b.se:.4f})\",\"runs/sessions_per_day_27k_excl1k.csv\"\n")


if __name__ == "__main__":
    main()
