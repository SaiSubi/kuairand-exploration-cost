"""Next-day return vs the quality of the day's random draws (27K excl. 1K): user FE, calendar-day FE, EXACT draw-count controls.
Corrects part B of 17_draw_quality_effects.py (which capped draw-count dummies at 10 and so confounded bad draws with activity).
Usage: python src/18_next_day_draws.py | tee runs/logs/next_day_draws.log
This is the source of the report's next-day table (Section 5) and the balance check in Appendix A4 (P(good draw) is
the same in every quartile of the user's history and of the day's activity).
"""
import importlib.util, time
import numpy as np, pandas as pd
from config import ROOT, EXP_START, paths
P = paths("27k"); t0 = time.time()
sp = importlib.util.spec_from_file_location("m16", ROOT / "src/17_draw_quality_effects.py"); m16 = importlib.util.module_from_spec(sp); sp.loader.exec_module(m16)
q = m16.m15.draw_quality()[["user_id", "video_id", "good"]]
uds, rv = [], []
for f in sorted((P["clean"] / "pages").glob("b*.parquet")):
    pg = pd.read_parquet(f, columns=["user_id","date","session_id","n_tab1","play_s"], filters=[("date", ">=", 20220408)])
    pg = pg[pg.user_id >= 1000]
    ra = pd.read_parquet(P["clean"]/"interactions"/f.name, columns=["user_id","video_id","date","is_rand"], filters=[("is_rand","==",1)])
    ra = ra[ra.user_id >= 1000].merge(q, on=["user_id","video_id"], how="left"); ra["good"] = ra.good.fillna(0)
    ud = pg.groupby(["user_id","date"]).agg(videos=("n_tab1","sum"), minutes=("play_s","sum"), sessions=("session_id","nunique")).reset_index()
    r = ra.groupby(["user_id","date"]).good.agg(["sum","count"]).rename(columns={"sum":"n_good","count":"n_rand"}).reset_index()
    uds.append(ud.merge(r, on=["user_id","date"], how="left").fillna({"n_good":0,"n_rand":0}))
    rv.append(ra[["user_id","date","good"]])
print(f"[{time.time()-t0:.0f}s] loaded", flush=True)
ud = pd.concat(uds, ignore_index=True); ud["minutes"] /= 60; ud["n_bad"] = ud.n_rand - ud.n_good
ud = ud.sort_values(["user_id","date"])
# cumulative tab-1 videos before day d (since Apr 8) = exposure history
ud["cum_videos_before"] = ud.groupby("user_id").videos.cumsum() - ud.videos
# --- dedup check: P(good draw) by cumulative history and by same-day videos, within user ---
rv = pd.concat(rv).merge(ud[["user_id","date","cum_videos_before","videos"]], on=["user_id","date"])
rv = rv[rv.date >= EXP_START]
rv["cum_q"] = rv.groupby("user_id").cum_videos_before.transform(lambda s: pd.qcut(s.rank(method="first"), 4, labels=False))
print("\nP(good draw) by the user's OWN cumulative-history quartile (within user), experiment period:")
print(rv.groupby("cum_q").good.agg(["mean","size"]).round(4).T.to_string())
rv["day_q"] = rv.groupby("user_id").videos.transform(lambda s: pd.qcut(s.rank(method="first"), 4, labels=False))
print("P(good draw) by same-day activity quartile (within user):")
print(rv.groupby("day_q").good.agg(["mean","size"]).round(4).T.to_string())
# --- next-day regression with pre-treatment controls ---
days = sorted(ud.date.unique()); idx = {d:i for i,d in enumerate(days)}
base = ud.set_index(["user_id","date"])[["videos","minutes","sessions"]]
t = ud[(ud.date >= EXP_START) & (ud.date < max(days))].copy()
for lab, off in [("next", 1), ("prev", -1), ("prev2", -2)]:
    key = pd.MultiIndex.from_arrays([t.user_id, t.date.map(lambda d: days[idx[d]+off] if 0 <= idx[d]+off < len(days) else -1)])
    o = base.reindex(key)
    t[f"{lab}_active"] = o.videos.notna().to_numpy().astype(float)
    for c in ["videos","minutes","sessions"]: t[f"{lab}_{c}"] = o[c].fillna(0).to_numpy()
nr = pd.get_dummies(pd.Categorical(t.n_rand.clip(upper=40).astype(int)), prefix="nr", drop_first=True).astype(float)
nr["n_rand_lin"] = t.n_rand.to_numpy(float); nr["n_rand_sq"] = t.n_rand.to_numpy(float) ** 2 / 100
t["share_bad"] = np.where(t.n_rand > 0, t.n_bad / t.n_rand.clip(lower=1), 0.0)
dd = pd.get_dummies(pd.Categorical(t.date), prefix="d", drop_first=True).astype(float)
ctrl = pd.DataFrame({"log_cum": np.log1p(t.cum_videos_before), "log_vid_today": np.log1p(t.videos), "log_min_today": np.log1p(t.minutes),
                     "log_prev_vid": np.log1p(t.prev_videos)}, index=t.index)
for spec, extra in [("exact draw-count controls", None), ("+ history & today's activity", ctrl[["log_cum","log_vid_today","log_min_today"]]),
                    ("+ also yesterday (drop prev placebo)", ctrl)]:
    parts = [t[["n_bad"]], nr.set_axis(t.index), dd.set_axis(t.index)] + ([extra] if extra is not None else [])
    Xb = pd.concat(parts, axis=1)
    ys = ["next_videos","next_minutes","next_active","prev_videos","prev_minutes","prev2_videos"]
    Z = np.column_stack([t[ys].to_numpy(float), Xb.to_numpy(float)])
    Zd, keep = m16.demean(Z, t.user_id.to_numpy())
    res = m16.fe_fit([(Zd, t.user_id.to_numpy()[keep])], list(Xb.columns), ys)
    print(f"\n{spec}: effect of one more BAD draw (instead of good), user FE + day FE + draw-count dummies")
    for y in ys:
        b, V = res[y]; print(f"   {y:14s} {b['n_bad']:+.4f} (SE {np.sqrt(V.loc['n_bad','n_bad']):.4f})  mean {t[y].mean():.2f}")

# share-bad version: days with >= 1 draw
tt = t[t.n_rand > 0]
Xs = pd.concat([tt[["share_bad"]], nr.set_axis(t.index).loc[tt.index], dd.set_axis(t.index).loc[tt.index]], axis=1)
ys = ["next_videos","next_minutes","next_active","prev_videos","prev_minutes","prev2_videos"]
Z = np.column_stack([tt[ys].to_numpy(float), Xs.to_numpy(float)])
Zd, keep = m16.demean(Z, tt.user_id.to_numpy())
res = m16.fe_fit([(Zd, tt.user_id.to_numpy()[keep])], list(Xs.columns), ys)
print(f"\nShare of the day's draws that were BAD (0 -> 1), days with >= 1 draw ({len(tt):,} user-days):")
for y in ys:
    b, V = res[y]; print(f"   {y:14s} {b['share_bad']:+.4f} (SE {np.sqrt(V.loc['share_bad','share_bad']):.4f})  mean {tt[y].mean():.2f}")
