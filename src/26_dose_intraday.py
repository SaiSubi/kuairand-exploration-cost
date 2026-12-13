"""Within-day check of the dose-jump design (src/25_dose_jumps.py): does the drop for high-dose users start at the exact hour the
random rate changes (Apr 22 15:00, May 2 14:00), or earlier in the day (date / file / holiday effects)?

Usage: python src/26_dose_intraday.py --data 1k|27k [--exclude-1k]     (run src/25_dose_jumps.py first: uses its user-day panel)
Outputs: runs/dose_intraday_<sfx>.csv

For cut hour C in {15, 14}: split each user-day into AM (before C) and PM (from C on). Event study as in src/25_dose_jumps.py
(user FE + pre-activity bin x date FE, dose x date, ref Apr 21) separately for AM and PM outcomes and for PM - AM.
If random videos cause the drop: on the switch day the AM coefficient looks like the day before and the PM one drops.
"""
import argparse
import importlib

import numpy as np
import pandas as pd

from config import ROOT, paths

dj = importlib.import_module("25_dose_jumps")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["1k", "27k"], default="1k")
    ap.add_argument("--exclude-1k", action="store_true")
    args = ap.parse_args()
    sfx = args.data + ("_excl1k" if args.exclude_1k else "")
    panel = pd.read_parquet(ROOT / f"runs/dose_jumps_panel_{sfx}.parquet",
                            columns=["user_id", "date", "T_low", "T_high", "bin"])
    users = panel.user_id.unique()

    parts = []
    for f in sorted((paths(args.data)["clean"] / "pages").glob("b*.parquet")):
        p = pd.read_parquet(f, columns=["user_id", "date", "hourmin", "play_s"])
        p = p[p.user_id.isin(users)]
        for C in (15, 14):
            g = p.assign(pm=(p.hourmin >= C * 100)).groupby(["user_id", "date", "pm"])["play_s"].sum().unstack(
                fill_value=0)
            parts.append(pd.DataFrame({"C": C, "am": g.get(False, 0) / 60, "pm": g.get(True, 0) / 60}).reset_index())
    m = pd.concat(parts).groupby(["C", "user_id", "date"])[["am", "pm"]].sum().reset_index()

    rows = []
    for C, sub in m.groupby("C"):
        d = panel.merge(sub.drop(columns="C"), on=["user_id", "date"], how="left").fillna({"am": 0, "pm": 0})
        d["log_min_am"] = np.log1p(d.am)
        d["log_min_pm"] = np.log1p(d.pm)
        d["pm_minus_am"] = d.log_min_pm - d.log_min_am
        d["active_am"] = (d.am > 0).astype(float)
        d["active_pm"] = (d.pm > 0).astype(float)
        for y in ["log_min_am", "log_min_pm", "pm_minus_am", "active_am", "active_pm"]:
            for dose in ["T_high", "T_low"]:
                e = dj.event_study(d, y, dose)
                e["cut_hour"] = C
                rows.append(e)
        print(f"cut {C}:00 done", flush=True)
    out = pd.concat(rows)
    out.to_csv(ROOT / f"runs/dose_intraday_{sfx}.csv", index=False)

    show = out[(out.dose == "T_high") & out.outcome.isin(["log_min_am", "log_min_pm", "pm_minus_am"])]
    for C, dates in [(15, [20220420, 20220422, 20220423]), (14, [20220428, 20220429, 20220430, 20220501, 20220502,
                                                                20220503])]:
        s = show[(show.cut_hour == C) & show.date.isin(dates)]
        print(f"\ncut {C}:00, dose T_high, beta (se) by date")
        print(s.assign(v=s.beta.round(3).astype(str) + " (" + s.se.round(3).astype(str) + ")")
              .pivot(index="date", columns="outcome", values="v").to_string())


if __name__ == "__main__":
    main()
