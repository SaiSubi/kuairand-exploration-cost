"""Cost of exploration per user-day at different random shares, two cases x two ad scenarios (report Table 2 / Fig 5).

Usage: python src/29_exploration_cost.py
Inputs (27K excl. 1K, experiment period, active user-days except Apr 22; computed by src/03_descriptives.py):
  feed (tab-1) videos/day 297.6, all videos/day 438.7, all minutes/day 105.7, random videos/day 2.88 (0.93% of feed).
  Slot cost: same pages, random 6.99 s vs recommended 21.83 s watch (runs/sanity_random_vs_rec_27k.csv).
  Session bound (src/15_window_recent_activity.py variant d, W=1): per early random video -2.65% of the remaining session (SE 0.58%):
  remaining videos -0.0265 * 92.9 = -2.46 videos, remaining watch -0.0145 * 21.6 = -0.313 min beyond the slot.
Main case = slot cost only (no change in videos). Pessimistic = slot + session bound applied to EVERY random video
(linear; an extrapolation beyond the ~1% observed share).
Ad scenarios: revenue proportional to videos watched (ads every N videos) or to minutes (ads every N minutes).
Revenue scale: 410M DAU x RMB 198.6 per DAU-year (approximate, company reports via secondary sources).
"""
import pandas as pd

from config import ROOT

FEED_V, ALL_V, ALL_MIN = 297.6, 438.7, 105.7
SLOT_S = 21.83 - 6.99
SESS_V, SESS_MIN = 2.46, 0.313
REV_B = 410e6 * 198.6 / 1e9  # RMB billions per year

rows = []
for s in [0.0, 0.01, 0.02, 0.05, 0.10, 0.20]:
    n = s * FEED_V
    slot_min = n * SLOT_S / 60
    for case, extra_min, extra_v in [("main", 0.0, 0.0), ("pessimistic", SESS_MIN, SESS_V)]:
        dmin = slot_min + n * extra_min
        dv = n * extra_v
        rows.append({"share": s, "case": case, "random_per_day": n, "minutes_lost": dmin,
                     "minutes_lost_pct": 100 * dmin / ALL_MIN, "videos_lost": dv, "videos_lost_pct": 100 * dv / ALL_V,
                     "rev_loss_per_video_ads_rmb_b": REV_B * dv / ALL_V, "rev_loss_per_minute_ads_rmb_b": REV_B * dmin / ALL_MIN})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "runs/exploration_cost.csv", index=False)
pd.set_option("display.width", 200)
print(f"revenue base RMB {REV_B:.1f}B/yr; slot cost {SLOT_S:.2f} s per random video")
print(out.round(2).to_string(index=False))
