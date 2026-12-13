# How much exploration can a short-video feed afford?

Final project for Internet Customer Analytics (UCLA Anderson MSBA, MGMTMSA-431), by Sai Subramanian B and Prarthana Patel.

**📄 Read the report: [report.pdf](report.pdf)** (8 pages + appendix)

Short-video apps have to show people videos the recommender is unsure about ("exploration") to learn new tastes.
We use **KuaiRand**, a public dataset from Kuaishou in which about 1% of feed slots were swapped for a video drawn at
random, to ask what that exploration costs in watch time and in retention.

**The short answer:** a random video gets about 68% less watch time than the recommended videos on the same page, but
people who happened to get *worse* random videos did not start fewer sessions or come back less the next day. At
today's ~1% exploration the cost is about 0.7% of watch time (1.6% in a pessimistic case).

This repo has every script behind the report, the result tables they wrote, and a map from each number in the report
to the script that produces it.

---

## Contents

```
src/            the analysis, one script per step, numbered in report order (config.py = shared paths and constants)
runs/           what the scripts wrote: result tables (*.csv), printed output (logs/), one figure (figs/)
report.pdf      the final report
runs/log.csv    a short run log: one line per analysis, with the key numbers
data/           NOT in the repo: raw KuaiRand files and the cleaned tables the scripts build (about 80 GB)
```

## Where each number in the report comes from

| Report | What | Script | Output |
| --- | --- | --- | --- |
| Sec 2 | Users, views, 0.93% random, usage per user-day | `03_descriptives.py` | `runs/descriptives_27k.csv` |
| Sec 4, Fig 2, A1 | Random vs recommended on the same pages (7.0 s vs 21.8 s, 8.6% vs 36.9% long views) | `02_prep.py` | `runs/sanity_random_vs_rec_27k.csv` |
| Sec 4 | Same pool videos: 34% long views when recommended vs 12% in a random slot | `03_descriptives.py` | `runs/descriptives_27k.csv` |
| Sec 4, A2 | Engagement model: AUC 0.76, model output table, 34% expected vs 9% actual on random videos | `04_features_v1.py`, `05_model1_v1.py` | `runs/model1_v1_coefs.csv`, `runs/logs/model1_v1.log` |
| A2 | More training data does not close the gap (25 vs 770 users) | `06_learning_curve.py` | `runs/learning_curve_v1.csv` |
| Fig 3 (Q1 to Q3) | Expected vs actual long views by popularity, user activity, depth | `09_delta.py` | `runs/delta_oneway_dev.csv` |
| Sec 5, A3 | Who gets random videos: light users about 6x per page, odd/even days r = 0.85 | `10_user_random_rate.py` | `runs/user_random_rate_27k_excl1k.csv` |
| A3 | Platform schedule (start Apr 22 ~3 pm, rate doubles May 2 2 pm) | `11_within_user_random.py` | `runs/within_user_random_*.csv` |
| A3 | +11% per page in the last 30 min; page size, tab switches, off-feed time do not explain it | `21_tab_switch_check.py`, `22_near_end_by_page_size.py`, `23_offfeed_entry_check.py` | `runs/logs/near_end_by_page_size_27k_excl1k.txt`, `runs/offfeed_entry_27k_excl1k.csv` |
| Sec 5, Fig 4 | Session-window test and its placebo (previous session 5.7% longer) | `12_session_window.py`, `14_window_placebo.py` | `runs/window_placebo_27k_excl1k.csv` |
| Sec 5, Fig 4 | Adding recent-use controls: −3.9% → −2.65% (t = −4.6), the upper bound | `15_window_recent_activity.py` | `runs/window_recent_activity_27k_excl1k.csv` |
| Sec 5, A4 | Good vs bad draws: draw quality, ending the session | `16_random_quality_leaving.py` | `runs/random_quality_leaving_27k_excl1k.csv` |
| Sec 5 (same day) | Long views on the next page after a bad vs good draw | `17_draw_quality_effects.py` | `runs/draw_quality_effects_27k_excl1k.csv` |
| Sec 5 (next day), A4 | Next-day minutes, videos, active; balance check (40.6% to 40.8% good draws) | `18_next_day_draws.py` | `runs/logs/next_day_draws.log` |
| Sec 5 | Another session later that day; sessions the next day | `19_sessions_per_day.py` | `runs/sessions_per_day_27k_excl1k.csv` |
| A3 (dropped) | Random videos on recent pages vs ending the session, far-lag placebo | `20_within_session.py` | `runs/within_session_27k_excl1k.csv` |
| A3 (dropped) | Users whose rate jumped more on May 2 (dose design) | `25_dose_jumps.py`, `26_dose_intraday.py` | `runs/dose_jumps_*`, `runs/dose_intraday_*` |
| Sec 6, Fig 5 | Cost at 1% to 20% exploration, two ad scenarios | `29_exploration_cost.py` | `runs/exploration_cost.csv` |

Scripts in `src/` that are not in this table are earlier checks we ran along the way (see the full list below).

## How to rerun

**1. Get the data** (CC BY-SA 4.0, from [Zenodo record 10439422](https://zenodo.org/records/10439422)):

```bash
mkdir -p data/raw data/raw27k
curl -L -o data/raw/KuaiRand-1K.tar.gz "https://zenodo.org/records/10439422/files/KuaiRand-1K.tar.gz?download=1"
tar -xzf data/raw/KuaiRand-1K.tar.gz -C data/raw
curl -L -o data/raw27k/KuaiRand-27K.tar.gz "https://zenodo.org/records/10439422/files/KuaiRand-27K.tar.gz?download=1"
tar -xzf data/raw27k/KuaiRand-27K.tar.gz -C data/raw27k
```

KuaiRand-1K is 1.1 GB (4.3 GB unpacked); KuaiRand-27K is 9.2 GB (46 GB unpacked). The paths the scripts expect are in
`src/config.py`.

**2. Install** (Python 3.12): `pip install -r requirements.txt`

**3. Build the clean tables** (run every script from the repo root):

```bash
python src/01_load.py --data 1k && python src/02_prep.py --data 1k
python src/01_load.py --data 27k && python src/02_prep.py --data 27k
```

`01_load.py` turns the CSVs into parquet with small data types, split into 32 user buckets for 27K so it fits in
16 GB of RAM. `02_prep.py` builds pages and sessions. Each takes about 4 minutes on 27K on a laptop.

**4. Run any analysis**, e.g. `python src/18_next_day_draws.py`. Each script's docstring says what it tests, what it
reads and what it writes. Every script needs steps 1 to 3. Most analyses use the 27K users; `04` to `09` and `28` work on the 1K users
(and read 27K logs for video track records). Other dependencies: `05`, `06`
and `07` need `04`; `08` needs `05` and `07`; `09` needs `05`; `13`, `14` and `15` reuse `12`; `17` reuses `16`, and
`18` and `19` reuse `17`; `26` needs `25`; `28` needs `08`.

## The setup in brief

- **Two user groups.** KuaiRand-1K is a random 1,000 of the 27,285 KuaiRand-27K users (same ids, same rows). We built
  and tuned the engagement model on the 1K users and ran every retention analysis on the other 26,285
  (`--exclude-1k` or `user_id >= 1000`).
- **Two periods.** April 8 to 21 has no random videos; we use it only for users' taste profiles and video track records.
  April 22 to May 8 is the experiment period.
- **Feed only.** Tab 1 (the main full-screen feed) has two-thirds of all views and 99% of random videos.
- **Pages and sessions.** Rows with the same user and timestamp are one page (one list request, usually 6 videos).
  A session ends after 30 minutes without a new page.
- **What is random.** Which slot on a page is swapped, and which pool video fills it, are random. *How many* random
  videos a user gets is not (light users and heavy-use stretches get more), so the retention tests compare good vs bad
  random draws rather than more vs fewer random videos.
- **Held-out checks.** The engagement model is cross-fit by user (5 folds) and never trained on random videos; random
  views of even-id users were used to choose between models, odd-id users are kept for a final check (`--final-test`).

## All scripts

| # | Script | In one line |
| --- | --- | --- |
| 01 | `01_load.py` | CSV → parquet with small dtypes, split into user buckets |
| 02 | `02_prep.py` | Pages, sessions, periods; the random vs recommended check |
| 03 | `03_descriptives.py` | Sample sizes, usage per user-day, per-user random share, same-video check |
| 04 | `04_features_v1.py` | Engagement model features: user baseline, video quality, taste, context |
| 05 | `05_model1_v1.py` | Long-view logit, cross-fit by user, checked on random videos |
| 06 | `06_learning_curve.py` | Is the model limited by training data? (no) |
| 07 | `07_features_v2.py` | Adds "people like you" taste from 27K co-viewing |
| 08 | `08_model1_v2.py` | Model with the added taste block (small gain) |
| 09 | `09_delta.py` | How the random-slot gap varies by popularity, user activity, depth (Fig 3) |
| 10 | `10_user_random_rate.py` | Do some users get more random videos than chance? (yes) |
| 11 | `11_within_user_random.py` | Within a user, is placement like coin flips? Platform schedule |
| 12 | `12_session_window.py` | Sessions with vs without an early random video (confounded) |
| 13 | `13_window_hazard_by_depth.py` | Shape of that "effect" over the session (implausible as causal) |
| 14 | `14_window_placebo.py` | Placebo: an early random video "predicts" a longer previous session |
| 15 | `15_window_recent_activity.py` | Recent-use controls shrink the window estimate to −2.65% (upper bound) |
| 16 | `16_random_quality_leaving.py` | Draw quality (good vs bad) and ending the session |
| 17 | `17_draw_quality_effects.py` | Good vs bad draws: engagement on later pages |
| 18 | `18_next_day_draws.py` | Good vs bad draws: next-day return, minutes, videos |
| 19 | `19_sessions_per_day.py` | Good vs bad draws: sessions later that day and the next day |
| 20 | `20_within_session.py` | Random videos on recent pages vs ending the session (fails a far-lag placebo) |
| 21 | `21_tab_switch_check.py` | Why more random videos near the end of sessions? Navigation (no) |
| 22 | `22_near_end_by_page_size.py` | ... smaller pages near the end? (no) |
| 23 | `23_offfeed_entry_check.py` | ... time spent off the feed? (no) |
| 24 | `24_share_vs_length.py` | Session-level random share vs session length |
| 25 | `25_dose_jumps.py` | Platform-wide rate jumps as a dose design (fails its checks) |
| 26 | `26_dose_intraday.py` | Within-day version of the dose design |
| 27 | `27_leave_checks.py` | First checks: random videos and ending the session, within user |
| 28 | `28_spillover.py` | Does a random video lower engagement on the videos after it? (no) |
| 29 | `29_exploration_cost.py` | Cost of 1% to 20% exploration in watch time and ad revenue |

## Data citation

Gao, C., Li, S., Zhang, Y., Chen, J., Li, B., Lei, W., Jiang, P., & He, X. (2022). KuaiRand: An Unbiased Sequential
Recommendation Dataset with Randomly Exposed Videos. *CIKM 2022*. arXiv:2208.08696.
