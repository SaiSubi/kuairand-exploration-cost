"""Step 1b: build interactions, pages and sessions per user bucket; reproduce the random-vs-recommended check.

Usage: python src/02_prep.py --data 1k|27k
Inputs:  data/<data>/parquet/log_*/bNN.parquet (from 01_load.py)
Outputs: data/<data>/clean/interactions/bNN.parquet  one row per video shown (all tabs), with page/session ids
         data/<data>/clean/pages/bNN.parquet         one row per page (same user_id and time_ms), all tabs
         runs/sanity_random_vs_rec_<data>.csv        random vs recommended within one-random pages (tab 1)
Every step is within a user, so buckets are independent. Ids are made unique across buckets.
"""
import argparse
import time

import numpy as np
import pandas as pd

from config import EXP_START, ROOT, SESSION_GAP_ALT_MIN, SESSION_GAP_MIN, paths

LOGS = ["log_std_pre", "log_std_exp", "log_rand"]  # src = 0, 1, 2


def load_bucket(P, b: int) -> pd.DataFrame:
    parts = []
    for src, name in enumerate(LOGS):
        f = P["parquet"] / name / f"b{b:02d}.parquet"
        if not f.exists():
            continue
        df = pd.read_parquet(f)
        df["src"] = np.int8(src)
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    bad = ((df["src"] == 2) != (df["is_rand"] == 1)).sum()
    if bad:
        print(f"  WARNING: {bad:,} rows where is_rand disagrees with source file; using source file")
    df["is_rand"] = (df["src"] == 2).astype("int8")
    df["period"] = (df["date"] >= EXP_START).astype("int8")  # 0 pre, 1 experiment
    return df


def build_pages(df: pd.DataFrame, page_offset: int, sess_offset: int) -> pd.DataFrame:
    # Recommended rows first within a page, in file order; random rows last (their position is unknown).
    df.sort_values(["user_id", "time_ms", "is_rand", "row_in_file"], inplace=True, kind="stable")
    df.reset_index(drop=True, inplace=True)

    new_page = (df["user_id"].diff() != 0) | (df["time_ms"].diff() != 0)
    local_page = (new_page.cumsum() - 1).to_numpy()
    df["page_id"] = (local_page + page_offset).astype("int64")

    std = df["is_rand"].to_numpy() == 0
    pos = np.full(len(df), -1, dtype="int16")
    pos[std] = df[std].groupby("page_id").cumcount().to_numpy()
    df["pos_in_page"] = pos  # inferred display position among recommended videos (extension only)

    df["_zero"] = (df["play_time_ms"] == 0).astype("int8")
    df["_t1"] = (df["tab"] == 1).astype("int8")
    g = df.groupby("page_id", sort=True)
    pages = pd.DataFrame({
        "user_id": g["user_id"].first(),
        "time_ms": g["time_ms"].first(),
        "date": g["date"].first(),
        "hourmin": g["hourmin"].first(),
        "period": g["period"].first(),
        "tab": g["tab"].first(),
        "mixed_tabs": (g["tab"].max() != g["tab"].min()).astype("int8"),
        "n_tab1": g["_t1"].sum().astype("int16"),  # mixed pages are mostly tab 1 + tab 6
        "n_videos": g.size().astype("int16"),
        "n_rand": g["is_rand"].sum().astype("int16"),
        "play_s": (g["play_time_ms"].sum() / 1000).astype("float32"),
        "n_long_view": g["long_view"].sum().astype("int16"),
        "n_zero_play": g["_zero"].sum().astype("int16"),
    }).reset_index()
    df.drop(columns=["_zero", "_t1"], inplace=True)

    # Sessions over all tabs: a gap > gap minutes between page requests starts a new session.
    gap = pages["time_ms"].diff() / 60000
    new_user = pages["user_id"].diff() != 0
    for gm, sfx in [(SESSION_GAP_MIN, ""), (SESSION_GAP_ALT_MIN, f"_{SESSION_GAP_ALT_MIN}m")]:
        sid = ((new_user | (gap > gm)).cumsum() - 1).to_numpy() + sess_offset
        pages[f"session_id{sfx}"] = sid.astype("int64")
        pages[f"page_in_session{sfx}"] = pages.groupby(f"session_id{sfx}").cumcount().astype("int16")
        pages[f"session_end{sfx}"] = (sid != np.roll(sid, -1)).astype("int8")
        pages.loc[pages.index[-1], f"session_end{sfx}"] = 1
    nxt = pages.groupby("user_id")["time_ms"].shift(-1)
    pages["gap_to_next_min"] = ((nxt - pages["time_ms"]) / 60000).astype("float32")

    df["session_id"] = pages["session_id"].to_numpy()[local_page]
    return pages


def sanity_sums(df: pd.DataFrame, pages: pd.DataFrame) -> pd.DataFrame:
    """Sums and counts (so buckets can be added up) for tab-1 pages with exactly one random video."""
    keep = pages.loc[(pages["tab"] == 1) & (pages["n_rand"] == 1) & (pages["mixed_tabs"] == 0), "page_id"]
    sub = df.loc[df["page_id"].isin(keep), ["is_rand", "play_time_ms", "duration_ms", "long_view", "is_like", "is_click"]]
    sub = sub.assign(
        watch_s=sub["play_time_ms"] / 1000,
        duration_s=sub["duration_ms"] / 1000,
        share_watched=(sub["play_time_ms"] / sub["duration_ms"].where(sub["duration_ms"] > 0)).clip(upper=1),
        n_share=sub["duration_ms"] > 0,
        rows=1,
    )
    cols = ["rows", "watch_s", "share_watched", "n_share", "long_view", "is_like", "is_click", "duration_s"]
    out = sub.groupby("is_rand")[cols].sum()
    out["pages"] = len(keep)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["1k", "27k"], default="1k")
    ap.add_argument("--buckets", type=int, help="override number of user buckets (testing)")
    args = ap.parse_args()
    P = paths(args.data)
    if args.buckets:
        P["n_buckets"] = args.buckets
    for sub in ["interactions", "pages"]:
        (P["clean"] / sub).mkdir(parents=True, exist_ok=True)
        for f in (P["clean"] / sub).glob("b*.parquet"):  # never mix outputs from different bucket counts
            f.unlink()

    page_offset = sess_offset = 0
    sums, stats = [], []
    for b in range(P["n_buckets"]):
        t = time.time()
        df = load_bucket(P, b)
        pages = build_pages(df, page_offset, sess_offset)
        page_offset = int(pages["page_id"].max()) + 1
        sess_offset = int(max(pages["session_id"].max(), pages[f"session_id_{SESSION_GAP_ALT_MIN}m"].max())) + 1

        sums.append(sanity_sums(df, pages))
        stats.append({
            "rows": len(df), "users": df["user_id"].nunique(), "rand_rows": int(df["is_rand"].sum()),
            "tab1_rows": int((df["tab"] == 1).sum()), "tab1_rand": int(((df["tab"] == 1) & (df["is_rand"] == 1)).sum()),
            "pages": len(pages), "mixed_tab_pages": int(pages["mixed_tabs"].sum()),
            "user_days": int(pages.groupby("user_id")["date"].nunique().sum()),
            "sessions": pages["session_id"].nunique(), "sessions_10m": pages["session_id_10m"].nunique(),
        })
        df.to_parquet(P["clean"] / "interactions" / f"b{b:02d}.parquet", index=False)
        pages.to_parquet(P["clean"] / "pages" / f"b{b:02d}.parquet", index=False)
        print(f"bucket {b:02d}: {len(df):,} rows, {len(pages):,} pages, {time.time() - t:.0f}s", flush=True)
        del df, pages

    s = pd.DataFrame(stats).sum()
    print(f"\n{args.data}: {s['rows']:,} interactions, {s['users']:,} users, {s['pages']:,} pages")
    print(f"random rows: {s['rand_rows']:,} ({s['rand_rows'] / s['rows']:.2%} of all; "
          f"{s['tab1_rand'] / s['tab1_rows']:.2%} of tab 1; {s['tab1_rand'] / s['rand_rows']:.1%} of random are in tab 1)")
    print(f"tab 1 share of rows: {s['tab1_rows'] / s['rows']:.1%}   pages mixing tabs: {s['mixed_tab_pages'] / s['pages']:.2%}")
    print(f"sessions per active user-day: {s['sessions'] / s['user_days']:.2f} (30-min gap), "
          f"{s['sessions_10m'] / s['user_days']:.2f} (10-min gap)")

    tot = pd.concat(sums).groupby(level=0).sum()
    res = pd.DataFrame({
        "rows": tot["rows"],
        "watch_s": tot["watch_s"] / tot["rows"],
        "share_watched": tot["share_watched"] / tot["n_share"],
        "long_view": tot["long_view"] / tot["rows"],
        "like": tot["is_like"] / tot["rows"],
        "valid_play": tot["is_click"] / tot["rows"],
        "duration_s": tot["duration_s"] / tot["rows"],
    })
    res.index = res.index.map({0: "recommended", 1: "random"})
    print(f"\ntab-1 pages with exactly one random video: {int(tot['pages'].iloc[0]):,}")
    print(res.round(4).to_string())
    print(f"random vs recommended watch time: {res.loc['random', 'watch_s'] / res.loc['recommended', 'watch_s'] - 1:+.1%}")
    (ROOT / "runs").mkdir(exist_ok=True)
    res.to_csv(ROOT / f"runs/sanity_random_vs_rec_{args.data}.csv")


if __name__ == "__main__":
    main()
