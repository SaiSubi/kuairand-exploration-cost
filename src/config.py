"""Paths and constants shared by all pipeline steps. Same code runs on 1K and 27K."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATASETS = {
    "1k": {
        "raw": ROOT / "data/raw/KuaiRand-1K/data",
        "logs": {
            "log_std_pre": ["log_standard_4_08_to_4_21_1k.csv"],
            "log_std_exp": ["log_standard_4_22_to_5_08_1k.csv"],
            "log_rand": ["log_random_4_22_to_5_08_1k.csv"],
        },
        "side": {
            "user_features": ["user_features_1k.csv"],
            "video_features_basic": ["video_features_basic_1k.csv"],
            "video_features_statistic": ["video_features_statistic_1k.csv"],
        },
        "n_buckets": 1,
    },
    "27k": {
        "raw": ROOT / "data/raw27k/KuaiRand-27K/data",
        "logs": {
            "log_std_pre": ["log_standard_4_08_to_4_21_27k_part1.csv", "log_standard_4_08_to_4_21_27k_part2.csv"],
            "log_std_exp": ["log_standard_4_22_to_5_08_27k_part1.csv", "log_standard_4_22_to_5_08_27k_part2.csv"],
            "log_rand": ["log_random_4_22_to_5_08_27k.csv"],
        },
        "side": {
            "user_features": ["user_features_27k.csv"],
            "video_features_basic": ["video_features_basic_27k.csv"],
            "video_features_statistic": [f"video_features_statistic_27k_part{i}.csv" for i in (1, 2, 3)],
        },
        "n_buckets": 32,  # users split by user_id % 32; each bucket is about the size of 1K
    },
}


def paths(data: str) -> dict:
    d = dict(DATASETS[data])
    base = ROOT / "data" / data
    d["parquet"] = base / "parquet"
    d["clean"] = base / "clean"
    return d


EXP_START = 20220422  # experiment period starts Apr 22 (random videos); pre-period Apr 8-21
SESSION_GAP_MIN = 30
SESSION_GAP_ALT_MIN = 10

LOG_TYPES = {
    "user_id": "int32", "video_id": "int32", "date": "int32", "hourmin": "int16",
    "time_ms": "int64", "is_click": "int8", "is_like": "int8", "is_follow": "int8",
    "is_comment": "int8", "is_forward": "int8", "is_hate": "int8", "long_view": "int8",
    "play_time_ms": "int32", "duration_ms": "int32", "profile_stay_time": "int32",
    "comment_stay_time": "int32", "is_profile_enter": "int8", "is_rand": "int8", "tab": "int8",
}
