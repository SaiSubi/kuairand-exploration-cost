"""Step 1a: convert KuaiRand CSVs to parquet with small dtypes, logs split into user buckets.

Usage: python src/01_load.py --data 1k|27k [--with-stats]
Writes data/<data>/parquet/<log>/b<NN>.parquet (bucket = user_id % n_buckets) and side tables.
Logs are streamed in blocks, so memory stays small even for 27K.
`row_in_file` keeps the file's row order: within-page order is inferred to be display order.
The statistics file is skipped by default: it averages over the whole month (includes the
experiment period), so popularity is built from pre-period logs instead.
"""
import argparse
import time

import numpy as np

import duckdb
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from config import LOG_TYPES, paths


def convert_log(name, files, raw, out_dir, n_buckets):
    out = out_dir / name
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.parquet"):
        f.unlink()
    types = {c: pa.type_for_alias(t) for c, t in LOG_TYPES.items()}
    writers, n_rows = {}, 0
    for part, fname in enumerate(files):
        reader = pacsv.open_csv(
            raw / fname,
            read_options=pacsv.ReadOptions(block_size=64 << 20),
            convert_options=pacsv.ConvertOptions(column_types=types),
        )
        row0 = 0
        for batch in reader:
            n = batch.num_rows
            # part * 1e9 + row keeps order unique across part files
            idx = pa.array(range(part * 10**9 + row0, part * 10**9 + row0 + n), pa.int64())
            batch = pa.RecordBatch.from_arrays(batch.columns + [idx], names=batch.schema.names + ["row_in_file"])
            row0 += n
            n_rows += n
            bucket = batch.column("user_id").to_numpy() % n_buckets if n_buckets > 1 else None
            for b in range(n_buckets):
                sub = batch if bucket is None else batch.filter(pa.array(bucket == b))
                if sub.num_rows == 0:
                    continue
                if b not in writers:
                    writers[b] = pq.ParquetWriter(out / f"b{b:02d}.parquet", sub.schema, compression="zstd")
                writers[b].write_batch(sub)
        print(f"    {fname}: {row0:,} rows")
    for w in writers.values():
        w.close()
    return n_rows


def convert_side(name, files, raw, out_dir):
    out = out_dir / f"{name}.parquet"
    file_list = ", ".join(f"'{raw / f}'" for f in files)
    con = duckdb.connect()
    con.execute("SET preserve_insertion_order = false")
    con.execute(
        f"COPY (SELECT * FROM read_csv([{file_list}], header=true, sample_size=-1)) "
        f"TO '{out}' (FORMAT parquet, COMPRESSION zstd)"
    )
    n = con.execute(f"SELECT count(*) FROM '{out}'").fetchone()[0]
    print(f"    {name}: {n:,} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["1k", "27k"], default="1k")
    ap.add_argument("--buckets", type=int, help="override number of user buckets (testing)")
    ap.add_argument("--with-stats", action="store_true", help="also convert video_features_statistic")
    args = ap.parse_args()
    P = paths(args.data)
    if args.buckets:
        P["n_buckets"] = args.buckets
    P["parquet"].mkdir(parents=True, exist_ok=True)

    for name, files in P["logs"].items():
        t = time.time()
        print(f"{name} -> {P['n_buckets']} bucket(s)")
        n = convert_log(name, files, P["raw"], P["parquet"], P["n_buckets"])
        print(f"  {name}: {n:,} rows in {time.time() - t:.0f}s")

    for name, files in P["side"].items():
        if name == "video_features_statistic" and not args.with_stats:
            continue
        t = time.time()
        convert_side(name, files, P["raw"], P["parquet"])
        print(f"  ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
