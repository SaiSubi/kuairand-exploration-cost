"""Model 1, Version 2 features: collaborative ("people like you") taste, added to the V1 table.

Usage: python src/07_features_v2.py
Input:  data/1k/model1/views_v1.parquet, 27K parquet logs
Output: data/1k/model1/user_vecs.npy, data/1k/model1/views_v2.parquet (V1 columns + the new ones, same row order)

1. User taste vectors (27K users, PRE-PERIOD only): truncated SVD of the user x video matrix of organic tab-1 views
   (videos with >= 20 pre-period views), entry 0.5 + long_view, normalized D_u^-1/2 A D_v^-1/2; rows scaled to unit length.
2. Audience vectors, as of the day before each view (27K organic tab-1 views, never random views):
     mean_aud = average taste vector of the users the video was SHOWN to (the recommender's targeting),
     mean_lv  = average taste vector of those who LONG-VIEWED it; both shrunk with m pseudo-views.
   Features for user i (u_i = i's vector, ubar = average vector over all views):
     v_aud   = u_i . mean_aud - u_i . ubar     (is i like the video's audience?)
     v_lvdir = u_i . (mean_lv - mean_aud)      (is i like those who long-viewed it, more than those merely shown it?)
     a_aud, a_lvdir: the same for the video's author (all the author's videos)
     u_typ   = u_i . ubar                       (how mainstream user i is; a baseline term)
"""
import time

import duckdb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd

from config import ROOT

D = ROOT / "data/1k/model1"
P27 = ROOT / "data/27k/parquet"
K, M, NB = 32, 10, 16
ORGANIC = f"read_parquet(['{P27}/log_std_pre/*.parquet', '{P27}/log_std_exp/*.parquet'])"


def main():
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)
    con = duckdb.connect(str(D / "work_v2.duckdb"))
    con.execute("SET memory_limit='7GB'; SET preserve_insertion_order=false")

    # ---------- 1. user taste vectors from the pre-period ----------
    con.execute(f"""create or replace table m as
        with pre as (select user_id, video_id, max(long_view)::int lv from '{P27}/log_std_pre/*.parquet' where tab = 1 group by 1, 2),
             keep as (select video_id from pre group by 1 having count(*) >= 20)
        select user_id, video_id, 0.5 + lv val from pre semi join keep using(video_id)""")
    df = con.execute("""select user_id, dense_rank() over (order by video_id) - 1 j, val::float val from m""").df()
    n_users = int(df.user_id.max()) + 1
    A = sp.csr_matrix((df.val.to_numpy(np.float32), (df.user_id.to_numpy(), df.j.to_numpy())),
                      shape=(n_users, int(df.j.max()) + 1))
    del df
    du = np.asarray(A.sum(1)).ravel(); dv = np.asarray(A.sum(0)).ravel()
    A = sp.diags(1 / np.sqrt(np.maximum(du, 1e-9))) @ A @ sp.diags(1 / np.sqrt(dv))
    log(f"matrix {A.shape[0]:,} users x {A.shape[1]:,} videos, {A.nnz:,} entries")
    U, S, _ = randomized_svd(A, K, n_iter=5, random_state=0)
    u = U * S
    norm = np.linalg.norm(u, axis=1, keepdims=True)
    u = np.where(norm > 0, u / np.maximum(norm, 1e-12), 0).astype(np.float32)
    has = du > 0
    log(f"SVD done; singular values {np.round(S[:6], 3)} ...; users with a vector {has.sum():,}")
    np.save(D / "user_vecs.npy", u)
    fcols = [f"f{k}" for k in range(K)]
    ufdf = pd.DataFrame(u, columns=fcols).assign(user_id=np.arange(n_users, dtype=np.int32))[has]
    con.register("ufdf", ufdf)
    con.execute("create or replace table uf as select * from ufdf")
    ubar = np.array(con.execute(f"select {', '.join(f'avg({c})' for c in fcols)} from {ORGANIC} o join uf using(user_id) where o.tab = 1").fetchone(), dtype=np.float64)
    log(f"ubar norm {np.linalg.norm(ubar):.3f}")

    # ---------- 2. views to score ----------
    v = pd.read_parquet(D / "views_v1.parquet")
    v["rid"] = np.arange(len(v))
    va = con.execute(f"select video_id, author_id from '{P27}/video_features_basic.parquet'").df()
    v = v.merge(va, on="video_id", how="left")
    v = v.sort_values("rid").reset_index(drop=True)
    con.register("need_v", v[["video_id", "date"]].drop_duplicates())
    con.register("need_a", v[["author_id", "date"]].dropna().astype({"author_id": "int64"}).drop_duplicates())
    con.register("vadf", va)
    con.execute("create or replace table va as select * from vadf")

    sums = ", ".join([f"sum({c}) s_{c}" for c in fcols] + [f"sum(long_view * {c}) l_{c}" for c in fcols])
    asof = ", ".join([f"sum(g.s_{c}) s_{c}" for c in fcols] + [f"sum(g.l_{c}) l_{c}" for c in fcols])

    def audience(key, need):
        parts = []
        for b in range(NB):
            src = (f"(select o.user_id, o.video_id, o.date, o.long_view from {ORGANIC} o where o.tab = 1 and o.video_id % {NB} = {b})"
                   if key == "video_id" else
                   f"(select o.user_id, va.author_id, o.date, o.long_view from {ORGANIC} o join va using(video_id) where o.tab = 1 and va.author_id % {NB} = {b})")
            con.execute(f"""create or replace temp table g as
                select x.{key}, x.date, count(*) n, sum(x.long_view) nlv, {sums}
                from {src} x join uf using(user_id) semi join (select distinct {key} from {need}) nk using({key})
                group by 1, 2""")
            parts.append(con.execute(f"""select t.{key}, t.date, coalesce(sum(g.n), 0) n, coalesce(sum(g.nlv), 0) nlv, {asof}
                from (select * from {need} where {key} % {NB} = {b}) t left join g on g.{key} = t.{key} and g.date < t.date
                group by 1, 2""").df())
            log(f"  {key} bucket {b}: {len(parts[-1]):,} ({key}, date) pairs")
        return pd.concat(parts, ignore_index=True)

    out = {}
    for key, need, pre in [("video_id", "need_v", "v"), ("author_id", "need_a", "a")]:
        g = audience(key, need)
        n = g.n.to_numpy(float)[:, None]; nlv = g.nlv.to_numpy(float)[:, None]
        S_ = np.nan_to_num(g[[f"s_{c}" for c in fcols]].to_numpy(float))
        L_ = np.nan_to_num(g[[f"l_{c}" for c in fcols]].to_numpy(float))
        mean_aud = (S_ + M * ubar) / (n + M)
        mean_lv = (L_ + M * mean_aud) / (nlv + M)
        vec = pd.DataFrame(np.hstack([mean_aud - ubar, mean_lv - mean_aud]).astype(np.float32),
                           columns=[f"aud{k}" for k in range(K)] + [f"lvd{k}" for k in range(K)])
        vec[key] = g[key].to_numpy().astype("int64"); vec["date"] = g.date.to_numpy()
        vv = v[["rid", "user_id", key, "date"]].dropna().astype({key: "int64"}).merge(vec, on=[key, "date"], how="left")
        ui = u[vv.user_id.to_numpy()]
        aud = vv[[f"aud{k}" for k in range(K)]].to_numpy(np.float32)
        lvd = vv[[f"lvd{k}" for k in range(K)]].to_numpy(np.float32)
        out[f"{pre}_aud"] = pd.Series((ui * aud).sum(1), index=vv.rid.to_numpy())
        out[f"{pre}_lvdir"] = pd.Series((ui * lvd).sum(1), index=vv.rid.to_numpy())
        log(f"{key} audience features done")
    for k_, s in out.items():
        v[k_] = s.reindex(v.rid).fillna(0).to_numpy(np.float32)
    v["u_typ"] = (u[v.user_id.to_numpy()] @ ubar).astype(np.float32)
    v.drop(columns=["author_id"]).to_parquet(D / "views_v2.parquet", index=False)
    print(v.groupby("is_rand")[["v_aud", "v_lvdir", "a_aud", "a_lvdir", "u_typ"]].agg(["mean", "std"]).T.round(4).to_string())
    log("done")


if __name__ == "__main__":
    main()
