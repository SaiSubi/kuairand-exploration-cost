"""Do some users get more random videos than chance allows? Unit = page (one list request).

Usage: python src/10_user_random_rate.py --data 1k|27k [--exclude-1k]
Inputs:  data/<data>/clean/pages/bNN.parquet
Outputs: runs/user_random_rate_<data>[_excl1k].csv   (one row per check)
         runs/user_random_rate_users_<data>[_excl1k].parquet   (per-user counts, for plots)

Paper: each list request has a fixed probability that ONE video is replaced by a random one. So the natural null is
"every page has the same chance of containing a random video", given how much of the page the user scrolled through
(random rows are only logged if reached, so the hit rate rises with the number of videos logged on the page).
Null model: P(page has a random) = p(page size), pooled over users. Per user: O = pages with a random, E = sum of p.
Checks:
  1. Pearson dispersion of O around E (chi2 with U-1 df) -- 1.0 under pure chance.
  2. Funnel: share of users outside the binomial 95% band (5% under chance).
  3. Excess SD of true per-user page hit rates (method of moments), all pages and full pages (>= 6 videos).
  4. Persistence: correlation of a user's O/E on odd vs even days (0 under chance).
  5. Elasticity of O to E (Poisson, O ~ log E): 1 if every page has the same chance.
  6. O/E by quintile of experiment-period pages/day and of PRE-period tab-1 videos/day (exogenous activity).
"""
import argparse

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from config import ROOT, paths

SIZE_CAP = 10  # pages with >= 10 videos pooled


def load(P, exclude_1k: bool):
    cells, pre = [], []
    for f in sorted((P["clean"] / "pages").glob("b*.parquet")):
        p = pd.read_parquet(f, columns=["user_id", "date", "period", "n_tab1", "n_videos", "n_rand"])
        if exclude_1k:
            p = p[p.user_id >= 1000]
        t1 = p[p.n_tab1 > 0]
        pre.append(t1[t1.period == 0].groupby("user_id").agg(pre_videos=("n_tab1", "sum"), pre_days=("date", "nunique")))
        e = t1[t1.period == 1].assign(
            size=lambda d: d.n_videos.clip(upper=SIZE_CAP).astype("int8"),
            half=lambda d: (d.date % 2).astype("int8"),
            hit=lambda d: (d.n_rand > 0).astype("int32"),
        )
        days = e.groupby("user_id")["date"].nunique().rename("exp_days")
        c = e.groupby(["user_id", "size", "half"]).agg(pages=("hit", "size"), hits=("hit", "sum"),
                                                        videos=("n_videos", "sum"), n_rand=("n_rand", "sum")).reset_index()
        cells.append(c.merge(days, on="user_id"))
        print(f"{f.name}: {len(e):,} experiment tab-1 pages", flush=True)
    return pd.concat(cells, ignore_index=True), pd.concat(pre)


def dispersion(O, E, V):
    x2 = float(((O - E) ** 2 / V).sum())
    df = len(O) - 1
    return x2 / df, stats.chi2.sf(x2, df)


def excess_sd(O, E, V, N):
    """Method of moments: E[(O-E)^2] = V + sigma^2 N^2 if true per-page rates vary across users with SD sigma."""
    s2 = float(((O - E) ** 2 - V).sum() / (N ** 2).sum())
    return np.sqrt(max(s2, 0.0))


def user_table(c, sizes=None):
    d = c if sizes is None else c[c["size"].isin(sizes)]
    p = d.groupby("size")["hits"].sum() / d.groupby("size")["pages"].sum()
    d = d.assign(E=d["pages"] * d["size"].map(p), V=d["pages"] * d["size"].map(p * (1 - p)))
    u = d.groupby("user_id")[["pages", "hits", "E", "V", "videos", "n_rand"]].sum()
    h = d.groupby(["user_id", "half"])[["hits", "E"]].sum().unstack(fill_value=0)
    u["oe_odd"] = h[("hits", 1)] / h[("E", 1)]
    u["oe_even"] = h[("hits", 0)] / h[("E", 0)]
    return u, p


def checks(u, label, pbar):
    rows = []
    O, E, V, N = u["hits"], u["E"], u["V"], u["pages"]
    disp, pval = dispersion(O, E, V)
    z = (O - E) / np.sqrt(V)
    sd = excess_sd(O, E, V, N)
    ok = u[(u.oe_odd.notna()) & (u.oe_even.notna()) & (u[["oe_odd", "oe_even"]].abs().sum(axis=1) < np.inf)]
    r = np.corrcoef(ok.oe_odd, ok.oe_even)[0, 1]
    rho = stats.spearmanr(ok.oe_odd, ok.oe_even).statistic
    glm = sm.GLM(O, sm.add_constant(np.log(E)), family=sm.families.Poisson()).fit(cov_type="HC1")
    # simulation under the null: each user's hits ~ sum of Bernoulli(p(size)); compare SD of O/E
    rng = np.random.default_rng(0)
    sim_sd = []
    for _ in range(200):
        sim = rng.poisson(E)  # pages are many and p small: Poisson ~ binomial; conservative (slightly MORE spread)
        sim_sd.append(np.std(sim / E))
    rows += [
        (label, "users", len(u), ""),
        (label, "pages", int(N.sum()), ""),
        (label, "mean page hit rate", float(O.sum() / N.sum()), "share of pages with a random video"),
        (label, "pearson dispersion (1 = chance)", disp, f"p = {pval:.1e}, df = {len(u) - 1}"),
        (label, "share of users |z| > 1.96 (0.05 = chance)", float((z.abs() > 1.96).mean()), ""),
        (label, "share of users z > 1.96", float((z > 1.96).mean()), "too many randoms"),
        (label, "share of users z < -1.96", float((z < -1.96).mean()), "too few randoms"),
        (label, "SD of O/E across users", float(np.std(O / E)), f"null simulation: {np.mean(sim_sd):.3f}"),
        (label, "excess SD of true page hit rate (pp)", 100 * sd, f"relative to mean: {sd / pbar:.0%}"),
        (label, "O/E odd vs even days, pearson r", float(r), f"spearman {rho:.3f}; 0 under chance"),
        (label, "elasticity of hits to expected hits", float(glm.params.iloc[1]),
         f"SE {glm.bse.iloc[1]:.3f}; 1 = same chance per page"),
    ]
    return rows


def by_activity(u, label):
    rows = []
    for col, name in [("pages_per_day", "exp pages/day"), ("pre_videos_per_day", "PRE tab-1 videos/day")]:
        d = u[u[col].notna()]
        q = pd.qcut(d[col], 5, labels=[f"Q{i}" for i in range(1, 6)])
        g = d.groupby(q, observed=True).agg(users=("hits", "size"), act=(col, "median"), hits=("hits", "sum"),
                                            E=("E", "sum"), pages=("pages", "sum"), n_rand=("n_rand", "sum"),
                                            videos=("videos", "sum"), hits_per_day=("hits_per_day", "median"))
        for k, r in g.iterrows():
            rows.append((label, f"by {name} {k}", r.hits / r.E,
                         f"median activity {r.act:.0f}; page hit rate {r.hits / r.pages:.2%}; "
                         f"per-video rate {r.n_rand / r.videos:.2%}; median random pages/day {r.hits_per_day:.2f}; "
                         f"users {r.users:.0f}"))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["1k", "27k"], default="1k")
    ap.add_argument("--exclude-1k", action="store_true")
    args = ap.parse_args()
    P = paths(args.data)
    sfx = args.data + ("_excl1k" if args.exclude_1k else "")
    c, pre = load(P, args.exclude_1k)

    out, users = [], None
    for label, sizes in [("all pages", None), ("full pages (>=6 videos)", list(range(6, SIZE_CAP + 1))),
                         ("6-video pages only", [6])]:
        u, p = user_table(c, sizes)
        days = c.groupby("user_id")["exp_days"].first()
        u = u.join(days).join(pre)
        u["pages_per_day"] = u["pages"] / u["exp_days"]
        u["hits_per_day"] = u["hits"] / u["exp_days"]
        u["pre_videos_per_day"] = u["pre_videos"] / u["pre_days"]
        pbar = float(u.hits.sum() / u.pages.sum())
        if sizes is None:
            out += [(label, f"hit rate, page size {k}", float(v), "") for k, v in p.items()]
            users = u
        out += checks(u, label, pbar)
        out += by_activity(u, label)

    res = pd.DataFrame(out, columns=["sample", "check", "value", "note"])
    pd.set_option("display.width", 250, "display.max_colwidth", 140, "display.max_rows", 200)
    print(res.to_string(index=False))
    res.to_csv(ROOT / f"runs/user_random_rate_{sfx}.csv", index=False)
    users.to_parquet(ROOT / f"runs/user_random_rate_users_{sfx}.parquet")


if __name__ == "__main__":
    main()
