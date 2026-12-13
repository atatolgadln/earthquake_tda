"""Independent-period test of the reframed H1 (fixed in reports/decisions_log.md on 2026-10-16 before this
script was first run). Declustered AFAD catalogue, 2005-2012, annual windows, M >= 3.3 (pre-break scale).
Design (as the pilot's 90% design): per window, R = 20 subsamples of 90% of the events; greedy delta-net with
delta = 4 km; DTM k = max(4, round(0.016 n)); caps Rips 400 km, DTM-Rips 500 km; top 15 classes per run.
Null: M = 99 sets of uniform points in the study domain per window, with the window's number of events, through
the same design. Recurrence: src/stage7_recurrence.py (rho = 0.25, 25% persistence tolerance, >= 0.8).
Statistic: total number of recurrent H1 features over the 8 windows; null totals per realisation index m;
one-sided Monte Carlo p = (1 + #{null >= real}) / (M + 1). Primary: Rips; secondary: DTM-Rips.
Usage: python3 src/indep_h1_test.py run   (PH + recurrence)   |   python3 src/indep_h1_test.py stats"""
import json, subprocess, sys, zlib
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.argv = [sys.argv[0], "frac90"] + sys.argv[1:]          # null_model reads argv[1]
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import null_model as nm
from net_ph import h1_pairs_net

R, M, TOP_K, DELTA = 20, 99, 15, 4.0
CAPS = {"rips": 400.0, "dtm": 500.0}
YEARS = [str(y) for y in range(2005, 2013)]
pts = pd.read_csv("data_processed/indep_points_M3.3.csv", parse_dates=["time"])
pts = pts[pts.main_af].copy()
pts["year"] = pts.time.dt.year.astype(str)
pts = pts[pts.year.isin(YEARS)]


def design(X, rng, wkey, ids=None):
    rows = []
    n = int(round(0.9 * len(X))); k = max(4, int(round(0.016 * n)))
    for r in range(R):
        idx = rng.choice(len(X), n, replace=False)
        for meth in ["rips", "dtm"]:
            p, _ = h1_pairs_net(X[idx], meth, k=k, cap=CAPS[meth], delta=DELTA, seed=r)
            for rank, q in enumerate(p[:TOP_K]):
                dv = q["death_vertices"]
                rows.append({"window": wkey, "catalogue": "declustered", "filtration": meth, "run": r, "rank": rank,
                             "birth": q["birth"], "death": q["death"], "pers": q["pers"],
                             "cx": None if dv is None else float(q["centroid"][0]),
                             "cy": None if dv is None else float(q["centroid"][1]),
                             "death_event_ids": None if (dv is None or ids is None) else ";".join(str(ids[idx[v]]) for v in dv)})
    return rows


def job(a):
    kind, y, m = a
    g = pts[pts.year == y]
    if kind == "real":
        rng = np.random.default_rng(zlib.crc32(f"indep|real|{y}".encode()))
        return kind, design(g[["x_km", "y_km"]].values, rng, y, g.event_id.values)
    rng = np.random.default_rng(zlib.crc32(f"indep|null|{y}|{m}".encode()))
    return kind, design(nm.uniform_in_domain(len(g), rng), rng, f"{y}|m{m}")


CACHE = "data_processed/indep_cache"   # one file per task (seeds are per task, so results do not depend on order)


def cached_job(a):
    import os
    f = f"{CACHE}/{a[0]}_{a[1]}_{a[2]}.csv"
    if not os.path.exists(f):
        kind, rows = job(a)
        pd.DataFrame(rows).to_csv(f + ".tmp", index=False); os.replace(f + ".tmp", f)
    return a[0], f


if __name__ == "__main__" and sys.argv[2] == "run":
    import os
    os.makedirs(CACHE, exist_ok=True)
    tasks = [("real", y, 0) for y in YEARS] + [("null", y, m) for m in range(M) for y in YEARS]
    out = {"real": [], "null": []}
    with Pool(2) as pool:
        for i, (kind, f) in enumerate(pool.imap_unordered(cached_job, tasks)):
            out[kind].append(f)
            if (i + 1) % 40 == 0 or i + 1 == len(tasks):
                print(f"{i + 1}/{len(tasks)}", flush=True)
    for kind in out:
        pd.concat([pd.read_csv(f) for f in sorted(out[kind])]).to_csv(f"data_processed/indep_h1_classes_{kind}.csv", index=False)
        subprocess.run(["python3", "src/stage7_recurrence.py", f"data_processed/indep_h1_classes_{kind}.csv",
                        f"_indep_{kind}"], check=True, stdout=subprocess.DEVNULL)
    print("finished")

if __name__ == "__main__" and sys.argv[2] == "stats":
    Fr = pd.read_csv("tables/stage7_features_indep_real.csv"); Fn = pd.read_csv("tables/stage7_features_indep_null.csv")
    Fn["year"] = Fn.window.astype(str).str.split("|").str[0]; Fn["m"] = Fn.window.astype(str).str.split("|").str[1]
    res, per = {}, []
    for f in ["rips", "dtm"]:
        r = Fr[(Fr.filtration == f) & Fr.recurrent].groupby(Fr.window.astype(str)).size().reindex(YEARS, fill_value=0)
        nn = Fn[(Fn.filtration == f) & Fn.recurrent].groupby(["year", "m"]).size() \
            .reindex(pd.MultiIndex.from_product([YEARS, [f"m{m}" for m in range(M)]]), fill_value=0)
        tot = nn.groupby(level=1).sum().values
        res[f] = {"role": "primary" if f == "rips" else "secondary", "real_total": int(r.sum()),
                  "null_total_mean": round(float(tot.mean()), 2), "null_total_q05_q95": [float(np.quantile(tot, .05)), float(np.quantile(tot, .95))],
                  "null_total_max": int(tot.max()), "p_monte_carlo": round(float((1 + (tot >= r.sum()).sum()) / (M + 1)), 4),
                  "supported_at_0.05": bool((1 + (tot >= r.sum()).sum()) / (M + 1) < 0.05)}
        nm_ = nn.groupby(level=0).mean()
        for y in YEARS:
            per.append({"window": y, "filtration": f, "n_points": int((pts.year == y).sum()), "real": int(r[y]),
                        "null_mean": round(float(nm_[y]), 2), "sign": int(np.sign(r[y] - nm_[y]))})
    json.dump(res, open("tables/indep_h1_test.json", "w"), indent=1)
    pd.DataFrame(per).to_csv("tables/indep_h1_per_window.csv", index=False)
    print(json.dumps(res, indent=1)); print(pd.DataFrame(per).to_string(index=False))
