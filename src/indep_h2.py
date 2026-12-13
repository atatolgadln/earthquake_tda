"""Independent period, H2 (descriptive only; fixed 2026-10-16 before first run). Annual windows 2005-2012,
M >= 3.3. Pilot N = 250 design: R = 20 subsamples of 250 events from the raw and from the declustered catalogue
(GUDHI flag complex, no net, DTM k = 4, caps Rips 400 km / DTM-Rips 500 km; infinite deaths clipped to the cap).
Per window x filtration: d = median_r W1(raw_r, decl_r); noise floor for catalogue c = median_r W1(c_r, c_(r+1 mod R));
H2 statistic = d / mean(noise_raw, noise_decl). Major windows: 2011 (Van, ML 6.7); 2012 (Fethiye, ML 6.0 exactly)
reported both ways. Reported as ranks among the 8 windows; no test."""
import json, sys, zlib
import numpy as np, pandas as pd
from multiprocessing import Pool
from gudhi.hera import wasserstein_distance
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from h1_localise import h1_pairs

N, R, K_DTM = 250, 20, 4
CAPS = {"rips": 400.0, "dtm": 500.0}
YEARS = [str(y) for y in range(2005, 2013)]
pts = pd.read_csv("data_processed/indep_points_M3.3.csv", parse_dates=["time"])
pts["year"] = pts.time.dt.year.astype(str)


def job(a):
    y, cat, meth = a
    g = pts[pts.year == y]
    if cat == "declustered":
        g = g[g.main_af]
    X = g[["x_km", "y_km"]].values
    rng = np.random.default_rng(zlib.crc32(f"indep_h2|{y}|{cat}".encode()))
    D = []
    for r in range(R):
        p = h1_pairs(X[rng.choice(len(X), N, replace=False)], meth, k=K_DTM, cap=CAPS[meth])
        d = np.array([[q["birth"], min(q["death"], CAPS[meth])] for q in p], float).reshape(-1, 2)
        D.append(d)
    return (y, cat, meth), D


W1 = lambda a, b: wasserstein_distance(a, b, order=1, internal_p=np.inf)

if __name__ == "__main__":
    tasks = [(y, c, m) for y in YEARS for c in ["raw", "declustered"] for m in ["rips", "dtm"]]
    with Pool(2) as pool:
        D = dict(pool.map(job, tasks))
    rows = []
    for y in YEARS:
        for m in ["rips", "dtm"]:
            raw, dec = D[(y, "raw", m)], D[(y, "declustered", m)]
            d = np.median([W1(raw[r], dec[r]) for r in range(R)])
            nr = np.median([W1(raw[r], raw[(r + 1) % R]) for r in range(R)])
            nd = np.median([W1(dec[r], dec[(r + 1) % R]) for r in range(R)])
            rows.append({"window": y, "filtration": m, "W1_raw_vs_decl": round(float(d), 1), "noise_raw": round(float(nr), 1),
                         "noise_decl": round(float(nd), 1), "H2_stat": round(float(d / ((nr + nd) / 2)), 3),
                         "major": y in ("2011", "2012"), "major_strict": y == "2011"})
    t = pd.DataFrame(rows)
    t["rank_desc"] = t.groupby("filtration").H2_stat.rank(ascending=False).astype(int)
    t.to_csv("tables/indep_h2.csv", index=False)
    print(t.to_string(index=False))
