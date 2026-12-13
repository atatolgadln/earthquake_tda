"""Feasibility check of the simplified student design (2015-2025, annual windows, declustered, M >= 2.5):
full point cloud per year (no subsampling), ripser Rips persistence (H0, H1), DBSCAN (eps 40 km, min_samples 5),
and two random comparisons with the same number of points: uniform in the study domain, and a smoothed version
of the real cloud (each point = a random real event + Gaussian displacement, sigma 50 km, kept if in the domain).
Summaries: number of H1 features with persistence > 25 km, total H1 persistence, largest H1 persistence."""
import sys, time
import numpy as np, pandas as pd
from ripser import ripser
from sklearn.cluster import DBSCAN
from shapely import contains_xy
sys.argv = [sys.argv[0], "N250"]
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import null_model as nm

REPS, P_THR, SIGMA = 30, 25.0, 50.0
pts = pd.read_csv("data_processed/analysis_points_M2.5.csv", parse_dates=["time"])
pts = pts[pts.main_af]
pts["year"] = pts.time.dt.year


def summ(X):
    h1 = ripser(X, maxdim=1)["dgms"][1]
    p = h1[:, 1] - h1[:, 0]
    return {"n_H1_gt25": int((p > P_THR).sum()), "total_pers_H1": float(p.sum()), "max_pers_H1": float(p.max())}


def smoothed(X, rng):
    out = np.empty((0, 2))
    while len(out) < len(X):
        P = X[rng.integers(0, len(X), 2 * len(X))] + rng.normal(0, SIGMA, (2 * len(X), 2))
        out = np.vstack([out, P[contains_xy(nm.DOMAIN, P[:, 0], P[:, 1])]])
    return out[:len(X)]


rows, nullrows = [], []
for y, g in pts.groupby("year"):
    t0 = time.time()
    X = g[["x_km", "y_km"]].values
    rng = np.random.default_rng(int(y))
    real = summ(X)
    lab = DBSCAN(eps=40, min_samples=5).fit(X).labels_
    nulls = {"uniform": [summ(nm.uniform_in_domain(len(X), rng)) for _ in range(REPS)],
             "smoothed": [summ(smoothed(X, rng)) for _ in range(REPS)]}
    for nn, L in nulls.items():
        for i, d in enumerate(L):
            nullrows.append({"year": y, "null": nn, "rep": i, **d})
    r = {"year": y, "n": len(X), "dbscan_clusters": int(lab.max() + 1), "dbscan_noise": round(float((lab < 0).mean()), 2)}
    for k, v in real.items():
        r[f"real_{k}"] = round(v, 1)
        for nn, L in nulls.items():
            vals = np.array([d[k] for d in L])
            r[f"{nn}_{k}_mean"] = round(float(vals.mean()), 1)
            r[f"{nn}_{k}_share_ge_real"] = round(float((vals >= v).mean()), 2)
    r["seconds"] = round(time.time() - t0, 1)
    rows.append(r)
    print(y, r["n"], r["seconds"], "s", flush=True)
t = pd.DataFrame(rows)
t.to_csv("tables/simple_design_check.csv", index=False)
pd.DataFrame(nullrows).to_csv("tables/simple_design_null_values.csv", index=False)
pd.set_option("display.width", 250)
for k in ["n_H1_gt25", "total_pers_H1", "max_pers_H1"]:
    print(t[["year", "n", f"real_{k}", f"uniform_{k}_mean", f"uniform_{k}_share_ge_real", f"smoothed_{k}_mean", f"smoothed_{k}_share_ge_real"]].to_string(index=False))
print(t[["year", "dbscan_clusters", "dbscan_noise"]].to_string(index=False))
