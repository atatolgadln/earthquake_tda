"""Stage 6: DBSCAN parameter scan on the analysis point clouds (projected km, Euclidean).
For every window x catalogue (raw / declustered) x eps x min_samples: number of clusters, noise share,
largest-cluster share; ARI between neighbouring eps values (same min_samples) and neighbouring
min_samples values (same eps), with DBSCAN noise treated as singletons. Also k-distance summaries."""
import json
import numpy as np, pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score
from scipy.spatial import cKDTree

EPS = [5, 7.5, 10, 15, 20, 25, 30, 40, 50, 60, 80]
MS = [1, 2, 3, 5, 8, 10, 15, 20]
pts = pd.read_csv("data_processed/analysis_points_M2.5.csv")


def labels_singleton_noise(lab):
    lab = lab.copy()
    noise = lab == -1
    lab[noise] = lab.max() + 1 + np.arange(noise.sum())
    return lab


rows, kd = [], []
for (w, cat), g in [((w, c), g if c == "raw" else g[g.main_af]) for w, g in pts.groupby("window") for c in ["raw", "declustered"]]:
    X = g[["x_km", "y_km"]].values
    labs = {}
    for ms in MS:
        for eps in EPS:
            lab = DBSCAN(eps=eps, min_samples=ms).fit(X).labels_
            labs[(eps, ms)] = lab
            k = lab[lab >= 0]
            sizes = np.bincount(k) if len(k) else np.array([0])
            rows.append({"window": w, "catalogue": cat, "n_points": len(X), "eps_km": eps, "min_samples": ms,
                         "n_clusters": int(lab.max() + 1), "n_clusters_size>=10": int((sizes >= 10).sum()),
                         "noise_share": round(float(np.mean(lab == -1)), 4),
                         "largest_cluster_share": round(float(sizes.max() / len(X)), 4)})
    for r in rows[-len(EPS) * len(MS):]:
        e, m = r["eps_km"], r["min_samples"]
        a = labels_singleton_noise(labs[(e, m)])
        i, j = EPS.index(e), MS.index(m)
        nb = []
        if i + 1 < len(EPS): nb.append(adjusted_rand_score(a, labels_singleton_noise(labs[(EPS[i + 1], m)])))
        if i > 0: nb.append(adjusted_rand_score(a, labels_singleton_noise(labs[(EPS[i - 1], m)])))
        r["ARI_eps_neighbours_min"] = round(float(min(nb)), 4)
        nb = []
        if j + 1 < len(MS): nb.append(adjusted_rand_score(a, labels_singleton_noise(labs[(e, MS[j + 1])])))
        if j > 0: nb.append(adjusted_rand_score(a, labels_singleton_noise(labs[(e, MS[j - 1])])))
        r["ARI_ms_neighbours_min"] = round(float(min(nb)), 4)
    tree = cKDTree(X)
    for ms in [3, 5, 10]:
        dk = np.sort(tree.query(X, k=ms)[0][:, -1])   # distance to the (ms-1)-th neighbour = DBSCAN core radius
        # knee: point of the sorted curve farthest from the chord between its ends
        xs = np.linspace(0, 1, len(dk)); ys = (dk - dk.min()) / (dk.max() - dk.min())
        knee = float(dk[np.argmax(np.abs(ys - xs))])
        kd.append({"window": w, "catalogue": cat, "min_samples": ms, "median_km": round(float(np.median(dk)), 2),
                   "p90_km": round(float(np.quantile(dk, 0.9)), 2), "knee_km": round(knee, 2)})
res = pd.DataFrame(rows); res.to_csv("tables/stage6_dbscan_scan.csv", index=False)
kdf = pd.DataFrame(kd); kdf.to_csv("tables/stage6_kdistance.csv", index=False)
print(kdf.groupby(["catalogue", "min_samples"])[["median_km", "p90_km", "knee_km"]].median().to_string())
summ = res.groupby(["catalogue", "min_samples", "eps_km"]).agg(
    clusters=("n_clusters_size>=10", "median"), noise=("noise_share", "median"), largest=("largest_cluster_share", "median"),
    ARI_eps=("ARI_eps_neighbours_min", "median"), ARI_ms=("ARI_ms_neighbours_min", "median")).round(3)
summ.to_csv("tables/stage6_dbscan_median_over_windows.csv")
pd.set_option("display.width", 200)
print(summ.loc["declustered"].to_string())
