"""Exploratory check (post hoc): are H1 death-triangle vertices DBSCAN noise more often than vertices of ANY
triangle that bounds an empty disc of the same size? Baseline: Delaunay triangles of the window's full cloud
whose circumradius lies within [0.8, 1.25] x the feature's empty-disc radius (death / sqrt(3) for an
equilateral death triangle). Uses the 90% design's recurrent features, all fixed epsilons."""
import numpy as np, pandas as pd
from scipy.spatial import Delaunay
from sklearn.cluster import DBSCAN

EPS = {"raw": [10, 15, 20, 25], "declustered": [30, 40, 50]}
cls = pd.read_csv("data_processed/stage7b_h1_classes_frac90.csv")
F = pd.read_csv("tables/stage7_features_frac90.csv"); F = F[F.recurrent]
pts = pd.read_csv("data_processed/analysis_points_M2.5.csv")


def circumradius(P):
    a = np.linalg.norm(P[:, 1] - P[:, 2], axis=1); b = np.linalg.norm(P[:, 0] - P[:, 2], axis=1)
    c = np.linalg.norm(P[:, 0] - P[:, 1], axis=1)
    s = (a + b + c) / 2
    area = np.sqrt(np.clip(s * (s - a) * (s - b) * (s - c), 1e-12, None))
    return a * b * c / (4 * area)


rows = []
for (w, cat), ff in F.groupby(["window", "catalogue"]):
    g = pts[pts.window == w]
    if cat == "declustered":
        g = g[g.main_af]
    X = g[["x_km", "y_km"]].values
    ids = g.event_id.values
    tri = Delaunay(X).simplices
    cr = circumradius(X[tri])
    for eps in EPS[cat]:
        lab = DBSCAN(eps=eps, min_samples=5).fit(X).labels_
        L = dict(zip(ids, lab))
        for f in ff.itertuples():
            r0 = f.ref_death / np.sqrt(3)
            base = tri[(cr >= 0.8 * r0) & (cr <= 1.25 * r0)]
            if len(base) == 0:
                continue
            base_noise = float(np.mean(lab[base.ravel()] < 0))
            fv = [L[int(e)] for ev in cls.loc[[int(i) for i in f.class_rows.split(";")]].death_event_ids.dropna()
                  for e in ev.split(";")]
            rows.append({"window": w, "catalogue": cat, "filtration": f.filtration, "eps": eps, "feature": f.feature,
                         "feature_vertex_noise": float(np.mean(np.array(fv) < 0)), "baseline_vertex_noise": base_noise,
                         "window_noise": float(np.mean(lab < 0)), "n_baseline_triangles": int(len(base))})
r = pd.DataFrame(rows)
r.to_csv("tables/noise_null_check.csv", index=False)
s = r.groupby(["catalogue", "filtration"]).agg(n_feature_eps=("feature", "size"),
                                               feature=("feature_vertex_noise", "mean"),
                                               empty_disc_baseline=("baseline_vertex_noise", "mean"),
                                               window=("window_noise", "mean")).round(2)
r["diff"] = r.feature_vertex_noise - r.baseline_vertex_noise
s["share_feature_above_baseline"] = r.groupby(["catalogue", "filtration"]).apply(lambda x: (x["diff"] > 0).mean()).round(2)
s["median_diff"] = r.groupby(["catalogue", "filtration"])["diff"].median().round(2)
print(s.to_string())
