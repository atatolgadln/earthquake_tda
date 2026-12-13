"""Adım 3 · Yıllık DBSCAN (eps = 30, 40, 50 km; min_samples = 5) tablosu ve haritaları.
Çıktılar: tables/adim3_dbscan.csv, figures/adim3_dbscan_<yıl>.png
"""
import sys
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
import hazirlik as hz

pts = pd.read_csv("data_processed/analysis_points_M2.5.csv")
pts = pts[pts.main_af]
EPS = [30, 40, 50]


def outline(ax):
    for g in getattr(hz.DOMAIN, "geoms", [hz.DOMAIN]):
        ax.plot(*g.exterior.xy, color="0.55", lw=0.6)
    for g in getattr(hz.TR, "geoms", [hz.TR]):
        ax.plot(*g.exterior.xy, color="0.3", lw=0.8)


rows = []
for y, g in pts.groupby("year"):
    X = g[["x_km", "y_km"]].values
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, eps in zip(axs, EPS):
        lab = DBSCAN(eps=eps, min_samples=5).fit(X).labels_
        k = lab.max() + 1
        sizes = np.bincount(lab[lab >= 0]) if k else np.array([0])
        rows.append({"yil": y, "n": len(X), "eps_km": eps, "kume_sayisi": int(k),
                     "gurultu_orani": round(float(np.mean(lab < 0)), 3),
                     "en_buyuk_kume": int(sizes.max()), "ortanca_kume": float(np.median(sizes)) if k else 0})
        outline(ax)
        ax.scatter(X[lab < 0, 0], X[lab < 0, 1], s=4, color="0.7", label="gürültü")
        cmap = plt.get_cmap("tab20")
        for j in range(k):
            m = lab == j
            ax.scatter(X[m, 0], X[m, 1], s=6, color=cmap(j % 20))
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{y} · ε = {eps} km · {k} küme · gürültü %{100*np.mean(lab<0):.0f}", fontsize=10)
    fig.tight_layout(); fig.savefig(f"figures/adim3_dbscan_{y}.png", dpi=130); plt.close(fig)

t = pd.DataFrame(rows)
t.to_csv("tables/adim3_dbscan.csv", index=False)
print(t.pivot(index="yil", columns="eps_km", values=["kume_sayisi", "gurultu_orani"]).to_string())
