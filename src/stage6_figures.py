"""Stage 6 figures: median-over-windows heatmaps (eps x min_samples) and example cluster maps."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.cluster import DBSCAN

INK, MUTED = "#1f1f1e", "#6b6b66"
BLUES = LinearSegmentedColormap.from_list("b", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": "#c9c8c2", "xtick.color": MUTED, "ytick.color": MUTED})
s = pd.read_csv("tables/stage6_dbscan_median_over_windows.csv")
EPS = sorted(s.eps_km.unique()); MS = sorted(s.min_samples.unique())
panels = [("clusters", "clusters with ≥ 10 events", 0, 16, "{:.0f}"),
          ("noise", "noise share", 0, 1, "{:.2f}"),
          ("ARI_eps", "stability: ARI with neighbouring ε", 0, 1, "{:.2f}")]
fig, ax = plt.subplots(2, 3, figsize=(15, 7.6))
for i, cat in enumerate(["raw", "declustered"]):
    for j, (col, title, vmin, vmax, fmt) in enumerate(panels):
        a = ax[i, j]
        M = s[s.catalogue == cat].pivot(index="min_samples", columns="eps_km", values=col).loc[MS, EPS].values
        im = a.imshow(M, cmap=BLUES, vmin=vmin, vmax=vmax, aspect="auto", origin="lower")
        for (r, c), v in np.ndenumerate(M):
            a.text(c, r, fmt.format(v), ha="center", va="center", fontsize=7,
                   color="white" if (v - vmin) / (vmax - vmin) > 0.55 else INK)
        a.set_xticks(range(len(EPS))); a.set_xticklabels([f"{e:g}" for e in EPS])
        a.set_yticks(range(len(MS))); a.set_yticklabels(MS)
        a.set_xlabel("ε (km)"); a.set_ylabel("min_samples")
        a.set_title(f"{'Raw' if cat == 'raw' else 'Declustered'}: {title}", loc="left", fontsize=9.5)
        if col == "ARI_eps":
            box = (EPS.index(10) - 0.5, MS.index(3) - 0.5, 4, 3) if cat == "raw" else (EPS.index(30) - 0.5, MS.index(5) - 0.5, 3, 1)
            a.add_patch(plt.Rectangle(box[:2], box[2], box[3], fill=False, ec="#eb6834", lw=2))
fig.suptitle("DBSCAN is stable on the raw catalogue (ARI ≈ 0.85–0.95 for ε 10–25 km) but fragile on the declustered one (ARI ≈ 0.5)",
             x=0.01, ha="left", fontsize=11)
fig.text(0.01, 0.005, "Each cell: median over the 22 six-month windows, M ≥ 2.5. Orange boxes: proposed settings for the H1 test. "
         "ARI = 1 in all-noise cells is trivial agreement, not stability.", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig("figures/stage6_dbscan_heatmaps.png", dpi=160)

pts = pd.read_csv("data_processed/analysis_points_M2.5.csv")
w = "2022-H2"
g = pts[pts.window == w]
cases = [("raw", g, 15), ("raw", g, 25), ("declustered", g[g.main_af], 30), ("declustered", g[g.main_af], 50)]
pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7a5cd6", "#c4452f"]
fig, ax = plt.subplots(2, 2, figsize=(14, 7.2), sharex=True, sharey=True)
for a, (cat, h, eps) in zip(ax.ravel(), cases):
    lab = DBSCAN(eps=eps, min_samples=5).fit(h[["x_km", "y_km"]].values).labels_
    noise = lab == -1
    a.scatter(h.x_km[noise], h.y_km[noise], s=4, color="#c9c8c2")
    sizes = pd.Series(lab[~noise]).value_counts()
    for k, c in enumerate(sizes.index[:8]):
        m = lab == c
        a.scatter(h.x_km[m], h.y_km[m], s=6, color=pal[k])
    other = ~noise & ~np.isin(lab, sizes.index[:8])
    a.scatter(h.x_km[other], h.y_km[other], s=6, color="#4a4a46")
    a.set_aspect("equal")
    a.set_title(f"{w}, {cat} ({len(h)} events), ε = {eps} km, min_samples = 5: {lab.max() + 1} clusters, "
                f"{noise.mean():.0%} noise", loc="left", fontsize=9)
    for sp in ["top", "right"]:
        a.spines[sp].set_visible(False)
fig.suptitle("Example window: the eight largest clusters are coloured, smaller clusters dark grey, noise light grey (km)",
             x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig("figures/stage6_dbscan_example_2022H2.png", dpi=150)
print("ok")
