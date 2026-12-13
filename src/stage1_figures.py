"""Stage 1 figures."""
import sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ripser import ripser

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from synthetic import all_clouds, inhomogeneous_hole, HOLE_CENTER, HOLE_RADIUS

H0, H1, PT = "#2a78d6", "#eb6834", "#8a8a85"
INK, MUTED = "#1f1f1e", "#6b6b66"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c9c8c2", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10})


def diagram(ax, dgms, title, lim=None):
    finite = [d[np.isfinite(d[:, 1])] for d in dgms]
    top = lim or max(float(np.max(f)) for f in finite if len(f)) * 1.05
    ax.plot([0, top], [0, top], color="#c9c8c2", lw=1)
    ax.scatter(finite[0][:, 0], finite[0][:, 1], s=10, color=H0, label="H₀", zorder=3)
    if len(dgms) > 1 and len(finite[1]):
        ax.scatter(finite[1][:, 0], finite[1][:, 1], s=14, color=H1, label="H₁", zorder=4,
                   edgecolor="white", linewidth=0.5)
    ax.set_xlim(0, top); ax.set_ylim(0, top); ax.set_aspect("equal")
    ax.set_xlabel("birth (km)"); ax.set_ylabel("death (km)")
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, loc="lower right")


# Figure 1: four synthetic clouds and their Rips diagrams
clouds = all_clouds()
titles = {"A_uniform": "A  uniform", "B_two_clusters": "B  two clusters",
          "C_noisy_circle": "C  noisy circle", "D_inhomogeneous_hole": "D  inhomogeneous, known hole"}
fig, axes = plt.subplots(2, 4, figsize=(13, 6.6))
for j, (name, X) in enumerate(clouds.items()):
    ax = axes[0, j]
    ax.scatter(X[:, 0], X[:, 1], s=3, color=PT)
    if name == "D_inhomogeneous_hole":
        ax.add_patch(plt.Circle(HOLE_CENTER, HOLE_RADIUS, fill=False, ls="--", color=MUTED, lw=1))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal")
    ax.set_title(titles[name], loc="left"); ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)")
    diagram(axes[1, j], ripser(X, maxdim=1)["dgms"], "Vietoris–Rips diagram")
fig.suptitle("Stage 1 — synthetic point clouds and their Rips persistence diagrams", x=0.01, ha="left",
             fontsize=11, color=INK)
fig.tight_layout()
fig.savefig("figures/stage1_fig1_synthetic_diagrams.png", dpi=170)

# Figure 2: outliers inside the hole, Rips vs DTM-Rips
d = np.load("data_processed/stage1_h1.npz")
fig, axes = plt.subplots(2, 3, figsize=(13, 8.4))
for i, (lab, n_out, rowtitle) in enumerate([("clean", 0, "no points in the hole"),
                                            ("outliers_in_hole", 6, "6 outliers inside the hole")]):
    X = inhomogeneous_hole(np.random.default_rng(1), n_outliers=n_out)
    ax = axes[i, 0]
    ax.scatter(X[:, 0], X[:, 1], s=3, color=PT)
    if n_out:
        ax.scatter(X[-n_out:, 0], X[-n_out:, 1], s=22, color=INK, marker="x", label="outliers")
    ax.add_patch(plt.Circle(HOLE_CENTER, HOLE_RADIUS, fill=False, ls="--", color=MUTED, lw=1))
    cr = d[f"{lab}_rips_cent"][0]; cd = d[f"{lab}_dtm_cent"][0]
    ax.scatter(*cr, s=70, marker="o", facecolor="none", edgecolor=H0, lw=2, label="death centroid, Rips")
    ax.scatter(*cd, s=70, marker="s", facecolor="none", edgecolor=H1, lw=2, label="death centroid, DTM-Rips")
    ax.set_xlim(20, 80); ax.set_ylim(20, 80); ax.set_aspect("equal")
    ax.set_title(f"D, {rowtitle}", loc="left"); ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    for j, m in enumerate(["rips", "dtm"]):
        ax = axes[i, j + 1]
        D = d[f"{lab}_{m}_diag"]
        P = D[:, 1] - D[:, 0]; k = int(np.argmax(P))
        ax.plot([0, 45], [0, 45], color="#c9c8c2", lw=1)
        ax.scatter(D[:, 0], D[:, 1], s=10, color=H1, edgecolor="white", linewidth=0.4)
        ax.annotate(f"most persistent: {P[k]:.1f}", (D[k, 0], D[k, 1]), xytext=(8, 6),
                    textcoords="offset points", fontsize=8, color=INK, ha="left")
        ax.set_xlim(0, 45); ax.set_ylim(0, 45); ax.set_aspect("equal")
        ax.set_xlabel("birth (filtration value)"); ax.set_ylabel("death")
        ax.set_title(("Rips" if m == "rips" else "DTM-Rips (k = 10)") + " H₁ diagram", loc="left")
fig.suptitle("Stage 1 — six outliers in the hole cut Rips persistence by 47% and DTM-Rips persistence by 25%",
             x=0.01, ha="left", fontsize=11, color=INK)
fig.tight_layout()
fig.savefig("figures/stage1_fig2_outliers_rips_vs_dtm.png", dpi=170)
print("ok")
