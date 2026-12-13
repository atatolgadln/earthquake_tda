"""Stage 4 figures for 2015-2025."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1e", "#6b6b66", "#e4e3de"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c9c8c2", "xtick.color": MUTED, "ytick.color": MUTED})
tab = pd.read_csv("tables/stage4_windows_2015_2025.csv")
x = np.arange(len(tab))
labels = [w.replace("-", "\n") for w in tab.window]


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7.5)
    for i in np.where(tab.major_sequence)[0]:
        ax.axvspan(i - 0.45, i + 0.45, color="#f6e3d9", zorder=0)


fig, ax = plt.subplots(2, 1, figsize=(13, 8.4), sharex=True)
a = ax[0]
a.plot(x, tab["raw_M2.5"], "-o", color=ORANGE, lw=2, ms=5, label="raw catalogue")
a.plot(x, tab["decl_M2.5"], "-o", color=BLUE, lw=2, ms=5, label="Gardner–Knopoff declustered (aftershocks)")
a.plot(x, tab["decl_affs_M2.5"], "--o", color=BLUE, lw=1.2, ms=3.5, alpha=0.7, label="declustered (after- and foreshocks)")
a.set_yscale("log"); a.set_ylim(150, 15000)
a.set_yticks([200, 300, 500, 1000, 2000, 5000, 10000]); a.set_yticklabels(["200", "300", "500", "1,000", "2,000", "5,000", "10,000"])
a.set_ylabel("events with M ≥ 2.5 per window (log scale)")
a.set_title("Declustering leaves 300–451 events with M ≥ 2.5 in every window, while raw counts range from 633 to 9,002",
            loc="left", fontsize=10.5, color=INK)
a.legend(frameon=False, loc="upper left", fontsize=8.5)
a.annotate("Kahramanmaraş\n(6 Feb 2023)", (x[tab.window.tolist().index("2023-H1")], 9002), xytext=(-70, -6),
           textcoords="offset points", fontsize=8, color=MUTED, ha="right", va="center")
style(a)
b = ax[1]
b.plot(x, tab["Mc_MAXC+0.2"], "-o", color=BLUE, lw=2, ms=5, label="Mc, MAXC + 0.2 (whole domain)")
b.plot(x, tab["Mc_GFT95"], "-s", color=AQUA, lw=1.5, ms=4, label="Mc, GFT 95% (whole domain)")
b.plot(x, tab["worst_region_GFT95"], ":^", color=ORANGE, lw=1.5, ms=5, label="worst region, GFT 95%")
b.axhline(2.5, color=INK, lw=1.2, ls="--"); b.text(len(x) - 0.5, 2.53, "analysis threshold M = 2.5", ha="right", va="bottom", fontsize=8, color=INK)
b.set_ylim(1.0, 2.8); b.set_ylabel("magnitude of completeness")
b.set_title("Mc stays below the M 2.5 threshold in every window (whole-window values; the first week after 6 Feb 2023 is not)",
            loc="left", fontsize=10.5, color=INK)
b.legend(frameon=False, loc="upper left", fontsize=8.5, ncol=3)
style(b)
fig.text(0.01, 0.005, "Shaded windows contain a main shock with M ≥ 6.0 (provisional threshold for H2). Study domain only; "
         "declustering run on the whole 2012–2025 catalogue including the M ≥ 4 lead-in.", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig("figures/stage4_windows_2015_2025.png", dpi=160)

# maps around 2023
cat = pd.read_csv("data_processed/afad_2012_2025_declustered.csv", parse_dates=["time"], low_memory=False)
d = cat[(~cat.lead_in) & cat.in_domain & (cat.mag >= 2.5)].copy()
d["window"] = d.time.dt.year.astype(str) + np.where(d.time.dt.month <= 6, "-H1", "-H2")
ws = ["2022-H2", "2023-H1", "2023-H2", "2024-H1"]
fig, ax = plt.subplots(2, 4, figsize=(15, 6.2), sharex=True, sharey=True)
for j, w in enumerate(ws):
    g = d[d.window == w]
    for i, (sub, col, lab) in enumerate([(g, ORANGE, "raw"), (g[g.main_af], BLUE, "declustered")]):
        a = ax[i, j]
        a.scatter(sub.x_km, sub.y_km, s=2, color=col)
        a.set_aspect("equal"); a.set_xlim(-850, 850); a.set_ylim(-400, 420)
        a.set_title(f"{w}, {lab}: {len(sub):,}", loc="left", fontsize=9)
        for s in ["top", "right"]:
            a.spines[s].set_visible(False)
fig.suptitle("Declustering removes most of the 2023 sequence, but a residual trace of the rupture zone remains in 2023-H1 and 2023-H2 (M ≥ 2.5, km)",
             x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(); fig.savefig("figures/stage4_maps_2022_2024.png", dpi=150)
print("ok")
