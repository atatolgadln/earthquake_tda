"""One-page pilot summary figure."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#b9b8b2", "#1f1f1e", "#6b6b66"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c9c8c2", "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))

# (a) recurrent features per window, real vs null
t = pd.read_csv("tables/stage7_real_vs_null.csv")
t["design"] = t.design.str.strip()
lab, real, null = [], [], []
for d in ["N250", "90%"]:
    for cat in ["declustered", "raw"]:
        for f in ["rips", "dtm"]:
            r = t[(t.design == f"real {d}") & (t.catalogue == cat) & (t.filtration == f)].recurrent_per_window.values
            n = t[(t.design == f"null {d}") & (t.catalogue == cat) & (t.filtration == f)].recurrent_per_window.values
            lab.append(f"{'250' if d == 'N250' else '90%'} · {'decl.' if cat == 'declustered' else 'raw'} · {'Rips' if f == 'rips' else 'DTM'}")
            real.append(r[0] if len(r) else 0); null.append(n[0] if len(n) else 0)
y = np.arange(len(lab))
a = ax[0]
a.barh(y + 0.2, real, height=0.38, color=BLUE, label="AFAD catalogue")
a.barh(y - 0.2, null, height=0.38, color=GREY, label="uniform null")
a.set_yticks(y); a.set_yticklabels(lab, fontsize=8); a.invert_yaxis()
a.set_xlabel("recurrent H₁ features per window")
a.set_title("(a) Recurrence is close to the null except 90% Rips;\nraw-null bars are underestimates (lowered cap)", loc="left", fontsize=9.5)
a.legend(frameon=False, loc="upper right")

# (b) noise share: feature vertices vs empty-disc baseline vs window
r = pd.read_csv("tables/noise_null_check.csv")
s = r.groupby(["catalogue", "filtration"])[["feature_vertex_noise", "baseline_vertex_noise", "window_noise"]].mean()
labels = [f"{'decl.' if c == 'declustered' else 'raw'} · {'Rips' if f == 'rips' else 'DTM'}" for c, f in s.index]
x = np.arange(len(s))
b = ax[1]
b.bar(x - 0.27, s.window_noise, 0.26, color=GREY, label="all events in window")
b.bar(x, s.baseline_vertex_noise, 0.26, color=ORANGE, label="rim of any empty disc of same size")
b.bar(x + 0.27, s.feature_vertex_noise, 0.26, color=BLUE, label="H₁ death-triangle vertices")
b.set_xticks(x); b.set_xticklabels(labels); b.set_ylim(0, 1); b.set_ylabel("share labelled DBSCAN noise")
b.set_title("(b) H₁ vertices are noise no more often than\nthe rim of any empty region of the same size", loc="left", fontsize=9.5)
b.legend(frameon=False, loc="upper left", fontsize=8)

# (c) H2: raw-vs-declustered bottleneck, major vs ordinary, with noise floor
h = pd.read_csv("tables/stage9_h2_bottleneck.csv")
nf = pd.read_csv("tables/stage9_h2_noise_floor.csv").groupby("filtration").within_catalogue_bottleneck.median()
c = ax[2]
for i, f in enumerate(["rips", "dtm"]):
    for j, (maj, col) in enumerate([(False, GREY), (True, ORANGE)]):
        v = h[(h.filtration == f) & (h.major == maj)].bottleneck_median.values
        xs = np.full(len(v), i * 1.0 + (j - 0.5) * 0.35) + np.random.default_rng(1).uniform(-0.06, 0.06, len(v))
        c.scatter(xs, v, s=22, color=col, label=("major main shock (M ≥ 6)" if maj else "ordinary window") if i == 0 else None, zorder=3)
        c.plot([xs.mean() - 0.12, xs.mean() + 0.12], [np.median(v)] * 2, color=INK, lw=2)
    c.plot([i - 0.4, i + 0.4], [nf[f]] * 2, color=MUTED, ls="--", lw=1)
c.text(1.42, nf["dtm"], "same-catalogue\nnoise floor", fontsize=7.5, color=MUTED, va="center")
c.set_xticks([0, 1]); c.set_xticklabels(["Rips", "DTM-Rips"]); c.set_xlim(-0.6, 1.9)
c.set_ylabel("bottleneck distance, raw vs declustered H₁ (km, N = 250)")
c.set_title("(c) Major windows differ by ~13%, within the\nsubsampling noise (one-sided p ≈ 0.06–0.54)", loc="left", fontsize=9.5)
c.legend(frameon=False, loc="upper left", fontsize=8)
for a_ in ax:
    for s_ in ["top", "right"]:
        a_.spines[s_].set_visible(False)
fig.suptitle("Pilot (AFAD 2015–2025, M ≥ 2.5): the topological signal is weak once compared with appropriate baselines",
             x=0.01, ha="left", fontsize=11.5)
fig.tight_layout(); fig.savefig("figures/pilot_summary.png", dpi=160)
print("ok")
