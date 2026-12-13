"""How much of the declustered 2024 catalogue lies inside the GK windows of the 6 Feb 2023 mainshocks?
Epicentres are APPROXIMATE (recalled AFAD values, to be replaced by catalogue values from a lead-in download):
Pazarcık 37.288N 37.043E, Mw 7.7 ; Elbistan 38.089N 37.239E, Mw 7.6."""
import json, sys
import numpy as np, pandas as pd
from pyproj import CRS, Transformer
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from decluster_gk import gk_window
LCC = CRS.from_proj4("+proj=lcc +lat_1=37 +lat_2=41 +lat_0=39 +lon_0=35 +x_0=0 +y_0=0 +ellps=WGS84 +units=km +no_defs")
tr = Transformer.from_crs("EPSG:4326", LCC, always_xy=True)
MS = {"Pazarcık (approx.)": (37.288, 37.043, 7.7), "Elbistan (approx.)": (38.089, 37.239, 7.6)}
df = pd.read_csv("data_processed/afad_full2024_declustered.csv", parse_dates=["time"])
d = df[df.in_domain & (df.mag >= 2.5) & df.main_aftershocks_only].copy()
inside = np.zeros(len(d), bool)
for name, (la, lo, m) in MS.items():
    x, y = tr.transform(lo, la); L, T = gk_window(m)
    inside |= np.hypot(d.x_km - x, d.y_km - y).values <= L
res = {"declustered_M>=2.5_2024": int(len(d)), "inside_2023_mainshock_windows": int(inside.sum()),
       "share": round(float(inside.mean()), 3)}
for w, g in d.groupby(np.where(d.time.dt.month <= 6, "H1", "H2")):
    res[f"share_{w}"] = round(float(inside[d.time.dt.month.values <= 6].mean() if w == "H1" else inside[d.time.dt.month.values > 6].mean()), 3)
json.dump(res, open("tables/stage4_leadin_check.json", "w"), indent=1, ensure_ascii=False); print(res)

raw = df[df.in_domain & (df.mag >= 2.5)]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), sharex=True, sharey=True)
for a, data, title in [(ax[0], raw, f"Raw, M ≥ 2.5 ({len(raw):,} events)"),
                       (ax[1], d, f"Gardner–Knopoff declustered, M ≥ 2.5 ({len(d):,} events)")]:
    a.scatter(data.x_km, data.y_km, s=3, color="#2a78d6")
    for name, (la, lo, m) in MS.items():
        x, y = tr.transform(lo, la); L, _ = gk_window(m)
        a.add_patch(plt.Circle((x, y), L, fill=False, color="#eb6834", lw=1.2, ls="--"))
    a.set_aspect("equal"); a.set_title(title, loc="left", fontsize=10); a.set_xlabel("x (km)")
    for s in ["top", "right"]: a.spines[s].set_visible(False)
ax[0].set_ylabel("y (km)")
fig.text(0.01, 0.01, "Dashed circles: GK windows (89 / 84 km) of the 6 Feb 2023 mainshocks at approximate epicentres. "
           "Their aftershocks are not removed because the 2023 mainshocks are not in the 2024 file.",
           ha="left", va="bottom", fontsize=8.5, color="#6b6b66")
fig.suptitle("2024: declustering removes about 60% of M ≥ 2.5 events, yet the 2023 rupture zone remains clearly visible",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig("figures/stage4_decluster_2024.png", dpi=160)
