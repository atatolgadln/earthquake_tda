"""Study domain (decision 2026-10-15, option 2) and projected coordinates.
Domain = AFAD 'turkey_land' + 'turkey_inland_water' events, plus 'open_sea' events whose distance to the
Turkey polygon (Natural Earth 1:110m) is <= BUFFER_KM. Events labelled as foreign or unlabelled are excluded.
Projection: Lambert conformal conic (standard parallels 37N, 41N; origin 39N 35E), units km.
Usage: python3 src/domain.py <tag>"""
import json, sys, warnings
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from pyproj import CRS, Transformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
tag = sys.argv[1]
BUFFER_KM = 50.0
LCC = CRS.from_proj4("+proj=lcc +lat_1=37 +lat_2=41 +lat_0=39 +lon_0=35 +x_0=0 +y_0=0 +ellps=WGS84 +units=km +no_defs")

df = pd.read_csv(f"data_processed/afad_{tag}_clean.csv", parse_dates=["time"])
from shapely.geometry import box
world = gpd.clip(gpd.read_file(gpd.datasets.get_path("naturalearth_lowres")), box(18, 30, 52, 48)).to_crs(LCC)  # clip before projecting
turkey = world[world.name == "Turkey"].geometry.union_all() if hasattr(world.geometry, "union_all") \
    else world[world.name == "Turkey"].geometry.unary_union

tr = Transformer.from_crs("EPSG:4326", LCC, always_xy=True)
df["x_km"], df["y_km"] = tr.transform(df.lon.values, df.lat.values)
pts = gpd.GeoSeries([Point(x, y) for x, y in zip(df.x_km, df.y_km)], crs=LCC)
df["dist_to_turkey_km"] = pts.distance(turkey).values          # 0 inside the polygon

df["in_domain"] = df.domain_class.isin(["turkey_land", "turkey_inland_water"]) | (
    (df.domain_class == "open_sea") & (df.dist_to_turkey_km <= BUFFER_KM)) | (
    (df.domain_class == "unlabelled") & (df.dist_to_turkey_km == 0))   # no AFAD label: keep only if inside the Turkey polygon
df.to_csv(f"data_processed/afad_{tag}_domain.csv", index=False)

summ = {"buffer_km": BUFFER_KM, "projection": LCC.to_proj4(), "coastline": "Natural Earth 1:110m (geopandas 0.14 naturalearth_lowres)"}
summ["by_class"] = {k: {"n": int(len(g)), "n_in_domain": int(g.in_domain.sum()),
                        "n_in_domain_M>=2.5": int((g.in_domain & (g.mag >= 2.5)).sum())}
                    for k, g in df.groupby("domain_class")}
summ["total_in_domain"] = int(df.in_domain.sum())
summ["total_in_domain_M>=2.5"] = int((df.in_domain & (df.mag >= 2.5)).sum())
summ["total_in_domain_M>=3.0"] = int((df.in_domain & (df.mag >= 3.0)).sum())
lab_land = df.domain_class == "turkey_land"
summ["label_vs_polygon_check"] = {
    "land_labelled_events_outside_polygon": int((lab_land & (df.dist_to_turkey_km > 0)).sum()),
    "their_median_distance_km": float(df.loc[lab_land & (df.dist_to_turkey_km > 0), "dist_to_turkey_km"].median()),
    "their_max_distance_km": float(df.loc[lab_land, "dist_to_turkey_km"].max()),
}
_dd = df[df.in_domain]
for (yr, h), g in _dd.groupby([_dd.time.dt.year, _dd.time.dt.month <= 6]):
    summ[f"window_{yr}-{'H1' if h else 'H2'}_M>=2.5"] = int((g.mag >= 2.5).sum())

# projection distortion vs haversine on random pairs of in-domain events
d = df[df.in_domain].reset_index(drop=True)
rng = np.random.default_rng(0)
i, j = rng.integers(0, len(d), 50000), rng.integers(0, len(d), 50000)
keep = i != j
i, j = i[keep], j[keep]
lat1, lon1, lat2, lon2 = map(np.radians, [d.lat.values[i], d.lon.values[i], d.lat.values[j], d.lon.values[j]])
hav = 2 * 6371.0088 * np.arcsin(np.sqrt(np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2))
euc = np.hypot(d.x_km.values[i] - d.x_km.values[j], d.y_km.values[i] - d.y_km.values[j])
m = hav > 1.0
rel = np.abs(euc[m] - hav[m]) / hav[m]
summ["projection_distortion_vs_haversine"] = {
    "n_pairs": int(m.sum()), "median_rel": float(np.median(rel)), "mean_rel": float(np.mean(rel)),
    "p99_rel": float(np.quantile(rel, 0.99)), "max_rel": float(np.max(rel)),
    "note": "haversine uses a spherical Earth (R = 6371.0088 km); the projection uses the WGS84 ellipsoid, so part of the difference is sphere-vs-ellipsoid, not projection error"}
json.dump(summ, open(f"tables/afad_{tag}_domain.json", "w"), indent=1)
print(json.dumps(summ, indent=1))

# map
fig, ax = plt.subplots(figsize=(11, 5.6))
world.plot(ax=ax, color="#f1f0ec", edgecolor="#c9c8c2", lw=0.6)
gpd.GeoSeries([turkey.buffer(BUFFER_KM)], crs=LCC).boundary.plot(ax=ax, color="#6b6b66", lw=0.8, ls="--")
gpd.GeoSeries([turkey], crs=LCC).boundary.plot(ax=ax, color="#4a4a46", lw=0.9)
out = df[~df.in_domain]
ax.scatter(out.x_km, out.y_km, s=2, color="#eb6834", label=f"excluded ({len(out):,})")
inn = df[df.in_domain]
ax.scatter(inn.x_km, inn.y_km, s=1, color="#8a8a85", label=f"in domain ({len(inn):,})")
big = inn[inn.mag >= 2.5]
ax.scatter(big.x_km, big.y_km, s=4, color="#2a78d6", label=f"in domain, M ≥ 2.5 ({len(big):,})")
ax.set_xlim(df.x_km.min() - 30, df.x_km.max() + 30); ax.set_ylim(df.y_km.min() - 30, df.y_km.max() + 30)
ax.set_aspect("equal"); ax.set_xlabel("x (km, Lambert conformal conic)"); ax.set_ylabel("y (km)")
ax.set_title(f"Study domain: Türkiye land and inland waters + sea within {BUFFER_KM:.0f} km of the coast (dashed); {tag}",
             loc="left", fontsize=10)
ax.legend(frameon=False, loc="lower right", fontsize=8, markerscale=4)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(f"figures/afad_{tag}_domain.png", dpi=160)
