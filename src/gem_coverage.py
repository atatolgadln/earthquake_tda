"""GEM Global Active Faults in the study domain, and distance of the 2015-2025 declustered M >= 2.5 events to the
nearest trace (decisions log, 2026-10-22). Data: harmonized GeoPackage of
https://github.com/GEMScienceTools/gem-global-active-faults (CC BY-SA 4.0; Styron and Pagani 2020), cloned to
data_external/gem_gaf. Uniform comparison: one set of uniform points in the domain, same number, seed 0.
Writes tables/gem_coverage.json and figures/gem_faults_coverage.png.
Usage: python3 src/gem_coverage.py"""
import sys, json, warnings
import numpy as np, pandas as pd, geopandas as gpd
from shapely import STRtree, points
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
sys.argv = [sys.argv[0], "N250"]
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import null_model as nm

GPKG = "data_external/gem_gaf/geopackage/gem_active_faults_harmonized.gpkg"
g = gpd.read_file(GPKG).set_crs(4326, allow_override=True).to_crs(nm.LCC)
gd = g[g.intersects(nm.DOMAIN)].copy()
lines = gd.geometry.values
tree = STRtree(lines)


def dist_to_fault(X):
    P = points(X)
    idx = tree.nearest(P)
    return np.array([P[i].distance(lines[j]) for i, j in enumerate(idx)])


pts = pd.read_csv("data_processed/analysis_points_M2.5.csv")
pts = pts[pts.main_af]
X = pts[["x_km", "y_km"]].values
d = dist_to_fault(X)
U = nm.uniform_in_domain(len(X), np.random.default_rng(0))
du = dist_to_fault(U)

out = {"traces_in_domain": int(len(gd)),
       "catalogues": gd.catalog_name.value_counts().to_dict(),
       "traces_with_Turkey_ids_ME_TR": int(gd.catalog_id.str.startswith("ME_TR").sum()),
       "length_in_domain_km": round(float(gd.geometry.intersection(nm.DOMAIN).length.sum()), 0),
       "events": int(len(X)),
       "events_share_within_10km": round(float((d <= 10).mean()), 3),
       "uniform_share_within_10km": round(float((du <= 10).mean()), 3),
       "events_median_distance_km": round(float(np.median(d)), 1),
       "uniform_median_distance_km": round(float(np.median(du)), 1),
       "events_farther_than_50km": int((d > 50).sum()),
       "events_share_farther_than_50km": round(float((d > 50).mean()), 3)}
json.dump(out, open("tables/gem_coverage.json", "w"), indent=1)
print(json.dumps(out, indent=1))

fig, ax = plt.subplots(figsize=(18, 9.6))
gpd.GeoSeries([nm.DOMAIN.boundary]).plot(ax=ax, color="#999999", lw=1)
ax.scatter(X[:, 0], X[:, 1], s=1.5, c="#c8c8c8", label="AFAD declustered M ≥ 2.5, 2015–2025")
gd.plot(ax=ax, color="#d04050", lw=1.2, label="GEM active faults (EMME)")
far = d > 50
ax.scatter(X[far, 0], X[far, 1], s=6, c="#2a7ae2", label="events > 50 km from any GEM fault")
ax.set_axis_off(); ax.set_aspect("equal")
ax.set_title("GEM active faults in the study domain, with 2015–2025 declustered seismicity", loc="left", fontsize=15)
ax.legend(loc="lower left", frameon=False, fontsize=13, markerscale=4)
fig.savefig("figures/gem_faults_coverage.png", dpi=100, bbox_inches="tight")
