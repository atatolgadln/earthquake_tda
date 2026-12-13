"""Method check for WP5 (2026-10-23, not a result for the proposal): for each year's most persistent H1 feature,
is its disc (death-triangle centroid, radius death/sqrt3) inside the study domain D, and how does the mid-rank
percentile of its GEM fault length change when the 1000 random discs may be anywhere in D (traces clipped to D)
versus only fully inside D? Writes tables/fault_disc_check.csv. Usage: python3 src/fault_disc_check.py"""
import sys, warnings, numpy as np, pandas as pd, geopandas as gpd, gudhi
warnings.filterwarnings("ignore")
from ripser import ripser
from shapely import contains_xy
from shapely.geometry import Point
sys.argv = [sys.argv[0], "N250"]; sys.path.insert(0, "src")
import null_model as nm
D = nm.DOMAIN
g = gpd.read_file("data_external/gem_gaf/geopackage/gem_active_faults_harmonized.gpkg").set_crs(4326, allow_override=True).to_crs(nm.LCC)
F = g[g.intersects(D)].geometry.intersection(D)          # traces clipped to D
Fu = F.union_all() if hasattr(F, "union_all") else F.unary_union
print("D area km2", round(D.area), " inradius-ish: max buffer(-r) nonempty")
for r in [25, 50, 75, 100, 125, 150, 175, 200]:
    E = D.buffer(-r); print(f"rho={r}: admissible centre area {E.area/D.area:.1%}")
def L(c, r): return Fu.intersection(Point(c).buffer(r, 256)).length
def rand_centres(region, n, rng):
    minx, miny, maxx, maxy = region.bounds; out = np.empty((0, 2))
    while len(out) < n:
        P = np.c_[rng.uniform(minx, maxx, 4*n), rng.uniform(miny, maxy, 4*n)]
        out = np.vstack([out, P[contains_xy(region, P[:, 0], P[:, 1])]])
    return out[:n]
def midrank(x, v): return ((v < x).sum() + 0.5 * (v == x).sum()) / len(v)
pts = pd.read_csv("data_processed/analysis_points_M2.5.csv", parse_dates=["time"]); pts = pts[pts.main_af]
rows = []
for y in range(2015, 2026):
    X = pts[pts.time.dt.year == y][["x_km", "y_km"]].values
    h = ripser(X, maxdim=1)["dgms"][1]; p = h[:, 1] - h[:, 0]; b, d = h[np.argmax(p)]
    st = gudhi.RipsComplex(points=X, max_edge_length=1.05*d).create_simplex_tree(max_dimension=1); st.expansion(2); st.compute_persistence()
    pr = [(st.filtration(sd)-st.filtration(sb), sd) for sb, sd in st.persistence_pairs() if len(sb) == 2 and sd]
    c = X[max(pr, key=lambda q: q[0])[1]].mean(0); r = d/np.sqrt(3)
    disc = Point(c).buffer(r, 256); inside = D.contains(disc); frac_in = disc.intersection(D).area/disc.area
    Lc = L(c, r); rng = np.random.default_rng(y)
    # (a) centres anywhere in D, traces clipped to D
    Ca = rand_centres(D, 1000, rng); La = np.array([L(q, r) for q in Ca])
    # (b) only discs fully inside D
    E = D.buffer(-r)
    if E.area > 0:
        Cb = rand_centres(E, 1000, rng); Lb = np.array([L(q, r) for q in Cb]); pb = midrank(Lc, Lb); zb = (Lb == 0).mean(); ea = E.area/D.area
    else: pb = zb = ea = np.nan
    rows.append(dict(year=y, pers=round(d-b,1), radius=round(r,1), disc_inside_D=inside, disc_share_in_D=round(frac_in,2), L_hole=round(Lc,1),
                     p_anywhere=round(midrank(Lc, La),3), zero_anywhere=round((La==0).mean(),3), p_inside=round(pb,3), zero_inside=round(zb,3), admissible_area=round(ea,3)))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("tables/fault_disc_check.csv", index=False)
