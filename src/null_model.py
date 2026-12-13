"""Null model (logged 2026-10-16): homogeneous Poisson-like (uniform) points in the study domain.
Domain polygon = Turkey (Natural Earth 1:110m) ∪ (50 km buffer of Turkey minus other countries' land),
in the project's Lambert conformal conic projection (km). For every window x catalogue, M realisations
with exactly the window's number of points are pushed through BOTH subsampling designs and the same
recurrence rule. Limitation: uniform intensity ignores the real heterogeneity of seismicity."""
import sys, zlib, warnings
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import box
from shapely import contains_xy
from multiprocessing import Pool
from pyproj import CRS
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from h1_localise import h1_pairs
from net_ph import h1_pairs_net
warnings.filterwarnings("ignore")

LCC = CRS.from_proj4("+proj=lcc +lat_1=37 +lat_2=41 +lat_0=39 +lon_0=35 +x_0=0 +y_0=0 +ellps=WGS84 +units=km +no_defs")
world = gpd.clip(gpd.read_file(gpd.datasets.get_path("naturalearth_lowres")), box(18, 30, 52, 48)).to_crs(LCC)
TR = world[world.name == "Turkey"].geometry.unary_union
OTHERS = world[world.name != "Turkey"].geometry.unary_union
DOMAIN = TR.union(TR.buffer(50.0).difference(OTHERS))
M, R, TOP_K = 3, 20, 15
CAPS = {"rips": 400.0, "dtm": 500.0}
settings = pd.read_csv("tables/stage7b_settings_per_window.csv") if len(sys.argv) > 1 and sys.argv[1] == "frac90" else None
counts = pd.read_csv("tables/analysis_points_per_window.csv").set_index("window")


def uniform_in_domain(n, rng):
    minx, miny, maxx, maxy = DOMAIN.bounds
    out = np.empty((0, 2))
    while len(out) < n:
        P = np.c_[rng.uniform(minx, maxx, 4 * n), rng.uniform(miny, maxy, 4 * n)]
        out = np.vstack([out, P[contains_xy(DOMAIN, P[:, 0], P[:, 1])]])
    return out[:n]


def job(args):
    design, w, cat, m = args
    n_full = int(counts.loc[w, "raw" if cat == "raw" else "declustered"])
    rng = np.random.default_rng(zlib.crc32(f"null|{design}|{w}|{cat}|{m}".encode()))
    X = uniform_in_domain(n_full, rng)
    rows = []
    for r in range(R):
        if design == "N250":
            idx = rng.choice(n_full, 250, replace=False)
            runs = {meth: h1_pairs(X[idx], meth, k=4, cap=CAPS[meth]) for meth in ["rips", "dtm"]}
        else:
            n = int(round(0.9 * n_full)); k = max(4, int(round(0.016 * n)))
            idx = rng.choice(n_full, n, replace=False)
            # Uniform points: large holes do not occur, so raw-size realisations use a lower cap to stay computable.
            # Classes that would die above the cap appear as infinite and are counted (column n_infinite).
            cap_r = CAPS["rips"] if cat == "declustered" else (150.0 if n <= 2000 else 75.0)
            runs = {meth: h1_pairs_net(X[idx], meth, k=k, cap=cap_r if meth == "rips" else cap_r * 1.25, delta=4.0, seed=r)[0]
                    for meth in ["rips", "dtm"]}
        for meth, p in runs.items():
            n_inf = sum(1 for q in p if not np.isfinite(q["death"]))
            for rank, q in enumerate(p[:TOP_K]):
                rows.append({"design": design, "window": w, "catalogue": cat, "realisation": m, "filtration": meth,
                             "run": r, "rank": rank, "birth": q["birth"], "death": q["death"], "pers": q["pers"], "n_infinite": n_inf,
                             "cx": None if q["centroid"] is None else float(q["centroid"][0]),
                             "cy": None if q["centroid"] is None else float(q["centroid"][1])})
    return rows


if __name__ == "__main__":
    design = sys.argv[1] if len(sys.argv) > 1 else "N250"
    tasks = [(design, w, c, m) for w in counts.index for c in ["raw", "declustered"] for m in range(M)]
    rows = []
    with Pool(2) as pool:
        for i, r in enumerate(pool.imap_unordered(job, tasks)):
            rows += r
            print(f"{i + 1}/{len(tasks)}", flush=True)
    df = pd.DataFrame(rows)
    # store each realisation as its own pseudo-window so that the recurrence script can be reused unchanged
    df["window"] = df.window + "|m" + df.realisation.astype(str)
    df.drop(columns=["design", "realisation"]).to_csv(f"data_processed/null_h1_classes_{design}.csv", index=False)
    print("finished")
