"""Stage 7: H1 persistence with localisation on repeated fixed-size subsamples.
For each window x catalogue (raw/declustered) x filtration (Rips/DTM-Rips): R subsamples of N events,
GUDHI flag complex up to dimension 2 (no edge collapse, so death simplices are valid for localisation).
Stores, per run, the TOP_K most persistent H1 classes with death-simplex event_ids and centroids, and the
full finite H1 diagram (for bottleneck distances in Stage 9)."""
import json, sys, zlib
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from h1_localise import h1_pairs

N, R, TOP_K, K_DTM = 250, 20, 15, 4
CAPS = {"rips": 400.0, "dtm": 500.0}
pts = pd.read_csv("data_processed/analysis_points_M2.5.csv")


def job(args):
    w, cat, method = args
    g = pts[pts.window == w]
    if cat == "declustered":
        g = g[g.main_af]
    seed = zlib.crc32(f"{w}|{cat}".encode())          # same subsamples for Rips and DTM-Rips
    rng = np.random.default_rng(seed)
    ids, X = g.event_id.values, g[["x_km", "y_km"]].values
    classes, diags = [], {}
    for r in range(R):
        idx = rng.choice(len(g), N, replace=False)
        p = h1_pairs(X[idx], method, k=K_DTM, cap=CAPS[method])
        diags[f"{w}|{cat}|{method}|{r}"] = np.array([[q["birth"], q["death"]] for q in p], float).reshape(-1, 2)
        for rank, q in enumerate(p[:TOP_K]):
            dv = q["death_vertices"]
            classes.append({"window": w, "catalogue": cat, "filtration": method, "run": r, "rank": rank,
                            "birth": q["birth"], "death": q["death"], "pers": q["pers"],
                            "cx": None if dv is None else float(q["centroid"][0]),
                            "cy": None if dv is None else float(q["centroid"][1]),
                            "death_event_ids": None if dv is None else ";".join(str(ids[idx[v]]) for v in dv)})
    return classes, diags


if __name__ == "__main__":
    tasks = [(w, c, m) for w in sorted(pts.window.unique()) for c in ["raw", "declustered"] for m in ["rips", "dtm"]]
    allc, alld = [], {}
    with Pool(2) as pool:
        for i, (c, d) in enumerate(pool.imap_unordered(job, tasks)):
            allc += c; alld.update(d)
            print(f"{i + 1}/{len(tasks)} done", flush=True)
    pd.DataFrame(allc).to_csv("data_processed/stage7_h1_classes.csv", index=False)
    np.savez_compressed("data_processed/stage7_h1_diagrams.npz", **alld)
    json.dump({"N": N, "R": R, "TOP_K": TOP_K, "K_DTM": K_DTM, "caps": CAPS}, open("tables/stage7_settings.json", "w"))
    print("finished")
