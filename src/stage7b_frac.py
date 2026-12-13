"""Stage 7b (post hoc sensitivity design, logged 2026-10-16): proportional subsampling.
For each window x catalogue: R = 20 subsamples of 90% of the events. Each subsample is reduced to a greedy
delta-net (delta = 4 km by default; increased in 1 km steps until the Rips 2-skeleton at cap 400 km has
<= 15 million triangles, decided once per window x catalogue on the first subsample). DTM values are computed
on the full 90% subsample with k = max(4, round(0.016 * n)) and carried to the net (weighted Rips).
No edge collapse (localisation needs the uncollapsed complex)."""
import json, sys, zlib
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.spatial.distance import cdist
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from net_ph import greedy_net, h1_pairs_net

FRAC, R, TOP_K, MAX_TRI = 0.9, 20, 15, 15e6
CAPS = {"rips": 400.0, "dtm": 500.0}
pts = pd.read_csv("data_processed/analysis_points_M2.5.csv")


def choose_delta(X):
    for delta in range(4, 21):
        Y = X[greedy_net(X, delta)]
        A = (cdist(Y, Y) <= CAPS["rips"]).astype(np.float32); np.fill_diagonal(A, 0)
        if np.trace(A @ A @ A) / 6 <= MAX_TRI:
            return float(delta)
    return 20.0


def job(args):
    w, cat = args
    g = pts[pts.window == w]
    if cat == "declustered":
        g = g[g.main_af]
    rng = np.random.default_rng(zlib.crc32(f"frac90|{w}|{cat}".encode()))
    ids, X = g.event_id.values, g[["x_km", "y_km"]].values
    n = int(round(FRAC * len(g)))
    k = max(4, int(round(0.016 * n)))
    subs = [rng.choice(len(g), n, replace=False) for _ in range(R)]
    delta = choose_delta(X[subs[0]])
    classes, diags, meta = [], {}, {"window": w, "catalogue": cat, "n_sub": n, "k_dtm": k, "delta_km": delta}
    nets = []
    for r, idx in enumerate(subs):
        for method in ["rips", "dtm"]:
            p, nn = h1_pairs_net(X[idx], method, k=k, cap=CAPS[method], delta=delta, seed=r)
            if method == "rips":
                nets.append(nn)
            diags[f"{w}|{cat}|{method}|{r}"] = np.array([[q["birth"], q["death"]] for q in p], float).reshape(-1, 2)
            for rank, q in enumerate(p[:TOP_K]):
                dv = q["death_vertices"]
                classes.append({"window": w, "catalogue": cat, "filtration": method, "run": r, "rank": rank,
                                "birth": q["birth"], "death": q["death"], "pers": q["pers"],
                                "cx": None if dv is None else float(q["centroid"][0]),
                                "cy": None if dv is None else float(q["centroid"][1]),
                                "death_event_ids": None if dv is None else ";".join(str(ids[idx[v]]) for v in dv)})
    meta["net_size_median"] = int(np.median(nets))
    return classes, diags, meta


if __name__ == "__main__":
    tasks = [(w, c) for w in sorted(pts.window.unique()) for c in ["raw", "declustered"]]
    heavy = [("2023-H1", "raw")]
    light = [t for t in tasks if t not in heavy]
    allc, alld, metas = [], {}, []
    with Pool(2) as pool:
        for i, (c, d, m) in enumerate(pool.imap_unordered(job, light)):
            allc += c; alld.update(d); metas.append(m)
            print(f"{i + 1}/{len(tasks)} done {m}", flush=True)
    for t in heavy:
        c, d, m = job(t); allc += c; alld.update(d); metas.append(m)
        print(f"{len(tasks)}/{len(tasks)} done {m}", flush=True)
    pd.DataFrame(allc).to_csv("data_processed/stage7b_h1_classes_frac90.csv", index=False)
    np.savez_compressed("data_processed/stage7b_h1_diagrams_frac90.npz", **alld)
    pd.DataFrame(metas).to_csv("tables/stage7b_settings_per_window.csv", index=False)
    print("finished")
