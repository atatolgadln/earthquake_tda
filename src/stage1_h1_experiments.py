"""Stage 1: Rips vs DTM-Rips on the inhomogeneous hole cloud, with and without outliers in the hole;
localisation accuracy; recurrence under repeated fixed-size subsampling."""
import json, sys, time
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from synthetic import inhomogeneous_hole, HOLE_CENTER
from h1_localise import h1_pairs, match_class

CAPS = {"rips": 30.0, "dtm": 45.0}
K_FULL, K_SUB = 10, 4          # DTM neighbours: ~1.3% of n in both cases
N_SUB, N_REP = 300, 20
DELTAS = [3.0, 5.0, 10.0]      # km
REL_TOL = 0.25


def summarise(pairs):
    r = match_class(pairs, HOLE_CENTER, 5.0)
    second = [p for p in pairs if p is not r][0]
    return {
        "hole_found_within_5km": r is not None,
        "hole_birth": None if r is None else round(r["birth"], 3),
        "hole_death": None if r is None else round(r["death"], 3),
        "hole_persistence": None if r is None else round(r["pers"], 3),
        "hole_centroid_error_km": None if r is None else round(float(np.linalg.norm(r["centroid"] - HOLE_CENTER)), 2),
        "next_largest_persistence": round(second["pers"], 3),
        "is_most_persistent": r is not None and r is pairs[0],
    }


def main(out_json, out_npz):
    res = {"settings": {"caps": CAPS, "K_FULL": K_FULL, "K_SUB": K_SUB, "N_SUB": N_SUB, "N_REP": N_REP,
                        "deltas_km": DELTAS, "rel_tol": REL_TOL}}
    keep = {}
    for label, n_out in [("clean", 0), ("outliers_in_hole", 6)]:
        X = inhomogeneous_hole(np.random.default_rng(1), n_outliers=n_out)
        keep[label] = X
        res[label] = {"n_points": len(X)}
        for m in ["rips", "dtm"]:
            t = time.time()
            p = h1_pairs(X, m, k=K_FULL, cap=CAPS[m])
            res[label][f"full_{m}"] = summarise(p) | {"seconds": round(time.time() - t, 1)}
            keep[f"{label}_{m}_diag"] = np.array([[q["birth"], q["death"]] for q in p if np.isfinite(q["death"])])
            keep[f"{label}_{m}_cent"] = np.array([q["centroid"] for q in p[:5] if q["centroid"] is not None])
        # repeated subsampling
        rng = np.random.default_rng(99)
        nn = []
        sub = {m: [] for m in ["rips", "dtm"]}
        for rep in range(N_REP):
            idx = rng.choice(len(X), N_SUB, replace=False)
            Y = X[idx]
            nn.append(np.median(cKDTree(Y).query(Y, k=2)[0][:, 1]))
            for m in ["rips", "dtm"]:
                p = h1_pairs(Y, m, k=K_SUB, cap=CAPS[m])
                rows = []
                for d in DELTAS:
                    r = match_class(p, HOLE_CENTER, d)
                    rows.append(None if r is None else (r["pers"], float(np.linalg.norm(r["centroid"] - HOLE_CENTER))))
                sub[m].append({"rows": rows, "top_pers": p[0]["pers"]})
        res[label]["subsample_median_nn_km"] = round(float(np.median(nn)), 2)
        for m in ["rips", "dtm"]:
            rec = {}
            for j, d in enumerate(DELTAS):
                hits = [s["rows"][j] for s in sub[m] if s["rows"][j] is not None]
                pers = np.array([h[0] for h in hits])
                med = np.median(pers) if len(pers) else np.nan
                within = int(np.sum(np.abs(pers - med) <= REL_TOL * med)) if len(pers) else 0
                rec[f"delta={d:g}km"] = {
                    "located_fraction": len(hits) / N_REP,
                    "located_and_persistence_within_25pct_of_median": within / N_REP,
                    "median_persistence": None if np.isnan(med) else round(float(med), 3),
                    "median_centroid_error_km": None if not hits else round(float(np.median([h[1] for h in hits])), 2),
                    "recurrent_by_80pct_rule": within / N_REP >= 0.8,
                }
            res[label][f"subsample_{m}"] = rec
    print(json.dumps(res, indent=1, default=str))
    json.dump(res, open(out_json, "w"), indent=1, default=str)
    np.savez(out_npz, **keep)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
