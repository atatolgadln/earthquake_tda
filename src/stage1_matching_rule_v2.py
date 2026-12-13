"""Stage 1: matching rule with an equal-size reference.
Reference class = coordinate-wise median centroid, median persistence and median death of the most
persistent H1 class across the subsamples. A subsample 'contains' the feature if some class has its
death centroid within rho * death_ref of the reference centroid and persistence within 25% of it."""
import json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from synthetic import inhomogeneous_hole, HOLE_CENTER
from h1_localise import h1_pairs

CAPS = {"rips": 30.0, "dtm": 45.0}
res = {}
for lab, n_out in [("clean", 0), ("outliers_in_hole", 6)]:
    X = inhomogeneous_hole(np.random.default_rng(1), n_outliers=n_out)
    for m in ["rips", "dtm"]:
        rng = np.random.default_rng(99)
        runs = [h1_pairs(X[rng.choice(len(X), 300, replace=False)], m, k=4, cap=CAPS[m]) for _ in range(20)]
        tops = [r[0] for r in runs if r[0]["centroid"] is not None]
        ref_c = np.median([t["centroid"] for t in tops], axis=0)
        ref_p = float(np.median([t["pers"] for t in tops]))
        ref_d = float(np.median([t["death"] for t in tops]))
        row = {"ref_persistence": round(ref_p, 2), "ref_death": round(ref_d, 2),
               "ref_centroid_error_vs_true_hole_km": round(float(np.linalg.norm(ref_c - HOLE_CENTER)), 2)}
        for rho in [0.1, 0.25, 0.5]:
            ok = sum(any(q["centroid"] is not None and np.linalg.norm(q["centroid"] - ref_c) <= rho * ref_d
                         and abs(q["pers"] - ref_p) <= 0.25 * ref_p for q in r) for r in runs)
            row[f"rho={rho}"] = {"delta_km": round(rho * ref_d, 1), "recurrence": ok / 20}
        res[f"{lab}_{m}"] = row
print(json.dumps(res, indent=1))
json.dump(res, open("tables/stage1_matching_rule_v2.json", "w"), indent=1)
