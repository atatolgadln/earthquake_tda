"""Stage 1: compare two matching rules for recurrence.
Rule A (absolute): death-centroid within delta km of a fixed point.
Rule B (scale-relative, real-data usable): match to the FULL-data reference class; centroid within
rho * death_ref of the reference centroid and persistence within 25% of the reference persistence."""
import json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from synthetic import inhomogeneous_hole
from h1_localise import h1_pairs

CAPS = {"rips": 30.0, "dtm": 45.0}
REF = {  # full-data most persistent class, from tables/stage1_h1_experiments.json + npz centroids
}
d = np.load("data_processed/stage1_h1.npz")
res = {}
for lab, n_out in [("clean", 0), ("outliers_in_hole", 6)]:
    X = inhomogeneous_hole(np.random.default_rng(1), n_outliers=n_out)
    for m in ["rips", "dtm"]:
        D = d[f"{lab}_{m}_diag"]; P = D[:, 1] - D[:, 0]; i = int(np.argmax(P))
        ref_c = d[f"{lab}_{m}_cent"][0]; ref_p = P[i]; ref_death = D[i, 1]
        rng = np.random.default_rng(99)
        out = {r: 0 for r in [0.1, 0.25, 0.5]}
        for rep in range(20):
            Y = X[rng.choice(len(X), 300, replace=False)]
            p = h1_pairs(Y, m, k=4, cap=CAPS[m])
            for rho in out:
                ok = any(q["centroid"] is not None
                         and np.linalg.norm(q["centroid"] - ref_c) <= rho * ref_death
                         and abs(q["pers"] - ref_p) <= 0.25 * ref_p for q in p)
                out[rho] += ok
        res[f"{lab}_{m}"] = {"ref_persistence": round(float(ref_p), 2), "ref_death": round(float(ref_death), 2),
                             **{f"rho={r}": {"delta_km": round(r * float(ref_death), 1), "recurrence": v / 20}
                                for r, v in out.items()}}
print(json.dumps(res, indent=1))
json.dump(res, open("tables/stage1_matching_rule.json", "w"), indent=1)
