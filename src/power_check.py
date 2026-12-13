"""Power check on PILOT data only (no independent-period topology): would the pilot's real-vs-null excess
(declustered catalogue, 90% design) still be visible if each window had only as many points as the independent
period's declustered clouds (median 188, range 126-234)?
Each pilot declustered window is randomly thinned to N_TARGET points (T thinnings); the null uses uniform points
in the study domain with the same N_TARGET (M realisations per window). Same 90% design, k rule, delta, caps,
and the recurrence rule of src/stage7_recurrence.py."""
import sys, zlib
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.argv = [sys.argv[0], "frac90"]
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import null_model as nm
from net_ph import h1_pairs_net

N_TARGET, T, M, R, TOP_K = 190, 3, 20, 20, 15
CAPS = {"rips": 400.0, "dtm": 500.0}
pts = pd.read_csv("data_processed/analysis_points_M2.5.csv")
pts = pts[pts.main_af]
WINS = sorted(pts.window.unique())


def run_design(X, rng, key, wname):
    rows = []
    n = int(round(0.9 * len(X))); k = max(4, int(round(0.016 * n)))
    for r in range(R):
        idx = rng.choice(len(X), n, replace=False)
        for meth in ["rips", "dtm"]:
            p, _ = h1_pairs_net(X[idx], meth, k=k, cap=CAPS[meth], delta=4.0, seed=r)
            for rank, q in enumerate(p[:TOP_K]):
                rows.append({"window": wname, "catalogue": key, "filtration": meth, "run": r, "rank": rank,
                             "birth": q["birth"], "death": q["death"], "pers": q["pers"],
                             "cx": None if q["centroid"] is None else float(q["centroid"][0]),
                             "cy": None if q["centroid"] is None else float(q["centroid"][1])})
    return rows


def job(a):
    kind, w, i = a
    rng = np.random.default_rng(zlib.crc32(f"power|{kind}|{w}|{i}".encode()))
    if kind == "real":
        g = pts[pts.window == w][["x_km", "y_km"]].values
        X = g[rng.choice(len(g), N_TARGET, replace=False)]
    else:
        X = nm.uniform_in_domain(N_TARGET, rng)
    return run_design(X, rng, kind, f"{w}|{kind[0]}{i}")


if __name__ == "__main__":
    tasks = [("real", w, t) for w in WINS for t in range(T)] + [("null", w, m) for w in WINS for m in range(M)]
    rows = []
    with Pool(2) as pool:
        for j, r in enumerate(pool.imap_unordered(job, tasks)):
            rows += r
            if (j + 1) % 50 == 0:
                print(f"{j + 1}/{len(tasks)}", flush=True)
    df = pd.DataFrame(rows)
    df["catalogue"] = "declustered"
    df.to_csv("data_processed/power_check_classes.csv", index=False)
    print("finished")
