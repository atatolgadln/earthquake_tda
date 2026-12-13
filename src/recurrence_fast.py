"""NumPy re-implementation of src/stage7_recurrence.py (same greedy rule, same output columns), written because
the pandas version needs ~1.5 h on the 99-realisation null. Equality with the original is checked in
src/check_recurrence_fast.py before use. Usage: python3 src/recurrence_fast.py <classes.csv> <TAG>"""
import sys
import numpy as np, pandas as pd

RHO, TOL, THRESH = 0.25, 0.25, 0.8


def features(cls):
    R = int(cls.run.max() + 1)
    feats = []
    for (w, cat, f), g in cls.groupby(["window", "catalogue", "filtration"]):
        g = g[g.cx.notna() & np.isfinite(g.death)]
        lab = g.index.values
        cx, cy, pers, death, birth, run = (g[c].values.astype(float) for c in ["cx", "cy", "pers", "death", "birth", "run"])
        run = run.astype(int)
        used = np.zeros(len(g), bool)
        fid = 0
        while not used.all():
            free = np.flatnonzero(~used)
            # same tie-breaking as the original's DataFrame.sort_values("pers", ascending=False).iloc[0]
            s = free[pd.Series(pers[free]).sort_values(ascending=False).index[0]]
            ref = (cx[s], cy[s], pers[s], death[s])
            m = []
            for it in range(2):
                m = []
                dist = np.hypot(cx[free] - ref[0], cy[free] - ref[1])
                ok = (dist <= RHO * ref[3]) & (np.abs(pers[free] - ref[2]) <= TOL * ref[2])
                for r in np.unique(run[free]):
                    sel = np.flatnonzero(ok & (run[free] == r))
                    if len(sel):
                        m.append(free[sel[np.argmin(dist[sel])]])
                if not m:
                    break
                if it == 0:
                    ref = (np.median(cx[m]), np.median(cy[m]), np.median(pers[m]), np.median(death[m]))
            used[s] = True
            if m:
                used[m] = True
                feats.append({"window": w, "catalogue": cat, "filtration": f, "feature": fid,
                              "recurrence": len(m) / R, "recurrent": len(m) / R >= THRESH,
                              "ref_cx": round(float(np.median(cx[m])), 2), "ref_cy": round(float(np.median(cy[m])), 2),
                              "ref_birth": round(float(np.median(birth[m])), 3), "ref_death": round(float(np.median(death[m])), 3),
                              "ref_pers": round(float(np.median(pers[m])), 3), "class_rows": ";".join(map(str, lab[m]))})
                fid += 1
    return pd.DataFrame(feats)


if __name__ == "__main__":
    F = features(pd.read_csv(sys.argv[1]))
    F.to_csv(f"tables/stage7_features{sys.argv[2]}.csv", index=False)
    print(len(F), int(F.recurrent.sum()))
