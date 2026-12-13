"""Stage 7: recurrence of H1 features across repeated subsamples (generalised Stage 1 matching rule).
Greedy procedure per window x catalogue x filtration:
  seed = most persistent unassigned class;
  match, in every run, the nearest unassigned class with |centroid - ref| <= RHO * ref_death and
  |pers - ref_pers| <= TOL * ref_pers (at most one per run);
  reference := median centroid / persistence / death of the matched set; re-match once with it;
  recurrence = (#runs matched) / R; recurrent if >= 0.8. Matched classes are then removed from the pool."""
import json, sys
import numpy as np, pandas as pd

RHO, TOL, THRESH = 0.25, 0.25, 0.8
IN = sys.argv[1] if len(sys.argv) > 1 else "data_processed/stage7_h1_classes.csv"
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
cls = pd.read_csv(IN)
R = int(cls.run.max() + 1)
feats = []
for (w, cat, f), g in cls.groupby(["window", "catalogue", "filtration"]):
    g = g[g.cx.notna() & np.isfinite(g.death)].copy()
    g["used"] = False
    fid = 0
    while not g.used.all():
        seed = g[~g.used].sort_values("pers", ascending=False).iloc[0]
        ref = dict(c=np.array([seed.cx, seed.cy]), pers=seed.pers, death=seed.death)
        for it in range(2):
            m = []
            for r, h in g[~g.used].groupby("run"):
                dist = np.hypot(h.cx - ref["c"][0], h.cy - ref["c"][1])
                ok = (dist <= RHO * ref["death"]) & (np.abs(h.pers - ref["pers"]) <= TOL * ref["pers"])
                if ok.any():
                    m.append(dist[ok].idxmin())
            if not m:
                break
            mm = g.loc[m]
            if it == 0:
                ref = dict(c=np.array([mm.cx.median(), mm.cy.median()]), pers=mm.pers.median(), death=mm.death.median())
        g.loc[seed.name, "used"] = True
        if m:
            g.loc[m, "used"] = True
            mm = g.loc[m]
            feats.append({"window": w, "catalogue": cat, "filtration": f, "feature": fid,
                          "recurrence": len(m) / R, "recurrent": len(m) / R >= THRESH,
                          "ref_cx": round(float(mm.cx.median()), 2), "ref_cy": round(float(mm.cy.median()), 2),
                          "ref_birth": round(float(mm.birth.median()), 3), "ref_death": round(float(mm.death.median()), 3),
                          "ref_pers": round(float(mm.pers.median()), 3), "class_rows": ";".join(map(str, m))})
            fid += 1
F = pd.DataFrame(feats)
F.to_csv(f"tables/stage7_features{TAG}.csv", index=False)
rec = F[F.recurrent]
summ = rec.groupby(["catalogue", "filtration", "window"]).agg(n_recurrent=("feature", "size"), max_pers=("ref_pers", "max")).reset_index()
summ.to_csv(f"tables/stage7_recurrent_per_window{TAG}.csv", index=False)
pv = summ.pivot_table(index="window", columns=["catalogue", "filtration"], values="n_recurrent", fill_value=0)
print(pv.to_string())
print(json.dumps({"RHO": RHO, "TOL": TOL, "THRESH": THRESH, "R": R,
                  "n_features_total": int(len(F)), "n_recurrent": int(F.recurrent.sum())}, indent=1))
