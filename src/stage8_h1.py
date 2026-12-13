"""Stage 8: test of Hypothesis H1 with the rules fixed in reports/decisions_log.md (2026-10-16).
For each recurrent H1 feature, every matched class is classified at each epsilon of the catalogue's fixed
DBSCAN range (min_samples = 5, DBSCAN run on the window's FULL point cloud of that catalogue):
  inside  : the three death-triangle vertices carry the same cluster label (>= 0)
  noise   : at least one vertex is DBSCAN noise
  between : vertices in different clusters, none noise
Feature label at one epsilon = majority over its matched classes (ties -> 'mixed').
Final feature label = 'inside' only if 'inside' at EVERY epsilon; otherwise the label shared by all epsilons,
else 'mixed'. A window is H1-positive if it has >= 1 'inside' feature.
H1 is supported for a catalogue x filtration if >= 3 of 22 windows are H1-positive.
Usage: python3 src/stage8_h1.py <classes.csv> <features.csv> <tag>"""
import json, sys
from collections import Counter
import numpy as np, pandas as pd
from sklearn.cluster import DBSCAN

EPS = {"raw": [10, 15, 20, 25], "declustered": [30, 40, 50]}
MIN_SAMPLES, MIN_WINDOWS = 5, 3
cls_path, feat_path, tag = sys.argv[1], sys.argv[2], sys.argv[3]
cls = pd.read_csv(cls_path)
F = pd.read_csv(feat_path)
F = F[F.recurrent].copy()
pts = pd.read_csv("data_processed/analysis_points_M2.5.csv")

labels = {}
for (w, cat) in F[["window", "catalogue"]].drop_duplicates().itertuples(index=False):
    g = pts[pts.window == w]
    if cat == "declustered":
        g = g[g.main_af]
    for eps in EPS[cat]:
        lab = DBSCAN(eps=eps, min_samples=MIN_SAMPLES).fit(g[["x_km", "y_km"]].values).labels_
        labels[(w, cat, eps)] = dict(zip(g.event_id.values, lab))

rows = []
for f in F.itertuples(index=False):
    members = cls.loc[[int(i) for i in str(f.class_rows).split(";")]]
    per_eps = {}
    for eps in EPS[f.catalogue]:
        L = labels[(f.window, f.catalogue, eps)]
        votes = []
        for ev in members.death_event_ids.dropna():
            lab = [L[int(e)] for e in ev.split(";")]
            votes.append("noise" if min(lab) < 0 else ("inside" if len(set(lab)) == 1 else "between"))
        c = Counter(votes).most_common()
        per_eps[eps] = c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else "mixed"
    vals = set(per_eps.values())
    final = "inside" if vals == {"inside"} else (vals.pop() if len(vals) == 1 else "mixed")
    rows.append({"window": f.window, "catalogue": f.catalogue, "filtration": f.filtration, "feature": f.feature,
                 "recurrence": f.recurrence, "ref_pers": f.ref_pers, "ref_death": f.ref_death,
                 "ref_cx": f.ref_cx, "ref_cy": f.ref_cy, **{f"eps{e}": v for e, v in per_eps.items()}, "final": final})
out = pd.DataFrame(rows)
out.to_csv(f"tables/stage8_h1_features_{tag}.csv", index=False)
verdict = {}
for cat in ["raw", "declustered"]:
    for filt in ["rips", "dtm"]:
        o = out[(out.catalogue == cat) & (out.filtration == filt)] if len(out) else out
        pos = sorted(o[o.final == "inside"].window.unique()) if len(o) else []
        verdict[f"{cat}|{filt}"] = {"n_recurrent_features": int(len(o)),
                                    "labels": dict(Counter(o.final)) if len(o) else {},
                                    "H1_positive_windows": pos, "n_positive": len(pos),
                                    "H1_supported": len(pos) >= MIN_WINDOWS}
json.dump(verdict, open(f"tables/stage8_h1_verdict_{tag}.json", "w"), indent=1)
print(json.dumps(verdict, indent=1))
