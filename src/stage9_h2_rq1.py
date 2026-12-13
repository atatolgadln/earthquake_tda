"""Stage 9 (pilot): H2 and RQ1.
H2: for each window, bottleneck distance between raw and declustered H1 diagrams at equal sample size
(N = 250 design; run r of raw vs run r of declustered, r = 0..19; median over runs). Compare windows with an
in-domain M >= 6.0 main shock (classification fixed in Stage 4, independent of declustering) with ordinary
windows; 2019-H2 (M 6.0 exactly) reported both ways. Effect size first; Mann-Whitney U only as indicative.
RQ1: Rips vs DTM-Rips, recurrence and persistence of recurrent features (90% design), real vs null, and
co-location of recurrent features between the two filtrations."""
import json
import numpy as np, pandas as pd, gudhi
from scipy.stats import mannwhitneyu

D = np.load("data_processed/stage7_h1_diagrams.npz")
tab = pd.read_csv("tables/stage4_windows_2015_2025.csv").set_index("window")
rows = []
for w in tab.index:
    for f in ["rips", "dtm"]:
        b = [gudhi.bottleneck_distance(D[f"{w}|raw|{f}|{r}"], D[f"{w}|declustered|{f}|{r}"]) for r in range(20)]
        rows.append({"window": w, "filtration": f, "bottleneck_median": float(np.median(b)),
                     "bottleneck_q25": float(np.quantile(b, 0.25)), "bottleneck_q75": float(np.quantile(b, 0.75)),
                     "major": bool(tab.loc[w, "major_sequence"]), "max_mag": float(tab.loc[w, "max_mag"])})
h2 = pd.DataFrame(rows); h2.to_csv("tables/stage9_h2_bottleneck.csv", index=False)
res = {}
for f in ["rips", "dtm"]:
    for label, excl in [("all", []), ("without_2019-H2", ["2019-H2"])]:
        x = h2[(h2.filtration == f) & ~h2.window.isin(excl)]
        a, b = x[x.major].bottleneck_median, x[~x.major].bottleneck_median
        res[f"{f}|{label}"] = {"n_major": int(len(a)), "n_ordinary": int(len(b)),
                               "median_major_km": round(float(a.median()), 2), "median_ordinary_km": round(float(b.median()), 2),
                               "ratio": round(float(a.median() / b.median()), 2),
                               "mannwhitney_p_one_sided_indicative": round(float(mannwhitneyu(a, b, alternative="greater").pvalue), 4)}
json.dump(res, open("tables/stage9_h2_summary.json", "w"), indent=1)
print(json.dumps(res, indent=1))

# RQ1
F = pd.read_csv("tables/stage7_features_frac90.csv")
rq = {}
for cat in ["declustered", "raw"]:
    R = F[(F.catalogue == cat) & F.recurrent]
    rr, dd = R[R.filtration == "rips"], R[R.filtration == "dtm"]
    co = 0
    for d in dd.itertuples():
        c = rr[rr.window == d.window]
        if len(c) and (np.hypot(c.ref_cx - d.ref_cx, c.ref_cy - d.ref_cy) <= 0.25 * d.ref_death).any():
            co += 1
    rq[cat] = {"recurrent_rips": int(len(rr)), "recurrent_dtm": int(len(dd)),
               "median_pers_rips": round(float(rr.ref_pers.median()), 1), "median_pers_dtm": round(float(dd.ref_pers.median()), 1),
               "dtm_features_with_rips_counterpart": f"{co}/{len(dd)}"}
json.dump(rq, open("tables/stage9_rq1_summary.json", "w"), indent=1)
print(json.dumps(rq, indent=1))
