"""Stage 4 on the full period 2015-2025 (22 six-month windows).
- Mc per window (whole domain, with bootstrap spread) and the worst regional GFT95.
- Gardner-Knopoff declustering of the WHOLE catalogue in the box (lead-in 2012-2014 M>=4 included, events
  outside the study domain included so that their aftershocks inside the domain are removed).
- Window classification for H2 by main-shock magnitude only (independent of the declustering output).
- 2023-H1 sensitivity: excluding the first week after 6 Feb 2023 04:17:32 (TSI), when Mc > 2.5."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mc import summary, gft
from decluster_gk import decluster_fast

MAJOR_M = 6.0      # PROVISIONAL threshold for 'major-sequence' windows; to be fixed by the supervisor
GAP = (pd.Timestamp("2023-02-06 04:17:32"), pd.Timestamp("2023-02-13 00:00:00"))

cat = pd.read_csv("data_processed/afad_2012_2025_catalogue.csv", parse_dates=["time"])
t = (cat.time - cat.time.min()).dt.total_seconds().values / 86400.0
for fs, key in [(0.0, "main_af"), (1.0, "main_affs")]:
    cat[key], cat["cluster_" + key[5:]] = decluster_fast(cat.x_km.values, cat.y_km.values, t, cat.mag.values, fs)
cat.to_csv("data_processed/afad_2012_2025_declustered.csv", index=False)

d = cat[(~cat.lead_in) & cat.in_domain].copy()
d["window"] = d.time.dt.year.astype(str) + np.where(d.time.dt.month <= 6, "-H1", "-H2")
d["region"] = np.select([d.domain_class == "open_sea", d.lon < 32, d.lon < 38],
                        ["sea", "west", "central"], "east")
rows = []
for w, g in d.groupby("window"):
    s = summary(g.mag.values, boot=True)
    worst = max(gft(h.mag.values, 95) for _, h in g.groupby("region"))
    big = g.loc[g.mag.idxmax()]
    r = {"window": w, "n_all": len(g), "Mc_MAXC+0.2": s["MAXC+0.2"], "Mc_GFT90": s["GFT90"], "Mc_GFT95": s["GFT95"],
         "MAXC_boot_sd": s["MAXC_boot_sd"], "worst_region_GFT95": worst,
         "max_mag": float(big.mag), "max_event": f"{big.time:%Y-%m-%d} {big.location}",
         "major_sequence": bool(big.mag >= MAJOR_M)}
    for thr in [2.5, 3.0]:
        x = g[g.mag >= thr]
        r[f"raw_M{thr}"] = len(x)
        r[f"decl_M{thr}"] = int(x.main_af.sum())
        r[f"decl_affs_M{thr}"] = int(x.main_affs.sum())
        r[f"removed_share_M{thr}"] = round(1 - x.main_af.mean(), 3)
    rows.append(r)
tab = pd.DataFrame(rows)
tab.to_csv("tables/stage4_windows_2015_2025.csv", index=False)

g = d[d.window == "2023-H1"]
if len(g) > 0:
    keep = ~((g.time >= GAP[0]) & (g.time < GAP[1]))
    sens = {"gap": [str(GAP[0]), str(GAP[1])],
            "with_gap_removed": {"n_all": int(keep.sum()), "Mc_MAXC+0.2": summary(g[keep].mag.values, boot=False)["MAXC+0.2"],
                                 "Mc_GFT95": gft(g[keep].mag.values, 95),
                                 "raw_M2.5": int((g[keep].mag >= 2.5).sum()), "decl_M2.5": int(((g[keep].mag >= 2.5) & g[keep].main_af).sum())},
            "events_in_gap_M2.5": int((~keep & (g.mag >= 2.5)).sum()),
            "events_in_gap_M2.5_kept_by_declustering": int((~keep & (g.mag >= 2.5) & g.main_af).sum())}
    json.dump(sens, open("tables/stage4_2023H1_gap_sensitivity.json", "w"), indent=1)
pd.set_option("display.width", 250)
print(tab[["window", "n_all", "Mc_MAXC+0.2", "Mc_GFT95", "worst_region_GFT95", "raw_M2.5", "decl_M2.5", "removed_share_M2.5",
           "decl_affs_M2.5", "raw_M3.0", "decl_M3.0", "max_mag", "major_sequence"]].to_string(index=False))
if len(g) > 0:
    print(json.dumps(sens, indent=1))
print(tab[tab.major_sequence][["window", "max_event", "max_mag"]].to_string(index=False))
