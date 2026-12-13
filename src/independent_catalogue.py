"""Independent period (fixed 2026-10-16, before any topology on these data): 2005-H1 .. 2013-H1, M >= 3.3,
pre-break AFAD magnitude scale. Same processing as the pilot (src/stage4_full.py, src/analysis_catalogue.py):
- Gardner-Knopoff declustering of the whole box catalogue (lead-in 2002-2004 M >= 4 included; events outside the
  study domain included so that their aftershocks inside the domain are removed). Events from 2013-11-19 on
  (magnitude break) are not used.
- Window table: Mc, worst regional GFT95, largest event, major-sequence flag (M >= 6.0), raw/declustered counts.
- Analysis point clouds: study domain, M >= 3.3, windows 2005-H1 .. 2013-H1."""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mc import summary, gft
from decluster_gk import decluster_fast

TAGS = ["lead2002-2004", "2005-2006", "2007-2008", "2009-2010", "2011-2012", "2013-2014"]
BREAK = pd.Timestamp("2013-11-19 00:00:00")
END = pd.Timestamp("2013-07-01 00:00:00")
THR, MAJOR_M = 3.3, 6.0

parts = []
for t in TAGS:
    d = pd.read_csv(f"data_processed/afad_{t}_domain.csv", parse_dates=["time"])
    d["source_tag"] = t
    parts.append(d)
cat = pd.concat(parts, ignore_index=True).sort_values("time").reset_index(drop=True)
dups = int(cat.event_id.duplicated().sum())
cat = cat.drop_duplicates("event_id")
cat = cat[cat.time < BREAK].reset_index(drop=True)
cat["lead_in"] = cat.time < "2005-01-01"
t = (cat.time - cat.time.min()).dt.total_seconds().values / 86400.0
for fs, key in [(0.0, "main_af"), (1.0, "main_affs")]:
    cat[key], cat["cluster_" + key[5:]] = decluster_fast(cat.x_km.values, cat.y_km.values, t, cat.mag.values, fs)
cat.to_csv("data_processed/afad_2002_2013_declustered.csv", index=False)

d = cat[(~cat.lead_in) & cat.in_domain & (cat.time < END)].copy()
d["window"] = d.time.dt.year.astype(str) + np.where(d.time.dt.month <= 6, "-H1", "-H2")
d["region"] = np.select([d.domain_class == "open_sea", d.lon < 32, d.lon < 38], ["sea", "west", "central"], "east")
rows = []
for w, g in d.groupby("window"):
    s = summary(g.mag.values, boot=True)
    big = g.loc[g.mag.idxmax()]
    x = g[g.mag >= THR - 1e-9]
    rows.append({"window": w, "n_all": len(g), "Mc_MAXC+0.2": s["MAXC+0.2"], "Mc_GFT95": s["GFT95"],
                 "worst_region_GFT95": max(gft(h.mag.values, 95) for _, h in g.groupby("region")),
                 "max_mag": float(big.mag), "max_event": f"{big.time:%Y-%m-%d} {big.location}",
                 "major_sequence": bool(big.mag >= MAJOR_M), "raw": len(x), "declustered": int(x.main_af.sum()),
                 "declustered_affs": int(x.main_affs.sum()), "removed_share": round(1 - x.main_af.mean(), 3)})
tab = pd.DataFrame(rows)
tab.to_csv("tables/indep_windows_2005_2013.csv", index=False)

p = d[d.mag >= THR - 1e-9].copy()
p["major_window"] = p.window.map(dict(zip(tab.window, tab.major_sequence)))
cols = ["event_id", "time", "window", "lat", "lon", "x_km", "y_km", "depth_km", "mag", "mag_type", "location",
        "domain_class", "main_af", "main_affs", "major_window"]
p[cols].to_csv("data_processed/indep_points_M3.3.csv", index=False)
p.groupby("window").agg(raw=("mag", "size"), declustered=("main_af", "sum"), major=("major_window", "first")) \
 .to_csv("tables/indep_points_per_window.csv")
pd.set_option("display.width", 250)
print("duplicate event_ids across files:", dups, "| catalogue rows used:", len(cat))
print(tab[["window", "n_all", "Mc_MAXC+0.2", "worst_region_GFT95", "raw", "declustered", "removed_share", "max_mag",
           "major_sequence", "max_event"]].to_string(index=False))
