"""Analysis-ready point clouds: study domain, 2015-2025, M >= 2.5, first week after 6 Feb 2023 excluded.
Writes one row per event with window, flags for raw/declustered, and the major-sequence class."""
import numpy as np, pandas as pd
GAP = (pd.Timestamp("2023-02-06 04:17:32"), pd.Timestamp("2023-02-13 00:00:00"))
cat = pd.read_csv("data_processed/afad_2012_2025_declustered.csv", parse_dates=["time"], low_memory=False)
d = cat[(~cat.lead_in) & cat.in_domain & (cat.mag >= 2.5)].copy()
d["in_gap"] = (d.time >= GAP[0]) & (d.time < GAP[1])
d = d[~d.in_gap].copy()
d["window"] = d.time.dt.year.astype(str) + np.where(d.time.dt.month <= 6, "-H1", "-H2")
tab = pd.read_csv("tables/stage4_windows_2015_2025.csv")
d["major_window"] = d.window.map(dict(zip(tab.window, tab.major_sequence)))
cols = ["event_id", "time", "window", "lat", "lon", "x_km", "y_km", "depth_km", "mag", "mag_type", "location",
        "domain_class", "main_af", "main_affs", "major_window"]
d[cols].to_csv("data_processed/analysis_points_M2.5.csv", index=False)
s = d.groupby("window").agg(raw=("mag", "size"), declustered=("main_af", "sum"), major=("major_window", "first"))
s.to_csv("tables/analysis_points_per_window.csv")
print(s.to_string()); print("total raw", len(d), "declustered", int(d.main_af.sum()))
