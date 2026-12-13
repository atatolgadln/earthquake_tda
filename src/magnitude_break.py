"""Monthly event count, median magnitude and counts above M 2.5, 3.0, 4.0 in the study domain, 2013-2014:
documents the downward shift of AFAD magnitudes from 2013-11-19 (decisions log, 2026-10-16).
Writes tables/magnitude_break_2013.csv. Usage: python3 src/magnitude_break.py"""
import pandas as pd

d = pd.read_csv("data_processed/afad_2013-2014_domain.csv", parse_dates=["time"])
d = d[d.in_domain]
g = d.groupby(d.time.dt.strftime("%Y-%m")).mag
t = pd.DataFrame({"n": g.size(), "median_mag": g.median().round(1),
                  "n_M25": g.apply(lambda m: int((m >= 2.5).sum())), "n_M30": g.apply(lambda m: int((m >= 3.0).sum())),
                  "n_M40": g.apply(lambda m: int((m >= 4.0).sum()))}).rename_axis("time").reset_index()
t.to_csv("tables/magnitude_break_2013.csv", index=False)
print(t.to_string(index=False))
