"""Mc in the week excluded after the 6 Feb 2023 Pazarcik mainshock (2023-02-06 04:17:32 to 2023-02-13 00:00 TSI),
as a whole and per day from 6 to 20 Feb 2023 (6 Feb counted from the mainshock time), study domain, all magnitudes (decisions log, 2026-10-22).
Methods as in src/mc.py: MAXC + 0.2, GFT at 90% and 95% (empty if the level is not reached).
Writes tables/pazarcik_week_mc.csv. Usage: python3 src/pazarcik_week_mc.py"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from mc import maxc, gft

d = pd.read_csv("data_processed/afad_2023Q1_domain.csv", parse_dates=["time"])
d = d[d.in_domain]


def row(label, m):
    f = lambda v: "" if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 1)
    return {"period": label, "n": len(m), "MAXC+0.2": round(maxc(m) + 0.2, 1), "GFT90": f(gft(m, 90.0)), "GFT95": f(gft(m, 95.0))}


w = d[(d.time >= "2023-02-06 04:17:32") & (d.time < "2023-02-13 00:00:00")]
rows = [row("2023-02-06 04:17:32 to 2023-02-13 00:00", w.mag.values)]
T0 = pd.Timestamp("2023-02-06 04:17:32")
for day in pd.date_range("2023-02-06", "2023-02-20"):
    s = d[(d.time >= max(day, T0)) & (d.time < day + pd.Timedelta(days=1))]
    rows.append(row(day.strftime("%Y-%m-%d"), s.mag.values))
t = pd.DataFrame(rows)
t.to_csv("tables/pazarcik_week_mc.csv", index=False)
print(t.to_string(index=False))
