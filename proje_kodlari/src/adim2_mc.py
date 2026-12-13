"""Adım 2 · Yıllık Mc: tüm alan ve dört alt bölge (deniz, batı < 32° D, orta 32–38° D, doğu >= 38° D).
Çalışma alanı içindeki M >= 1,0 olaylar; 2023 için Pazarcık haftası dahil ve hariç iki satır.
Çıktı: tables/adim2_yillik_mc.csv
"""
import sys
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import hazirlik as hz
from mc_gk import mc_summary

d = hz.read_raw()
d = d[~d.source.str.contains("lead") & (d.time >= "2015-01-01") & (d.time < "2026-01-01") & (d.mag >= 1.0)].copy()
d["x"], d["y"] = hz.project(d.lon, d.lat)
d = d[hz.in_domain(d.x, d.y)].copy()
land = hz.on_land(d.x, d.y)
d["bolge"] = np.select([~land, d.lon < 32, d.lon < 38], ["deniz", "bati", "orta"], "dogu")
week = (d.time >= hz.PAZARCIK_BAS) & (d.time < hz.PAZARCIK_SON)

rows = []
for y, g in d.groupby(d.time.dt.year):
    sets = [(str(y), g)]
    if y == 2023:
        sets.append(("2023 (Pazarcık haftası hariç)", g[~week.loc[g.index]]))
    for lab, h in sets:
        for r, hh in [("tum alan", h)] + list(h.groupby("bolge")):
            s = mc_summary(hh.mag.values)
            rows.append({"yil": lab, "bolge": r, **s})
t = pd.DataFrame(rows)
t.to_csv("tables/adim2_yillik_mc.csv", index=False)
print(t[t.bolge == "tum alan"].to_string(index=False))
print("bölgelerde en yüksek GFT95:", t[t.bolge != "tum alan"].GFT95.max(),
      "| en yüksek MAXC+0.2:", t[t.bolge != "tum alan"]["MAXC+0.2"].max())
print(t[t.bolge != "tum alan"].sort_values("GFT95", ascending=False).head(5).to_string(index=False))
