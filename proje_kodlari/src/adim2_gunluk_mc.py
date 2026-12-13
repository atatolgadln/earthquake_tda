"""Adım 2 · Pazarcık depreminden sonra günlük Mc ve kesim tarihinin denetimi.

6 Şubat 2023 04.17.32 (TSİ) ile 31 Mart 2023 arasındaki, çalışma alanı içindeki M >= 1,0 olaylar için her takvim
günü (TSİ) MAXC + 0,2, GFT90 ve GFT95 hesaplanır. GFT, en az 50 olay kalana kadar %90 / %95 uyuma ulaşamazsa boş kalır.
Kural (önerideki B planı): Mc'nin 2,5'i aştığı son günün sonuna kadar dışarıda bırakılan süre uzatılır; Mc = 2,5,
M >= 2,5 eşiği için tamamlılık sayılır.
Çıktı: tables/adim2_pazarcik_gunluk_mc.csv
"""
import sys
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import hazirlik as hz
from mc_gk import mc_summary

d = hz.read_raw()
d = d[~d.source.str.contains("lead") & (d.time >= hz.PAZARCIK_BAS) & (d.time < "2023-04-01") & (d.mag >= 1.0)].copy()
d["x"], d["y"] = hz.project(d.lon, d.lat)
d = d[hz.in_domain(d.x, d.y)].copy()
rows = []
for day, g in d.groupby(d.time.dt.normalize()):
    rows.append({"gun": day.date().isoformat(), **mc_summary(g.mag.values)})
t = pd.DataFrame(rows)
t["en_buyuk_mc"] = t[["MAXC+0.2", "GFT90", "GFT95"]].max(axis=1)
t["esigi_asiyor"] = t.en_buyuk_mc > 2.5
t.to_csv("tables/adim2_pazarcik_gunluk_mc.csv", index=False)
son = t[t.esigi_asiyor].gun.max()
print(t.to_string(index=False))
print("Mc'nin 2,5'i aştığı son gün:", son, "-> kesim:", (pd.Timestamp(son) + pd.Timedelta(days=1)).date(), "00.00 TSİ")
