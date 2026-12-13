"""Analiz kataloğu: 2015–2025, çalışma alanı, M >= 2,5, Gardner–Knopoff ayıklaması (bütün sorgu kutusunda,
2012–2014 M >= 4 ön dönem verisiyle), Pazarcık haftası (6 Şubat 2023 04.17.32 – 13 Şubat 2023 00.00 TSİ) çıkarılır.
Ayrıca ön çalışmanın altı aylık pencere tablosuyla (tables/pilot_stage4_windows_2015_2025.csv) karşılaştırma yazar.
Çıktılar: data_processed/analysis_points_M2.5.csv, tables/katalog_denetim.csv
"""
import sys
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import hazirlik as hz
from mc_gk import decluster

d = hz.read_raw()
lead = d[d.source.str.contains("lead2012-2014")]
main = d[~d.source.str.contains("lead") & (d.time >= "2015-01-01") & (d.time < "2026-01-01") & (d.mag >= 1.0)]
c = pd.concat([lead.assign(lead_in=True), main.assign(lead_in=False)], ignore_index=True)
c["x_km"], c["y_km"] = hz.project(c.lon, c.lat)
c["in_domain"] = hz.in_domain(c.x_km, c.y_km)
c["on_land"] = hz.on_land(c.x_km, c.y_km)
tday = (c.time - pd.Timestamp("2000-01-01")).dt.total_seconds().values / 86400

# M >= 2,5 olayların durumu yalnızca kendisinden büyük ya da eşit olaylara bağlıdır: ayıklama M >= 2,5'te yapılır
k = (c.mag >= 2.5).values
c["main_af"] = False
c.loc[k, "main_af"] = decluster(c.x_km.values[k], c.y_km.values[k], tday[k], c.mag.values[k])
c["main_affs"] = False
c.loc[k, "main_affs"] = decluster(c.x_km.values[k], c.y_km.values[k], tday[k], c.mag.values[k], foreshocks=True)

c["pazarcik_week"] = (c.time >= hz.PAZARCIK_BAS) & (c.time < hz.PAZARCIK_SON)
c["win"] = c.time.dt.year.astype(str) + np.where(c.time.dt.month <= 6, "-H1", "-H2")

s = c[~c.lead_in & c.in_domain]
pil = pd.read_csv("tables/pilot_stage4_windows_2015_2025.csv").set_index("window")
t = pd.DataFrame({
    "n_all_pilot": pil.n_all, "n_all": s.groupby("win").size(),
    "raw_M2.5_pilot": pil["raw_M2.5"], "raw_M2.5": s[s.mag >= 2.5].groupby("win").size(),
    "decl_M2.5_pilot": pil["decl_M2.5"], "decl_M2.5": s[(s.mag >= 2.5) & s.main_af].groupby("win").size(),
    "decl_affs_pilot": pil["decl_affs_M2.5"], "decl_affs": s[(s.mag >= 2.5) & s.main_affs].groupby("win").size()})
t["fark_decl"] = t["decl_M2.5"] - t["decl_M2.5_pilot"]
t.to_csv("tables/katalog_denetim.csv")
print(t.to_string())

a = s[(s.mag >= 2.5) & ~s.pazarcik_week].copy()
a["year"] = a.time.dt.year
a[["time", "year", "lon", "lat", "depth", "mag", "mtype", "x_km", "y_km", "on_land", "main_af", "EventID", "Location"]] \
    .to_csv("data_processed/analysis_points_M2.5.csv", index=False)
print("yıllık ayıklanmış olay sayısı:", a[a.main_af].groupby("year").size().to_dict())
print("2023 ayıklanmamış (Pazarcık haftası hariç):", len(a[a.year == 2023]))
