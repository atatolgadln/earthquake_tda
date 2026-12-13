"""Veri hazırlığı (ön çalışma arşivinin yeniden kurulması, Aralık 2026).

Ham AFAD dosyalarını birleştirir, çalışma alanını (Türkiye kara alanı + kıyıdan 50 km deniz,
başka ülkelerin kara alanı hariç; Natural Earth 1:110m, geopandas 0.14.4) ve Lambert konformal
konik izdüşümünü kurar. Ortak yardımcılar burada; betikler bu modülü içe aktarır.
"""
import glob
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely import contains_xy
from shapely.ops import unary_union

LCC = "+proj=lcc +lat_1=37 +lat_2=41 +lat_0=39 +lon_0=35 +datum=WGS84 +units=km +no_defs"
PAZARCIK_BAS = pd.Timestamp("2023-02-06 04:17:32")     # TSİ; AFAD saatleri TSİ
PAZARCIK_SON = pd.Timestamp("2023-02-16 00:00:00")   # günlük Mc denetimiyle 13 Şubat yerine 16 Şubat (src/adim2_gunluk_mc.py)


def domain():
    from shapely.geometry import box
    w = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
    w = w[w.intersects(box(18, 28, 52, 50))].copy()          # yalnızca bölgedeki ülkeler
    w["geometry"] = w.geometry.intersection(box(18, 28, 52, 50))
    w = w.to_crs(LCC)
    w["geometry"] = w.geometry.buffer(0)
    tr = unary_union(list(w[w.name == "Turkey"].geometry))
    others = unary_union(list(w[w.name != "Turkey"].geometry))
    sea = tr.buffer(50.0, 256).difference(others)
    return tr, unary_union([tr, sea])


TR, DOMAIN = domain()


def read_raw(pattern="data_raw/afad_*_raw.csv"):
    parts = []
    for f in sorted(glob.glob(pattern)):
        d = pd.read_csv(f, encoding="utf-8-sig")
        d["source"] = f.split("/")[-1]
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d["time"] = pd.to_datetime(d.Date, format="%d/%m/%Y %H:%M:%S")
    d = d.rename(columns={"Longitude": "lon", "Latitude": "lat", "Depth": "depth", "Magnitude": "mag", "Type": "mtype"})
    return d


def project(lon, lat):
    from pyproj import Transformer
    t = Transformer.from_crs("EPSG:4326", LCC, always_xy=True)
    return t.transform(np.asarray(lon), np.asarray(lat))


def in_domain(x, y):
    return contains_xy(DOMAIN, np.asarray(x), np.asarray(y))


def on_land(x, y):
    return contains_xy(TR, np.asarray(x), np.asarray(y))
