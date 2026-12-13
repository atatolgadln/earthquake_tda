"""Fay verisi yükleme ve daire içi fay uzunluğunun hızlı, kesin hesabı.

Kaynaklar:
  gem   : GEM Global Active Faults (Styron ve Pagani 2020), commit 56816508ad92, CC BY-SA 4.0
  mta   : MTA Türkiye Diri Fay Haritası 2026 (Elmacı vd. 2026), tdfh.mta.gov.tr'den indirilen GeoJSON, bütün fay tipleri (1–4)
  mta123: aynı veri, FAY_TIPI 4 (AKTIVITE = "OK") olmadan
Fay izleri birleştirilir (üst üste binen çizgiler bir kez sayılır) ve verilen bölgeyle kırpılır.
Daire içi uzunluk, her doğru parçasının daireyle kesişimi analitik olarak hesaplanarak bulunur
(shapely kesişimiyle aynı sonucu verir, çok daha hızlıdır).
"""
import numpy as np
import geopandas as gpd
import shapely
from scipy.spatial import cKDTree
import hazirlik as hz

MTA_PATH = "data_external/mta_tdfh2026/TDFH_2026.geojson"
GEM_PATH = "data_external/gem_gaf/geopackage/gem_active_faults_harmonized.gpkg"


def yukle(kaynak):
    if kaynak == "gem":
        g = gpd.read_file(GEM_PATH).set_crs(4326, allow_override=True)
    else:
        g = gpd.read_file(MTA_PATH)
        g["geometry"] = shapely.force_2d(g.geometry.values)
        if kaynak == "mta123":
            g = g[g.FAY_TIPI.astype(str) != "4"]
    g = g.to_crs(hz.LCC)
    g["geometry"] = shapely.make_valid(g.geometry.values)
    return shapely.union_all(g.geometry.values)


def _segmentler(geom):
    segs = []
    for part in shapely.get_parts(geom):
        if part.geom_type not in ("LineString", "LinearRing"):
            if part.geom_type in ("MultiLineString", "GeometryCollection"):
                s = _segmentler(part)
                if len(s):
                    segs.append(s)
            continue
        c = np.asarray(part.coords)[:, :2]
        if len(c) > 1:
            segs.append(np.c_[c[:-1], c[1:]])
    return np.vstack(segs) if segs else np.empty((0, 4))


class FayUzunluk:
    """Bölgeyle kırpılmış fay izleri; L(c, r) = daire içindeki toplam uzunluk (km)."""

    def __init__(self, U, bolge):
        self.geom = U.intersection(bolge)
        self.bolge = bolge
        S = _segmentler(self.geom)
        S = S[np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1]) > 0]
        self.S = S
        self.mid = 0.5 * (S[:, :2] + S[:, 2:])
        self.half = 0.5 * np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1])
        self.hmax = self.half.max()
        self.tree = cKDTree(self.mid)
        self.uzunluk = float(2 * self.half.sum())

    def L(self, c, r):
        idx = self.tree.query_ball_point(c, r + self.hmax)
        if not idx:
            return 0.0
        S = self.S[idx]
        p0 = S[:, :2] - np.asarray(c)
        d = S[:, 2:] - S[:, :2]
        a = (d * d).sum(1); b = (d * p0).sum(1); cc = (p0 * p0).sum(1) - r * r
        disc = b * b - a * cc
        ok = disc > 0
        s = np.sqrt(np.where(ok, disc, 0))
        t1 = np.clip((-b - s) / a, 0, 1); t2 = np.clip((-b + s) / a, 0, 1)
        return float((np.where(ok, t2 - t1, 0) * np.sqrt(a)).sum())

    def yogunluk(self, c, r):
        disc = shapely.Point(c).buffer(r, 256).intersection(self.bolge)
        return self.L(c, r) / disc.area if disc.area > 0 else np.nan
