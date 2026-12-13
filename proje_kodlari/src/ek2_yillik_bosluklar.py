"""Ek denetim 2 · Her yılın en kalıcı boşluğu (betimsel) ve bölgesel referans.

Her yıl için en kalıcı H1 özelliği, seçilmiş olsun olmasın, Adım 5'teki kurallarla konumlandırılır
(GUDHI ölüm üçgeni, en küçük çevreleyen dairenin merkezi, r = d/√3, aday üçgenler) ve GEM fay uzunluğu
1000 iç daireyle karşılaştırılır (ulusal referans, ana sınıflandırma). Ek bilgi olarak aynı karşılaştırma,
rastgele merkezler yalnızca dairenin bulunduğu boylam bandından (32° D'nin batısı, 32–38° D, 38° D'nin doğusu)
seçilerek tekrarlanır (bölgesel referans; sınıflandırmayı değiştirmez).
Seçilen boşluklar (2017, 2021) için ulusal karşılaştırma 10 farklı tohumla tekrarlanır.
Çıktılar: tables/ek2_yillik_en_buyuk_bosluklar.csv, tables/ek1_tohum_fay.csv, figures/ek2_yillik_en_buyuk_bosluklar.png
"""
import sys, pickle, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import geopandas as gpd
import gudhi, shapely
from shapely import contains_xy
from shapely.geometry import Point, MultiPoint, Polygon
from scipy.spatial.distance import cdist
from pyproj import Transformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import hazirlik as hz

D = hz.DOMAIN
g = gpd.read_file("data_external/gem_gaf/geopackage/gem_active_faults_harmonized.gpkg").set_crs(4326, allow_override=True).to_crs(hz.LCC)
F = g[g.intersects(D)].geometry.intersection(D)
FU = shapely.union_all(F.values)
inv = Transformer.from_crs("EPSG:4326", hz.LCC, always_xy=True)
fwd = Transformer.from_crs(hz.LCC, "EPSG:4326", always_xy=True)


def L(c, r): return FU.intersection(Point(c).buffer(r, 256)).length
def midrank(x, v): return ((v < x).sum() + 0.5 * (v == x).sum()) / len(v)
def sinif(p): return "sakin blok adayı" if p < 0.05 else ("sessiz fay bölgesi adayı" if p > 0.95 else "belirgin olmayan boşluk")
def mec(P): return np.array(shapely.minimum_bounding_circle(MultiPoint(P)).centroid.coords[0])


def rand_centres(region, n, rng):
    minx, miny, maxx, maxy = region.bounds
    out = np.empty((0, 2))
    while len(out) < n:
        P = np.c_[rng.uniform(minx, maxx, 4 * n), rng.uniform(miny, maxy, 4 * n)]
        out = np.vstack([out, P[contains_xy(region, P[:, 0], P[:, 1])]])
    return out[:n]


def band(lon):
    lo, hi, ad = (20, 32, "batı") if lon < 32 else ((32, 38, "orta") if lon < 38 else (38, 50, "doğu"))
    xs, ys = inv.transform(np.r_[np.linspace(lo, hi, 60), np.linspace(hi, lo, 60)], np.r_[np.full(60, 30.0), np.full(60, 46.0)])
    return ad, Polygon(np.c_[xs, ys])


pts = pd.read_csv("data_processed/analysis_points_M2.5.csv"); pts = pts[pts.main_af]
sel_years = set(pd.read_csv("tables/adim4_secilen_bosluklar.csv").yil)
rows, discs, fayseed = [], [], []
for y in range(2015, 2026):
    r = pickle.load(open(f"data_processed/ip34/year_{y}.pkl", "rb"))
    X = r["X"]; h1 = r["dgms"][1]; p = h1[:, 1] - h1[:, 0]; i0 = int(np.argmax(p)); b, d = h1[i0]
    smax = np.array([q["max"] for q in r["smoothed50"]])
    st = gudhi.RipsComplex(points=X, max_edge_length=1.05 * d).create_simplex_tree(max_dimension=1)
    st.expansion(2); st.compute_persistence()
    pairs = [(sb, sd) for sb, sd in st.persistence_pairs() if len(sb) == 2 and sd]
    sb, sd = min(pairs, key=lambda q: abs(st.filtration(q[0]) - b) + abs(st.filtration(q[1]) - d))
    gd = st.filtration(sd); T = X[list(sd)]; c = mec(T); rr = gd / np.sqrt(3)
    Dm = cdist(X, X)
    i, j = max([(sd[0], sd[1]), (sd[0], sd[2]), (sd[1], sd[2])], key=lambda e: Dm[e])
    W = [w for w in range(len(X)) if w not in (i, j) and max(Dm[i, w], Dm[j, w]) <= Dm[i, j] * (1 + 1e-9)]
    C = np.array([mec(X[[i, j, w]]) for w in W])
    E = D.buffer(-rr)
    Ln = np.array([L(q, rr) for q in rand_centres(E, 1000, np.random.default_rng(y))])
    pn = midrank(L(c, rr), Ln); pc = np.array([midrank(L(q, rr), Ln) for q in C])
    lon, lat = fwd.transform(*c)
    bad, bpoly = band(lon)
    Eb = E.intersection(bpoly)
    Lb = np.array([L(q, rr) for q in rand_centres(Eb, 1000, np.random.default_rng(y + 5000))])
    pb = midrank(L(c, rr), Lb)
    cls_c = {sinif(q) for q in pc}
    rows.append({"yil": y, "secildi": y in sel_years, "kalicilik_km": round(float(p[i0]), 1),
                 "asilan_yumusatilmis": int((smax < p[i0]).sum()), "merkez_lon": round(lon, 2), "merkez_lat": round(lat, 2),
                 "yaricap_km": round(rr, 1), "daire_alanda": bool(D.contains(Point(c).buffer(rr, 256))),
                 "L_km": round(L(c, rr), 1), "p_ulusal": round(pn, 3),
                 "sinif": sinif(pn) if len(cls_c) == 1 and sinif(pn) in cls_c else "konuma duyarlı",
                 "aday_ucgen": len(W), "aday_p_min": round(pc.min(), 3), "aday_p_max": round(pc.max(), 3),
                 "boylam_bandi": bad, "p_bolgesel": round(pb, 3), "sinif_bolgesel_ek_bilgi": sinif(pb)})
    discs.append((y, c, rr, y in sel_years))
    if y in sel_years:
        for k in range(10):
            Lk = np.array([L(q, rr) for q in rand_centres(E, 1000, np.random.default_rng([y, 99, k]))])
            fayseed.append({"yil": y, "tohum": k, "p": round(midrank(L(c, rr), Lk), 3), "sinif": sinif(midrank(L(c, rr), Lk))})
    print(rows[-1], flush=True)

t = pd.DataFrame(rows); t.to_csv("tables/ek2_yillik_en_buyuk_bosluklar.csv", index=False)
pd.DataFrame(fayseed).to_csv("tables/ek1_tohum_fay.csv", index=False)

fig, ax = plt.subplots(figsize=(11, 5.8))
for gg in getattr(D, "geoms", [D]):
    ax.plot(*gg.exterior.xy, color="0.6", lw=0.6)
for gg in getattr(hz.TR, "geoms", [hz.TR]):
    ax.plot(*gg.exterior.xy, color="0.35", lw=0.8)
for geom in F.values:
    for part in getattr(geom, "geoms", [geom]):
        if part.length > 0:
            ax.plot(*part.xy, color="#c0392b", lw=0.5, alpha=0.6)
cmap = plt.get_cmap("viridis")
for k, (y, c, rr, s) in enumerate(discs):
    col = cmap(k / 10)
    ax.add_patch(plt.Circle(c, rr, fill=False, color=col, lw=2.6 if s else 1.2, ls="-" if s else "--"))
    ax.text(c[0], c[1], str(y), ha="center", va="center", fontsize=8, color=col, fontweight="bold" if s else "normal")
ax.plot([], [], color="0.3", lw=2.6, label="seçilen boşluk (ana ayarlar)")
ax.plot([], [], color="0.3", lw=1.2, ls="--", label="seçilmeyen yılın en büyük boşluğu")
ax.plot([], [], color="#c0392b", lw=0.8, label="GEM diri fay izleri")
ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
ax.set_title("Her yılın en kalıcı H₁ boşluğu (2015–2025)", fontsize=11)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig("figures/ek2_yillik_en_buyuk_bosluklar.png", dpi=140); plt.close(fig)
print(t.to_string(index=False))
print(pd.DataFrame(fayseed).groupby("yil").p.agg(["min", "max"]).to_string())
