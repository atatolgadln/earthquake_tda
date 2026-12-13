"""Adım 5 · Seçilen boşlukların konumu ve diri fay haritasıyla karşılaştırılması.

Her seçilen boşluk (tables/adim4_secilen_bosluklar.csv) için:
  * GUDHI ile ölüm üçgeni (Rips, ölüm değerinin 1,05 katında kesilmiş; Ripser'ın doğum–ölüm çiftine en yakın çift);
  * daire: merkez = ölüm üçgenini içine alan en küçük dairenin merkezi, yarıçap r = d/√3 (Jung teoremi);
  * aday üçgenler: ölüm kenarını içeren ve öteki iki kenarı ondan uzun olmayan bütün üçgenler, her birinin merkezi;
  * L(C): daire içindeki GEM fay izi uzunluğu (çalışma alanıyla sınırlı);
  * 1000 rastgele daire: aynı yarıçapta, tamamı alanın içinde (merkezler D.buffer(-r) içinde, tohum = yıl);
    orta sıra yüzdeliği p; sınıf: p < 0,05 sakin blok adayı, p > 0,95 sessiz fay bölgesi adayı, diğerleri belirgin olmayan;
  * aday merkezlerin hepsinde sınıf aynı değilse "konuma duyarlı";
  * yarıçap duyarlılığı: 0,5r ve 1,5r (daire alanın dışına taşarsa fay yoğunluğu, uzunluk / alan, ile karşılaştırılır).
GEM: Styron ve Pagani (2020), CC BY-SA 4.0; commit 56816508ad92.
Çıktılar: tables/adim5_fay_karsilastirma.csv, tables/adim5_aday_merkezler.csv, figures/adim5_bosluk_<yıl>_<sıra>.png,
          figures/adim5_genel_harita.png
"""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import geopandas as gpd
import gudhi, shapely
from shapely import contains_xy
from shapely.geometry import Point, MultiPoint
from scipy.spatial.distance import cdist
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import hazirlik as hz

D = hz.DOMAIN
g = gpd.read_file("data_external/gem_gaf/geopackage/gem_active_faults_harmonized.gpkg").set_crs(4326, allow_override=True).to_crs(hz.LCC)
F = g[g.intersects(D)].geometry.intersection(D)
FU = shapely.union_all(F.values)


def L(c, r, clip=False):
    disc = Point(c).buffer(r, 256)
    if clip:
        disc = disc.intersection(D)
        return FU.intersection(disc).length / disc.area
    return FU.intersection(disc).length


def rand_centres(region, n, rng):
    minx, miny, maxx, maxy = region.bounds
    out = np.empty((0, 2))
    while len(out) < n:
        P = np.c_[rng.uniform(minx, maxx, 4 * n), rng.uniform(miny, maxy, 4 * n)]
        out = np.vstack([out, P[contains_xy(region, P[:, 0], P[:, 1])]])
    return out[:n]


def midrank(x, v):
    return ((v < x).sum() + 0.5 * (v == x).sum()) / len(v)


def sinif(p):
    return "sakin blok adayı" if p < 0.05 else ("sessiz fay bölgesi adayı" if p > 0.95 else "belirgin olmayan boşluk")


def mec(P):
    return np.array(shapely.minimum_bounding_circle(MultiPoint(P)).centroid.coords[0])


def null_for(c, r, rng):
    """Daire alanın içindeyse uzunluk karşılaştırması (iç daireler); değilse yoğunluk karşılaştırması."""
    inside = D.contains(Point(c).buffer(r, 256))
    if inside:
        C = rand_centres(D.buffer(-r), 1000, rng)
        return "uzunluk", np.array([L(q, r) for q in C]), lambda cc: L(cc, r)
    C = rand_centres(D, 1000, rng)
    return "yoğunluk", np.array([L(q, r, clip=True) for q in C]), lambda cc: L(cc, r, clip=True)


pts = pd.read_csv("data_processed/analysis_points_M2.5.csv"); pts = pts[pts.main_af]
sel = pd.read_csv("tables/adim4_secilen_bosluklar.csv")
rows, cand_rows, discs = [], [], []
for k, s in sel.reset_index(drop=True).iterrows():
    y = int(s.yil); X = pts[pts.year == y][["x_km", "y_km"]].values
    b, d = s.dogum_km, s.olum_km
    st = gudhi.RipsComplex(points=X, max_edge_length=1.05 * d).create_simplex_tree(max_dimension=1)
    st.expansion(2); st.compute_persistence()
    pairs = [(sb, sd) for sb, sd in st.persistence_pairs() if len(sb) == 2 and sd]
    sb, sd = min(pairs, key=lambda q: abs(st.filtration(q[0]) - b) + abs(st.filtration(q[1]) - d))
    gb, gd = st.filtration(sb), st.filtration(sd)
    T = X[list(sd)]; c = mec(T); r = gd / np.sqrt(3)
    Dm = cdist(X, X)
    i, j = max([(sd[0], sd[1]), (sd[0], sd[2]), (sd[1], sd[2])], key=lambda e: Dm[e])
    W = [w for w in range(len(X)) if w not in (i, j) and max(Dm[i, w], Dm[j, w]) <= Dm[i, j] * (1 + 1e-9)]
    C = np.array([mec(X[[i, j, w]]) for w in W])
    rng = np.random.default_rng(y)
    kind, null, stat = null_for(c, r, rng)
    p = midrank(stat(c), null)
    pc = np.array([midrank(stat(q), null) for q in C])
    cls_c = {sinif(q) for q in pc}
    final = sinif(p) if len(cls_c) == 1 and sinif(p) in cls_c else "konuma duyarlı"
    out = {"yil": y, "sira": k + 1, "dogum_km": round(gb, 2), "olum_km": round(gd, 2), "kalicilik_km": round(gd - gb, 2),
           "ripser_gudhi_fark": round(abs(gb - b) + abs(gd - d), 4),
           "merkez_x_km": round(c[0], 1), "merkez_y_km": round(c[1], 1),
           "merkez_lon": None, "merkez_lat": None, "yaricap_km": round(r, 1),
           "daire_alanda": bool(D.contains(Point(c).buffer(r, 256))), "karsilastirma": kind,
           "L_km": round(L(c, r), 1), "rastgele_ortanca_L_km": round(float(np.median(null)), 1) if kind == "uzunluk" else None,
           "faysiz_rastgele_oran": round(float(np.mean(null == 0)), 3),
           "p": round(p, 3), "sinif_bildirilen_ucgen": sinif(p),
           "aday_ucgen_sayisi": len(W), "aday_p_min": round(pc.min(), 3), "aday_p_max": round(pc.max(), 3),
           "aday_en_buyuk_kayma_km": round(float(np.linalg.norm(C - c, axis=1).max()), 1), "sinif": final}
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(hz.LCC, "EPSG:4326", always_xy=True).transform(*c)
    out["merkez_lon"], out["merkez_lat"] = round(lon, 2), round(lat, 2)
    for fac in (0.5, 1.5):
        kd, nl, stf = null_for(c, fac * r, np.random.default_rng(y + int(fac * 10)))
        pf = midrank(stf(c), nl)
        out[f"p_{fac}r"] = round(pf, 3); out[f"sinif_{fac}r"] = sinif(pf); out[f"karsilastirma_{fac}r"] = kd
    rows.append(out)
    for w, q, pq in zip(W, C, pc):
        cand_rows.append({"yil": y, "sira": k + 1, "ucuncu_kose": int(w), "merkez_x_km": round(q[0], 1), "merkez_y_km": round(q[1], 1), "p": round(pq, 3), "sinif": sinif(pq)})
    discs.append((y, k + 1, X, T, c, r, C, out))
    print(y, k + 1, out["kalicilik_km"], out["yaricap_km"], out["L_km"], out["p"], final, flush=True)

res = pd.DataFrame(rows); res.to_csv("tables/adim5_fay_karsilastirma.csv", index=False)
pd.DataFrame(cand_rows).to_csv("tables/adim5_aday_merkezler.csv", index=False)


def base(ax):
    for gg in getattr(D, "geoms", [D]):
        ax.plot(*gg.exterior.xy, color="0.6", lw=0.6)
    for gg in getattr(hz.TR, "geoms", [hz.TR]):
        ax.plot(*gg.exterior.xy, color="0.35", lw=0.8)
    for geom in F.values:
        for part in getattr(geom, "geoms", [geom]):
            if part.length > 0:
                ax.plot(*part.xy, color="#c0392b", lw=0.6, alpha=0.8)


for y, k, X, T, c, r, C, out in discs:
    fig, ax = plt.subplots(figsize=(10, 5.2))
    base(ax)
    ax.scatter(X[:, 0], X[:, 1], s=4, color="0.25", label=f"{y} depremleri (ayıklanmış, M ≥ 2,5)")
    ax.add_patch(plt.Circle(c, r, fill=False, color="#1f5fa8", lw=2, label=f"boşluk dairesi (r = {r:.0f} km)"))
    ax.scatter(C[:, 0], C[:, 1], marker="x", s=25, color="#1f5fa8", label="aday merkezler")
    ax.scatter(T[:, 0], T[:, 1], marker="^", s=40, color="#e67e22", label="ölüm üçgeni")
    ax.plot([], [], color="#c0392b", lw=0.8, label="GEM diri fay izleri")
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{y} · boşluk {k}: kalıcılık {out['kalicilik_km']:.0f} km · L = {out['L_km']:.0f} km · p = {out['p']:.3f} · {out['sinif']}".replace("0.", "0,"), fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(f"figures/adim5_bosluk_{y}_{k}.png", dpi=140); plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 5.6))
base(ax)
col = {"sakin blok adayı": "#2e86c1", "sessiz fay bölgesi adayı": "#8e44ad", "belirgin olmayan boşluk": "#7f8c8d", "konuma duyarlı": "#e67e22"}
for y, k, X, T, c, r, C, out in discs:
    ax.add_patch(plt.Circle(c, r, fill=False, color=col[out["sinif"]], lw=1.8))
    ax.text(c[0], c[1], str(y), ha="center", va="center", fontsize=8)
for lab, cc in col.items():
    ax.plot([], [], color=cc, lw=2, label=lab)
ax.plot([], [], color="#c0392b", lw=0.8, label="GEM diri fay izleri")
ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
ax.set_title("Seçilen boşluklar (ana ayarlar) ve fay sınıfları", fontsize=11)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=5, fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig("figures/adim5_genel_harita.png", dpi=140); plt.close(fig)
print(res.to_string(index=False))
