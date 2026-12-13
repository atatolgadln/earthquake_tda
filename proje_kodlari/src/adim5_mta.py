"""Adım 5 ve Ek denetim 2, MTA Türkiye Diri Fay Haritası 2026 ile (GEM sonuçlarıyla yan yana).

Kurallar adim5_fay.py ve ek2_yillik_en_buyuk_bosluklar.py ile aynıdır (Jung merkezi, r = d/√3, aday üçgenler,
1000 rastgele daire, orta sıra p, aynı tohumlar). Değişen yalnızca fay verisi ve iki ek denetimdir:
  kaynak   : gem (önceki sonuç), mta (MTA 2026, bütün fay tipleri), mta123 (MTA 2026, FAY_TIPI 4 = AKTIVITE "OK" olmadan)
  referans : D  (önerideki kural: rastgele daireler tamamen çalışma alanının, yani Türkiye + 50 km deniz şeridinin içinde)
             TR (rastgele daireler tamamen Türkiye karasının içinde; MTA haritası denizde neredeyse fay göstermediği için)
Ana sonuç: kaynak = mta, referans = D (önerideki kural). Diğerleri duyarlılık denetimidir.
Çıktılar: tables/adim5_mta_fay_karsilastirma.csv, tables/ek2_mta_yillik_en_buyuk_bosluklar.csv, tables/ek1_mta_tohum_fay.csv,
          figures/adim5_mta_bosluk_<yıl>_<sıra>.png, figures/adim5_mta_genel_harita.png, figures/ek2_mta_yillik_en_buyuk_bosluklar.png,
          figures/fay_verisi_gem_mta.png
"""
import sys, pickle, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import gudhi, shapely
from shapely import contains_xy
from shapely.geometry import Point, MultiPoint, Polygon
from scipy.spatial.distance import cdist
from pyproj import Transformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import hazirlik as hz
import fay_veri as fv

D, TR = hz.DOMAIN, hz.TR
REF = {"D": D, "TR": TR}
inv = Transformer.from_crs("EPSG:4326", hz.LCC, always_xy=True)
fwd = Transformer.from_crs(hz.LCC, "EPSG:4326", always_xy=True)
U = {k: fv.yukle(k) for k in ("gem", "mta", "mta123")}
FL = {(k, rf): fv.FayUzunluk(U[k], R) for k in U for rf, R in REF.items()}
for (k, rf), f in FL.items():
    print(f"{k:7s} {rf:2s} toplam fay uzunluğu {f.uzunluk:8.0f} km", flush=True)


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


def konumla(X, b, d):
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
    return gb, gd, c, r, T, C


def karsilastir(f, c, r, C, rng, region=None):
    """Daire referans bölgesinin içindeyse uzunluk, değilse yoğunluk karşılaştırması (adim5_fay.py ile aynı)."""
    R = f.bolge if region is None else region
    if f.bolge.contains(Point(c).buffer(r, 256)):
        Q = rand_centres(R.intersection(f.bolge.buffer(-r)) if region is not None else f.bolge.buffer(-r), 1000, rng)
        null = np.array([f.L(q, r) for q in Q]); stat = lambda cc: f.L(cc, r); kind = "uzunluk"
    else:
        Q = rand_centres(f.bolge, 1000, rng)
        null = np.array([f.yogunluk(q, r) for q in Q]); stat = lambda cc: f.yogunluk(cc, r); kind = "yoğunluk"
    p = midrank(stat(c), null)
    pc = np.array([midrank(stat(q), null) for q in C]) if len(C) else np.array([p])
    cls = {sinif(q) for q in pc}
    final = sinif(p) if len(cls) == 1 and sinif(p) in cls else "konuma duyarlı"
    return dict(karsilastirma=kind, L_km=round(f.L(c, r), 1), rastgele_ortanca=round(float(np.median(null)), 4 if kind == "yoğunluk" else 1),
                faysiz_rastgele_oran=round(float(np.mean(null == 0)), 3), p=round(p, 3),
                aday_p_min=round(pc.min(), 3), aday_p_max=round(pc.max(), 3), sinif=final)


# ---------- 1. Seçilen boşluklar (Adım 5) ----------
pts = pd.read_csv("data_processed/analysis_points_M2.5.csv"); pts = pts[pts.main_af]
sel = pd.read_csv("tables/adim4_secilen_bosluklar.csv")
rows, seedrows, discs = [], [], []
for k, s in sel.reset_index(drop=True).iterrows():
    y = int(s.yil); X = pts[pts.year == y][["x_km", "y_km"]].values
    gb, gd, c, r, T, C = konumla(X, s.dogum_km, s.olum_km)
    lon, lat = fwd.transform(*c)
    for (src, rf), f in FL.items():
        out = {"yil": y, "sira": k + 1, "kaynak": src, "referans": rf, "kalicilik_km": round(gd - gb, 2),
               "merkez_lon": round(lon, 2), "merkez_lat": round(lat, 2), "yaricap_km": round(r, 1),
               "daire_referansin_icinde": bool(f.bolge.contains(Point(c).buffer(r, 256))), "aday_ucgen": len(C)}
        out.update(karsilastir(f, c, r, C, np.random.default_rng(y)))
        for fac in (0.5, 1.5):
            o = karsilastir(f, c, fac * r, np.empty((0, 2)), np.random.default_rng(y + int(fac * 10)))
            out[f"p_{fac}r"], out[f"sinif_{fac}r"], out[f"karsilastirma_{fac}r"] = o["p"], o["sinif"], o["karsilastirma"]
        if out["karsilastirma"] == "uzunluk":
            for t in range(10):
                o = karsilastir(f, c, r, np.empty((0, 2)), np.random.default_rng([y, 99, t]))
                seedrows.append({"yil": y, "kaynak": src, "referans": rf, "tohum": t, "p": o["p"], "sinif": o["sinif"]})
        rows.append(out)
        print(y, src, rf, out["L_km"], out["rastgele_ortanca"], out["p"], out["aday_p_min"], out["aday_p_max"], out["p_0.5r"], out["p_1.5r"], out["sinif"], flush=True)
    discs.append((y, k + 1, X, T, c, r, C))
res = pd.DataFrame(rows); res.to_csv("tables/adim5_mta_fay_karsilastirma.csv", index=False)
sd = pd.DataFrame(seedrows); sd.to_csv("tables/ek1_mta_tohum_fay.csv", index=False)

# ---------- 2. Her yılın en büyük boşluğu (Ek denetim 2) ----------
sel_years = set(sel.yil)
yrows, ydiscs = [], []
for y in range(2015, 2026):
    rr_ = pickle.load(open(f"data_processed/ip34/year_{y}.pkl", "rb"))
    X = rr_["X"]; h1 = rr_["dgms"][1]; pers = h1[:, 1] - h1[:, 0]; i0 = int(np.argmax(pers)); b, d = h1[i0]
    gb, gd, c, r, T, C = konumla(X, b, d)
    lon, lat = fwd.transform(*c); bad, bpoly = band(lon)
    for (src, rf), f in FL.items():
        o = karsilastir(f, c, r, C, np.random.default_rng(y))
        ob = karsilastir(f, c, r, np.empty((0, 2)), np.random.default_rng(y + 5000), region=bpoly) if o["karsilastirma"] == "uzunluk" else {"p": np.nan, "sinif": ""}
        yrows.append({"yil": y, "secildi": y in sel_years, "kaynak": src, "referans": rf, "kalicilik_km": round(float(pers[i0]), 1),
                      "merkez_lon": round(lon, 2), "merkez_lat": round(lat, 2), "yaricap_km": round(r, 1),
                      "karsilastirma": o["karsilastirma"], "L_km": o["L_km"], "p_ulusal": o["p"], "sinif": o["sinif"],
                      "aday_p_min": o["aday_p_min"], "aday_p_max": o["aday_p_max"],
                      "boylam_bandi": bad, "p_bolgesel": ob["p"], "sinif_bolgesel_ek_bilgi": ob["sinif"]})
    ydiscs.append((y, c, r, y in sel_years))
    print(y, "tamam", flush=True)
yt = pd.DataFrame(yrows); yt.to_csv("tables/ek2_mta_yillik_en_buyuk_bosluklar.csv", index=False)


# ---------- 3. Şekiller ----------
def fay_ciz(ax, f, color="#c0392b", lw=0.4):
    ax.add_collection(LineCollection(f.S.reshape(-1, 2, 2), colors=color, linewidths=lw, alpha=0.8))


def base(ax, f):
    for gg in getattr(D, "geoms", [D]):
        ax.plot(*gg.exterior.xy, color="0.6", lw=0.6)
    for gg in getattr(TR, "geoms", [TR]):
        ax.plot(*gg.exterior.xy, color="0.35", lw=0.8)
    fay_ciz(ax, f)


fm = FL[("mta", "D")]
for y, k, X, T, c, r, C in discs:
    o = res[(res.yil == y) & (res.kaynak == "mta") & (res.referans == "D")].iloc[0]
    fig, ax = plt.subplots(figsize=(10, 5.2)); base(ax, fm)
    ax.scatter(X[:, 0], X[:, 1], s=4, color="0.25", label=f"{y} depremleri (ayıklanmış, M ≥ 2,5)")
    ax.add_patch(plt.Circle(c, r, fill=False, color="#1f5fa8", lw=2, label=f"boşluk dairesi (r = {r:.0f} km)"))
    ax.scatter(C[:, 0], C[:, 1], marker="x", s=25, color="#1f5fa8", label="aday merkezler")
    ax.scatter(T[:, 0], T[:, 1], marker="^", s=40, color="#e67e22", label="ölüm üçgeni")
    ax.plot([], [], color="#c0392b", lw=0.8, label="MTA 2026 diri fay izleri")
    ax.set_aspect("equal"); ax.autoscale(); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{y} · boşluk {k}: L = {o.L_km:.0f} km · p = {o.p:.3f} · {o.sinif} (MTA 2026)".replace("0.", "0,"), fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(); fig.savefig(f"figures/adim5_mta_bosluk_{y}_{k}.png", dpi=140); plt.close(fig)

col = {"sakin blok adayı": "#2e86c1", "sessiz fay bölgesi adayı": "#8e44ad", "belirgin olmayan boşluk": "#7f8c8d", "konuma duyarlı": "#e67e22"}
fig, ax = plt.subplots(figsize=(11, 5.6)); base(ax, fm)
for y, k, X, T, c, r, C in discs:
    o = res[(res.yil == y) & (res.kaynak == "mta") & (res.referans == "D")].iloc[0]
    ax.add_patch(plt.Circle(c, r, fill=False, color=col[o.sinif], lw=1.8)); ax.text(c[0], c[1], str(y), ha="center", va="center", fontsize=8)
for lab, cc in col.items():
    ax.plot([], [], color=cc, lw=2, label=lab)
ax.plot([], [], color="#c0392b", lw=0.8, label="MTA 2026 diri fay izleri")
ax.set_aspect("equal"); ax.autoscale(); ax.set_xticks([]); ax.set_yticks([])
ax.set_title("Seçilen boşluklar (ana ayarlar) ve fay sınıfları · MTA Türkiye Diri Fay Haritası 2026", fontsize=11)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=5, fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig("figures/adim5_mta_genel_harita.png", dpi=140); plt.close(fig)

fig, ax = plt.subplots(figsize=(11, 5.8)); base(ax, fm)
cmap = plt.get_cmap("viridis")
for i, (y, c, r, s) in enumerate(ydiscs):
    cc = cmap(i / 10)
    ax.add_patch(plt.Circle(c, r, fill=False, color=cc, lw=2.6 if s else 1.2, ls="-" if s else "--"))
    ax.text(c[0], c[1], str(y), ha="center", va="center", fontsize=8, color=cc, fontweight="bold" if s else "normal")
ax.plot([], [], color="0.3", lw=2.6, label="seçilen boşluk (ana ayarlar)")
ax.plot([], [], color="0.3", lw=1.2, ls="--", label="seçilmeyen yılın en büyük boşluğu")
ax.plot([], [], color="#c0392b", lw=0.8, label="MTA 2026 diri fay izleri")
ax.set_aspect("equal"); ax.autoscale(); ax.set_xticks([]); ax.set_yticks([])
ax.set_title("Her yılın en kalıcı H₁ boşluğu (2015–2025) · MTA Türkiye Diri Fay Haritası 2026", fontsize=11)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig("figures/ek2_mta_yillik_en_buyuk_bosluklar.png", dpi=140); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(14, 4.4))
for ax, (src, ad) in zip(axs, [("gem", "GEM Global Active Faults"), ("mta", "MTA Türkiye Diri Fay Haritası 2026")]):
    for gg in getattr(D, "geoms", [D]):
        ax.plot(*gg.exterior.xy, color="0.6", lw=0.6)
    for gg in getattr(TR, "geoms", [TR]):
        ax.plot(*gg.exterior.xy, color="0.35", lw=0.8)
    fay_ciz(ax, FL[(src, "D")])
    for y, k, X, T, c, r, C in discs:
        ax.add_patch(plt.Circle(c, r, fill=False, color="#1f5fa8", lw=1.6)); ax.text(c[0], c[1], str(y), ha="center", va="center", fontsize=8)
    ax.set_aspect("equal"); ax.autoscale(); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{ad}: çalışma alanında {FL[(src, 'D')].uzunluk:,.0f} km".replace(",", "."), fontsize=10)
fig.tight_layout(); fig.savefig("figures/fay_verisi_gem_mta.png", dpi=140); plt.close(fig)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(res.to_string(index=False))
print(sd.groupby(["yil", "kaynak", "referans"]).p.agg(["min", "max"]).to_string())
print(yt.pivot_table(index="yil", columns=["kaynak", "referans"], values="p_ulusal").to_string())
print(yt.pivot_table(index="yil", columns=["kaynak", "referans"], values="sinif", aggfunc="first").to_string())
