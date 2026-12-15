"""Adım 1 (İP1) · Sentetik denemeler.

Önerideki üç sentetik bulut (gürültülü çember, iki küme, düzgün dağılımlı noktalar) için:
  1. Ripser ile H0 ve H1 kalıcılık diyagramları; çemberde tek baskın H1 özelliği.
  2. H0 ölüm değerleri ile tek bağlantılı kümelemenin birleşme yüksekliklerinin karşılaştırılması.
  3. min_samples = 1 için DBSCAN kümeleri ile d(x, y) <= eps grafiğinin bağlantılı bileşenlerinin
     beş eps değerinde karşılaştırılması. eps değerleri, grafiğin 50, 10, 5, 2 ve 1 bileşene ayrıldığı
     birleşme yükseklikleridir; her biri iki nokta arasındaki gerçek bir uzaklığa tam eşittir, böylece
     sınır durumu (uzaklık = eps) da sınanır.

Bulutlar bu dosyanın içinde üretilir (tohum 2026, birim km, 100 x 100 km'lik kare). Üretici
fonksiyonlar arşivdeki src/synthetic.py ile aynıdır ve rastgele sayılar aynı sırayla çekildiği için
bulutlar kod rehberindeki Adım 1 kodunun kullandığı bulutlarla birebir aynıdır.

Çalıştırma:  python3 adim1_sentetik.py   (arşivin ana klasöründen çalıştırılırsa çıktılar arşivin
tables/ ve figures/ klasörlerine yazılır; arşivdeki hiçbir dosyanın üzerine yazmaz)
Çıktılar:
  tables/adim1_sentetik.csv
  figures/adim1_bulutlar.png, figures/adim1_diyagramlar.png, figures/adim1_h0_birlesme.png,
  figures/adim1_dbscan_kumeler.png (min_samples = 1 için DBSCAN kümeleri, grafiğin 10 ve 2 bileşene ayrıldığı ε'larda)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ripser import ripser
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score


def duzgun(rng, n=300):
    """Karenin içinde düzgün dağılımlı n nokta."""
    return rng.uniform(0, 100, size=(n, 2))


def iki_kume(rng, n=300, sd=5.0):
    """Merkezleri (25, 50) ve (75, 50) olan, standart sapması sd km'lik iki normal dağılımdan n/2'şer nokta."""
    a = rng.normal([25, 50], sd, size=(n // 2, 2))
    b = rng.normal([75, 50], sd, size=(n - n // 2, 2))
    return np.vstack([a, b])


def gurultulu_cember(rng, n=200, r=30.0, sd=2.0):
    """Merkezi (50, 50), yarıçapı r km olan çember üzerinde n nokta; her koordinata sd km gürültü."""
    t = rng.uniform(0, 2 * np.pi, n)
    pts = np.array([50.0, 50.0]) + r * np.c_[np.cos(t), np.sin(t)]
    return pts + rng.normal(0, sd, size=(n, 2))


def uc_bulut(seed=2026):
    """Önerideki üç bulut. Sıra src/synthetic.py'deki all_clouds ile aynıdır (düzgün, iki küme, çember),
    bu yüzden aynı tohumla aynı noktalar çıkar."""
    rng = np.random.default_rng(seed)
    X_duzgun = duzgun(rng)
    X_iki = iki_kume(rng)
    X_cember = gurultulu_cember(rng)
    return {"Gürültülü çember": X_cember, "İki küme": X_iki, "Düzgün noktalar": X_duzgun}


Path("tables").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)

bulutlar = uc_bulut(seed=2026)
ADLAR = {k: k for k in bulutlar}

satirlar, diyagramlar, h0_ciftleri = [], {}, {}
for ad, X in bulutlar.items():
    dgms = ripser(X, maxdim=1)["dgms"]
    diyagramlar[ad] = dgms

    # 1. H1: en kalıcı iki özellik
    h1 = dgms[1]
    p1 = np.sort(h1[:, 1] - h1[:, 0])[::-1] if len(h1) else np.array([0.0])
    ilk_iki = np.r_[p1, 0.0][:2]

    # 2. H0 ölümleri = tek bağlantılı birleşme yükseklikleri
    h0 = dgms[0][:, 1]
    h0 = np.sort(h0[np.isfinite(h0)])                 # ölümü sonsuz olan noktayı çıkar
    yuk = np.sort(linkage(pdist(X), method="single")[:, 2])
    h0_ciftleri[ad] = (yuk, h0)
    h0_esit = bool(len(h0) == len(yuk) and np.allclose(h0, yuk, rtol=1e-5, atol=1e-4))
    h0_fark = float(np.max(np.abs(h0 - yuk))) if len(h0) == len(yuk) else np.nan

    # 3. DBSCAN (min_samples = 1) = d <= eps grafiğinin bileşenleri, beş eps değerinde
    D = squareform(pdist(X))
    for c in [50, 10, 5, 2, 1]:                       # eps = c bileşen bırakan birleşme yüksekliği
        eps = yuk[-c]
        k, bilesen = connected_components(D <= eps, directed=False)
        etiket = DBSCAN(eps=eps * (1 + 1e-9), min_samples=1).fit(X).labels_
        ayni = bool(adjusted_rand_score(bilesen, etiket) == 1.0 and etiket.max() + 1 == k)
        satirlar.append({"bulut": ADLAR[ad], "n": len(X), "hedef_bilesen": c, "eps_km": round(float(eps), 4),
                         "bilesen_sayisi": int(k), "dbscan_kume_sayisi": int(etiket.max() + 1),
                         "dbscan_esit_bilesen": ayni, "h0_esit_birlesme": h0_esit,
                         "h0_en_buyuk_fark": h0_fark,
                         "h1_en_kalici_1": round(float(ilk_iki[0]), 1), "h1_en_kalici_2": round(float(ilk_iki[1]), 1)})

tablo = pd.DataFrame(satirlar)
tablo.to_csv("tables/adim1_sentetik.csv", index=False)

# Kısa özet
for ad in ADLAR.values():
    t = tablo[tablo.bulut == ad]
    print(f"{ad:16s} n={t.n.iloc[0]}  H0=birleşme: {t.h0_esit_birlesme.iloc[0]} "
          f"(en büyük fark {t.h0_en_buyuk_fark.iloc[0]:.1e})  "
          f"DBSCAN=bileşen (5 eps): {t.dbscan_esit_bilesen.all()}  "
          f"en kalıcı iki H1: {t.h1_en_kalici_1.iloc[0]}, {t.h1_en_kalici_2.iloc[0]}")

# Şekil 1: bulutlar
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, (ad, X) in zip(ax, bulutlar.items()):
    a.scatter(X[:, 0], X[:, 1], s=6, color="0.2")
    a.set_title(ADLAR[ad]); a.set_aspect("equal"); a.set_xlabel("km"); a.set_ylabel("km")
fig.tight_layout(); fig.savefig("figures/adim1_bulutlar.png", dpi=150); plt.close(fig)

# Şekil 2: kalıcılık diyagramları
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, (ad, dgms) in zip(ax, diyagramlar.items()):
    h0 = dgms[0][np.isfinite(dgms[0][:, 1])]
    ust = max(h0[:, 1].max(), dgms[1][:, 1].max() if len(dgms[1]) else 0) * 1.05
    a.plot([0, ust], [0, ust], color="0.6", lw=1)
    a.scatter(h0[:, 0], h0[:, 1], s=10, label="H₀")
    if len(dgms[1]):
        a.scatter(dgms[1][:, 0], dgms[1][:, 1], s=14, marker="^", label="H₁")
    a.set_xlim(0, ust); a.set_ylim(0, ust); a.set_aspect("equal")
    a.set_title(ADLAR[ad]); a.set_xlabel("doğum (km)"); a.set_ylabel("ölüm (km)"); a.legend(loc="lower right")
fig.tight_layout(); fig.savefig("figures/adim1_diyagramlar.png", dpi=150); plt.close(fig)

# Şekil 3: H0 ölümleri ile birleşme yükseklikleri
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, (ad, (yuk, h0)) in zip(ax, h0_ciftleri.items()):
    a.scatter(yuk, h0, s=8)
    m = max(yuk.max(), h0.max()) * 1.05
    a.plot([0, m], [0, m], color="0.6", lw=1)
    a.set_title(ADLAR[ad]); a.set_xlabel("tek bağlantılı birleşme yüksekliği (km)"); a.set_ylabel("H₀ ölüm değeri (km)")
fig.tight_layout(); fig.savefig("figures/adim1_h0_birlesme.png", dpi=150); plt.close(fig)
# Şekil 4: DBSCAN kümeleri (min_samples = 1), grafiğin 10 ve 2 bileşene ayrıldığı ε'larda
fig, ax = plt.subplots(2, 3, figsize=(12, 8))
renk = plt.get_cmap("tab10")
for j, (ad, X) in enumerate(bulutlar.items()):
    yuk = h0_ciftleri[ad][0]
    for i, c in enumerate([10, 2]):
        eps = yuk[-c]
        etiket = DBSCAN(eps=eps * (1 + 1e-9), min_samples=1).fit(X).labels_
        a = ax[i, j]
        for k in range(etiket.max() + 1):
            m = etiket == k
            a.scatter(X[m, 0], X[m, 1], s=8 if m.sum() > 1 else 40, marker="o" if m.sum() > 1 else "x", color=renk(k % 10))
        a.set_title(f"{ADLAR[ad]}: ε = {eps:.2f} km, {etiket.max() + 1} küme", fontsize=10)
        a.set_aspect("equal"); a.set_xlabel("km"); a.set_ylabel("km")
fig.suptitle("DBSCAN kümeleri (min_samples = 1); her renk bir küme, × tek noktalık küme", fontsize=11)
fig.tight_layout(); fig.savefig("figures/adim1_dbscan_kumeler.png", dpi=150); plt.close(fig)
print("Yazıldı: tables/adim1_sentetik.csv, figures/adim1_bulutlar.png, figures/adim1_diyagramlar.png, figures/adim1_h0_birlesme.png, figures/adim1_dbscan_kumeler.png")
