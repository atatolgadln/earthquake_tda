# Türkiye Depremselliğindeki Sessiz Bölgelerin Kalıcı Homoloji ile İncelenmesi

[![TÜBİTAK 2209-A](https://img.shields.io/badge/T%C3%9CB%C4%B0TAK-2209--A-C44536?style=flat-square)](https://www.tubitak.gov.tr/)
[![Python 3.13](https://img.shields.io/badge/Python-3.13-2E6F9E?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![TDA · Ripser & GUDHI](https://img.shields.io/badge/TDA-Ripser%20%7C%20GUDHI-1C2838?style=flat-square)](https://ripser.scikit-tda.org/)
[![AFAD 2015–2025](https://img.shields.io/badge/Veri-AFAD%202015--2025-2A8C7A?style=flat-square)](https://deprem.afad.gov.tr/event-catalog)

> **İzmir Ekonomi Üniversitesi · Matematik Bölümü · TÜBİTAK 2209-A Lisans Araştırma Projesi**  
> Türkiye'nin 2015–2025 dönemi AFAD deprem kataloğundaki ($M \ge 2.5$, artçıları ayıklanmış) olağandışı sessiz bölgelerin **1-boyutlu Vietoris–Rips kalıcı homolojisi ($H_1$)**, **Monte Carlo rastgele modelleri** ve **diri fay haritaları (GEM & MTA TDFH-2026)** ile incelenmesi.

---

## Temel Bulgular

| Soru | Yöntem | Ana Sonuç |
|---|---|---|
| **1. Deprem haritaları rastgele mi?** | Her yıl için 39 düzgün (uniform) rastgele bulut | 11 yılın **tamamında** $H_1 > 25\text{ km}$ sayısı ve toplam $H_1$ kalıcılığı tüm düzgün bulutlardan küçük; **7 yılda** en büyük boşluk tüm düzgün bulutlardan büyük (belirgin kümelenme). |
| **2. Yoğunluk korunduğunda hangi boşluklar olağandışı?** | Her yıl için 39 yumuşatılmış bulut ($\sigma = 50\text{ km}$), $\ge 38/39$ kuralı | Yalnızca **2017** (**153.3 km**, Konya–Aksaray) ve **2021** (**144.3 km**, Eskişehir–Ankara) boşlukları 39 bulutun tamamını aşar (`39/39`). |
| **3. Seçilen boşluklar fay açısından fakir mi, zengin mi?** | Ölüm üçgeni + Jung çemberi ($r = d/\sqrt{3}$), 1000 rastgele daire | **GEM:** 2017 $p = 0.086$, 2021 $p = 0.864$ · **MTA 2026:** 2017 $p = 0.191$, 2021 $p = 0.244$. Ana ayarlarda her iki boşluk da **"belirgin olmayan boşluk"** sınıfındadır. |

<p align="center">
  <img src="proje_kodlari/figures/adim5_genel_harita.png" alt="Seçilen 2017 ve 2021 boşlukları genel harita" width="92%">
  <br>
  <sub><em>Seçilen iki olağandışı boşluğun (2017 Konya–Aksaray, r = 146.2 km; 2021 Eskişehir–Ankara, r = 132.4 km) çalışma alanındaki konumları ve GEM diri fay izleri.</em></sub>
</p>

---

## Analiz Akışı (Adım 1–5)

1. **Adım 1 — Sentetik Denemeler (`proje_kodlari/adim1_sentetik.py`):** Gürültülü çember ($n=200$), iki Gauss kümesi ($n=300$) ve düzgün nokta bulutu ($n=300$) üzerinde $H_0$ ölüm değerlerinin tek bağlantılı kümeleme birleşme yüksekliklerine eşitliği (maksimum fark $\le 2.7 \times 10^{-7}\text{ km}$) ve `min_samples = 1` DBSCAN kümelerinin Rips bileşenleriyle birebir örtüştüğü doğrulanır.
2. **Adım 2 — Katalog, $M_c$ ve Pazarcık Kesimi (`src/katalog.py`, `src/adim2_mc.py`, `src/adim2_gunluk_mc.py`):**
   - Çalışma alanı $D$: Türkiye kara alanı + kıyıdan 50 km deniz (Natural Earth 1:110m, Lambert konformal konik izdüşüm, km).
   - 2015–2025 arası $M \ge 1.0$ **329.330** olay; yıllık ve alt bölgesel $M_c \le 2.0$ (`MAXC+0.2`, `GFT90`, `GFT95`).
   - Gardner–Knopoff (1974) artçı ayıklaması (2012–2014 $M \ge 4$ ön dönem verisiyle) ve günlük $M_c$ denetimiyle uzatılan Pazarcık kesimi (**6 Şubat 2023 04:17 – 16 Şubat 2023 00:00 TSİ**) sonrası toplam **7.777** olay (yıllık **625–800**).
3. **Adım 3 — Yıllık DBSCAN & Kalıcı Homoloji (`src/adim3_dbscan.py`, `src/adim3_4_hesap.py`):**
   - $\varepsilon = 30, 40, 50\text{ km}$ (`min_samples = 5`) için yıllık küme sayıları ve gürültü oranları.
   - Her yılın tam nokta bulutu üzerinde `Ripser` ile $H_0$ ve $H_1$ diyagramları.
4. **Adım 4 — Rastgele Modeller ve Boşluk Seçimi (`src/adim4_tablolar.py`, `src/ek1_tohum.py`):**
   - 39 düzgün ve 39 yumuşatılmış ($\sigma = 50\text{ km}$) bulut; duyarlılık için $15 / 35\text{ km}$ eşikleri, $\sigma = 25 / 100\text{ km}$ ve 5 ek tohum (toplam 6 çalıştırma: `2021` **6/6**, `2017` **5/6**).
5. **Adım 5 — Diri Fay Karşılaştırması (`src/adim5_fay.py`, `src/ek2_yillik_bosluklar.py`, `src/adim5_mta.py`):**
   - `GUDHI` ölüm üçgeni + **Jung teoremi** en küçük çevreleyen çember merkezi ($r = d/\sqrt{3}$) ve tüm aday üçgenler (2017: 16, 2021: 9).
   - 1000 rastgele daireye göre fay uzunluğu orta sıra yüzdeliği $p$ ($p < 0.05$: *sakin blok adayı*, $p > 0.95$: *sessiz fay bölgesi adayı*, arası: *belirgin olmayan boşluk*).

---

## Seçilen Boşluklar — Özet Tablo

| Yıl & Bölge | Merkez | $r$ (km) | Kalıcılık (km) | GEM $L$ / Ortanca (km) | GEM $p$ (10 tohum) | MTA 2026 $L$ / Ortanca (km) | MTA $p$ | Sınıf |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **2017** Konya–Aksaray | 38.09° K, 33.77° D | 146.2 | **153.3** | 1131.9 / 1620.6 | **0.086** (`0.079–0.103`) | 1546 / 2213 | **0.191** | belirgin olmayan |
| **2021** Eskişehir–Ankara | 39.75° K, 31.99° D | 132.4 | **144.3** | 1650.8 / 1369.6 | **0.864** (`0.848–0.877`) | 1383 / 1946 | **0.244** | belirgin olmayan |

<p align="center">
  <img src="proje_kodlari/figures/adim5_bosluk_2017_1.png" alt="2017 Konya-Aksaray boşluğu" width="47%">
  <img src="proje_kodlari/figures/adim5_bosluk_2021_2.png" alt="2021 Eskişehir-Ankara boşluğu" width="47%">
</p>

> Ekim 2026 ön çalışma arşivi ile Aralık 2026 final kod çıktılarının ayrıntılı yıl bazlı karşılaştırması için bkz. [`Onceki_ve_Yeni_Ciktilar_Karsilastirma.pdf`](Onceki_ve_Yeni_Ciktilar_Karsilastirma.pdf).

---

## Depo Yapısı

```text
earthquake_tda/
├── proje_kodlari/                       # Final analiz paketi (Aralık 2026, Adım 1–5 + Ek 1–2)
│   ├── adim1_sentetik.py                # Adım 1: Sentetik bulutlar, H0=tek bağlantılı, DBSCAN=bileşen
│   ├── rebuild.sh                       # Adım 2–4 uçtan uca üretim betiği
│   ├── requirements.txt                 # Sabitlenmiş paket sürümleri (geopandas==0.14.4 dahil)
│   ├── README_sonuclar.md               # Yöntem notları ve MTA 2026 karşılaştırma özeti
│   ├── src/                             # katalog, adim2_*, adim3_*, adim4_*, adim5_*, ek1/ek2
│   ├── tables/                          # Üretilen 15 CSV sonuç tablosu
│   └── figures/                         # Üretilen 20 PNG grafik ve harita
├── data_raw/                            # Ham AFAD katalog CSV dosyaları + SHA-256 CHECKSUMS.txt
├── src/                                 # Ön çalışma arşivi betikleri (Ekim 2026)
├── tables/ & figures/ & reports/        # Ön çalışma çıktıları ve tarihli karar kaydı (decisions_log.md)
└── Onceki_ve_Yeni_Ciktilar_Karsilastirma.pdf  # Ön çalışma vs. final çıktı karşılaştırma raporu (5 sayfa)
```

---

## Yeniden Üretme (Kurulum & Çalıştırma)

> **Not:** Çalışma alanı sınırı `geopandas==0.14.4` içindeki `naturalearth_lowres` veri setini kullanır; sürümü sabit tutmak önerilir.

```bash
# 1. Sanal ortam ve bağımlılıklar
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r proje_kodlari/requirements.txt

# 2. Ham AFAD dosyalarını proje_kodlari/data_raw/ içine kopyala ve doğrula
cp data_raw/afad_*_raw.csv proje_kodlari/data_raw/
cp tables/stage4_windows_2015_2025.csv proje_kodlari/tables/pilot_stage4_windows_2015_2025.csv
cd proje_kodlari
(cd data_raw && sha256sum -c CHECKSUMS.txt)

# 3. Adım 1–4'ü çalıştır (~3–7 dakika)
mkdir -p data_processed
python adim1_sentetik.py
bash rebuild.sh

# 4. Adım 5 (GEM diri fay haritası) ve ek denetimler
git clone https://github.com/GEMScienceTools/gem-global-active-faults.git data_external/gem_gaf
(cd data_external/gem_gaf && git checkout 56816508ad92)
python src/adim5_fay.py
python src/ek1_tohum.py
python src/ek2_yillik_bosluklar.py
```

### MTA Türkiye Diri Fay Haritası 2026 (`adim5_mta.py`)
Telif koşulları nedeniyle MTA'nın GeoJSON dosyası depoda yer almaz. [tdfh.mta.gov.tr](https://tdfh.mta.gov.tr) → **Harita (TDFH-2026)** → **GeoJSON indir** adımıyla `TDFH_2026.geojson` dosyasını `proje_kodlari/data_external/mta_tdfh2026/` altına yerleştirdikten sonra çalıştırabilirsiniz:

```bash
python src/adim5_mta.py
```

---

## Veri Kaynakları ve Atıf

- **AFAD Deprem Kataloğu (2015–2025):** [deprem.afad.gov.tr/event-catalog](https://deprem.afad.gov.tr/event-catalog)
- **GEM Global Active Faults:** Styron, R. & Pagani, M. (2020), *Earthquake Spectra*, 36(1_suppl), 160–180 (CC BY-SA 4.0, commit `56816508ad92`)
- **MTA TDFH-2026:** Elmacı, H. vd. (2026), *Türkiye Diri Fay Haritası*, Maden Tetkik ve Arama Genel Müdürlüğü, Özel Yayın Serisi-60, ISBN 978-625-8107-74-6
