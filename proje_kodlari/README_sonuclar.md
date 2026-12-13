# Adım 2–5 sonuçları (Aralık 2026)

Bu klasör, önerinin Adım 2–5'ini son kurallarla (39'ar rastgele bulut, Jung merkezi, aday üçgenler, iç dairelerle fay karşılaştırması) çalıştıran kodu ve çıktılarını içerir. Adım 1'in betiği (adim1_sentetik.py) ana klasördedir. Öğrencinin raporu öğrencinin kendi çalıştırmalarına dayanmalıdır.

## Veri hazırlığının yeniden kurulması

Ekim 2026'daki ön çalışma arşivi elde olmadığı için veri hazırlığı aynı ham AFAD dosyalarından (`data_raw/`) yeniden yazıldı (`src/hazirlik.py`, `src/mc_gk.py`, `src/katalog.py`). Ön çalışmanın altı aylık pencere tablosuyla (`tables/pilot_stage4_windows_2015_2025.csv`) denetim `tables/katalog_denetim.csv` dosyasındadır:

- Mc (MAXC+0,2, GFT90, GFT95): 22 pencerenin hepsinde ön çalışmayla aynı (`src/denetim_mc.py`).
- Artçıları ayıklanmış M ≥ 2,5 olay sayısı: her pencerede ön çalışmadan en fazla 2 olay farklı.
- Çalışma alanındaki M ≥ 1,0 olay sayısı 2015–2025'te 329.330 (ön çalışmada 328.906). Fark, yeniden çizilen alan sınırının (Natural Earth 1:110m, kıyıdan 50 km deniz) ön çalışmadakinden biraz farklı olmasından gelir; izdüşüm parametreleri de ön çalışmadakilerle aynı olmayabilir (burada lat_1 = 37°, lat_2 = 41°, lat_0 = 39°, lon_0 = 35°).

## Pazarcık kesim tarihi (10 Aralık 2026)

Öneride Pazarcık depreminden sonraki ilk hafta (6 Şubat 2023 04.17.32 – 13 Şubat 2023 00.00, TSİ) çıkarılıyor ve kesim tarihinin günlük Mc ile denetlenmesi isteniyordu. `src/adim2_gunluk_mc.py` 6 Şubat–31 Mart 2023 için her takvim günü MAXC + 0,2, GFT90 ve GFT95 hesaplar (`tables/adim2_pazarcik_gunluk_mc.csv`). Bir tahminin 2,5'i aştığı son gün 15 Şubat'tır (GFT90 = 2,6; 14 Şubat'ta GFT95 = 2,6); 16 Şubat–31 Mart arasında hiçbir tahmin 2,5'i aşmaz. Önerideki kurala göre kesim 16 Şubat 2023 00.00'a uzatıldı (`src/hazirlik.py`, PAZARCIK_SON). Bu, 2023'ten 9 ayıklanmış olay daha çıkarır (729 → 720). 2023'ün en büyük boşluğu ve bütün fay sonuçları değişmedi; tohum denetiminde 2023 boşluğu 6 çalıştırmanın 3'ü yerine 1'inde seçilir.

## Çalıştırma

```bash
pip install -r requirements.txt
(cd data_raw && sha256sum -c CHECKSUMS.txt)   # ham dosyaların denetimi
python3 adim1_sentetik.py       # Adım 1: sentetik denemeler (birkaç saniye)
bash rebuild.sh                 # katalog.py, adim2_mc.py, adim2_gunluk_mc.py, adim3_dbscan.py, adim3_4_hesap.py, adim4_tablolar.py (yaklaşık 7 dakika)
git clone https://github.com/GEMScienceTools/gem-global-active-faults.git data_external/gem_gaf
(cd data_external/gem_gaf && git checkout 56816508ad92)
python3 src/katalog.py          # analiz kataloğu ve denetim tablosu (birkaç saniye)
python3 src/adim2_mc.py         # yıllık Mc
python3 src/adim2_gunluk_mc.py  # Pazarcık sonrası günlük Mc ve kesim tarihi
python3 src/adim3_dbscan.py     # yıllık DBSCAN tablo ve haritaları
python3 src/adim3_4_hesap.py    # kalıcı homoloji ve 39'ar rastgele bulut (iki çekirdekte yaklaşık 6 dakika)
python3 src/adim4_tablolar.py   # sıra tabloları, boşluk seçimi, yıllık diyagramlar
python3 src/adim5_fay.py        # seçilen boşlukların fay karşılaştırması ve haritalar
```

## Çıktılar

| Dosya | İçerik |
|---|---|
| tables/adim2_yillik_mc.csv | Yıllık Mc, tüm alan ve dört alt bölge |
| tables/adim2_pazarcik_gunluk_mc.csv | Pazarcık sonrası günlük Mc (6 Şubat–31 Mart 2023) |
| tables/adim3_dbscan.csv, figures/adim3_dbscan_<yıl>.png | ε = 30, 40, 50 km DBSCAN |
| figures/adim3_diyagramlar.png | Yıllık H₀/H₁ kalıcılık diyagramları |
| tables/adim4_yillik_siralar.csv | Ana ayarlar (25 km, σ = 50 km): iki model × üç özet, iki yönlü kural |
| tables/adim4_duyarlilik.csv | 15/35 km eşikleri ve σ = 25/100 km |
| tables/adim4_secilen_bosluklar.csv, tables/adim4_secim_duyarlilik.csv | Seçilen boşluklar ve σ'ya göre sayıları |
| tables/adim5_fay_karsilastirma.csv, tables/adim5_aday_merkezler.csv | Fay karşılaştırması, aday merkezler, yarıçap duyarlılığı |
| figures/adim5_bosluk_<yıl>_<sıra>.png, figures/adim5_genel_harita.png | Boşluk haritaları |

GEM verisi: Styron ve Pagani (2020), Earthquake Spectra 36(1_suppl), 160–180, CC BY-SA 4.0.

## Ek denetimler

```bash
python3 src/ek1_tohum.py              # yumuşatılmış model 5 ek tohumla (iki çekirdekte yaklaşık 4 dakika)
python3 src/ek2_yillik_bosluklar.py   # her yılın en büyük boşluğu, bölgesel referans, fay karşılaştırmasında 10 tohum
```

| Dosya | İçerik |
|---|---|
| tables/ek1_tohum_secim.csv | Her yıl ve tohum için en büyük boşluğun aştığı yumuşatılmış bulut sayısı ve seçilip seçilmediği |
| tables/ek1_tohum_fay.csv | Seçilen boşlukların fay karşılaştırması, 10 tohum |
| tables/ek2_yillik_en_buyuk_bosluklar.csv, figures/ek2_yillik_en_buyuk_bosluklar.png | Her yılın en büyük boşluğu, ulusal sınıf, bölgesel referans (ek bilgi) |

Bölgesel referans ana sınıflandırmayı değiştirmez; rastgele daire merkezleri yalnızca boşluğun bulunduğu boylam bandından (32° D'nin batısı, 32–38° D, 38° D'nin doğusu) seçilir.

## MTA Türkiye Diri Fay Haritası 2026 ile karşılaştırma (10 Aralık 2026)

Veri: tdfh.mta.gov.tr → Menü → Harita (TDFH-2026) → "GeoJSON indir". İnen dosya (`TDFH_2026.geojson`, 12.966 çizgi parçası, EPSG:4326, öznitelikler FAY_TIPI, FAY_ADI, AKTIVITE, KAYMA_TURU vb.) `data_external/mta_tdfh2026/` klasörüne konur. Sayfada "Her Hakkı Saklıdır" yazdığı için dosya bu pakete konmamıştır; kullanım koşulları portalın "Yasal Bilgilendirme" bölümünden okunmalıdır. Kaynak: Elmacı, H., Kürçer, A., Özalp, S., Altuntaş, G., Avcı, H.O., Aydoğan, H., Yüce, A.A., Öztürker, A.R., Karayazı, O., Bayrak, A., Özdemir, E., Çal, Ç., Güven, C., Yalvaç, O., 2026. Türkiye Diri Fay Haritası. Maden Tetkik ve Arama Genel Müdürlüğü, Özel Yayın Serisi-60. ISBN: 978-625-8107-74-6. Ankara-Türkiye.

```bash
python3 src/adim5_mta.py   # yaklaşık 10 dakika; data_processed/ip34 (adim3_4_hesap.py çıktısı) gerekir
```

`src/fay_veri.py` fay izlerini birleştirir, alanla kırpar ve daire içindeki uzunluğu her doğru parçası için analitik olarak hesaplar (shapely kesişimiyle en fazla 0,1 km fark; GEM ile önceki p değerleri aynen elde edildi). Kurallar ve tohumlar Adım 5 ile aynıdır. Üç fay verisi ve iki referans bölge birlikte çalıştırılır:

- kaynak `gem` (önceki sonuç), `mta` (MTA 2026, bütün fay tipleri; ana sonuç), `mta123` (FAY_TIPI 4 olmadan; bu tipteki bütün çizgilerin AKTIVITE kodu "OK"tır, kodun anlamı TDFH-2026 kitabından doğrulanmalıdır);
- referans `D` (önerideki kural: rastgele daireler tamamen çalışma alanının içinde) ve `TR` (rastgele daireler tamamen Türkiye karasının içinde). İkinci referans, MTA haritasının denizde neredeyse fay göstermemesi nedeniyle eklenmiştir: çalışma alanındaki MTA fay uzunluğunun yaklaşık %2'si Türkiye kara poligonunun dışındadır (GEM'de yaklaşık %12).

Seçilen boşluklar (ana sonuç: mta, D):

| Boşluk | L (MTA) | Rastgele ortanca | p | Aday p | 0,5r / 1,5r p | Sınıf |
|---|---|---|---|---|---|---|
| 2017, Konya–Aksaray | 1546 km | 2213 km | 0,191 | 0,191–0,361 | 0,338 / 0,036 | belirgin olmayan boşluk |
| 2021, Eskişehir–Ankara | 1383 km | 1946 km | 0,244 | 0,090–0,536 | 0,084 / 0,474 | belirgin olmayan boşluk |

Sınıf, altı kaynak–referans birleşiminin 2021'de hepsinde, 2017'de beşinde "belirgin olmayan boşluk"tur; tek istisna GEM ile kara referansında 2017'dir (p = 0,043, sakin blok adayı). 2021 boşluğu GEM ile ortancadan fazla fay içerirken (p = 0,864) MTA ile ortancadan az fay içerir (p = 0,244). Yarıçap duyarlılığında bazı birleşimlerde p < 0,05 çıkar (2017 1,5r mta–D 0,036; 2021 0,5r mta–TR 0,036 ve mta123–TR 0,013). On tohumla p aralığı (mta, D): 2017 0,169–0,202; 2021 0,235–0,268.

Her yılın en büyük boşluğu: MTA verisiyle (iki referansta ve iki fay seçiminde) 11 yılın hepsi ulusal karşılaştırmada "belirgin olmayan boşluk"tur; GEM ile D referansında da öyledir, GEM ile kara referansında 2017 sakin blok adayı, 2022 konuma duyarlıdır. mta–D'de en yüksek ulusal p 2015'tedir (0,919), en düşük 2017'dedir (0,191). Bölgesel referansta (ek bilgi) 2021 boşluğu batı bandında p = 0,009 verir; ancak dairenin merkezi 31,99° D'dedir, yani bant sınırının 0,01° batısındadır, bu yüzden bu sonuç bant sınırının yerine çok duyarlıdır.

| Dosya | İçerik |
|---|---|
| tables/adim5_mta_fay_karsilastirma.csv | Seçilen boşluklar, 3 kaynak × 2 referans, aday üçgenler ve yarıçap duyarlılığı |
| tables/ek1_mta_tohum_fay.csv | Seçilen boşluklar, 10 tohum, 3 kaynak × 2 referans |
| tables/ek2_mta_yillik_en_buyuk_bosluklar.csv | Her yılın en büyük boşluğu, 3 kaynak × 2 referans, bölgesel referans |
| figures/adim5_mta_bosluk_2017_1.png, figures/adim5_mta_bosluk_2021_2.png, figures/adim5_mta_genel_harita.png | MTA fay izleriyle boşluk haritaları |
| figures/ek2_mta_yillik_en_buyuk_bosluklar.png | Her yılın en büyük boşluğu, MTA fay izleriyle |
| figures/fay_verisi_gem_mta.png | GEM ve MTA fay izleri yan yana, seçilen iki boşlukla |
