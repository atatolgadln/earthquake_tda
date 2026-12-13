#!/usr/bin/env bash
# Ham AFAD dosyalarından analiz kataloğunu ve Adım 2–4 tablolarını üretir (iki çekirdekte yaklaşık 7 dakika).
# Adım 5 için önce GEM ve MTA verilerini indirin (README_sonuclar.md), sonra: python3 src/adim5_mta.py
set -e
python3 src/katalog.py
python3 src/adim2_mc.py
python3 src/adim2_gunluk_mc.py
python3 src/adim3_dbscan.py
python3 src/adim3_4_hesap.py
python3 src/adim4_tablolar.py
