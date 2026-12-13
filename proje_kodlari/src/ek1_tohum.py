"""Ek denetim 1 · Tohum duyarlılığı.
(a) Her yıl için yumuşatılmış model (sigma = 50 km) 5 farklı tohumla daha 39'ar bulutla yeniden üretilir;
    en kalıcı boşluğun kaç bulutun en büyüğünü aştığı ve seçilip seçilmediği (>= 38/39) tohum başına yazılır.
(b) Seçilen boşlukların fay karşılaştırması (1000 iç daire) 10 farklı tohumla tekrarlanır.
Çıktılar: tables/ek1_tohum_secim.csv, tables/ek1_tohum_fay.csv
"""
import sys, pickle, glob
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
from multiprocessing import Pool
from adim3_4_hesap import smoothed, h1_pers

SEEDS = [1, 2, 3, 4, 5]


def run(args):
    y, k = args
    r = pickle.load(open(f"data_processed/ip34/year_{y}.pkl", "rb"))
    X, pmax = r["X"], r["p_real"].max()
    rng = np.random.default_rng([y, 777, k])
    smax = np.array([h1_pers(smoothed(X, rng, 50.0)).max() for _ in range(39)])
    return {"yil": y, "tohum": f"ek{k}", "en_kalici_km": round(float(pmax), 1), "asilan_bulut": int((smax < pmax).sum()),
            "secildi": bool((smax < pmax).sum() >= 38)}


if __name__ == "__main__":
    rows = []
    for f in sorted(glob.glob("data_processed/ip34/year_*.pkl")):
        r = pickle.load(open(f, "rb"))
        smax = np.array([d["max"] for d in r["smoothed50"]]); pmax = r["p_real"].max()
        rows.append({"yil": r["year"], "tohum": "ana", "en_kalici_km": round(float(pmax), 1),
                     "asilan_bulut": int((smax < pmax).sum()), "secildi": bool((smax < pmax).sum() >= 38)})
    jobs = [(y, k) for y in range(2015, 2026) for k in SEEDS]
    with Pool(2) as pool:
        rows += pool.map(run, jobs)
    t = pd.DataFrame(rows)
    t.to_csv("tables/ek1_tohum_secim.csv", index=False)
    print(t.pivot(index="yil", columns="tohum", values="asilan_bulut").to_string())
    print(t.groupby("yil").secildi.sum().to_string())
