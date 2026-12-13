"""Adım 3–4 · Yıllık kalıcı homoloji ve rastgele modeller (ağır hesap; sonuçları data_processed/ip34/ altına yazar).

Her yıl (2015–2025, artçıları ayıklanmış M >= 2,5, çalışma alanı):
  * Ripser ile gerçek bulutun H0/H1 diyagramları;
  * 39 düzgün dağılımlı bulut ve 39 yumuşatılmış bulut (sigma = 50 km)  -- tohum: yılın kendisi,
    önce 39 düzgün sonra 39 yumuşatılmış (kod rehberindeki Adım 4 koduyla aynı sıra);
  * duyarlılık için 39'ar yumuşatılmış bulut daha: sigma = 25 ve 100 km (tohum: yıl*1000 + sigma).
Her bulut için 15, 25, 35 km eşiklerinde H1 özellik sayısı, toplam H1 kalıcılığı ve en büyük H1 kalıcılığı saklanır.
Çalıştırma: python3 src/adim3_4_hesap.py   (iki çekirdekte yaklaşık 15–20 dakika)
"""
import sys, os, pickle, time
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
from multiprocessing import Pool
from ripser import ripser
from shapely import contains_xy
import hazirlik as hz

N_REP, THRS, SIGMAS = 39, (15.0, 25.0, 35.0), (25.0, 50.0, 100.0)
D = hz.DOMAIN
OUT = "data_processed/ip34"


def uniform_in_domain(n, rng):
    minx, miny, maxx, maxy = D.bounds
    out = np.empty((0, 2))
    while len(out) < n:
        P = np.c_[rng.uniform(minx, maxx, 3 * n), rng.uniform(miny, maxy, 3 * n)]
        out = np.vstack([out, P[contains_xy(D, P[:, 0], P[:, 1])]])
    return out[:n]


def smoothed(X, rng, sigma):
    out = np.empty((0, 2))
    while len(out) < len(X):
        P = X[rng.integers(0, len(X), 2 * len(X))] + rng.normal(0, sigma, (2 * len(X), 2))
        out = np.vstack([out, P[contains_xy(D, P[:, 0], P[:, 1])]])
    return out[:len(X)]


def h1_pers(X):
    h1 = ripser(X, maxdim=1)["dgms"][1]
    return h1[:, 1] - h1[:, 0]


def summ(p):
    return {**{f"n_gt{int(t)}": int((p > t).sum()) for t in THRS}, "total": float(p.sum()), "max": float(p.max())}


def run_year(y):
    t0 = time.time()
    pts = pd.read_csv("data_processed/analysis_points_M2.5.csv")
    X = pts[(pts.year == y) & pts.main_af][["x_km", "y_km"]].values
    dg = ripser(X, maxdim=1)["dgms"]
    res = {"year": y, "n": len(X), "X": X, "dgms": dg, "p_real": dg[1][:, 1] - dg[1][:, 0]}
    rng = np.random.default_rng(y)
    res["uniform"] = [summ(h1_pers(uniform_in_domain(len(X), rng))) for _ in range(N_REP)]
    res["smoothed50"] = [summ(h1_pers(smoothed(X, rng, 50.0))) for _ in range(N_REP)]
    for s in (25.0, 100.0):
        r2 = np.random.default_rng(y * 1000 + int(s))
        res[f"smoothed{int(s)}"] = [summ(h1_pers(smoothed(X, r2, s))) for _ in range(N_REP)]
    res["sec"] = time.time() - t0
    with open(f"{OUT}/year_{y}.pkl", "wb") as f:
        pickle.dump(res, f)
    return y, len(X), round(res["sec"], 1)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    years = [y for y in range(2015, 2026) if not os.path.exists(f"{OUT}/year_{y}.pkl")]
    with Pool(2) as pool:
        for r in pool.imap_unordered(run_year, years):
            print("bitti", r, flush=True)
