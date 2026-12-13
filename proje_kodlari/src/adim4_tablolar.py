"""Adım 4 · Rastgele modellerle karşılaştırma tabloları, boşluk seçimi ve yıllık diyagram şekli.
Girdi: data_processed/ip34/year_<yıl>.pkl (adim3_4_hesap.py)
Çıktılar:
  tables/adim4_yillik_siralar.csv     ana ayarlar (25 km, sigma = 50 km): iki model x üç özet, iki yönlü kural
  tables/adim4_duyarlilik.csv          15/35 km eşikleri ve sigma = 25/100 km
  tables/adim4_secilen_bosluklar.csv   ana ayarlarla seçilen boşluklar (39 yumuşatılmış en büyüğün en az 38'ini aşan)
  tables/adim4_secim_duyarlilik.csv    sigma = 25/100 km ile seçilen boşluk sayıları
  figures/adim3_diyagramlar.png        yıllık H0/H1 kalıcılık diyagramları
"""
import sys, pickle, glob
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = {}
for f in sorted(glob.glob("data_processed/ip34/year_*.pkl")):
    r = pickle.load(open(f, "rb")); R[r["year"]] = r
N = 39


def rank(real, vals):
    vals = np.asarray(vals)
    below, above = int((vals < real).sum()), int((vals > real).sum())
    flag = "hepsinden küçük" if above == N else ("hepsinden büyük" if below == N else "")
    return below, above, flag


def real_summ(p, thr):
    return {"n_gt": int((p > thr).sum()), "total": float(p.sum()), "max": float(p.max())}


rows, sens = [], []
for y, r in R.items():
    p = r["p_real"]
    for model, key in [("düzgün", "uniform"), ("yumuşatılmış (σ = 50 km)", "smoothed50")]:
        rs = real_summ(p, 25.0)
        for s, col in [("n_gt", "n_gt25"), ("total", "total"), ("max", "max")]:
            b, a, fl = rank(rs[s], [d[col] for d in r[key]])
            rows.append({"yil": y, "n": r["n"], "model": model, "ozet": {"n_gt": "25 km'yi aşan H1 sayısı", "total": "toplam H1 kalıcılığı", "max": "en büyük H1 kalıcılığı"}[s],
                         "gercek": round(rs[s], 1), "rastgele_ortanca": round(float(np.median([d[col] for d in r[key]])), 1),
                         "kucuk_olan": b, "buyuk_olan": a, "sira_disi": fl})
    # duyarlılık: eşik 15/35 (iki model, özellik sayısı)
    for thr in (15, 35):
        for model, key in [("düzgün", "uniform"), ("yumuşatılmış (σ = 50 km)", "smoothed50")]:
            b, a, fl = rank(int((p > thr).sum()), [d[f"n_gt{thr}"] for d in r[key]])
            sens.append({"yil": y, "ayar": f"eşik {thr} km", "model": model, "ozet": f"{thr} km'yi aşan H1 sayısı",
                         "gercek": int((p > thr).sum()), "kucuk_olan": b, "buyuk_olan": a, "sira_disi": fl})
    # duyarlılık: sigma 25/100 (üç özet, eşik 25)
    for sg in (25, 100):
        rs = real_summ(p, 25.0)
        for s, col in [("n_gt", "n_gt25"), ("total", "total"), ("max", "max")]:
            b, a, fl = rank(rs[s], [d[col] for d in r[f"smoothed{sg}"]])
            sens.append({"yil": y, "ayar": f"σ = {sg} km", "model": f"yumuşatılmış (σ = {sg} km)",
                         "ozet": {"n_gt": "25 km'yi aşan H1 sayısı", "total": "toplam H1 kalıcılığı", "max": "en büyük H1 kalıcılığı"}[s],
                         "gercek": round(rs[s], 1), "kucuk_olan": b, "buyuk_olan": a, "sira_disi": fl})

t = pd.DataFrame(rows); t.to_csv("tables/adim4_yillik_siralar.csv", index=False)
s = pd.DataFrame(sens); s.to_csv("tables/adim4_duyarlilik.csv", index=False)

# boşluk seçimi
sel, selsens = [], []
for y, r in R.items():
    h1 = r["dgms"][1]; p = h1[:, 1] - h1[:, 0]
    for sg in (50, 25, 100):
        smax = np.array([d["max"] for d in r[f"smoothed{sg}"]])
        idx = [i for i in np.argsort(-p) if (smax < p[i]).sum() >= N - 1]
        if sg == 50:
            for i in idx:
                sel.append({"yil": y, "dogum_km": round(float(h1[i, 0]), 2), "olum_km": round(float(h1[i, 1]), 2),
                            "kalicilik_km": round(float(p[i]), 2), "asilan_bulut": int((smax < p[i]).sum()),
                            "yumusatilmis_en_buyuk_ortanca": round(float(np.median(smax)), 1)})
        selsens.append({"yil": y, "sigma_km": sg, "secilen_sayisi": len(idx),
                        "en_kalici_asilan": int((smax < p.max()).sum())})
pd.DataFrame(sel).to_csv("tables/adim4_secilen_bosluklar.csv", index=False)
pd.DataFrame(selsens).to_csv("tables/adim4_secim_duyarlilik.csv", index=False)

# yıllık diyagramlar
ys = sorted(R)
fig, axs = plt.subplots(3, 4, figsize=(16, 12))
for ax, y in zip(axs.flat, ys):
    dg = R[y]["dgms"]; h0 = dg[0][np.isfinite(dg[0][:, 1])]; h1 = dg[1]
    m = max(h0[:, 1].max(), h1[:, 1].max()) * 1.05
    ax.plot([0, m], [0, m], color="0.6", lw=1)
    ax.scatter(h0[:, 0], h0[:, 1], s=6, label="H₀")
    ax.scatter(h1[:, 0], h1[:, 1], s=10, marker="^", label="H₁")
    ax.set_xlim(0, m); ax.set_ylim(0, m); ax.set_aspect("equal")
    ax.set_title(f"{y} (n = {R[y]['n']})", fontsize=10); ax.set_xlabel("doğum (km)"); ax.set_ylabel("ölüm (km)")
axs.flat[0].legend(loc="lower right")
for ax in list(axs.flat)[len(ys):]:
    ax.axis("off")
fig.tight_layout(); fig.savefig("figures/adim3_diyagramlar.png", dpi=130); plt.close(fig)

print(t.pivot_table(index="yil", columns=["model", "ozet"], values="sira_disi", aggfunc="first").to_string())
print(pd.DataFrame(sel).to_string(index=False))
print(pd.DataFrame(selsens).pivot(index="yil", columns="sigma_km", values="secilen_sayisi").to_string())
