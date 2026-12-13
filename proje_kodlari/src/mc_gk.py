"""Tamamlılık büyüklüğü (Mc) ve Gardner–Knopoff (1974) artçı ayıklaması."""
import numpy as np
from scipy.spatial import cKDTree

DM = 0.1


def _bins(m):
    return np.round(np.asarray(m, float) / DM) * DM


def maxc(m):
    m = _bins(m)
    vals, cnt = np.unique(m, return_counts=True)
    return float(vals[np.argmax(cnt)])


def b_mle(m, mc):
    m = _bins(m); m = m[m >= mc - 1e-9]
    return np.log10(np.e) / (m.mean() - (mc - DM / 2)), len(m)


def gft(m, level):
    """Wiemer ve Wyss (2000) uyum iyiliği: R >= level olan en küçük Mc."""
    m = _bins(m)
    for mc in np.round(np.arange(m.min(), m.max(), DM), 1):
        b, n = b_mle(m, mc)
        if n < 50:
            break
        a = np.log10(n) + b * mc
        edges = np.round(np.arange(mc, m.max() + DM / 2, DM), 1)
        obs = np.array([(m >= e - 1e-9).sum() for e in edges], float)   # birikimli gözlenen sayılar
        syn = 10 ** (a - b * edges)                                      # birikimli GR beklentisi
        R = 100 - 100 * np.abs(obs - syn).sum() / obs.sum()
        if R >= level:
            return float(mc)
    return np.nan


def mc_summary(m):
    m = np.asarray(m, float)
    if len(m) < 50:
        return {"n": len(m), "MAXC+0.2": np.nan, "GFT90": np.nan, "GFT95": np.nan}
    return {"n": len(m), "MAXC+0.2": round(maxc(m) + 0.2, 1), "GFT90": gft(m, 90), "GFT95": gft(m, 95)}


def gk_windows(M):
    M = np.asarray(M, float)
    d = 10 ** (0.1238 * M + 0.983)                                   # km
    t = np.where(M >= 6.5, 10 ** (0.032 * M + 2.7389), 10 ** (0.5409 * M - 0.547))  # gün
    return d, t


def decluster(x, y, t_days, M, foreshocks=False):
    """Büyükten küçüğe: bağımsız kalan her olayın penceresindeki (uzaklık <= d(M), 0 <= dt <= T(M);
    foreshocks=True ise |dt| <= T(M)) daha küçük ya da eşit büyüklükteki henüz atanmamış olaylar
    bağımlı sayılır. Ana şok True döner. Ön çalışmanın analiz kataloğu (main_af) yalnızca artçıları ayıklar."""
    x, y, t_days, M = map(np.asarray, (x, y, t_days, M))
    order = np.lexsort((t_days, -M))                                # büyüklük azalan, eşitlikte zamana göre
    tree = cKDTree(np.c_[x, y])
    d, T = gk_windows(M)
    main = np.ones(len(M), bool)
    assigned = np.zeros(len(M), bool)
    for i in order:
        if assigned[i]:
            continue
        assigned[i] = True
        nb = np.array(tree.query_ball_point([x[i], y[i]], d[i]), int)
        nb = nb[~assigned[nb]]
        if len(nb) == 0:
            continue
        dt = t_days[nb] - t_days[i]
        win = (np.abs(dt) <= T[i]) if foreshocks else ((dt >= 0) & (dt <= T[i]))
        nb = nb[win & (M[nb] <= M[i])]
        main[nb] = False
        assigned[nb] = True
    return main
