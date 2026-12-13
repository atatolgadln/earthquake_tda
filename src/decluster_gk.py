"""Gardner-Knopoff (1974) window declustering.
Window fits (as commonly used, e.g. van Stiphout et al. 2012, CORSSA):
  L(M) = 10**(0.1238*M + 0.983) km
  T(M) = 10**(0.032*M + 2.7389) days if M >= 6.5 else 10**(0.5409*M - 0.547) days
Algorithm (largest-first): events are visited in decreasing magnitude; an event not yet flagged as
dependent becomes a mainshock, and every not-yet-assigned smaller-or-equal event inside its
space-time window is flagged as its dependent. By default only the window AFTER the mainshock is
used (aftershocks); fs_time_prop > 0 also removes foreshocks within fs_time_prop*T before it.
Known limitation: the circular window is centred on the epicentre, so aftershocks along a long rupture
(e.g. M~7.8, rupture of a few hundred km) beyond L(M) are not captured."""
import numpy as np
from scipy.spatial import cKDTree


def gk_window(m):
    m = np.asarray(m, float)
    L = 10 ** (0.1238 * m + 0.983)
    T = np.where(m >= 6.5, 10 ** (0.032 * m + 2.7389), 10 ** (0.5409 * m - 0.547))
    return L, T


def decluster(x_km, y_km, t_days, mag, fs_time_prop=0.0):
    """Returns (is_mainshock bool array, cluster_id int array; cluster_id = index of its mainshock)."""
    n = len(mag)
    tree = cKDTree(np.c_[x_km, y_km])
    L, T = gk_window(mag)
    order = np.lexsort((t_days, -np.asarray(mag)))    # magnitude desc, then time asc
    cluster = np.full(n, -1)
    for i in order:
        if cluster[i] != -1:
            continue
        cluster[i] = i
        cand = np.array(tree.query_ball_point([x_km[i], y_km[i]], L[i]), dtype=int)
        if len(cand) == 0:
            continue
        dt = t_days[cand] - t_days[i]
        inwin = (dt > 0) & (dt <= T[i])
        if fs_time_prop > 0:
            inwin |= (dt < 0) & (-dt <= fs_time_prop * T[i])
        sel = cand[inwin & (mag[cand] <= mag[i]) & (cluster[cand] == -1)]
        cluster[sel] = i
    return cluster == np.arange(n), cluster


def decluster_fast(x_km, y_km, t_days, mag, fs_time_prop=0.0):
    """Same rule as decluster(), but candidates are first selected by time (binary search on sorted
    times) and distances computed only for them. Returns arrays in the ORIGINAL order."""
    x_km, y_km, t_days, mag = map(np.asarray, (x_km, y_km, t_days, mag))
    n = len(mag)
    ot = np.argsort(t_days, kind="stable")
    ts, xs, ys, ms = t_days[ot], x_km[ot], y_km[ot], mag[ot]
    L, T = gk_window(ms)
    order = np.lexsort((ts, -ms))
    cluster = np.full(n, -1)
    for i in order:
        if cluster[i] != -1:
            continue
        cluster[i] = i
        lo = np.searchsorted(ts, ts[i] - fs_time_prop * T[i], side="left") if fs_time_prop > 0 else i
        hi = np.searchsorted(ts, ts[i] + T[i], side="right")
        idx = np.arange(lo, hi)
        idx = idx[idx != i]
        if len(idx) == 0:
            continue
        dt = ts[idx] - ts[i]
        ok = ((dt > 0) | ((fs_time_prop > 0) & (dt < 0))) & (cluster[idx] == -1) & (ms[idx] <= ms[i])
        idx, dt = idx[ok], dt[ok]
        d = np.hypot(xs[idx] - xs[i], ys[idx] - ys[i])
        cluster[idx[d <= L[i]]] = i
    main_sorted = cluster == np.arange(n)
    main = np.empty(n, bool); main[ot] = main_sorted
    cl = np.empty(n, int); cl[ot] = ot[cluster]
    return main, cl
