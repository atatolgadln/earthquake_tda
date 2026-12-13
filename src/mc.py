"""Stage 4: magnitude of completeness.
MAXC: mode of the non-cumulative frequency-magnitude distribution (0.1 bins); MAXC+0.2 is the common
correction for its known underestimation (Woessner & Wiemer 2005).
GFT: goodness-of-fit test (Wiemer & Wyss 2000): smallest Mc whose Gutenberg-Richter fit (Aki-Utsu b with
bin correction) explains R >= 90% (or 95%) of the observed cumulative counts above Mc.
Uncertainty: bootstrap (200 resamples). NOTE: the bootstrap treats events as exchangeable, which is
only an approximation for clustered seismicity; report it as a spread, not a confidence interval."""
import numpy as np

DM = 0.1


def _bins(m):
    m = np.round(m, 1)
    return np.round(np.arange(m.min(), m.max() + DM / 2, DM), 1), m


def maxc(m):
    b, m = _bins(m)
    counts = np.array([(m == x).sum() for x in b])
    return float(b[np.argmax(counts)])


def b_value(m, mc):
    s = m[m >= mc - 1e-9]
    return np.log10(np.e) / (s.mean() - (mc - DM / 2)), len(s)


def gft(m, level=90.0, n_min=50, return_curve=False):
    bins, m = _bins(m)
    curve = []
    found = np.nan
    for mc in bins:
        b, n = b_value(m, mc)
        if n < n_min:
            break
        a = np.log10(n) + b * mc
        sel = bins[bins >= mc - 1e-9]
        obs = np.array([(m >= x - 1e-9).sum() for x in sel])
        syn = 10 ** (a - b * sel)
        R = 100 - 100 * np.abs(obs - syn).sum() / obs.sum()
        curve.append((float(mc), float(R), float(b), int(n)))
        if np.isnan(found) and R >= level:
            found = float(mc)
    return (found, curve) if return_curve else found


def bootstrap(m, fn, n=200, seed=0):
    rng = np.random.default_rng(seed)
    vals = np.array([fn(rng.choice(m, len(m), replace=True)) for _ in range(n)], dtype=float)
    return float(np.nanmean(vals)), float(np.nanstd(vals)), float(np.mean(np.isnan(vals)))


def summary(m, boot=True):
    m = np.asarray(m, float)
    out = {"n": int(len(m)), "MAXC": maxc(m)}
    out["MAXC+0.2"] = round(out["MAXC"] + 0.2, 1)
    out["GFT90"] = gft(m, 90)
    out["GFT95"] = gft(m, 95)
    if boot:
        for name, fn in [("MAXC", maxc), ("GFT90", lambda x: gft(x, 90))]:
            mu, sd, fail = bootstrap(m, fn)
            out[f"{name}_boot_mean"] = round(mu, 2)
            out[f"{name}_boot_sd"] = round(sd, 2)
            if fail:
                out[f"{name}_boot_fail_share"] = round(fail, 2)
    mc_used = out["MAXC+0.2"]
    b, n = b_value(np.round(m, 1), mc_used)
    out["b_at_MAXC+0.2"] = round(float(b), 2)
    out["n_above_MAXC+0.2"] = int(n)
    return out
