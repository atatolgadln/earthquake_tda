"""Synthetic point clouds for Stage 1 (units: km, square [0,100]^2)."""
import numpy as np

HOLE_CENTER = np.array([50.0, 50.0])
HOLE_RADIUS = 14.0  # no belt or background point lies closer than this to the centre


def uniform(rng, n=300):
    return rng.uniform(0, 100, size=(n, 2))


def two_clusters(rng, n=300, sd=5.0):
    a = rng.normal([25, 50], sd, size=(n // 2, 2))
    b = rng.normal([75, 50], sd, size=(n - n // 2, 2))
    return np.vstack([a, b])


def noisy_circle(rng, n=200, r=30.0, sd=2.0):
    t = rng.uniform(0, 2 * np.pi, n)
    pts = HOLE_CENTER + r * np.c_[np.cos(t), np.sin(t)]
    return pts + rng.normal(0, sd, size=(n, 2))


def inhomogeneous_hole(rng, n_belt=500, n_blob=200, n_bg=80, n_outliers=0):
    """Dense, unevenly populated belt around a known empty disc, plus a dense
    blob (aftershock-like) and sparse background. Optional outliers inside the hole."""
    # belt: radius ~ N(22, 3) truncated at HOLE_RADIUS; angles denser on one side
    r = rng.normal(22, 3, size=4 * n_belt)
    r = r[r > HOLE_RADIUS][:n_belt]
    mix = rng.uniform(size=n_belt) < 0.6
    t = np.where(mix, rng.vonmises(0.0, 1.5, n_belt), rng.uniform(-np.pi, np.pi, n_belt))
    belt = HOLE_CENTER + r[:, None] * np.c_[np.cos(t), np.sin(t)]
    blob = rng.normal([85, 85], 3.0, size=(n_blob, 2))
    bg = rng.uniform(0, 100, size=(4 * n_bg, 2))
    bg = bg[np.linalg.norm(bg - HOLE_CENTER, axis=1) > HOLE_RADIUS][:n_bg]
    parts = [belt, blob, bg]
    if n_outliers:
        rr = 6.0 * np.sqrt(rng.uniform(size=n_outliers))
        tt = rng.uniform(0, 2 * np.pi, n_outliers)
        parts.append(HOLE_CENTER + rr[:, None] * np.c_[np.cos(tt), np.sin(tt)])
    return np.vstack(parts)


def all_clouds(seed=2026):
    rng = np.random.default_rng(seed)
    return {
        "A_uniform": uniform(rng),
        "B_two_clusters": two_clusters(rng),
        "C_noisy_circle": noisy_circle(rng),
        "D_inhomogeneous_hole": inhomogeneous_hole(rng),
    }
