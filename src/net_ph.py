"""H1 persistence with localisation on large point clouds via a greedy delta-net.
Rips: Rips complex on the net. By the stability theorem (diameter convention) the diagram moves by at
most 2*delta in bottleneck distance, because every point lies within delta of the net.
DTM-Rips: DTM values are computed on the FULL sample (k neighbours), then a weighted Rips complex
(gudhi.WeightedRipsComplex, as used by gudhi's own DTMRipsComplex) is built on the net with those weights."""
import numpy as np
import gudhi
from gudhi.weighted_rips_complex import WeightedRipsComplex
from gudhi.point_cloud.dtm import DistanceToMeasure
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def greedy_net(X, delta, seed=0):
    """Indices of a delta-net: every point is within delta of a chosen point; chosen points are > delta apart."""
    if delta <= 0:
        return np.arange(len(X))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    tree = cKDTree(X)
    covered = np.zeros(len(X), bool)
    chosen = []
    for i in order:
        if covered[i]:
            continue
        chosen.append(i)
        covered[tree.query_ball_point(X[i], delta)] = True
    return np.array(chosen)


def h1_pairs_net(X, method, k=4, cap=400.0, delta=2.0, seed=0):
    net = greedy_net(X, delta, seed)
    Y = X[net]
    if method == "rips":
        st = gudhi.RipsComplex(points=Y, max_edge_length=cap).create_simplex_tree(max_dimension=2)
    else:
        f = DistanceToMeasure(k, q=2).fit_transform(X) if k > 1 else np.zeros(len(X))
        st = WeightedRipsComplex(distance_matrix=cdist(Y, Y), weights=f[net], max_filtration=cap).create_simplex_tree(max_dimension=2)
    st.compute_persistence()
    out = []
    for b, d in st.persistence_pairs():
        if len(b) != 2:
            continue
        fb, fd = st.filtration(b), (st.filtration(d) if d else np.inf)
        out.append({"birth": fb, "death": fd, "pers": fd - fb,
                    "centroid": Y[d].mean(0) if d else None,
                    "death_vertices": [int(net[v]) for v in d] if d else None})
    out.sort(key=lambda r: -r["pers"])
    return out, len(net)
