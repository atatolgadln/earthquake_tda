"""Stage 1 numerical verifications.
V1: Rips H0 death times == single-linkage merge heights.
V2: DBSCAN(eps, min_samples=1) partition == connected components of VR_eps (edge iff d <= eps),
    including eps chosen exactly equal to a pairwise distance (boundary convention).
V3: how agreement degrades for min_samples > 1.
"""
import json, sys
import numpy as np
import gudhi
from ripser import ripser
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist, squareform
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import DBSCAN
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from synthetic import all_clouds


def canon(labels):
    """Partition as a frozenset of frozensets; DBSCAN noise (-1) becomes singletons."""
    groups = {}
    for i, l in enumerate(labels):
        key = ("noise", i) if l == -1 else l
        groups.setdefault(key, []).append(i)
    return frozenset(frozenset(g) for g in groups.values())


def graph_components(D, eps):
    A = csr_matrix(D <= eps)
    return connected_components(A, directed=False)[1]


def gudhi_rips_components(X, eps):
    st = gudhi.RipsComplex(points=X, max_edge_length=eps).create_simplex_tree(max_dimension=1)
    parent = list(range(len(X)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for s, f in st.get_skeleton(1):
        if len(s) == 2:
            parent[find(s[0])] = find(s[1])
    return np.array([find(i) for i in range(len(X))])


def main():
    out = {}
    rng = np.random.default_rng(7)
    for name, X in all_clouds().items():
        D = squareform(pdist(X))
        heights = np.sort(linkage(pdist(X), method="single")[:, 2])
        # V1 with ripser and gudhi
        h0_rip = ripser(D, distance_matrix=True, maxdim=0)["dgms"][0][:, 1]
        h0_rip = np.sort(h0_rip[np.isfinite(h0_rip)])
        st = gudhi.RipsComplex(points=X).create_simplex_tree(max_dimension=1)
        st.compute_persistence()
        h0_gud = st.persistence_intervals_in_dimension(0)[:, 1]
        h0_gud = np.sort(h0_gud[np.isfinite(h0_gud)])
        v1 = {
            "n_points": len(X),
            "ripser_max_abs_diff": float(np.max(np.abs(h0_rip - heights))),
            "gudhi_max_abs_diff": float(np.max(np.abs(h0_gud - heights))),
        }
        # V2: eps grid incl. values exactly equal to pairwise distances
        upper = D[np.triu_indices(len(X), 1)]
        grids = {
            "generic_eps(quantiles)": np.quantile(heights, np.linspace(0.05, 0.99, 15)),
            "eps_exactly_a_merge_height": rng.choice(heights, 10, replace=False),
            "eps_exactly_a_pairwise_distance": rng.choice(upper[upper < heights.max()], 10, replace=False),
        }
        v2 = {}
        for cat, grid in grids.items():
            m_db = m_db_nudged = m_gudhi = 0
            for eps in map(float, grid):
                ref = canon(graph_components(D, eps))
                if canon(DBSCAN(eps=eps, min_samples=1).fit(X).labels_) != ref:
                    m_db += 1
                e2 = eps * (1 + 1e-9)
                if canon(DBSCAN(eps=e2, min_samples=1).fit(X).labels_) != canon(graph_components(D, e2)):
                    m_db_nudged += 1
                if canon(gudhi_rips_components(X, eps)) != ref:
                    m_gudhi += 1
            v2[cat] = {"n": len(grid), "DBSCAN_mismatch": m_db,
                       "DBSCAN_mismatch_after_eps*(1+1e-9)": m_db_nudged,
                       "GUDHI_Rips_mismatch": m_gudhi}
        v2["max_abs_diff_sklearn_vs_scipy_distances"] = float(
            np.abs(__import__("sklearn.metrics", fromlist=["pairwise_distances"]).pairwise_distances(X) - D).max())
        # V3: min_samples > 1, eps = median merge height
        eps = float(np.median(heights)) * 1.5
        comp = graph_components(D, eps)
        v3 = {}
        for ms in [1, 3, 5, 10, 20]:
            db = DBSCAN(eps=eps, min_samples=ms).fit(X).labels_
            relab = np.where(db == -1, -(np.arange(len(db)) + 10), db)  # noise -> singletons
            v3[f"min_samples={ms}"] = {
                "ARI_vs_Rips_components": round(float(adjusted_rand_score(comp, relab)), 4),
                "noise_fraction": round(float(np.mean(db == -1)), 3),
            }
        out[name] = {"V1": v1, "V2": v2, "V3_eps": round(eps, 3), "V3": v3}
    print(json.dumps(out, indent=1))
    json.dump(out, open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
