"""H1 persistence with death-simplex localisation (GUDHI), for Rips and DTM-Rips."""
import numpy as np
import gudhi
from gudhi.dtm_rips_complex import DTMRipsComplex


def h1_pairs(X, method="rips", k=10, cap=45.0, collapse=False):
    """Return list of dicts (birth, death, persistence, death_centroid) for H1, sorted by persistence.
    Flag complex built on the 1-skeleton, optionally edge-collapsed, then expanded to dimension 2.
    WARNING (tested in Stage 1): edge collapse preserves the persistence DIAGRAM but changes which
    triangle is reported as the death simplex, so it must NOT be used when localising classes."""
    if method == "rips":
        st = gudhi.RipsComplex(points=X, max_edge_length=cap).create_simplex_tree(max_dimension=1)
    elif method == "dtm":
        st = DTMRipsComplex(points=X, k=k, max_filtration=cap).create_simplex_tree(max_dimension=1)
    else:
        raise ValueError(method)
    if collapse:
        st.collapse_edges(nb_iterations=3)
    st.expansion(2)
    st.compute_persistence()
    out = []
    for b, d in st.persistence_pairs():
        if len(b) != 2:
            continue
        fb = st.filtration(b)
        fd = st.filtration(d) if d else np.inf
        out.append({"birth": fb, "death": fd, "pers": fd - fb,
                    "centroid": X[d].mean(0) if d else None,
                    "death_vertices": list(d) if d else None})
    out.sort(key=lambda r: -r["pers"])
    return out


def match_class(pairs, centre, delta):
    """Most persistent finite H1 class whose death-simplex centroid lies within delta km of centre."""
    for r in pairs:
        if r["centroid"] is not None and np.linalg.norm(r["centroid"] - centre) <= delta:
            return r
    return None
