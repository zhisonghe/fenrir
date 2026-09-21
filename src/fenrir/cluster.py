"""Reduce redundancy among enriched terms and pick representative terms.

Terms are compared by the Jaccard index of their *hit genes* (the genes of interest
annotated to each term). The resulting weighted graph is clustered (Louvain, Leiden,
or average-linkage hierarchical clustering) separately for every query gene set
(and library), and one representative term is picked per cluster.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

# metric -> True if smaller is better
_METRICS = {"pvalue": True, "padj": True, "fold_enrichment": False, "odds_ratio": False,
            "overlap": False, "gene_ratio": False}


def jaccard_matrix(gene_sets: list[set]) -> np.ndarray:
    """Pairwise Jaccard index between sets (diagonal = 1)."""
    vocab: dict = {}
    rows, cols = [], []
    for i, s in enumerate(gene_sets):
        for g in s:
            rows.append(i)
            cols.append(vocab.setdefault(g, len(vocab)))
    m = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(gene_sets), max(len(vocab), 1)))
    inter = (m @ m.T).toarray()
    size = np.asarray(m.sum(axis=1)).ravel()
    union = size[:, None] + size[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def _cluster_labels(sets: list[set], method: str, resolution: float, threshold: float, seed: int):
    n = len(sets)
    if n == 1:
        return np.array([0])
    jac = jaccard_matrix(sets)
    if method == "hierarchical":
        dist = 1 - jac
        np.fill_diagonal(dist, 0)
        return fcluster(linkage(squareform(dist, checks=False), "average"),
                        t=1 - threshold, criterion="distance") - 1
    adj = jac.copy()
    np.fill_diagonal(adj, 0)
    if method == "louvain":
        import networkx as nx
        graph = nx.from_numpy_array(adj)
        comms = nx.community.louvain_communities(graph, weight="weight", resolution=resolution, seed=seed)
        labels = np.zeros(n, dtype=int)
        for k, members in enumerate(comms):
            labels[list(members)] = k
        return labels
    if method == "leiden":
        try:
            import igraph
        except ImportError as e:
            raise ImportError("method='leiden' needs python-igraph: pip install python-igraph") from e
        rows, cols = np.nonzero(np.triu(adj, 1))
        graph = igraph.Graph(n=n, edges=list(zip(rows.tolist(), cols.tolist())))
        graph.es["weight"] = adj[rows, cols].tolist()
        igraph.set_random_number_generator(__import__("random").Random(seed))
        part = graph.community_leiden(objective_function="modularity", weights="weight",
                                      resolution=resolution, n_iterations=-1)
        return np.array(part.membership)
    raise ValueError("method must be 'louvain', 'leiden' or 'hierarchical'")


def cluster_terms(res: pd.DataFrame, method: str = "louvain", resolution: float = 1.5,
                  threshold: float = 0.5, by: str = "pvalue", by_library: bool = True,
                  genes_col: str = "genes", sep: str = ";", seed: int = 0) -> pd.DataFrame:
    """Cluster enriched terms by shared hit genes and flag one representative per cluster.

    Clustering is done separately within every ``query`` (if the result comes from
    :func:`fenrir.ora_multi`) and, unless ``by_library=False``, within every ``library``.

    Parameters
    ----------
    method : ``"louvain"`` (default) or ``"leiden"`` community detection on the
        Jaccard-weighted graph (``resolution`` controls granularity: higher = more,
        smaller clusters), or ``"hierarchical"`` (average linkage; terms are merged
        while their mean Jaccard similarity is >= ``threshold``).
    by : metric used to choose the representative of each cluster: ``"pvalue"``,
        ``"padj"`` (smallest wins) or ``"fold_enrichment"``, ``"odds_ratio"``,
        ``"overlap"``, ``"gene_ratio"`` (largest wins). Ties are broken by p-value.
    by_library : ``False`` clusters across libraries (e.g. GO BP + MF + CC together).

    Returns a copy of ``res`` with added ``cluster`` (unique integer id) and
    ``is_representative`` columns. Filter to significant terms *before* calling
    (see :func:`fenrir.representative_terms`).
    """
    if by not in _METRICS:
        raise ValueError(f"by must be one of {sorted(_METRICS)}")
    out = res.reset_index(drop=True).copy()
    if out.empty:
        return out.assign(cluster=pd.Series(dtype=int), is_representative=pd.Series(dtype=bool))
    keys = [c for c in ("query", "library") if c in out.columns and (c != "library" or by_library)]
    groups = list(out.groupby(keys, sort=False).indices.values()) if keys else [np.arange(len(out))]
    cluster = np.zeros(len(out), dtype=int)
    offset = 0
    for idx in groups:
        sets = [set(str(g).split(sep)) - {""} for g in out[genes_col].iloc[idx]]
        labels = _cluster_labels(sets, method, resolution, threshold, seed)
        cluster[idx] = labels + offset
        offset += labels.max() + 1
    out["cluster"] = cluster
    metric = out[by].to_numpy(dtype=float)
    metric = metric if _METRICS[by] else -metric
    tiebreak = out["pvalue"].to_numpy(dtype=float) if "pvalue" in out else np.zeros(len(out))
    order = np.lexsort((tiebreak, metric, cluster))      # by cluster, then metric, then p-value
    first = np.r_[True, cluster[order][1:] != cluster[order][:-1]]
    out["is_representative"] = False
    out.loc[order[first], "is_representative"] = True
    return out


def representative_terms(res: pd.DataFrame, alpha: float = 0.01, alpha_col: str = "padj",
                         by: str = "pvalue", **cluster_kw) -> pd.DataFrame:
    """Pick the union of representative terms across all query gene sets.

    For every query (and library): keep terms with ``alpha_col < alpha``, cluster them
    by shared hit genes (:func:`cluster_terms`) and take one representative per cluster.
    The representatives of all queries are then pooled.

    Returns a DataFrame with one row per distinct (library, term): ``library, term,
    first_query`` (first query, in order of appearance in ``res``, where it is a
    representative) and ``n_queries`` (in how many queries it is a representative).
    Pass it to :func:`fenrir.dotplot_multi` as ``terms``.
    """
    sig = res[res[alpha_col] < alpha]
    if sig.empty:
        empty = pd.DataFrame(columns=["library", "term", "first_query", "n_queries"])
        empty.attrs.update(alpha=alpha, alpha_col=alpha_col)
        return empty
    cl = cluster_terms(sig, by=by, **cluster_kw)
    reps = cl[cl["is_representative"]].copy()
    if "query" not in reps:
        reps["query"] = "query"
    q_order = {q: i for i, q in enumerate(pd.unique(res["query"] if "query" in res else ["query"]))}
    reps["_q"] = reps["query"].map(q_order)
    reps = reps.sort_values(["_q", "pvalue"], kind="stable")
    agg = reps.groupby(["library", "term"], sort=False).agg(first_query=("query", "first"),
                                                            n_queries=("query", "nunique"))
    out = agg.reset_index()
    out.attrs.update(alpha=alpha, alpha_col=alpha_col)   # lets dotplot_multi draw what was selected
    return out
