"""Reduce redundancy among enriched terms by clustering on gene overlap."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def cluster_terms(res: pd.DataFrame, threshold: float = 0.5, genes_col: str = "genes",
                  sep: str = ";") -> pd.DataFrame:
    """Cluster terms by Jaccard similarity of their hit genes (average linkage).

    ``threshold`` is the minimum within-cluster similarity (0.5 = merge terms
    sharing about half of their hits). Adds ``cluster`` and ``is_representative``
    (the best p-value term per cluster and library). Clusters never mix libraries.
    """
    out = res.copy()
    out["cluster"] = pd.NA
    out["is_representative"] = False
    offset = 0
    for _, idx in out.groupby("library", sort=False).groups.items():
        sub = out.loc[idx]
        sets = [set(str(g).split(sep)) - {""} for g in sub[genes_col]]
        n = len(sets)
        if n == 1:
            labels = np.array([1])
        else:
            dist = np.zeros((n, n))
            for i in range(n):
                for j in range(i + 1, n):
                    u = len(sets[i] | sets[j])
                    dist[i, j] = dist[j, i] = 1 - (len(sets[i] & sets[j]) / u if u else 0)
            labels = fcluster(linkage(squareform(dist, checks=False), "average"),
                              t=1 - threshold, criterion="distance")
        out.loc[idx, "cluster"] = labels + offset
        offset += labels.max()
    out["cluster"] = out["cluster"].astype(int)
    order = "pvalue" if "pvalue" in out else out.columns[0]
    best = out.sort_values(order).groupby(["library", "cluster"], sort=False).head(1).index
    out.loc[best, "is_representative"] = True
    return out
