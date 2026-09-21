"""Ranked (GSEA-style) enrichment: a thin wrapper around ``gseapy.prerank``."""
import pandas as pd
import gseapy as gp

from .ora import _resolve_libraries

_RENAME = {"Name": "library", "Term": "term", "ES": "es", "NES": "nes", "NOM p-val": "pvalue",
           "FDR q-val": "padj", "FWER p-val": "fwer", "Tag %": "tag_pct", "Gene %": "gene_pct",
           "Lead_genes": "leading_edge"}


def prepare_ranking(ranking: pd.Series, case_insensitive: bool = True) -> pd.Series:
    """Clean a gene-indexed score Series: drop NaN/inf, collapse duplicate genes
    (keeping the largest |score|), sort descending."""
    r = pd.Series(ranking, dtype=float).replace([float("inf"), float("-inf")], float("nan")).dropna()
    r.index = r.index.astype(str).str.upper() if case_insensitive else r.index.astype(str)
    r = r.loc[r.abs().groupby(level=0).idxmax()] if r.index.duplicated().any() else r
    return r.sort_values(ascending=False)


def gsea(ranking: pd.Series, gene_sets, species: str = "human", min_size: int = 15, max_size: int = 500,
         permutation_num: int = 1000, weight: float = 1.0, seed: int = 0, threads: int = 4,
         case_insensitive: bool = True) -> pd.DataFrame:
    """Pre-ranked GSEA.

    Parameters
    ----------
    ranking : Series indexed by gene symbol with a per-gene score, e.g. signed
        -log10(p), the DE t-statistic or log fold change (larger = more up).
    gene_sets : as for :func:`fenrir.ora` (dict, source name, or dict of libraries).

    Returns a DataFrame (library, term, es, nes, pvalue, padj, ...,
    leading_edge) sorted by padj. Positive NES = enriched at the top of the ranking.
    """
    rnk = prepare_ranking(ranking, case_insensitive)
    frames = []
    for lib, sets in _resolve_libraries(gene_sets, species, None).items():
        sets = {t: [str(g).upper() if case_insensitive else str(g) for g in m] for t, m in sets.items()}
        res = gp.prerank(rnk=rnk, gene_sets=sets, min_size=min_size, max_size=max_size,
                         permutation_num=permutation_num, weight=weight, seed=seed, threads=threads,
                         outdir=None, no_plot=True, verbose=False).res2d
        res = res.rename(columns=_RENAME)
        res["library"] = lib
        frames.append(res)
    out = pd.concat(frames, ignore_index=True)
    for c in ("es", "nes", "pvalue", "padj", "fwer"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    keep = [c for c in _RENAME.values() if c in out.columns]
    out = out[keep].sort_values(["padj", "pvalue"], kind="stable").reset_index(drop=True)
    out["leading_edge"] = out["leading_edge"].astype(str)
    return out
