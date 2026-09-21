"""Over-representation analysis (one-sided Fisher / hypergeometric, DAVID-style EASE)."""
import warnings
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from statsmodels.stats.multitest import multipletests

from .annotations import load_gene_sets

GeneSets = Mapping[str, Iterable[str]]


def _norm(genes, case_insensitive):
    return {str(g).upper() if case_insensitive else str(g) for g in genes if pd.notna(g)}


def ora(genes: Iterable[str], background: Iterable[str] | None, gene_sets: "GeneSets | str | Mapping[str, GeneSets | str]",
        species: str = "human", method: str = "fisher", min_size: int = 5, max_size: int = 500,
        min_overlap: int = 1, correction: str = "fdr_bh", case_insensitive: bool = True,
        library_name: str | None = None) -> pd.DataFrame:
    """Over-representation analysis.

    Parameters
    ----------
    genes : genes of interest (symbols matching the gene sets).
    background : the universe the genes could have come from (e.g. all genes
        detected/tested in your experiment). Strongly recommended. If ``None``,
        the union of all gene-set genes is used (with a warning).
    gene_sets : a ``{term: genes}`` dict, a source name (``"GO_BP"``, ``"reactome"``...),
        or a ``{library_name: dict-or-source-name}`` dict to test several
        libraries at once (multiple-testing correction is applied per library).
    method : ``"fisher"`` (one-sided Fisher's exact / hypergeometric) or
        ``"ease"`` (DAVID's conservative EASE score: overlap reduced by one).
    min_size, max_size : term size limits, counted **within the background**.
    min_overlap : only report terms with at least this many hits.
    correction : any ``statsmodels`` multipletests method (default BH FDR). The
        family is every term passing the size filters in that library.

    Returns
    -------
    DataFrame sorted by adjusted p-value with columns: library, term, overlap,
    term_size, n_genes, n_background, gene_ratio, bg_ratio, fold_enrichment,
    odds_ratio, pvalue, padj, genes. Filtering summary is in ``df.attrs``.
    """
    if method not in ("fisher", "ease"):
        raise ValueError("method must be 'fisher' or 'ease'")

    libs = _resolve_libraries(gene_sets, species, library_name)
    gset = _norm(genes, case_insensitive)
    if background is None:
        bg = set()
        for lib in libs.values():
            for g in lib.values():
                bg |= _norm(g, case_insensitive)
        warnings.warn("No background given: using all genes in the gene sets as background. "
                      "This is usually too large and inflates significance.", stacklevel=2)
    else:
        bg = _norm(background, case_insensitive)
    n_in = len(gset)
    outside = gset - bg
    if outside:
        warnings.warn(f"{len(outside)}/{n_in} genes of interest are not in the background and were "
                      f"dropped (e.g. {sorted(outside)[:5]}). The background should contain them.",
                      stacklevel=2)
        gset &= bg
    n, N = len(gset), len(bg)
    if n == 0:
        raise ValueError("No genes of interest remain after intersecting with the background.")

    frames = []
    for lib_name, sets in libs.items():
        rows = []
        for term, members in sets.items():
            m = _norm(members, case_insensitive) & bg
            K = len(m)
            if not (min_size <= K <= max_size):
                continue
            hits = m & gset
            rows.append((term, len(hits), K, ";".join(sorted(hits))))
        if not rows:
            continue
        df = pd.DataFrame(rows, columns=["term", "overlap", "term_size", "genes"])
        k, K = df["overlap"].to_numpy(), df["term_size"].to_numpy()
        # P(X >= k) for X ~ Hypergeom(N, K, n); EASE tests k-1 instead (p=1 when k<=1)
        k_test = k - 1 if method == "ease" else k
        df["pvalue"] = np.where(k_test <= 0, 1.0, hypergeom.sf(np.maximum(k_test, 1) - 1, N, K, n))
        df["padj"] = multipletests(df["pvalue"], method=correction)[1]
        a, b, c, d = k + .5, n - k + .5, K - k + .5, N - K - n + k + .5  # Haldane-corrected
        df["odds_ratio"] = (a * d) / (b * c)
        df["fold_enrichment"] = (k / n) / (K / N)
        df["gene_ratio"] = k / n
        df["bg_ratio"] = K / N
        df.insert(0, "library", lib_name)
        frames.append(df[df["overlap"] >= min_overlap])

    cols = ["library", "term", "overlap", "term_size", "n_genes", "n_background", "gene_ratio",
            "bg_ratio", "fold_enrichment", "odds_ratio", "pvalue", "padj", "genes"]
    res = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=cols)
    res["n_genes"], res["n_background"] = n, N
    res = res[cols].sort_values(["padj", "pvalue"], kind="stable").reset_index(drop=True)
    res.attrs.update(n_input=n_in, n_genes=n, n_background=N, method=method, correction=correction)
    return res


def _resolve_libraries(gene_sets, species, library_name) -> dict[str, GeneSets]:
    """Normalise the `gene_sets` argument into {library_name: {term: genes}}."""
    def is_set_dict(d):  # {term: list-of-genes}
        return all(not isinstance(v, (dict, str)) for v in d.values())

    if isinstance(gene_sets, str):
        return {library_name or gene_sets: load_gene_sets(gene_sets, species)}
    if isinstance(gene_sets, Mapping):
        if gene_sets and is_set_dict(gene_sets):
            return {library_name or "custom": gene_sets}
        return {name: (load_gene_sets(v, species) if isinstance(v, str) else v)
                for name, v in gene_sets.items()}
    raise TypeError("gene_sets must be a dict, a source name, or a dict of libraries")


def ora_multi(queries: "Mapping[str, Iterable[str]] | pd.Series", background: Iterable[str] | None,
              gene_sets: "GeneSets | str | Mapping[str, GeneSets | str]", species: str = "human",
              **ora_kwargs) -> pd.DataFrame:
    """Run :func:`ora` on several gene sets against the same background and gene-set libraries.

    Parameters
    ----------
    queries : ``{name: genes}`` dict, or a Series mapping gene -> group label (e.g. the
        cluster of each differentially expressed gene); each distinct label becomes a query.
    background, gene_sets, species, **ora_kwargs : as for :func:`ora`
        (``method``, ``min_size``, ``max_size``, ``correction``, ...). Libraries are loaded once.

    Returns the concatenated results with an extra first column ``query``. Queries are kept
    in the order given (sorted label order for a Series). Queries with no genes left after
    intersecting with the background are skipped with a warning.
    """
    if isinstance(queries, pd.Series):
        queries = {lab: list(g.index) for lab, g in queries.groupby(queries, sort=True)}
    ci = ora_kwargs.get("case_insensitive", True)
    libs = _resolve_libraries(gene_sets, species, ora_kwargs.pop("library_name", None))
    if background is None:
        warnings.warn("No background given: using all genes in the gene sets as background.", stacklevel=2)
        bg = None
    else:
        bg = list(background)
        bg_norm = _norm(bg, ci)
    frames, attrs = [], {}
    for name, genes in queries.items():
        genes = list(genes)
        if bg is not None:
            outside = _norm(genes, ci) - bg_norm
            if outside:
                warnings.warn(f"[{name}] {len(outside)}/{len(set(genes))} genes not in the background were "
                              f"dropped (e.g. {sorted(outside)[:5]}).", stacklevel=2)
                genes = [g for g in genes if (str(g).upper() if ci else str(g)) in bg_norm]
        if not genes:
            warnings.warn(f"[{name}] no genes left after intersecting with the background; skipped.",
                          stacklevel=2)
            continue
        res = ora(genes, bg, libs, species=species, **ora_kwargs)
        attrs[name] = res.attrs
        res.insert(0, "query", name)
        frames.append(res)
    if not frames:
        raise ValueError("No query produced results.")
    out = pd.concat(frames, ignore_index=True)
    out.attrs["queries"] = attrs
    return out
