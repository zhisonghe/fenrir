"""Simple matplotlib plots for enrichment results."""
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def dotplot(res, top: int = 20, x: str = "fold_enrichment", size: str = "overlap", color: str = "padj",
            title: str | None = None, ax=None):
    """Dot plot of the top terms (by adjusted p-value). Works for :func:`fenrir.ora` output;
    for GSEA output use ``x="nes"``, ``size="tag_pct"``-like columns as you prefer."""
    d = res.sort_values("padj").head(top).iloc[::-1]
    ax = ax or plt.subplots(figsize=(7, 0.32 * len(d) + 1.5))[1]
    sc = ax.scatter(d[x], range(len(d)), s=30 + 12 * d[size].astype(float),
                    c=-np.log10(d[color].clip(lower=1e-300)), cmap="viridis_r")
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels([t if len(t) < 60 else t[:57] + "..." for t in d["term"]])
    ax.set_xlabel(x)
    ax.figure.colorbar(sc, ax=ax, label=f"-log10({color})")
    if title:
        ax.set_title(title)
    ax.margins(y=0.03)
    return ax


def _metric(df, name):
    """Column values for a plot aesthetic; p-value-like columns become -log10."""
    if name in ("pvalue", "padj"):
        return -np.log10(df[name].clip(lower=1e-300)), f"-log10({name})"
    return df[name].astype(float), name


def dotplot_multi(res, terms=None, queries=None, color: str = "fold_enrichment", size: str = "overlap",
                  max_padj: "float | str | None" = "auto", term_order: str = "first_query", cmap: str = "inferno",
                  color_limits: tuple | None = None, color_scale: str = "sqrt", size_range=(10, 300),
                  size_scale: str = "sqrt", labels_right: bool = False, max_label_len: int = 70,
                  figsize: tuple | None = None, ax=None):
    """Compare enrichment across query gene sets: queries on x, terms on y.

    Parameters
    ----------
    res : output of :func:`fenrir.ora_multi` (all terms, all queries).
    terms : which terms to draw: the DataFrame from :func:`fenrir.representative_terms`
        (uses its ``library``/``term`` columns), a list of term names, or ``None`` to
        compute representatives with the defaults.
    queries : x-axis order (default: order of appearance in ``res``); may be a subset.
    color, size : columns mapped to fill colour and dot size (``"fold_enrichment"``,
        ``"overlap"``, ``"odds_ratio"``, ``"gene_ratio"``, ``"pvalue"``/``"padj"`` shown as -log10).
    max_padj : dots are drawn only where ``padj <= max_padj`` (``None`` = draw all). The default
        ``"auto"`` is ``max(0.05, alpha)`` when ``terms`` comes from :func:`representative_terms`
        (so every pooled term is drawn in the query it was selected in), else 0.05. Terms with no
        dot left are reported in a warning.
    term_order : ``"first_query"`` sorts terms by the first query (left to right) in which
        they are drawn, then by p-value there (block-diagonal layout); ``"as_given"`` keeps
        the order of ``terms``.
    color_limits : ``(vmin, vmax)``; values outside are squished to the limits.
    color_scale, size_scale : ``"sqrt"`` or ``"linear"``.
    labels_right : put term labels (and the legends on the left) on the right side.

    Returns the matplotlib Axes.
    """
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    if "query" not in res:
        res = res.assign(query="query")
    queries = list(queries) if queries is not None else list(dict.fromkeys(res["query"]))
    if terms is None:
        from .cluster import representative_terms
        terms = representative_terms(res)
    if isinstance(terms, pd.DataFrame):
        keys = list(zip(terms["library"], terms["term"]))
    else:
        names = list(terms)
        present = res[res["term"].isin(names)].drop_duplicates(["library", "term"])
        rank = {t: i for i, t in enumerate(names)}
        keys = list(zip(*[present.sort_values("term", key=lambda s: s.map(rank))[c] for c in ("library", "term")]))
    if not keys:
        raise ValueError("No terms to plot.")

    if max_padj == "auto":
        alpha = getattr(terms, "attrs", {}).get("alpha") if isinstance(terms, pd.DataFrame) else None
        max_padj = max(0.05, alpha) if alpha is not None else 0.05
    d = res[res["query"].isin(queries)].copy()
    d["_key"] = list(zip(d["library"], d["term"]))
    d = d[d["_key"].isin(set(keys))]
    if max_padj is not None:
        d = d[d["padj"] <= max_padj]
    if d.empty:
        raise ValueError("None of the selected terms is enriched in the selected queries.")
    drawn_keys = set(d["_key"])
    missing = [k[1] for k in keys if k not in drawn_keys]
    if missing:
        warnings.warn(f"{len(missing)} of {len(keys)} terms have no result with padj <= {max_padj} in the "
                      f"selected queries and were not drawn (raise max_padj or use None): "
                      f"{missing[:5]}{' ...' if len(missing) > 5 else ''}", stacklevel=2)
    d["_x"] = d["query"].map({q: i for i, q in enumerate(queries)})
    d["_c"], clabel = _metric(d, color)
    d["_s"], slabel = _metric(d, size)

    if term_order == "first_query":
        first = d.sort_values(["_x", "pvalue"]).drop_duplicates("_key")
        ordered = list(first["_key"])
    elif term_order == "as_given":
        ordered = [k for k in keys if k in set(d["_key"])]
    else:
        raise ValueError("term_order must be 'first_query' or 'as_given'")
    ypos = {k: len(ordered) - 1 - i for i, k in enumerate(ordered)}   # first term on top
    d["_y"] = d["_key"].map(ypos)
    dup = pd.Series([t for _, t in ordered]).duplicated(keep=False).to_numpy()
    ylabels = [(f"{t} [{lib}]" if dup[i] else t) for i, (lib, t) in enumerate(ordered)]
    ylabels = [s if len(s) <= max_label_len else s[:max_label_len - 3] + "..." for s in ylabels]

    smin, smax = size_range
    lo, hi = float(d["_s"].min()), float(d["_s"].max())

    def to_area(v):
        frac = np.clip((np.asarray(v, dtype=float) - lo) / (hi - lo), 0, 1) if hi > lo else np.ones(np.shape(v))
        return smin + (smax - smin) * (np.sqrt(frac) if size_scale == "sqrt" else frac)

    vmin, vmax = color_limits or (float(d["_c"].min()), float(d["_c"].max()))
    if color_scale == "sqrt" and vmin >= 0:
        norm = mcolors.PowerNorm(0.5, vmin=vmin, vmax=vmax, clip=True)
    else:
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)

    if ax is None:
        figsize = figsize or (0.6 * len(queries) + 4 + 0.06 * max(map(len, ylabels)),
                              0.32 * len(ordered) + 1.5)
        _, ax = plt.subplots(figsize=figsize)
    sc = ax.scatter(d["_x"], d["_y"], s=to_area(d["_s"].to_numpy()), c=d["_c"], cmap=cmap, norm=norm,
                    edgecolors="black", linewidths=0.6, zorder=3)
    ax.set_xticks(range(len(queries)))
    ax.set_xticklabels(queries, rotation=45 if len(queries) > 8 else 0,
                       ha="right" if len(queries) > 8 else "center")
    ax.set_yticks(range(len(ordered)))
    ax.set_yticklabels(ylabels[::-1])   # tick 0 (bottom) is the last term
    ax.set_xlim(-0.6, len(queries) - 0.4)
    ax.set_ylim(-0.7, len(ordered) - 0.3)
    ax.grid(True, color="0.9", zorder=0)
    ax.set_axisbelow(True)
    if labels_right:
        ax.yaxis.tick_right()
    side = "left" if labels_right else "right"
    cb = ax.figure.colorbar(sc, ax=ax, location=side, shrink=0.4, anchor=(0.0, 1.0), pad=0.03)
    cb.set_label(clabel)
    marks = np.unique(np.round(np.quantile(d["_s"], [0.1, 0.5, 1.0]), 0 if hi > 5 else 2))
    handles = [ax.scatter([], [], s=float(to_area(m)), c="white", edgecolors="black", linewidths=0.6,
                          label=f"{m:g}") for m in marks]
    ax.legend(handles=handles, title=slabel, frameon=False, labelspacing=1.2,
              loc="lower right" if labels_right else "lower left",
              bbox_to_anchor=(-0.03, 0) if labels_right else (1.03, 0))
    return ax
