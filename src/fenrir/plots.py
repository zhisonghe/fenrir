"""Simple matplotlib plots for enrichment results."""
import matplotlib.pyplot as plt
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
