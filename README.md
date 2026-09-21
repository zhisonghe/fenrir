<p align="center">
  <img src="docs/logo/logo.png" alt="fenrir logo" width="220">
</p>

# fenrir: functional enrichment for notebooks

Over-representation analysis (Fisher's exact test, optionally DAVID's EASE score) and
ranked GSEA over GO, Reactome, KEGG and MSigDB, with gene ID conversion and species support.

- **ORA**: own thin implementation on `scipy`/`statsmodels` (validated against `scipy.stats.fisher_exact` and `gseapy.enrich` in the tests)
- **GSEA**: wraps [`gseapy.prerank`](https://github.com/zqfang/GSEApy)
- **GO**: built from the official GAF + OBO files with [goatools](https://github.com/tanghaibao/goatools), annotations propagated up the ontology
- **Reactome / KEGG / Hallmark / WikiPathways / ...**: from MSigDB via GSEApy
- **ID conversion**: [MyGene.info](https://mygene.info) via `mygene`

## Install

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Add `python-igraph` (`pip install -e ".[leiden]"`) to use Leiden clustering.
Requires Python >= 3.10 and internet access (first download of annotations, and ID conversion).
Annotations are cached in `~/.cache/fenrir` (override with the `FENRIR_CACHE_DIR` environment variable).
A runnable walkthrough is in `notebooks/example.ipynb`.

## Quick start

```python
import fenrir

genes = ["STAT1", "IRF1", "GBP1", "CXCL10", ...]        # gene symbols of interest
background = [...]                                        # all genes that could have been selected

res = fenrir.ora(genes, background,
             {"GO_BP": "GO_BP", "Reactome": "reactome", "KEGG": "kegg"},
             species="human")
res[res.padj < 0.05].head()
```

The **background** matters: use every gene detected/tested in your experiment, not the whole genome.
Genes of interest missing from the background are dropped with a warning.

## Gene-set sources

`fenrir.load_gene_sets(source, species="human")` returns `{term: [gene symbols]}`.

| `source` | Contents |
|---|---|
| `"GO_BP"`, `"GO_MF"`, `"GO_CC"` | Gene Ontology (any supported species) |
| `"reactome"` | Reactome pathways (human, mouse) |
| `"kegg"` | KEGG legacy pathways (human only) |
| `"hallmark"` | MSigDB Hallmark (human, mouse) |
| `"wikipathways"`, `"biocarta"`, `"pid"` | Other MSigDB pathway collections |
| any MSigDB category, e.g. `"c7.all"` | Raw MSigDB collection name |
| `"path/to/sets.gmt"` | Your own GMT file |

Supported species: human, mouse, rat, zebrafish, fly, worm, yeast, arabidopsis (GO);
human and mouse (MSigDB). Use `fenrir.available_sources()` to list names.

```python
fenrir.load_go("human", "BP", exclude_evidence=("IEA",))   # drop electronic annotations
fenrir.load_msigdb("c2.cp.reactome", version="2025.1")     # pick an MSigDB release
```

## Over-representation analysis

```python
# one library
res = fenrir.ora(genes, background, "GO_BP")

# several libraries at once (FDR is applied per library)
res = fenrir.ora(genes, background, {"GO_BP": "GO_BP", "Hallmark": "hallmark"})

# your own gene sets
res = fenrir.ora(genes, background, {"my_set": ["A", "B", "C"], "other": ["D", "E"]}, min_size=2)

# DAVID-style EASE score (more conservative: overlap reduced by one)
res = fenrir.ora(genes, background, "reactome", method="ease")

# term size limits are counted within the background
res = fenrir.ora(genes, background, "GO_BP", min_size=10, max_size=300)
```

Result columns: `library, term, overlap, term_size, n_genes, n_background, gene_ratio, bg_ratio,
fold_enrichment, odds_ratio, pvalue, padj, genes`. Sorted by `padj`; run details are in `res.attrs`.

Other options: `correction` (any `statsmodels` method, default `"fdr_bh"`), `min_overlap`,
`case_insensitive` (default `True`).

## Reduce redundancy

GO results are highly redundant. `cluster_terms` groups significant terms by the Jaccard index of
their hit genes and flags one representative per cluster:

```python
sig = res[res.padj < 0.01]
cl = fenrir.cluster_terms(sig, method="louvain", resolution=1.5, by="pvalue")
cl[cl.is_representative]
```

- `method`: `"louvain"` (default) or `"leiden"` (needs `python-igraph`) community detection on the
  Jaccard-weighted graph, where a higher `resolution` gives more, smaller clusters; or
  `"hierarchical"` (average linkage, merge while mean similarity >= `threshold`).
- `by`: how the representative is chosen: `"pvalue"` (default), `"padj"`, `"fold_enrichment"`,
  `"odds_ratio"`, `"overlap"` or `"gene_ratio"`.
- Clustering runs separately per library (and per query for `ora_multi` output). Use
  `by_library=False` to cluster across libraries, e.g. GO BP + MF + CC together.

## Compare several gene sets

A common design: test several gene sets (for example clusters of differentially expressed genes)
against the same background, pick representative terms per gene set, pool them, and compare.

```python
# 1. ORA for each gene set (dict {name: genes}, or a Series mapping gene -> cluster label)
res = fenrir.ora_multi(gene_sets_of_interest, background, {"GO_BP": "GO_BP"}, min_size=10)
#    e.g. clusters = pd.Series({"STAT1": 1, "MKI67": 2, ...}); fenrir.ora_multi(clusters, background, ...)

# 2. per gene set: keep padj < 0.01, cluster terms, take one representative per cluster; pool them
terms = fenrir.representative_terms(res, alpha=0.01, method="louvain", resolution=1.5, by="pvalue")

# 3. dot plot: gene sets on x, pooled representative terms on y
ax = fenrir.dotplot_multi(res, terms)
```

`representative_terms` returns one row per distinct term (`library, term, first_query, n_queries`).
`dotplot_multi` then looks each pooled term up in the *full* result of every gene set, so a term
picked as representative in one gene set also shows its enrichment in the others.

`dotplot_multi` options:

```python
fenrir.dotplot_multi(res, terms,
                     queries=["c3", "c1", "c2"],       # x order (e.g. from a dendrogram), or a subset
                     color="fold_enrichment",           # fill: fold_enrichment, odds_ratio, pvalue/padj (-log10) ...
                     size="overlap",                    # dot size: number of hit genes
                     color_limits=(0, 50),              # values above are squished to the limit
                     color_scale="sqrt", cmap="inferno",
                     max_padj="auto",                   # draw dots where padj <= max(0.05, alpha used for terms); None: draw all
                     term_order="first_query",          # or "as_given"
                     labels_right=True)                 # term labels on the right
```

By default terms are ordered by the first gene set (left to right) in which they are enriched,
then by p-value, which gives a block-diagonal layout.

## Ranked GSEA

```python
# ranked_scores: pd.Series indexed by gene symbol, e.g. signed -log10 p, t-statistic or log fold change
gs = fenrir.gsea(ranked_scores, {"Hallmark": "hallmark", "Reactome": "reactome"},
             min_size=15, max_size=500, permutation_num=1000, seed=0)
gs.head()   # library, term, es, nes, pvalue, padj, fwer, tag_pct, gene_pct, leading_edge
```

Positive NES means enrichment at the top of the ranking. Duplicate genes keep the score with the
largest absolute value; NaN and infinite scores are dropped.

## Gene ID conversion

Gene sets use **symbols**, so convert other ID types first. Supported types: `symbol`, `entrez`,
`ensembl`, `uniprot`, `refseq`.

```python
fenrir.convert_ids(["TP53", "BRCA1", "NOPE1"], "symbol", "entrez")
#   long-format DataFrame (input, output); one-to-many mappings give several rows,
#   unmapped inputs have output = NaN

symbols = fenrir.convert_list(["ENSG00000141510", "ENSG00000012048"], "ensembl", "symbol")
fenrir.convert_list(["Trp53"], "symbol", "entrez", species="mouse")
```

## Other species

```python
mouse_bp = fenrir.load_gene_sets("GO_BP", species="mouse")
res = fenrir.ora(mouse_genes, mouse_bg, {"GO_BP": mouse_bp, "Reactome": "reactome"}, species="mouse")
```

Gene symbols must match the species' convention (for example `Trp53` in mouse, `TP53` in human);
matching is case-insensitive by default.

## Notes

- KEGG is available for human only, as the MSigDB legacy snapshot. Check KEGG's license terms for your use.
- MSigDB is pinned to release 2025.1 by default so results are reproducible.
- Python API summary: `ora`, `ora_multi`, `gsea`, `load_gene_sets`, `load_go`, `load_msigdb`, `available_sources`,
  `read_gmt`, `write_gmt`, `convert_ids`, `convert_list`, `cluster_terms`, `representative_terms`, `dotplot`, `dotplot_multi`.

## Tests

```bash
.venv/bin/python -m pytest -q                  # everything
.venv/bin/python -m pytest -q -m "not network" # offline tests only
```
