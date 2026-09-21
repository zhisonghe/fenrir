"""fenrir: notebook-friendly functional enrichment (ORA + GSEA)."""
from .annotations import available_sources, load_gene_sets, load_go, load_msigdb, read_gmt, write_gmt
from .cluster import cluster_terms, representative_terms
from .gsea import gsea
from .idmap import convert_ids, convert_list
from .ora import ora, ora_multi
from .plots import dotplot, dotplot_multi

__all__ = ["ora", "gsea", "load_gene_sets", "load_go", "load_msigdb", "available_sources",
           "read_gmt", "write_gmt", "convert_ids", "convert_list", "cluster_terms", "representative_terms", "ora_multi", "dotplot", "dotplot_multi"]
