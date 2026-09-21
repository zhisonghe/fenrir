"""Gene-set loaders. Every loader returns ``dict[term_label, list[gene_symbol]]``.

GO is built from the official GAF + OBO (annotations propagated to ancestors via
goatools, using ``is_a`` and ``part_of``); Reactome/KEGG/Hallmark/etc. come from
MSigDB through GSEApy. Everything is cached under ``~/.cache/fenrir`` (override with
the ``FENRIR_CACHE_DIR`` env var).
"""
import gzip
from collections import defaultdict

import gseapy as gp

from ._cache import cache_dir, download
from .species import get_species

GO_OBO_URL = "https://current.geneontology.org/ontology/go-basic.obo"
GAF_URL = "https://current.geneontology.org/annotations/{stem}.gaf.gz"
DEFAULT_MSIGDB = "2025.1"  # pinned for reproducibility; pass msigdb_version to change

_ASPECT = {"BP": "biological_process", "MF": "molecular_function", "CC": "cellular_component"}
_GAF_ASPECT = {"P": "BP", "F": "MF", "C": "CC"}

# friendly name -> MSigDB category template ({p} = "" for human, "m" prefix logic below)
_MSIGDB_ALIASES = {
    "hallmark": ("h.all", "mh.all"),
    "reactome": ("c2.cp.reactome", "m2.cp.reactome"),
    "kegg": ("c2.cp.kegg_legacy", None),   # KEGG is human-only in MSigDB
    "kegg_medicus": ("c2.cp.kegg_medicus", None),
    "wikipathways": ("c2.cp.wikipathways", "m2.cp.wikipathways"),
    "biocarta": ("c2.cp.biocarta", "m2.cp.biocarta"),
    "pid": ("c2.cp.pid", None),
    "go_bp_msigdb": ("c5.go.bp", "m5.go.bp"),
    "go_mf_msigdb": ("c5.go.mf", "m5.go.mf"),
    "go_cc_msigdb": ("c5.go.cc", "m5.go.cc"),
}


# ----------------------------------------------------------------------------- GO
def load_go(species: str = "human", aspect: str = "BP", exclude_evidence: tuple = (),
            propagate: bool = True, refresh: bool = False) -> dict[str, list[str]]:
    """GO gene sets for one aspect (``"BP"``, ``"MF"`` or ``"CC"``).

    Parameters
    ----------
    exclude_evidence : evidence codes to drop, e.g. ``("IEA",)`` for
        electronic annotations only.
    propagate : add each gene to all ancestor terms (true-path rule). Almost
        always what you want; without it, enrichment is biased to specific terms.
    """
    from goatools.obo_parser import GODag

    aspect = aspect.upper()
    if aspect not in _ASPECT:
        raise ValueError(f"aspect must be one of {list(_ASPECT)}")
    sp = get_species(species)
    obo = download(GO_OBO_URL, refresh)
    gaf = download(GAF_URL.format(stem=sp.gaf), refresh)
    dag = GODag(str(obo), optional_attrs={"relationship"}, prt=None)

    direct: dict[str, set[str]] = defaultdict(set)
    excl = set(exclude_evidence)
    with gzip.open(gaf, "rt") as fh:
        for line in fh:
            if line.startswith("!"):
                continue
            c = line.rstrip("\n").split("\t")
            if len(c) < 9 or "NOT" in c[3] or c[6] in excl:
                continue
            if _GAF_ASPECT.get(c[8]) != aspect:
                continue
            direct[c[4]].add(c[2])

    genes_by_term: dict[str, set[str]] = defaultdict(set)
    for go_id, genes in direct.items():
        term = dag.get(go_id)
        if term is None or term.is_obsolete:
            continue
        targets = {term.item_id}
        if propagate:
            targets |= term.get_all_upper()
        for t in targets:
            tt = dag[t]
            if tt.namespace == _ASPECT[aspect]:
                genes_by_term[tt.item_id] |= genes

    return {f"{dag[t].name} ({t})": sorted(g) for t, g in genes_by_term.items()}


# ------------------------------------------------------------------------- MSigDB
def load_msigdb(category: str, species: str = "human", version: str = DEFAULT_MSIGDB,
                refresh: bool = False) -> dict[str, list[str]]:
    """MSigDB collection by friendly alias (see ``available_sources()``) or raw
    category (e.g. ``"c2.cp.reactome"``, ``"h.all"``, ``"c7.all"``)."""
    sp = get_species(species)
    if sp.msigdb is None:
        raise ValueError(f"MSigDB has no {sp.name} release; use load_go() for {sp.name}.")
    key = category.lower()
    if key in _MSIGDB_ALIASES:
        human_cat, mouse_cat = _MSIGDB_ALIASES[key]
        cat = human_cat if sp.msigdb == "Hs" else mouse_cat
        if cat is None:
            raise ValueError(f"{category!r} is not available in MSigDB for {sp.name}.")
    else:
        cat = category
    dbver = f"{version}.{sp.msigdb}"
    gmt = cache_dir() / f"msigdb_{dbver}_{cat}.gmt"
    if refresh or not gmt.exists():
        sets = gp.Msigdb().get_gmt(category=cat, dbver=dbver)
        if not sets:
            raise RuntimeError(f"MSigDB returned nothing for {cat!r} ({dbver})")
        write_gmt(sets, gmt)
    return read_gmt(gmt)


# ------------------------------------------------------------------------- GMT IO
def read_gmt(path) -> dict[str, list[str]]:
    out = {}
    with open(path) as fh:
        for line in fh:
            f = line.rstrip("\n").split("\t")
            if len(f) > 2:
                out[f[0]] = [g for g in f[2:] if g]
    return out


def write_gmt(sets: dict[str, list[str]], path) -> None:
    with open(path, "w") as fh:
        for name, genes in sets.items():
            fh.write("\t".join([name, "na", *genes]) + "\n")


# ----------------------------------------------------------------------- front door
def available_sources() -> list[str]:
    return ["GO_BP", "GO_MF", "GO_CC", *_MSIGDB_ALIASES, "<any MSigDB category>", "<path.gmt>"]


def load_gene_sets(source: str, species: str = "human", **kw) -> dict[str, list[str]]:
    """Load a gene-set collection by name.

    ``source``: ``"GO_BP" | "GO_MF" | "GO_CC"`` (GAF-based, any species),
    an MSigDB alias (``"reactome"``, ``"kegg"``, ``"hallmark"``, ``"wikipathways"``...),
    a raw MSigDB category, or a path to a ``.gmt`` file. Extra keyword arguments
    go to :func:`load_go` / :func:`load_msigdb`.
    """
    s = str(source)
    if s.lower().endswith(".gmt"):
        return read_gmt(s)
    if s.upper().startswith("GO_") and s.upper()[3:] in _ASPECT:
        return load_go(species, s.upper()[3:], **kw)
    return load_msigdb(s, species, **kw)
