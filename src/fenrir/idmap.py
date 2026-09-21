"""Gene ID conversion (symbol / Entrez / Ensembl / UniProt / RefSeq) via MyGene.info."""
import warnings
from typing import Iterable

import pandas as pd

from .species import get_species

# id type -> (MyGene.info query scope, field returned)
ID_TYPES = {
    "symbol": ("symbol,alias", "symbol"),
    "entrez": ("entrezgene", "entrezgene"),
    "ensembl": ("ensembl.gene", "ensembl.gene"),
    "uniprot": ("uniprot", "uniprot.Swiss-Prot"),
    "refseq": ("refseq", "refseq.rna"),
}
_ALIASES = {"entrezgene": "entrez", "ensembl_gene": "ensembl", "ensembl.gene": "ensembl",
            "ensg": "ensembl", "gene_symbol": "symbol", "hgnc": "symbol"}


def _norm(t: str) -> str:
    t = _ALIASES.get(t.lower(), t.lower())
    if t not in ID_TYPES:
        raise ValueError(f"Unknown ID type {t!r}; choose from {sorted(ID_TYPES)}")
    return t


def _flatten(x) -> list[str]:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return []
    if isinstance(x, (list, tuple)):
        return [str(i) for i in x]
    return [str(x)]


def _get(hit: dict, dotted: str):
    cur = hit
    for part in dotted.split("."):
        if isinstance(cur, list):  # e.g. ensembl is a list of dicts
            cur = [c.get(part) for c in cur if isinstance(c, dict)]
            flat = []
            for c in cur:
                flat.extend(_flatten(c))
            return flat
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def convert_ids(ids: Iterable[str], from_type: str = "symbol", to_type: str = "entrez",
                species: str = "human") -> pd.DataFrame:
    """Map gene IDs between types.

    Returns a long-format DataFrame with columns ``input`` and ``output``
    (one row per mapping, so one-to-many mappings give several rows; unmapped
    inputs have ``output`` = NaN). Use :func:`convert_list` for a flat list.
    """
    import mygene

    f, t = _norm(from_type), _norm(to_type)
    ids = list(dict.fromkeys(str(i) for i in ids))
    taxid = get_species(species).taxid
    if f == t:
        return pd.DataFrame({"input": ids, "output": ids})
    mg = mygene.MyGeneInfo()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hits = mg.querymany(ids, scopes=ID_TYPES[f][0], fields=ID_TYPES[t][1],
                            species=taxid, returnall=False, verbose=False)
    rows, seen = [], set()
    for h in hits:
        q = h["query"]
        if h.get("notfound"):
            continue
        for out in _flatten(_get(h, ID_TYPES[t][1])):
            if (q, out) not in seen:
                seen.add((q, out))
                rows.append((q, out))
    df = pd.DataFrame(rows, columns=["input", "output"])
    missing = [i for i in ids if i not in set(df["input"])]
    if missing:
        df = pd.concat([df, pd.DataFrame({"input": missing, "output": pd.NA})], ignore_index=True)
    return df


def convert_list(ids: Iterable[str], from_type: str = "symbol", to_type: str = "entrez",
                 species: str = "human", verbose: bool = True) -> list[str]:
    """Flat, de-duplicated list of converted IDs (unmapped IDs are dropped)."""
    ids = list(ids)
    m = convert_ids(ids, from_type, to_type, species)
    out = list(dict.fromkeys(m["output"].dropna()))
    if verbose:
        n_in = m["input"].nunique()
        n_ok = m.dropna()["input"].nunique()
        print(f"[fenrir.idmap] {n_ok}/{n_in} {from_type} IDs mapped to {to_type} "
              f"({len(out)} unique outputs)")
    return out
