"""Species registry: names/aliases -> taxon id, GO GAF file, MSigDB suffix."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Species:
    name: str
    taxid: int
    gaf: str  # file stem under current.geneontology.org/annotations/
    msigdb: str | None  # MSigDB release suffix ("Hs"/"Mm"); None = not available


_SPECIES = [
    Species("human", 9606, "goa_human", "Hs"),
    Species("mouse", 10090, "mgi", "Mm"),
    Species("rat", 10116, "rgd", None),
    Species("zebrafish", 7955, "zfin", None),
    Species("fly", 7227, "fb", None),
    Species("worm", 6239, "wb", None),
    Species("yeast", 559292, "sgd", None),
    Species("arabidopsis", 3702, "tair", None),
]
_ALIASES = {
    "hsapiens": "human", "homo sapiens": "human", "hs": "human",
    "mmusculus": "mouse", "mus musculus": "mouse", "mm": "mouse",
    "rnorvegicus": "rat", "rattus norvegicus": "rat",
    "drerio": "zebrafish", "danio rerio": "zebrafish",
    "dmelanogaster": "fly", "drosophila": "fly",
    "celegans": "worm", "c. elegans": "worm",
    "scerevisiae": "yeast", "athaliana": "arabidopsis",
}
BY_NAME = {s.name: s for s in _SPECIES}


def get_species(species: str | int) -> Species:
    """Resolve a name, alias or NCBI taxon id to a :class:`Species`."""
    if isinstance(species, int):
        for s in _SPECIES:
            if s.taxid == species:
                return s
    else:
        key = species.strip().lower()
        key = _ALIASES.get(key, key)
        if key in BY_NAME:
            return BY_NAME[key]
    raise ValueError(f"Unsupported species {species!r}. Supported: {sorted(BY_NAME)}")
