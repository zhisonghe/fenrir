import numpy as np
import pandas as pd
import pytest

import fenrir

pytestmark = pytest.mark.network


def test_go_propagation_human():
    bp = fenrir.load_go("human", "BP")
    child = next(v for k, v in bp.items() if k.startswith("interferon-mediated signaling pathway"))
    assert len(bp) > 10000
    root = bp["biological_process (GO:0008150)"]
    assert set(child) <= set(root) and len(root) > 15000


def test_msigdb_sources():
    assert len(fenrir.load_gene_sets("hallmark")) == 50
    assert any(k.startswith("KEGG") for k in fenrir.load_gene_sets("kegg"))
    assert len(fenrir.load_gene_sets("reactome", species="mouse")) > 1000
    with pytest.raises(ValueError):
        fenrir.load_gene_sets("kegg", species="mouse")


def test_convert_ids():
    m = fenrir.convert_ids(["TP53", "BRCA1", "NOTAGENE123"], "symbol", "entrez")
    d = dict(zip(m["input"], m["output"]))
    assert d["TP53"] == "7157" and d["BRCA1"] == "672" and pd.isna(d["NOTAGENE123"])
    ens = fenrir.convert_list(["7157"], "entrez", "ensembl")
    assert ens == ["ENSG00000141510"]
    assert fenrir.convert_list(["Trp53"], "symbol", "entrez", species="mouse") == ["22059"]


def test_end_to_end_ora_and_gsea():
    hall = fenrir.load_gene_sets("hallmark")
    genes = hall["HALLMARK_INTERFERON_GAMMA_RESPONSE"][:60]
    bg = sorted({g for s in hall.values() for g in s})
    res = fenrir.ora(genes, bg, {"hallmark": hall})
    assert res.loc[0, "term"].startswith("HALLMARK_INTERFERON") and res.loc[0, "padj"] < 1e-10

    rng = np.random.default_rng(0)
    rank = pd.Series(rng.normal(size=len(bg)), index=bg)
    rank[hall["HALLMARK_INTERFERON_GAMMA_RESPONSE"]] += 1.5
    g = fenrir.gsea(rank, hall, permutation_num=200)
    top = g.iloc[0]
    assert top["term"] == "HALLMARK_INTERFERON_GAMMA_RESPONSE" and top["nes"] > 0
