import gseapy as gp
import numpy as np
import pandas as pd
import pytest
from scipy.stats import fisher_exact

import fenrir

BG = [f"G{i}" for i in range(200)]
SETS = {"A": BG[:20], "B": BG[20:60], "C": BG[10:30] + ["OUTSIDE1", "OUTSIDE2"], "tiny": BG[:3]}
GENES = BG[:12] + BG[25:28]


def test_fisher_matches_scipy():
    res = fenrir.ora(GENES, BG, SETS, min_size=5).set_index("term")
    n, N = len(GENES), len(BG)
    for t in ("A", "B", "C"):
        m = set(SETS[t]) & set(BG)
        k, K = len(m & set(GENES)), len(m)
        p = fisher_exact([[k, n - k], [K - k, N - K - n + k]], alternative="greater")[1]
        assert res.loc[t, "pvalue"] == pytest.approx(p)
    assert "tiny" not in res.index          # below min_size
    assert res.loc["C", "term_size"] == 20  # out-of-background genes ignored


def test_matches_gseapy_enrich():
    ours = fenrir.ora(GENES, BG, SETS, min_size=1).set_index("term")["pvalue"]
    theirs = gp.enrich(gene_list=GENES, gene_sets=SETS, background=BG, outdir=None, no_plot=True,
                       verbose=False).results.set_index("Term")["P-value"]
    for t in theirs.index.intersection(ours.index):
        assert ours[t] == pytest.approx(theirs[t])


def test_ease_is_more_conservative():
    f = fenrir.ora(GENES, BG, SETS, method="fisher").set_index("term")
    e = fenrir.ora(GENES, BG, SETS, method="ease").set_index("term")
    assert (e["pvalue"] >= f["pvalue"] - 1e-12).all()
    one_hit = fenrir.ora(["G100"], BG, {"X": BG[95:110]}, method="ease", min_size=1)
    assert one_hit.loc[0, "pvalue"] == 1.0


def test_genes_outside_background_warn():
    with pytest.warns(UserWarning, match="not in the background"):
        res = fenrir.ora(GENES + ["NOT_IN_BG"], BG, SETS)
    assert res.attrs["n_genes"] == len(GENES)


def test_multi_library_and_case_insensitive():
    libs = {"lib1": SETS, "lib2": {"Z": [g.lower() for g in BG[:15]]}}
    res = fenrir.ora(GENES, BG, libs)
    assert set(res["library"]) == {"lib1", "lib2"}
    assert res.groupby("library")["padj"].min().notna().all()


def test_cluster_terms_groups_redundant_sets():
    sets = {"A": BG[:20], "A2": BG[:19], "B": BG[20:60]}
    res = fenrir.cluster_terms(fenrir.ora(BG[:20] + BG[30:50], BG, sets))
    cl = res.set_index("term")["cluster"]
    assert cl["A"] == cl["A2"] != cl["B"]
    assert res.groupby("cluster")["is_representative"].sum().eq(1).all()
