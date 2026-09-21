import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest

import fenrir

BG = [f"G{i}" for i in range(300)]
# two redundant families per "biology": (A, A2, A3) and (B, B2); plus C
SETS = {"A": BG[:30], "A2": BG[:28], "A3": BG[2:30], "B": BG[100:140], "B2": BG[100:135],
        "C": BG[200:230], "noise": BG[250:290]}
QUERIES = {"q1": BG[:30] + BG[100:110], "q2": BG[100:140] + BG[200:230], "q3": BG[200:230]}


def test_ora_multi_matches_single_ora():
    multi = fenrir.ora_multi(QUERIES, BG, SETS, min_size=5)
    assert list(dict.fromkeys(multi["query"])) == ["q1", "q2", "q3"]
    for q, genes in QUERIES.items():
        single = fenrir.ora(genes, BG, SETS, min_size=5).set_index("term")["pvalue"]
        got = multi[multi["query"] == q].set_index("term")["pvalue"]
        assert got.sort_index().to_numpy() == pytest.approx(single.sort_index().to_numpy())


def test_ora_multi_from_labelled_series():
    labels = pd.Series({g: "x" for g in QUERIES["q1"]} | {g: "y" for g in QUERIES["q3"]})
    res = fenrir.ora_multi(labels, BG, SETS)
    assert set(res["query"]) == {"x", "y"}


def test_ora_multi_warns_per_query_about_missing_background():
    with pytest.warns(UserWarning, match=r"\[q1\].*not in the background"):
        fenrir.ora_multi({"q1": QUERIES["q1"] + ["ZZZ"], "q3": QUERIES["q3"]}, BG, SETS)


@pytest.mark.parametrize("method", ["louvain", "leiden", "hierarchical"])
def test_cluster_terms_methods(method):
    res = fenrir.ora_multi(QUERIES, BG, SETS)
    sig = res[res["padj"] < 0.05]
    cl = fenrir.cluster_terms(sig, method=method).set_index(["query", "term"])["cluster"]
    assert cl["q1", "A"] == cl["q1", "A2"] == cl["q1", "A3"]
    assert cl["q1", "A"] != cl["q1", "B"]
    reps = fenrir.cluster_terms(sig, method=method)
    assert reps.groupby("cluster")["is_representative"].sum().eq(1).all()


def test_representative_metric_and_union():
    res = fenrir.ora_multi(QUERIES, BG, SETS)
    by_p = fenrir.cluster_terms(res[(res["query"] == "q1") & (res["padj"] < 0.05)], by="pvalue")
    by_n = fenrir.cluster_terms(res[(res["query"] == "q1") & (res["padj"] < 0.05)], by="overlap")
    for df, col, best in ((by_p, "pvalue", "min"), (by_n, "overlap", "max")):
        for _, g in df.groupby("cluster"):
            rep = g[g.is_representative].iloc[0][col]
            assert rep == getattr(g[col], best)()
    reps = fenrir.representative_terms(res, alpha=0.05)
    assert reps["term"].is_unique
    assert set(reps["first_query"]) <= {"q1", "q2", "q3"}
    # C is a representative in q2 and q3 -> counted once, in 2 queries
    c = reps[reps["term"] == "C"].iloc[0]
    assert c["n_queries"] == 2 and c["first_query"] == "q2"


def test_dotplot_multi_labels_match_dots():
    res = fenrir.ora_multi(QUERIES, BG, SETS)
    reps = fenrir.representative_terms(res, alpha=0.05)
    ax = fenrir.dotplot_multi(res, reps)
    labels = {int(t.get_position()[1]): t.get_text() for t in ax.get_yticklabels()}
    xy = ax.collections[0].get_offsets()
    queries = [t.get_text() for t in ax.get_xticklabels()]
    drawn = {(queries[int(x)], labels[int(y)]) for x, y in xy}
    sig = res[(res["padj"] <= 0.05) & res["term"].isin(reps["term"])]
    assert drawn == set(zip(sig["query"], sig["term"]))
    assert queries == ["q1", "q2", "q3"]


def test_dotplot_multi_options():
    res = fenrir.ora_multi(QUERIES, BG, SETS)
    ax = fenrir.dotplot_multi(res, ["A", "C"], queries=["q3", "q1"], color="padj", size="fold_enrichment",
                              term_order="as_given", labels_right=True, max_padj=None)
    assert [t.get_text() for t in ax.get_xticklabels()] == ["q3", "q1"]
    with pytest.raises(ValueError):
        fenrir.dotplot_multi(res, ["does not exist"])


def test_no_significant_terms_is_handled():
    res = fenrir.ora_multi({"q": BG[250:252]}, BG, SETS)
    assert fenrir.cluster_terms(res[res["padj"] < 1e-12]).empty
    assert fenrir.representative_terms(res, alpha=1e-12).empty


def test_clustering_and_representatives_are_per_query():
    """Each query is clustered on its own; pooling happens only afterwards."""
    res = fenrir.ora_multi(QUERIES, BG, SETS)
    sig = res[res["padj"] < 0.05]
    cl = fenrir.cluster_terms(sig)
    assert (cl.groupby("cluster")["query"].nunique() == 1).all()          # no cluster mixes queries
    pooled = set(zip(*[fenrir.representative_terms(res, alpha=0.05)[c] for c in ("library", "term")]))
    manual = set()
    for _, g in res.groupby("query"):                                      # explicit per-query loop
        c = fenrir.cluster_terms(g[g["padj"] < 0.05])
        manual |= set(zip(c[c["is_representative"]]["library"], c[c["is_representative"]]["term"]))
    assert pooled == manual
    # a term that is redundant with another one only *across* queries is not merged away
    two = pd.concat([res[(res["query"] == "q1") & (res["term"] == "A")],
                     res[(res["query"] == "q3") & (res["term"] == "C")]])
    assert fenrir.cluster_terms(two)["is_representative"].all()


def test_dotplot_draws_every_selected_term_even_with_lenient_alpha():
    res = fenrir.ora_multi(QUERIES, BG, SETS)
    # loose alpha: some representatives have 0.05 < padj < alpha in the query they came from
    reps = fenrir.representative_terms(res, alpha=0.9)
    assert reps.attrs["alpha"] == 0.9
    ax = fenrir.dotplot_multi(res, reps)                                   # max_padj="auto"
    assert len(ax.get_yticklabels()) == len(reps)


def test_dotplot_warns_about_terms_that_cannot_be_drawn():
    res = fenrir.ora_multi(QUERIES, BG, SETS)
    reps = fenrir.representative_terms(res, alpha=0.9)
    thr = res.loc[res["term"].isin(reps["term"]), "padj"].min()            # keeps only the single best result
    with pytest.warns(UserWarning, match=r"not drawn"):
        ax = fenrir.dotplot_multi(res, reps, max_padj=thr)
    assert len(ax.get_yticklabels()) < len(reps)
