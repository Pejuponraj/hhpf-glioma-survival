#!/usr/bin/env python3
# =============================================================================
#  loop_gene_analysis.py
#  Reviewer issue M6: WHICH genes generate the persistent loops that drive the
#  prognostic descriptor d-hat? This script identifies the genes at which the
#  dominant loop forms in high-d-hat (poor-prognosis) patients, aggregates them,
#  and (optionally) runs pathway/gene-set enrichment. The output gene + pathway
#  lists are the material to send the clinical co-author for interpretation.
#
#  Method (honest, computable): for each patient we take the H1 generator with the
#  largest persistence (the dominant loop) and record the two genes of the *birth
#  edge* -- the critical edge at which that loop closes. Aggregating these across
#  high-d-hat patients gives the genes most often responsible for dominant loops.
#  (Full cycle-vertex extraction is not exposed by the high-level API; the birth
#  edge is a robust, defensible proxy for the loop's critical locus.)
#
#  Requirements: pip install gudhi scikit-learn pandas numpy  (gseapy optional)
#  Usage:  python loop_gene_analysis.py tcga_lgg/merged_survival_ready_clinical.csv
# =============================================================================

import sys
import numpy as np
import pandas as pd
import gudhi
from collections import Counter
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

N_GENES = 300
KNN_K = 8
HIGH_FRAC = 0.5          # "high-dhat" = top half by dominant loop persistence
TOP_GENES = 30           # genes to report / enrich
NON_GENE = {"OS_event", "OS_time", "age_days", "gender",
            "idh_mut", "codel_1p19q", "grade"}


def load(path):
    df = pd.read_csv(path, index_col=0)
    genes = [c for c in df.columns if c not in NON_GENE]
    X = df[genes].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X = np.log2(X + 1.0)
    X = X.loc[:, (X > 0).mean(axis=0) >= 0.5]
    top = X.var(axis=0).sort_values(ascending=False).head(N_GENES).index.tolist()
    return X[top], top


def build_graph(Xdf):
    G = StandardScaler().fit_transform(Xdf.values.T)
    nn = NearestNeighbors(n_neighbors=KNN_K + 1, metric="correlation").fit(G)
    _, idx = nn.kneighbors(G)
    edges = sorted({(min(i, j), max(i, j)) for i, nb in enumerate(idx) for j in nb[1:]})
    return edges


def dominant_loop_edge(nv, edges):
    """Return (dhat, (v1, v2)) for the birth edge of the most-persistent H1 class."""
    st = gudhi.SimplexTree()
    for v, fv in enumerate(nv):
        st.insert([v], filtration=float(fv))
    for (u, w) in edges:
        st.insert([u, w], filtration=float(max(nv[u], nv[w])))
    st.expansion(2)
    st.make_filtration_non_decreasing()
    st.compute_persistence()
    fmax = float(np.max(nv))
    best_pers, best_edge = -1.0, None
    for s_birth, s_death in st.persistence_pairs():
        if len(s_birth) != 2:            # only H1 births (edges)
            continue
        b = st.filtration(s_birth)
        d = st.filtration(s_death) if len(s_death) else fmax
        pers = (d if np.isfinite(d) else fmax) - b
        if pers > best_pers:
            best_pers, best_edge = pers, (s_birth[0], s_birth[1])
    return best_pers, best_edge


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "tcga_lgg/merged_survival_ready_clinical.csv"
    Xdf, genes = load(path)
    edges = build_graph(Xdf)
    Z = StandardScaler().fit_transform(Xdf.values)
    Z = np.nan_to_num(Z)
    print(f"[loop-genes] {Z.shape[0]} patients, {len(genes)} genes, "
          f"{len(edges)} edges")

    dhat, loop_edges = [], []
    for i in range(Z.shape[0]):
        p, e = dominant_loop_edge(Z[i], edges)
        dhat.append(p); loop_edges.append(e)
        if (i + 1) % 100 == 0:
            print(f"    {i+1}/{Z.shape[0]}")
    dhat = np.array(dhat)

    # high-dhat (poor-prognosis) patients
    thr = np.quantile(dhat, 1 - HIGH_FRAC)
    high = dhat >= thr
    print(f"[loop-genes] high-dhat patients: {high.sum()} (dhat >= {thr:.3f})")

    # aggregate the genes on the dominant-loop birth edge
    cnt = Counter()
    for i in np.where(high)[0]:
        e = loop_edges[i]
        if e is None:
            continue
        cnt[genes[e[0]]] += 1
        cnt[genes[e[1]]] += 1
    tbl = pd.DataFrame(cnt.most_common(), columns=["gene", "loop_count"])
    tbl["frac_of_high_dhat"] = (tbl["loop_count"] / high.sum()).round(3)
    tbl.to_csv("loop_driving_genes.csv", index=False)
    print(f"[loop-genes] wrote loop_driving_genes.csv "
          f"({len(tbl)} genes); top {TOP_GENES}:")
    print(tbl.head(TOP_GENES).to_string(index=False))

    # optional enrichment (needs internet; safe to skip)
    top_list = tbl["gene"].head(TOP_GENES).tolist()
    try:
        import gseapy as gp
        print("\n[enrichment] querying Enrichr (KEGG, GO Biological Process) ...")
        enr = gp.enrichr(gene_list=top_list,
                         gene_sets=["KEGG_2021_Human",
                                    "GO_Biological_Process_2021"],
                         organism="human", outdir=None)
        res = enr.results.sort_values("Adjusted P-value").head(20)
        res.to_csv("loop_enrichment.csv", index=False)
        print("[enrichment] wrote loop_enrichment.csv; top terms:")
        print(res[["Gene_set", "Term", "Adjusted P-value", "Genes"]]
              .head(10).to_string(index=False))
    except Exception as e:
        print(f"\n[enrichment] skipped ({e}). Send loop_driving_genes.csv to a "
              f"gene-set tool (Enrichr/DAVID/g:Profiler) or the clinical co-author.")

    print("\nDONE. Send loop_driving_genes.csv (and loop_enrichment.csv if present) "
          "to the oncologist co-author for biological interpretation (M6).")


if __name__ == "__main__":
    main()
