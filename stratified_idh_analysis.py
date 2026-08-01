#!/usr/bin/env python3
# =============================================================================
#  stratified_idh_analysis.py
#  THE decisive test for the reviewer's question:
#      "Is d-hat just restating IDH biology?"
#
#  Covariate adjustment (what we did so far) is a weaker answer. The strong
#  answer is STRATIFICATION: look INSIDE the IDH-wildtype group only, and
#  INSIDE the IDH-mutant group only. If d-hat still separates survival within
#  each stratum, it cannot be a mere readout of IDH status.
#
#  Settings are IDENTICAL to the main pipeline (paper Section IV):
#      N_GENES = 300, KNN_K = 8, TAU_FRAC = 0.2, flag complex dim 2.
#
#  HONEST WARNING BUILT IN: in TCGA-LGG most patients are IDH-mutant, so the
#  IDH-wildtype stratum is small and may be UNDERPOWERED. The script prints
#  n and events per stratum so a null result can be read correctly (absence of
#  power vs absence of effect). Do not report a non-significant underpowered
#  stratum as evidence of no effect.
#
#  Requirements: pip install gudhi lifelines scikit-learn pandas numpy matplotlib
#  Usage:
#    TCGA only:
#      python stratified_idh_analysis.py TCGA_clinical.csv
#    TCGA + CGGA (strongest evidence):
#      python stratified_idh_analysis.py TCGA_clinical.csv CGGA_expr.txt CGGA_clin.txt
# =============================================================================

import sys
import numpy as np
import pandas as pd
import gudhi
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

# ---- identical to the main pipeline ----------------------------------------
N_GENES = 300
KNN_K = 8
TAU_FRAC = 0.2          # not used for d-hat (d-hat is filter-invariant) but kept
                        # so the construction matches the paper exactly
MIN_STRATUM_EVENTS = 10  # below this we flag the stratum as underpowered
NON_GENE = {"OS_event", "OS_time", "age_days", "gender",
            "idh_mut", "codel_1p19q", "grade"}


# =============================================================================
# topology core (same construction as tcga_topo_survival_v3.py)
# =============================================================================
def build_gene_graph(Xdf):
    G = StandardScaler().fit_transform(Xdf.values.T)
    nn = NearestNeighbors(n_neighbors=KNN_K + 1, metric="correlation").fit(G)
    _, idx = nn.kneighbors(G)
    edges = sorted({(min(i, j), max(i, j)) for i, nb in enumerate(idx) for j in nb[1:]})
    return edges


def dhat_for_cohort(Xdf, edges, label=""):
    Z = StandardScaler().fit_transform(Xdf.values)
    Z = np.nan_to_num(Z)
    out = np.zeros(Z.shape[0])
    for i in range(Z.shape[0]):
        nv = Z[i]
        st = gudhi.SimplexTree()
        for v, fv in enumerate(nv):
            st.insert([v], filtration=float(fv))
        for (u, w) in edges:
            st.insert([u, w], filtration=float(max(nv[u], nv[w])))
        st.expansion(2)
        st.make_filtration_non_decreasing()
        st.compute_persistence()
        fmax = float(np.max(nv))
        d1 = st.persistence_intervals_in_dimension(1)
        if len(d1):
            pers = [max((d if np.isfinite(d) else fmax) - b, 0.0) for b, d in d1]
            out[i] = max(pers) if pers else 0.0
        if (i + 1) % 100 == 0:
            print(f"    {label}d-hat {i+1}/{Z.shape[0]}")
    return out


# =============================================================================
# loaders
# =============================================================================
def load_tcga(path):
    df = pd.read_csv(path, index_col=0)
    genes = [c for c in df.columns if c not in NON_GENE]
    X = df[genes].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X = np.log2(X + 1.0)
    X = X.loc[:, (X > 0).mean(axis=0) >= 0.5]
    top = X.var(axis=0).sort_values(ascending=False).head(N_GENES).index.tolist()
    X = X[top]
    meta = pd.DataFrame(index=df.index)
    meta["OS_time"] = df["OS_time"].astype(float)
    meta["OS_event"] = df["OS_event"].astype(int)
    meta["age"] = pd.to_numeric(df.get("age_days"), errors="coerce")
    for c in ["idh_mut", "codel_1p19q", "grade"]:
        if c in df.columns:
            meta[c] = pd.to_numeric(df[c], errors="coerce")
    print(f"[TCGA] {X.shape[0]} patients x {X.shape[1]} genes; "
          f"events={int(meta['OS_event'].sum())}")
    return X, meta, top


def load_cgga(expr_path, clin_path, ref_genes):
    E = pd.read_csv(expr_path, sep="\t", index_col=0)
    E = E[~E.index.duplicated(keep="first")]
    Xe = E.T
    found = sum(1 for g in ref_genes if g in Xe.columns)
    print(f"[CGGA] {found}/{len(ref_genes)} reference genes found")
    Xe = Xe.reindex(columns=ref_genes)
    Xe = np.log2(Xe.apply(pd.to_numeric, errors="coerce") + 1.0)
    cm = Xe.mean().fillna(0.0)
    Xe = Xe.fillna(cm).fillna(0.0)

    C = pd.read_csv(clin_path, sep="\t")
    C.columns = [c.strip() for c in C.columns]
    idcol = "CGGA_ID" if "CGGA_ID" in C.columns else C.columns[0]
    C = C.set_index(idcol)

    def col(*names):
        for n in names:
            for c in C.columns:
                if c.lower().replace(" ", "") == n.lower().replace(" ", ""):
                    return C[c]
        return None

    meta = pd.DataFrame(index=C.index)
    meta["OS_time"] = pd.to_numeric(col("OS", "OS_days"), errors="coerce")
    meta["OS_event"] = pd.to_numeric(
        col("Censor", "Censor(alive=0;dead=1)", "Status"), errors="coerce")
    meta["age"] = pd.to_numeric(col("Age"), errors="coerce")
    g = col("Grade", "WHO_grade")
    if g is not None:
        meta["grade"] = g.astype(str).str.extract(r"(II+|IV|\d+)")[0].map(
            {"II": 2, "III": 3, "IV": 4, "2": 2, "3": 3, "4": 4})
    idh = col("IDH_mutation_status", "IDH")
    if idh is not None:
        meta["idh_mut"] = idh.astype(str).str.lower().map(
            lambda v: 1 if "mut" in v else (0 if ("wt" in v or "wild" in v) else np.nan))
    cod = col("1p19q_codeletion_status", "1p19q_Codeletion_status", "codel")
    if cod is not None:
        meta["codel_1p19q"] = cod.astype(str).str.lower().map(
            lambda v: 0 if "non" in v else (1 if "codel" in v else np.nan))

    if "grade" in meta.columns:
        meta = meta[meta["grade"].isin([2, 3])]
    common = [s for s in meta.index if s in Xe.index]
    Xe, meta = Xe.loc[common], meta.loc[common]
    meta = meta.dropna(subset=["OS_time", "OS_event"])
    Xe = Xe.loc[meta.index]
    print(f"[CGGA] {len(meta)} WHO II/III patients; "
          f"events={int(meta['OS_event'].sum())}")
    return Xe, meta


# =============================================================================
# the stratified test
# =============================================================================
def stratified_test(dhat, meta, cohort):
    print(f"\n######## {cohort}: IDH-STRATIFIED ANALYSIS ########")
    if "idh_mut" not in meta.columns:
        print("  no IDH column -> cannot stratify")
        return

    idh = meta["idh_mut"].values
    time = meta["OS_time"].values.astype(float)
    event = meta["OS_event"].values.astype(int)

    for name, mask in [("IDH-WILDTYPE", idh == 0), ("IDH-MUTANT", idh == 1)]:
        m = mask & ~pd.isna(idh)
        n, ev = int(m.sum()), int(event[m].sum())
        print(f"\n--- {cohort} / {name}: n={n}, events={ev} ---")
        if n < 20 or ev < 5:
            print("    too few patients/events -> skipped")
            continue
        if ev < MIN_STRATUM_EVENTS:
            print(f"    [!] UNDERPOWERED ({ev} events): a null result here means "
                  f"'not enough power', NOT 'no effect'")

        d, t, e = dhat[m], time[m], event[m]

        # (a) KM median split within the stratum
        hi = d >= np.median(d)
        lr = logrank_test(t[hi], t[~hi], e[hi], e[~hi])
        print(f"    log-rank (median split): p = {lr.p_value:.4g}  "
              f"(high n={int(hi.sum())}, low n={int((~hi).sum())})")
        kmf = KaplanMeierFitter()
        for lab, mm in [("high-dhat", hi), ("low-dhat", ~hi)]:
            kmf.fit(t[mm], e[mm], label=lab)
            ms = kmf.median_survival_time_
            print(f"      {lab}: median survival = "
                  f"{'not reached' if not np.isfinite(ms) else f'{ms:.0f}'}")

        # (b) continuous d-hat Cox within the stratum, adjusted for age (+1p19q, grade)
        cols = {"dhat": d}
        for c in ["age", "codel_1p19q", "grade"]:
            if c in meta.columns:
                cols[c] = meta[c].values[m]
        F = pd.DataFrame(cols)
        F["OS_time"], F["OS_event"] = t, e
        F = F.dropna()
        keep = [c for c in F.columns if c not in ("OS_time", "OS_event")
                and F[c].std() > 1e-8]
        if "dhat" not in keep or len(F) < 20:
            print("    Cox skipped (degenerate)")
            continue
        Fz = F.copy()
        Fz[keep] = (F[keep] - F[keep].mean()) / F[keep].std()
        try:
            cph = CoxPHFitter(penalizer=0.1).fit(
                Fz[keep + ["OS_time", "OS_event"]], "OS_time", "OS_event")
            r = cph.summary.loc["dhat"]
            adj = [c for c in keep if c != "dhat"]
            print(f"    Cox within stratum (adj. for {adj}); "
                  f"n={len(F)}, events={int(F['OS_event'].sum())}:")
            print(f"      dhat  HR={np.exp(r['coef']):.3f}  p={r['p']:.4g}  "
                  f"(95% CI {np.exp(r['coef lower 95%']):.2f}"
                  f"-{np.exp(r['coef upper 95%']):.2f})")
            verdict = ("SIGNIFICANT within stratum -> not a pure IDH readout"
                       if r["p"] < 0.05 else
                       "not significant within this stratum")
            print(f"      -> {verdict}")
        except Exception as ex:
            print(f"    Cox failed: {ex}")


def main():
    if len(sys.argv) < 2:
        print("usage: python stratified_idh_analysis.py TCGA_clinical.csv "
              "[CGGA_expr.txt CGGA_clin.txt]")
        sys.exit(1)

    Xt, meta_t, ref_genes = load_tcga(sys.argv[1])
    edges = build_gene_graph(Xt)
    print(f"[graph] {Xt.shape[1]} nodes, {len(edges)} edges "
          f"(N_GENES={N_GENES}, KNN_K={KNN_K}) -- matches the paper")
    print("[TCGA] computing d-hat ...")
    dhat_t = dhat_for_cohort(Xt, edges, "TCGA ")
    stratified_test(dhat_t, meta_t, "TCGA-LGG")

    if len(sys.argv) >= 4:
        Xe, meta_e = load_cgga(sys.argv[2], sys.argv[3], ref_genes)
        print("[CGGA] computing d-hat (graph fixed from TCGA) ...")
        dhat_e = dhat_for_cohort(Xe, edges, "CGGA ")
        stratified_test(dhat_e, meta_e, "CGGA")

    print("\n=========================================================")
    print("HOW TO READ THIS:")
    print("  Significant in BOTH strata (either cohort) -> strongest possible")
    print("  answer to 'is it just IDH?': NO, it works inside each IDH group.")
    print("  Significant in one stratum only -> report honestly, note the other")
    print("  stratum's event count (power).")
    print("  Non-significant everywhere WITH adequate events -> the signal is")
    print("  largely IDH-driven; the paper must be reframed accordingly.")
    print("=========================================================")


if __name__ == "__main__":
    main()
