#!/usr/bin/env python3
# =============================================================================
#  cgga_external_validation.py
#  EXTERNAL VALIDATION of the topological survival signature on the Chinese
#  Glioma Genome Atlas (CGGA), independent of TCGA. This is the single most
#  important step for a Q1 claim: does the dominant loop-persistence descriptor
#  d-hat replicate as a prognostic, IDH/1p19q-independent marker in a second,
#  unrelated cohort?
#
#  DESIGN (proper external validation):
#    * The reference co-expression graph and gene set are FIXED from TCGA (train).
#    * CGGA expression is aligned to the SAME genes; d-hat is computed on CGGA
#      patients with the SAME lower-star construction.
#    * Stratification (median split of CGGA d-hat) + multivariable Cox on CGGA.
#    Nothing is re-tuned on CGGA.
#
#  GET THE CGGA DATA (manual, one-time):
#    http://www.cgga.org.cn/download.jsp  -> DataSet ID mRNAseq_693
#    download 'Clinical Data' and 'Expression Data from STAR+RSEM', unzip:
#      CGGA.mRNAseq_693.RSEM-genes.20200506.txt        (expression; genes x samples)
#      CGGA.mRNAseq_693_clinical.20200506.txt          (clinical)
#
#  Requirements: pip install gudhi lifelines scikit-learn pandas numpy matplotlib
#  Usage:
#    python cgga_external_validation.py TCGA_clinical.csv CGGA_expr.txt CGGA_clin.txt
# =============================================================================

import sys
import numpy as np
import pandas as pd
import gudhi
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test

N_GENES = 300
KNN_K = 8
TAU_FRAC = 0.20
SEED = 0
NON_GENE = {"OS_event", "OS_time", "age_days", "gender",
            "idh_mut", "codel_1p19q", "grade"}
rng = np.random.default_rng(SEED)


# ---------- shared topology core (identical to the TCGA pipeline) -------------
def build_gene_graph(Xdf):
    G = StandardScaler().fit_transform(Xdf.values.T)
    nn = NearestNeighbors(n_neighbors=KNN_K + 1, metric="correlation").fit(G)
    _, idx = nn.kneighbors(G)
    edges = sorted({(min(i, j), max(i, j)) for i, nb in enumerate(idx) for j in nb[1:]})
    return edges


def dhat_for_cohort(Xdf, edges):
    """dominant loop persistence per patient (cohort-standardized node function)."""
    Z = StandardScaler().fit_transform(Xdf.values)
    Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)   # bulletproof vs NaN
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
            print(f"    d-hat {i+1}/{Z.shape[0]}")
    return out


# ---------- TCGA (reference: fixes the gene set and graph) --------------------
def load_tcga(path):
    df = pd.read_csv(path, index_col=0)
    genes = [c for c in df.columns if c not in NON_GENE]
    X = df[genes].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    X = np.log2(X + 1.0)
    X = X.loc[:, (X > 0).mean(axis=0) >= 0.5]
    top = X.var(axis=0).sort_values(ascending=False).head(N_GENES).index.tolist()
    print(f"[TCGA] reference gene set = {len(top)} genes")
    return X[top], top


# ---------- CGGA (external test) ---------------------------------------------
def load_cgga(expr_path, clin_path, ref_genes):
    # expression: genes x samples -> samples x genes, aligned to ref_genes
    E = pd.read_csv(expr_path, sep="\t", index_col=0)
    E = E[~E.index.duplicated(keep="first")]
    Xe = E.T                                    # samples x genes
    present = [g for g in ref_genes if g in Xe.columns]
    print(f"[CGGA] {len(present)}/{len(ref_genes)} reference genes found in CGGA")
    Xe = Xe.reindex(columns=ref_genes)          # same order; missing -> NaN
    Xe = np.log2(Xe.apply(pd.to_numeric, errors="coerce") + 1.0)
    # impute: fully-missing genes -> 0; partially-missing -> column mean
    colmean = Xe.mean()
    colmean = colmean.fillna(0.0)
    Xe = Xe.fillna(colmean)
    Xe = Xe.fillna(0.0)                          # any residual NaN -> 0

    # clinical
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

    os_time = pd.to_numeric(col("OS", "OS_days"), errors="coerce")
    censor = pd.to_numeric(col("Censor", "Censor(alive=0;dead=1)", "Status"),
                           errors="coerce")
    age = pd.to_numeric(col("Age"), errors="coerce")
    grade_raw = col("Grade", "WHO_grade")
    idh_raw = col("IDH_mutation_status", "IDH")
    codel_raw = col("1p19q_codeletion_status", "1p19q_Codeletion_status", "codel")

    clin = pd.DataFrame(index=C.index)
    clin["OS_time"] = os_time
    clin["OS_event"] = censor
    clin["age"] = age
    if grade_raw is not None:
        clin["grade"] = grade_raw.astype(str).str.extract(r"(II+|IV|\d+)")[0].map(
            {"II": 2, "III": 3, "IV": 4, "2": 2, "3": 3, "4": 4})
    if idh_raw is not None:
        clin["idh_mut"] = idh_raw.astype(str).str.lower().map(
            lambda v: 1 if "mut" in v else (0 if ("wt" in v or "wild" in v) else np.nan))
    if codel_raw is not None:
        clin["codel_1p19q"] = codel_raw.astype(str).str.lower().map(
            lambda v: 0 if "non" in v else (1 if "codel" in v else np.nan))

    # restrict to lower-grade glioma (WHO II/III) to match TCGA-LGG
    if "grade" in clin.columns:
        before = len(clin)
        clin = clin[clin["grade"].isin([2, 3])]
        print(f"[CGGA] restricted to WHO II/III: {len(clin)}/{before}")

    # align expression and clinical by sample id
    common = [s for s in clin.index if s in Xe.index]
    Xe = Xe.loc[common]
    clin = clin.loc[common]
    clin = clin.dropna(subset=["OS_time", "OS_event"])
    Xe = Xe.loc[clin.index]
    print(f"[CGGA] analysable: {len(clin)} patients, "
          f"events={int(clin['OS_event'].sum())}")
    return Xe, clin


# ---------- validation --------------------------------------------------------
def validate(dhat, clin):
    time = clin["OS_time"].values.astype(float)
    event = clin["OS_event"].values.astype(int)
    med = np.median(dhat)
    hi = dhat >= med
    print("\n[CGGA stratification] median split of d-hat:")
    lr = logrank_test(time[hi], time[~hi], event[hi], event[~hi])
    print(f"    log-rank p = {lr.p_value:.4g}  (high n={hi.sum()}, low n={(~hi).sum()})")
    kmf = KaplanMeierFitter()
    for lab, m in [("high-dhat", hi), ("low-dhat", ~hi)]:
        kmf.fit(time[m], event[m], label=lab)
        print(f"    {lab}: median survival = {kmf.median_survival_time_:.0f}")

    # KM figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4.2))
        for lab, m, c in [(f"high $\\hat d$ (n={hi.sum()})", hi, "#c0392b"),
                          (f"low $\\hat d$ (n={(~hi).sum()})", ~hi, "#2c7fb8")]:
            kmf.fit(time[m], event[m], label=lab)
            kmf.plot_survival_function(ax=ax, color=c, linewidth=2)
        ax.set_xlabel("Overall survival (days)"); ax.set_ylabel("Survival probability")
        ax.set_title(f"CGGA external validation\nlog-rank p = {lr.p_value:.2e}")
        ax.set_ylim(0, 1.02); ax.legend(frameon=False); ax.grid(alpha=0.25)
        fig.tight_layout(); fig.savefig("km_cgga.pdf", bbox_inches="tight")
        fig.savefig("km_cgga.png", dpi=200, bbox_inches="tight"); plt.close(fig)
        print("    [figure] wrote km_cgga.pdf / km_cgga.png")
    except Exception as e:
        print(f"    [figure] skipped: {e}")

    # multivariable Cox: d-hat adjusted for age + IDH + 1p19q (+ grade)
    feat = {"dhat": dhat, "OS_time": time, "OS_event": event}
    for c in ["age", "idh_mut", "codel_1p19q", "grade"]:
        if c in clin.columns:
            feat[c] = clin[c].values
    F = pd.DataFrame(feat).dropna()
    cov = [c for c in F.columns if c not in ("OS_time", "OS_event") and F[c].std() > 1e-8]
    Fz = F.copy(); Fz[cov] = (F[cov] - F[cov].mean()) / F[cov].std()
    try:
        cph = CoxPHFitter(penalizer=0.1).fit(Fz[cov + ["OS_time", "OS_event"]],
                                             "OS_time", "OS_event")
        r = cph.summary.loc["dhat"]
        print(f"\n[CGGA multivariable Cox] adjusted for {[c for c in cov if c!='dhat']}; "
              f"n={len(F)}, events={int(F['OS_event'].sum())}:")
        print(f"    dhat  HR={np.exp(r['coef']):.3f}  p={r['p']:.4g}  "
              f"(95% CI {np.exp(r['coef lower 95%']):.2f}-{np.exp(r['coef upper 95%']):.2f})")
        print("    -> if p<0.05, the topological signal REPLICATES independently in CGGA.")
    except Exception as e:
        print(f"    Cox failed: {e}")


def main():
    if len(sys.argv) < 4:
        print("usage: python cgga_external_validation.py "
              "TCGA_clinical.csv CGGA_expr.txt CGGA_clin.txt")
        sys.exit(1)
    tcga_csv, cgga_expr, cgga_clin = sys.argv[1], sys.argv[2], sys.argv[3]
    Xt, ref_genes = load_tcga(tcga_csv)
    edges = build_gene_graph(Xt)                # graph FIXED from TCGA
    print("[graph] reference co-expression graph built on TCGA")
    Xe, clin = load_cgga(cgga_expr, cgga_clin, ref_genes)
    print("[CGGA] computing d-hat on external cohort ...")
    dhat = dhat_for_cohort(Xe, edges)
    validate(dhat, clin)
    print("\nDONE. Report the CGGA log-rank p and the CGGA multivariable-Cox p. "
          "Both significant => external validation supports a Q1 claim.")


if __name__ == "__main__":
    main()