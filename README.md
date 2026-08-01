# hhpf-glioma-survival
# HHPF Topological Survival Signature for Glioma

Code for the paper **"H-Hyperconnected Topological Filtering of Gene-Expression
Networks: A Prognostic Signature for Glioma Survival Independent of IDH and
1p/19q Status, Validated Across Two Cohorts."**

We build a per-patient topological representation of gene expression (persistent
homology of each patient's profile on a cohort reference co-expression graph),
filter it with an H-hyperconnected hereditary construction (HHPF), and show that
the dominant loop-persistence descriptor `d-hat` stratifies glioma overall
survival in **TCGA-LGG** and the independent **CGGA** cohort, independent of IDH
mutation, 1p/19q codeletion and WHO grade.

## 1. Requirements

- Python 3.11-3.14
- Install packages:

```
pip install gudhi persim lifelines scikit-survival scikit-learn pandas numpy matplotlib scipy requests gseapy
```

Note: gudhi and scikit-survival are compiled packages. If a wheel is not available
for your Python version, use Python 3.11/3.12 or a conda environment.

## 2. Data

No raw data is redistributed here; all data is public.

- TCGA-LGG (expression + survival): NCI GDC (https://api.gdc.cancer.gov, Release 45),
  STAR-Counts, primary-tumour samples.
- Clinical markers (IDH, 1p/19q): cBioPortal study lgg_tcga_pan_can_atlas_2018.
- CGGA (external validation): dataset mRNAseq_693 (STAR+RSEM FPKM + clinical) from
  http://www.cgga.org.cn/download.jsp

## 3. Scripts and run order

| Step | Script | Produces |
|------|--------|----------|
| 1 | gdc_download_tcga.py | tcga_lgg/merged_survival_ready.csv |
| 2 | add_clinical_lgg.py | ..._clinical.csv (adds IDH / 1p19q / grade) |
| 3 | tcga_topo_survival_v3.py | main analysis + reviewer stats; km_dhat.pdf |
| 4 | cgga_external_validation.py | CGGA validation; km_cgga.pdf |
| 5 | stratified_idh_analysis.py | within-IDH-stratum Cox (TCGA + CGGA) |
| 6 | loop_gene_analysis.py | loop-generating genes + enrichment |

### Example commands

```
python gdc_download_tcga.py
python add_clinical_lgg.py tcga_lgg/merged_survival_ready.csv
python tcga_topo_survival_v3.py tcga_lgg/merged_survival_ready_clinical.csv
python cgga_external_validation.py tcga_lgg/merged_survival_ready_clinical.csv CGGA.mRNAseq_693.RSEM-genes.20200506.txt CGGA.mRNAseq_693_clinical.20200506.txt
python stratified_idh_analysis.py tcga_lgg/merged_survival_ready_clinical.csv CGGA.mRNAseq_693.RSEM-genes.20200506.txt CGGA.mRNAseq_693_clinical.20200506.txt
python loop_gene_analysis.py tcga_lgg/merged_survival_ready_clinical.csv
```

## 4. Method parameters (identical across all scripts)

- Top N_GENES = 300 highest-variance genes as graph nodes
- KNN_K = 8 correlation neighbours per gene
- Flag complex to dimension 2; lower-star filtration by standardized expression
- HHPF threshold tau = c * d-hat, c = 0.20
- Survival: penalised Cox; Harrell C-index with 50 bootstrap resamples;
  Kaplan-Meier + log-rank; multivariable Cox for independence

The dominant descriptor d-hat is retained by the filter by construction, so the
HHPF invariance guarantee characterises the robustness of the representation, not
a computation step for d-hat (see paper, Section III-D).

## 5. Key results

- TCGA-LGG (n=469, 126 deaths): log-rank p = 7.4e-11; multivariable HR 1.20 per SD
  (p = 0.029) adjusting for age, IDH, 1p/19q.
- CGGA (n=420, 197 deaths): log-rank p = 5.4e-4; HR 1.25 (p = 0.002), also adjusting
  for grade.
- Within-IDH strata (CGGA): IDH-wildtype HR 1.30 (p = 0.047), IDH-mutant HR 1.19
  (p = 0.035).

## 6. Citation

Please cite the paper (details on publication) and the CGGA and GDC/TCGA resources.

## License

MIT (add a LICENSE file).
