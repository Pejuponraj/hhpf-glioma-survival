#!/usr/bin/env python3
# =============================================================================
#  gdc_download_tcga.py
#  Download TCGA RNA-seq (STAR - Counts) + overall-survival for one TCGA project
#  from the NCI Genomic Data Commons (GDC), and build analysis-ready tables for
#  Paper 1 (H-hyperconnected topological survival pipeline).
#
#  OPEN ACCESS ONLY. Gene-expression quantification and clinical/survival for
#  TCGA are open; no dbGaP token needed. Verified against GDC API Release 45
#  (Dec 2025). API base: https://api.gdc.cancer.gov
#
#  Requirements:  pip install requests pandas
#  Usage:         python gdc_download_tcga.py           (defaults to TCGA-LGG)
#                 edit PROJECT_ID below to your chosen cohort.
#
#  Outputs (in ./tcga_<project>/):
#     expression_tpm.csv   rows = samples (TCGA barcode), cols = genes (TPM)
#     survival.csv         barcode, OS_time (days), OS_event (1=dead,0=censored)
#     merged_survival_ready.csv   inner-join of the two, ready for the pipeline
# =============================================================================

import io
import os
import tarfile
import time
import json
import requests
import pandas as pd

# ---- CHOOSE YOUR COHORT ------------------------------------------------------
# Examples: "TCGA-LGG" (low-grade glioma), "TCGA-LUAD", "TCGA-BRCA", "TCGA-KIRC".
# LGG/GBM tend to have strong survival signal and are common survival benchmarks.
PROJECT_ID = "TCGA-LGG"
SAMPLE_TYPES = ["Primary Tumor"]        # keep only primary tumour samples
MAX_FILES = None                        # None = all; set e.g. 30 for a quick test
# -----------------------------------------------------------------------------

GDC = "https://api.gdc.cancer.gov"
FILES_EP = f"{GDC}/files"
DATA_EP = f"{GDC}/data"
CASES_EP = f"{GDC}/cases"

OUTDIR = f"tcga_{PROJECT_ID.replace('TCGA-', '').lower()}"
os.makedirs(OUTDIR, exist_ok=True)


def _post(url, payload):
    r = requests.post(url, json=payload,
                      headers={"Content-Type": "application/json"}, timeout=120)
    r.raise_for_status()
    return r


# =============================================================================
# 1. Find the RNA-seq STAR-Counts files for this project (open access)
# =============================================================================
def query_expression_files():
    filters = {
        "op": "and",
        "content": [
            {"op": "in", "content": {"field": "cases.project.project_id",
                                     "value": [PROJECT_ID]}},
            {"op": "in", "content": {"field": "data_category",
                                     "value": ["Transcriptome Profiling"]}},
            {"op": "in", "content": {"field": "data_type",
                                     "value": ["Gene Expression Quantification"]}},
            {"op": "in", "content": {"field": "analysis.workflow_type",
                                     "value": ["STAR - Counts"]}},
            {"op": "in", "content": {"field": "access", "value": ["open"]}},
            {"op": "in", "content": {"field": "cases.samples.sample_type",
                                     "value": SAMPLE_TYPES}},
        ],
    }
    fields = ",".join([
        "file_id", "file_name",
        "cases.submitter_id",
        "cases.samples.sample_type",
        "cases.samples.submitter_id",
    ])
    payload = {"filters": filters, "fields": fields,
               "format": "JSON", "size": "20000"}
    hits = _post(FILES_EP, payload).json()["data"]["hits"]

    rows = []
    for h in hits:
        case = h["cases"][0]
        barcode = case["submitter_id"]                     # e.g. TCGA-CS-4941
        # sample-level barcode if present (distinguishes multiple samples/case)
        samp = case.get("samples", [{}])[0]
        rows.append({"file_id": h["file_id"],
                     "file_name": h["file_name"],
                     "barcode": barcode,
                     "sample_type": samp.get("sample_type", "")})
    df = pd.DataFrame(rows).drop_duplicates("file_id")
    if MAX_FILES:
        df = df.head(MAX_FILES)
    print(f"[1] {len(df)} STAR-Counts files for {PROJECT_ID}")
    return df


# =============================================================================
# 2. Bulk-download the files (POST /data returns a tar.gz of all requested ids)
# =============================================================================
def download_files(file_df):
    ids = file_df["file_id"].tolist()
    print(f"[2] downloading {len(ids)} files as one archive ...")
    # POST /data with a list of ids -> gzipped tar. Chunk to stay under limits.
    id_to_frame = {}
    CHUNK = 200
    for i in range(0, len(ids), CHUNK):
        chunk = ids[i:i + CHUNK]
        r = _post(DATA_EP, {"ids": chunk})
        tar = tarfile.open(fileobj=io.BytesIO(r.content), mode="r:gz")
        for member in tar.getmembers():
            if member.isfile() and member.name.endswith(".tsv"):
                fid = member.name.split("/")[0]  # GDC nests as <uuid>/<file>
                f = tar.extractfile(member)
                id_to_frame[fid] = f.read()
        print(f"    got {min(i+CHUNK, len(ids))}/{len(ids)}")
        time.sleep(0.5)
    return id_to_frame


# =============================================================================
# 3. Parse a STAR-Counts TSV -> {gene_name: tpm_unstranded}
#    File layout: 4 summary rows start with 'N_' then a header, then genes.
#    Columns: gene_id, gene_name, gene_type, unstranded, stranded_first,
#             stranded_second, tpm_unstranded, fpkm_unstranded, fpkm_uq_unstranded
# =============================================================================
def parse_star_counts(raw_bytes):
    df = pd.read_csv(io.BytesIO(raw_bytes), sep="\t", comment=None,
                     skiprows=1)  # row 0 is a '# gene-model' comment line
    # drop the N_* summary rows
    df = df[~df["gene_id"].astype(str).str.startswith("N_")]
    df = df.dropna(subset=["gene_name"])
    # collapse duplicate gene symbols by mean TPM
    s = df.groupby("gene_name")["tpm_unstranded"].mean()
    return s


def build_expression_matrix(file_df, id_to_bytes):
    cols = {}
    for _, row in file_df.iterrows():
        raw = id_to_bytes.get(row["file_id"])
        if raw is None:
            continue
        try:
            cols[row["barcode"]] = parse_star_counts(raw)
        except Exception as e:
            print(f"    skip {row['barcode']}: {e}")
    expr = pd.DataFrame(cols).T          # rows = samples, cols = genes
    expr.index.name = "barcode"
    print(f"[3] expression matrix: {expr.shape[0]} samples x {expr.shape[1]} genes")
    return expr


# =============================================================================
# 4. Pull overall survival from the clinical (cases) endpoint
#    OS_event = 1 if vital_status == 'Dead' else 0
#    OS_time  = days_to_death (dead)  OR  days_to_last_follow_up (alive)
# =============================================================================
def query_survival():
    filters = {"op": "in",
               "content": {"field": "project.project_id", "value": [PROJECT_ID]}}
    fields = ",".join([
        "submitter_id",
        "demographic.vital_status",
        "demographic.days_to_death",
        "diagnoses.days_to_last_follow_up",
        "diagnoses.age_at_diagnosis",
        "demographic.gender",
    ])
    payload = {"filters": filters, "fields": fields,
               "format": "JSON", "size": "20000",
               "expand": "demographic,diagnoses"}
    hits = _post(CASES_EP, payload).json()["data"]["hits"]

    rows = []
    for h in hits:
        bc = h.get("submitter_id")
        demo = h.get("demographic", {}) or {}
        diags = h.get("diagnoses", [{}]) or [{}]
        d0 = diags[0] if diags else {}
        vital = (demo.get("vital_status") or "").strip()
        dtd = demo.get("days_to_death")
        dlf = d0.get("days_to_last_follow_up")
        event = 1 if vital.lower() == "dead" else 0
        time_days = dtd if (event == 1 and dtd is not None) else dlf
        rows.append({"barcode": bc,
                     "OS_event": event,
                     "OS_time": time_days,
                     "age_days": d0.get("age_at_diagnosis"),
                     "gender": demo.get("gender")})
    surv = pd.DataFrame(rows).dropna(subset=["OS_time"])
    surv = surv[surv["OS_time"] > 0]
    print(f"[4] survival: {len(surv)} cases, events = {int(surv['OS_event'].sum())}")
    return surv


# =============================================================================
# 5. Merge and save
# =============================================================================
def main():
    fdf = query_expression_files()
    id_bytes = download_files(fdf)
    expr = build_expression_matrix(fdf, id_bytes)
    surv = query_survival()

    expr.to_csv(os.path.join(OUTDIR, "expression_tpm.csv"))
    surv.to_csv(os.path.join(OUTDIR, "survival.csv"), index=False)

    # expression barcodes are sample-level (TCGA-CS-4941); survival is case-level.
    # collapse expression barcode to the 12-char case barcode for the join.
    expr2 = expr.copy()
    expr2["case"] = [b[:12] for b in expr2.index]
    expr2 = expr2.groupby("case").mean()          # avg if >1 sample per case
    merged = surv.set_index("barcode").join(expr2, how="inner")
    merged.to_csv(os.path.join(OUTDIR, "merged_survival_ready.csv"))
    print(f"[5] merged: {merged.shape[0]} patients x "
          f"{merged.shape[1]} cols -> {OUTDIR}/merged_survival_ready.csv")
    print("    columns OS_time, OS_event are the survival target; the rest are "
          "gene TPM features. Feed this to the topological pipeline.")


if __name__ == "__main__":
    main()
