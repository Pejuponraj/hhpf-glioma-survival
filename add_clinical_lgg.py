#!/usr/bin/env python3
# =============================================================================
#  add_clinical_lgg.py
#  Pull the gold-standard LGG prognostic markers -- IDH mutation status,
#  1p/19q codeletion, WHO grade -- from cBioPortal for the TCGA-LGG cohort, and
#  merge them into merged_survival_ready.csv so the multivariable Cox can adjust
#  for them (the reviewer's key question: is dhat prognostic INDEPENDENT of
#  IDH / 1p19q / grade?).
#
#  Why cBioPortal: IDH & 1p/19q are molecular calls, NOT in GDC's standard
#  clinical fields. cBioPortal curates them for lgg_tcga, keyed by TCGA barcode,
#  which matches your CSV index directly. (Papers routinely cite cBioPortal for
#  exactly these variables.)
#
#  This script DISCOVERS the attribute IDs at runtime (does not hardcode guesses)
#  and prints the unique raw values so the encoding is transparent/auditable.
#
#  Requirements: pip install requests pandas
#  Usage:  python add_clinical_lgg.py tcga_lgg/merged_survival_ready.csv
# =============================================================================

import sys
import time
import requests
import pandas as pd
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

STUDY = "lgg_tcga_pan_can_atlas_2018"   # better IDH/1p19q coverage than lgg_tcga
BASE = "https://www.cbioportal.org/api"

S = requests.Session()
S.mount("https://", HTTPAdapter(max_retries=Retry(
    total=6, backoff_factor=1.0, status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET", "POST"])))


def get(url, **params):
    for a in range(1, 6):
        try:
            r = S.get(url, params=params, timeout=120,
                      headers={"Accept": "application/json", "Connection": "close"})
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if a == 5:
                raise
            print(f"    retry {a}: {type(e).__name__}")
            time.sleep(2 * a)


def discover_attributes():
    attrs = get(f"{BASE}/studies/{STUDY}/clinical-attributes")
    want = {"idh": [], "codel": [], "grade": [], "subtype": []}
    for a in attrs:
        aid = a["clinicalAttributeId"]
        name = (a.get("displayName", "") + " " + aid).lower()
        if "idh" in name and "method" not in name and "indicator" not in name:
            want["idh"].append(aid)
        if "1p" in name or "19q" in name or "codel" in name:
            want["codel"].append(aid)
        if "subtype" in name:
            want["subtype"].append(aid)
        if "grade" in name:
            want["grade"].append(aid)
    print("[attributes discovered]")
    for k, v in want.items():
        print(f"    {k:8s}: {v}")
    return want


def fetch_patient_clinical():
    # pull ALL patient-level clinical data, then pivot
    data = get(f"{BASE}/studies/{STUDY}/clinical-data",
               clinicalDataType="PATIENT", projection="SUMMARY",
               pageSize=100000, pageNumber=0)
    df = pd.DataFrame(data)
    piv = df.pivot_table(index="patientId", columns="clinicalAttributeId",
                         values="value", aggfunc="first")
    return piv


def encode(piv, want):
    out = pd.DataFrame(index=piv.index)

    def first_present(cols):
        for c in cols:
            if c in piv.columns:
                return piv[c]
        return None

    # ---- SUBTYPE field carries BOTH IDH and 1p/19q in pan-can atlas ----------
    # e.g. "LGG_IDHwt", "LGG_IDHmut-non-codel", "LGG_IDHmut-codel"
    sub = first_present(want["subtype"])
    sub_idh = sub_codel = None
    if sub is not None:
        print(f"[subtype raw values] {sorted(sub.dropna().unique())}")
        s = sub.astype(str).str.lower()
        sub_idh = s.apply(lambda v: 0 if "idhwt" in v or "idh-wt" in v
                          else (1 if "idhmut" in v or "idh-mut" in v else pd.NA))
        sub_codel = s.apply(lambda v: 0 if ("non-codel" in v or "idhwt" in v
                                             or "idh-wt" in v)
                            else (1 if "codel" in v else pd.NA))

    # ---- dedicated IDH field (if any) ---------------------------------------
    idh = first_present(want["idh"])
    idh_ded = None
    if idh is not None:
        print(f"[idh raw values] {sorted(idh.dropna().unique())}")

        def enc_idh(v):
            v = str(v).lower()
            if v in ("yes", "y", "1") or "mut" in v:
                return 1
            if v in ("no", "n", "0") or "wt" in v or "wild" in v:
                return 0
            return pd.NA
        idh_ded = idh.apply(enc_idh)

    # prefer whichever gives more coverage; fill gaps from the other
    if idh_ded is not None and sub_idh is not None:
        out["idh_mut"] = idh_ded.where(idh_ded.notna(), sub_idh)
    elif sub_idh is not None:
        out["idh_mut"] = sub_idh
    elif idh_ded is not None:
        out["idh_mut"] = idh_ded

    # ---- 1p/19q: dedicated field, else from subtype -------------------------
    codel = first_present(want["codel"])
    codel_ded = None
    if codel is not None:
        print(f"[1p19q raw values] {sorted(codel.dropna().unique())}")

        def enc_codel(v):
            v = str(v).lower()
            if "non-codel" in v or "non codel" in v or "intact" in v:
                return 0
            if "codel" in v or "1p/19q" in v:
                return 1
            if v in ("yes", "1"):
                return 1
            if v in ("no", "0"):
                return 0
            return pd.NA
        codel_ded = codel.apply(enc_codel)
    if codel_ded is not None and sub_codel is not None:
        out["codel_1p19q"] = codel_ded.where(codel_ded.notna(), sub_codel)
    elif sub_codel is not None:
        out["codel_1p19q"] = sub_codel
    elif codel_ded is not None:
        out["codel_1p19q"] = codel_ded

    # ---- grade --------------------------------------------------------------
    grade = first_present(want["grade"])
    if grade is not None:
        print(f"[grade raw values] {sorted(grade.dropna().unique())}")
        out["grade"] = grade.astype(str).str.extract(r"(\d+)").astype(float)
        rom = {"g2": 2, "g3": 3, "ii": 2, "iii": 3}
        miss = out["grade"].isna()
        out.loc[miss, "grade"] = grade[miss].astype(str).str.lower().map(rom)
    return out


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "tcga_lgg/merged_survival_ready.csv"
    surv = pd.read_csv(path, index_col=0)
    want = discover_attributes()
    piv = fetch_patient_clinical()
    clin = encode(piv, want)
    print(f"[clinical] {clin.shape[0]} patients with clinical; "
          f"columns={list(clin.columns)}")

    merged = surv.join(clin, how="left")          # join on TCGA barcode
    n_idh = merged["idh_mut"].notna().sum() if "idh_mut" in merged else 0
    n_cod = merged["codel_1p19q"].notna().sum() if "codel_1p19q" in merged else 0
    n_gr = merged["grade"].notna().sum() if "grade" in merged else 0
    print(f"[merge] matched -> IDH:{n_idh}  1p19q:{n_cod}  grade:{n_gr} "
          f"(of {len(merged)} patients)")

    outpath = path.replace(".csv", "_clinical.csv")
    merged.to_csv(outpath)
    print(f"[done] wrote {outpath}")
    print("Next: run tcga_topo_survival_v3.py on THIS file to adjust the Cox for "
          "IDH / 1p19q / grade.")


if __name__ == "__main__":
    main()