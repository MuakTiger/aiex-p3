#!/usr/bin/env python3
"""False-positive cause analysis for the T3L liver-lesion model on the test_eval scans (CPU job).

Question: when T3L+pp predicts a liver lesion on a scan whose expert mask has none (GT <= 0.5 mL), is it a model
error, a treated site, a benign look-alike, or a lesion the expert mask does not contain?

Per predicted component (T3L after the pre-specified post-processing) that does not touch the expert mask
(dilated by 2 voxels): volume, CT HU (mean, p10, p90), fraction inside the AtlasNet liver, overlap with the
independent AtlasNet-Tumors lesion labels (23-31). Per scan: report flags from the same scan's report (regex on
sentences, negated sentences ignored), Bedrock LLM fields (lirads, metastasis, new lesion, treatments),
expert liver lesions at the patient's other visits.

Category rules (fixed before the run, first match wins; applied to scans with a false-positive component):
  A label_missing_likely  same-scan report describes a liver lesion (non-negated) or LLM LI-RADS >= 3,
                          or (AtlasNet also marks a lesion there and the patient has expert lesions at another visit)
  B treated_site          treatment words in the report (TACE, lipiodol, ablation, resection, ...) or FP HU p90 > 300
  C benign_lookalike      cyst / hemangioma / FNH / abscess words, or FP mean HU < 20 (fluid density)
  D outside_liver         largest FP component < 80% inside the AtlasNet liver
  E unexplained
Control: the same report and history rates on negative scans WITHOUT a false positive.
Outputs (patient-level tables stay in the team S3 results prefix; summary is aggregate only, no report text):
  fp_components.parquet, fp_scans.parquet, fp_summary.json
"""
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "boto3>=1.35", "botocore>=1.35", "nibabel==5.2.1",
                "scipy", "pyarrow", "pandas"], check=True)
import boto3  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reports as R  # noqa: E402  (stage 3 keyword module: treatment regex)

REGION, BUCKET, ROOT = "ap-northeast-2", "<S3_BUCKET>", "students/P3_PROJECT/aws-p3-team03"
E = os.environ
CT = Path(E.get("SM_CHANNEL_CT", "/opt/ml/input/data/ct"))
SPLIT = Path(E.get("SM_CHANNEL_SPLIT", "/opt/ml/input/data/split"))
META = Path(E.get("SM_CHANNEL_META", "/opt/ml/input/data/meta"))
OUT, WORK = Path("/opt/ml/checkpoints"), Path("/opt/ml/work")
LONG_JOB = E.get("LONG_JOB", "p3t03-liver-seglong-1221-1824")
SEG_JOB = E.get("SEG_JOB", "p3t03-liver-seg-1221-1338")
REPORTS_JOB = E.get("REPORTS_JOB", "p3t03-liver-reports-1221-1430")
MODEL = E.get("MODEL", "T3L")
LIVER, ATLAS_LESION = set(range(14, 32)), set(range(23, 32))
s3 = boto3.client("s3", region_name=REGION)

LIVER_WORD = r"\b(liver|hepatic|hepato\w*|segment\s*(?:[1-8]|i{1,3}|iv|v|vi{1,3})|s[1-8]\b|couinaud|lobe)"
LESION_WORD = r"\b(lesion\w*|mass\w*|nodul\w*|tumou?r\w*|metasta\w*|hcc|carcinoma|focus|foci|neoplas\w*|enhanc\w* area)"
NEGATION = r"\b(no|without|negative for|free of|absence of|resolved|no longer|not (seen|visible|identified|demonstrated))\b"
BENIGN = r"\b(cyst\w*|hemangioma\w*|haemangioma\w*|fnh|focal nodular hyperplasia|abscess\w*|biloma|hamartoma)\b"
POST_TX = r"\b(lipiodol|tace|chemoemboli\w*|ablat\w*|rfa|mwa|post-?(treatment|ablation|tace)|necros\w*|resect\w*|hepatectom\w*|cavity)\b"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def download(prefix, dst, suffix=""):
    dst.mkdir(parents=True, exist_ok=True)
    keys, token = [], None
    while True:
        r = s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix, **({"ContinuationToken": token} if token else {}))
        keys += [o["Key"] for o in r.get("Contents", []) if o["Key"].endswith(suffix)]
        if not r.get("IsTruncated"):
            break
        token = r["NextContinuationToken"]

    def get(k):
        p = dst / k[len(prefix):].lstrip("/")
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            s3.download_file(BUCKET, k, str(p))

    with ThreadPoolExecutor(32) as ex:
        list(ex.map(get, keys))
    log(f"downloaded {len(keys)} from {prefix}")


def report_flags(text):
    """Sentence-level regex flags. A sentence with a negation word does not count as a lesion mention."""
    sents = [s for s in re.split(r"(?<=[.;!?])\s+|\n+", text or "") if s.strip()]
    f = {"rep_liver_lesion": 0, "rep_liver_negative": 0, "rep_benign": 0, "rep_post_treatment": 0, "rep_lirads": None}
    for s in sents:
        sl = s.lower()
        both = re.search(LIVER_WORD, sl) and re.search(LESION_WORD, sl)
        neg = re.search(NEGATION, sl)
        if both and not neg:
            f["rep_liver_lesion"] = 1
        if both and neg:
            f["rep_liver_negative"] = 1
        if re.search(BENIGN, sl) and re.search(LIVER_WORD, sl) and not neg:
            f["rep_benign"] = 1
        if re.search(POST_TX, sl):
            f["rep_post_treatment"] = 1
        m = re.findall(r"li-?rads\s*(?:category\s*)?(?:lr-?)?\s*([1-5])", sl)
        if m:
            f["rep_lirads"] = max(int(x) for x in m + ([f["rep_lirads"]] if f["rep_lirads"] else []))
    f["rep_treatment_kw"] = R.treatment_flag(text or "", "C22")
    f["rep_length_chars"] = len(text or "")
    return f


def scan_components(args):
    """Components of the post-processed prediction that do not touch the expert mask."""
    import nibabel as nib
    import numpy as np
    from scipy import ndimage

    cv, pred_dir, org_dir = args
    out = {"cv_id": cv, "components": []}
    try:
        gimg = nib.load(str(CT / cv / "liver_lesion.nii.gz"))
        g = np.asanyarray(gimg.dataobj) > 0
        vml = float(np.prod(gimg.header.get_zooms()[:3])) / 1000.0
        p = np.asanyarray(nib.load(str(pred_dir / f"{cv}.nii.gz")).dataobj) == 1
        org = np.asanyarray(nib.load(str(org_dir / f"{cv}.nii.gz")).dataobj)
        if p.shape != g.shape or org.shape != g.shape:
            out["error"] = f"shape {p.shape} {org.shape} vs {g.shape}"
            return out
        liver = np.isin(org, list(LIVER))
        liver_d = ndimage.binary_dilation(liver, iterations=3)
        lab, n = ndimage.label(p, structure=np.ones((3, 3, 3), bool))
        idx = np.arange(1, n + 1)
        if n:   # pre-specified post-processing: >= 0.5 mL and >= 50% inside the dilated liver
            size = ndimage.sum_labels(np.ones_like(lab), lab, idx) * vml
            inside = ndimage.mean(liver_d, lab, idx)
            keep = idx[(size >= 0.5) & (inside >= 0.5)]
        else:
            keep = idx
        out.update({"gt_ml": float(g.sum() * vml), "pred_raw_ml": float(p.sum() * vml),
                    "pred_pp_ml": 0.0, "fp_ml": 0.0, "n_fp_components": 0})
        if not len(keep):
            return out
        ct = np.asanyarray(nib.load(str(CT / cv / "ct.nii.gz")).dataobj).astype(np.float32)
        gd = ndimage.binary_dilation(g, iterations=2) if g.any() else g
        atlas = np.isin(org, list(ATLAS_LESION))
        for k in keep:
            m = lab == k
            vol = float(m.sum() * vml)
            out["pred_pp_ml"] += vol
            if (m & gd).any():
                continue
            hu = ct[m]
            out["components"].append({
                "cv_id": cv, "comp_ml": vol, "hu_mean": float(hu.mean()), "hu_p10": float(np.percentile(hu, 10)),
                "hu_p90": float(np.percentile(hu, 90)), "in_liver_frac": float(liver[m].mean()),
                "atlas_lesion_frac": float(atlas[m].mean())})
            out["fp_ml"] += vol
            out["n_fp_components"] += 1
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)[:200]
    return out


def gt_volume(cv):
    import nibabel as nib
    import numpy as np

    try:
        img = nib.load(str(CT / cv / "liver_lesion.nii.gz"))
        return cv, float((np.asanyarray(img.dataobj) > 0).sum() * np.prod(img.header.get_zooms()[:3]) / 1000.0)
    except Exception:  # noqa: BLE001
        return cv, float("nan")


def categorize(r):
    """Pre-specified rules (see module docstring). r: one scan row with its largest FP component."""
    if r.rep_liver_lesion == 1 or (r.get("llm_lirads") or 0) >= 3 or (r.get("rep_lirads") or 0) >= 3 or \
            (r.atlas_lesion_frac_max >= 0.3 and r.other_visit_lesion == 1):
        return "A_label_missing_likely"
    if r.rep_treatment_kw == 1 or r.rep_post_treatment == 1 or r.hu_p90_max > 300:
        return "B_treated_site"
    if r.rep_benign == 1 or r.hu_mean_largest < 20:
        return "C_benign_lookalike"
    if r.in_liver_frac_largest < 0.8:
        return "D_outside_liver"
    return "E_unexplained"


def main():
    import numpy as np
    import pandas as pd

    OUT.mkdir(parents=True, exist_ok=True)
    scans = pd.read_csv(SPLIT / "scans.csv")
    test = scans[scans.test_eval == 1]
    pred_dir, org_dir = WORK / "pred", WORK / "organs"
    download(f"{ROOT}/02_results/seg/{LONG_JOB}/pred/{MODEL}/", pred_dir, ".nii.gz")
    download(f"{ROOT}/02_results/seg/{SEG_JOB}/pred/T1/", org_dir, ".nii.gz")
    rep_dir = WORK / "reports"
    download(f"{ROOT}/02_results/reports/{REPORTS_JOB}/", rep_dir, "llm_labels.parquet")

    cases = [c for c in test.cv_id if (pred_dir / f"{c}.nii.gz").exists() and (org_dir / f"{c}.nii.gz").exists()]
    log("test scans with prediction and organ map:", len(cases), "of", len(test))
    res = []
    with ProcessPoolExecutor(max(2, (os.cpu_count() or 4) - 2)) as ex:
        for i, r in enumerate(ex.map(scan_components, [(c, pred_dir, org_dir) for c in cases], chunksize=2)):
            res.append(r)
            if (i + 1) % 50 == 0:
                log(f"scans {i + 1}/{len(cases)}")
    comps = pd.DataFrame([c for r in res for c in r["components"]])
    sc = pd.DataFrame([{k: v for k, v in r.items() if k != "components"} for r in res])
    log("scan errors:", int(sc.get("error", pd.Series(dtype=str)).notna().sum()))

    # expert lesions at the patient's other visits (all scans of the test patients)
    pts = set(test.patient_id)
    allv = scans[scans.patient_id.isin(pts)]
    with ThreadPoolExecutor(16) as ex:
        gv = dict(ex.map(gt_volume, allv.cv_id.tolist()))
    allv = allv.assign(gt_all_ml=allv.cv_id.map(gv))

    def other_visit(row):
        o = allv[(allv.patient_id == row.patient_id) & (allv.cv_id != row.cv_id)]
        return pd.Series({"other_visit_lesion": int((o.gt_all_ml > 0.5).any()), "n_other_visits": int(len(o)),
                          "other_visit_max_ml": float(o.gt_all_ml.max()) if len(o) else float("nan")})

    sc = sc.merge(test[["cv_id", "patient_id", "cohort", "phase"]], on="cv_id", how="left")
    sc = pd.concat([sc, sc.apply(other_visit, axis=1)], axis=1)

    # report flags (text is read here and never written out)
    meta = pd.read_csv(next(META.glob("*metadata*.csv")))
    rep = dict(zip(meta["CancerVerse ID"], meta["report"].fillna("").astype(str)))
    rf = pd.DataFrame([{"cv_id": c, **report_flags(rep.get(c, ""))} for c in sc.cv_id])
    sc = sc.merge(rf, on="cv_id", how="left")
    lf = next(rep_dir.rglob("llm_labels.parquet"), None)
    if lf is not None:
        ll = pd.read_parquet(lf)
        keep = [c for c in ("cv_id", "llm_lirads", "llm_metastasis", "llm_new_lesion", "llm_treatments") if c in ll]
        ll = ll[keep].copy()
        if "llm_treatments" in ll:
            ll["llm_any_treatment"] = ll.llm_treatments.fillna("").astype(str).str.len().gt(0).astype(int)
            ll = ll.drop(columns=["llm_treatments"])
        sc = sc.merge(ll, on="cv_id", how="left")

    # largest FP component per scan
    if len(comps):
        big = comps.sort_values("comp_ml", ascending=False).drop_duplicates("cv_id")
        agg = comps.groupby("cv_id").agg(hu_p90_max=("hu_p90", "max"), atlas_lesion_frac_max=("atlas_lesion_frac", "max"))
        big = big.rename(columns={"comp_ml": "fp_largest_ml", "hu_mean": "hu_mean_largest", "in_liver_frac": "in_liver_frac_largest"})
        sc = sc.merge(big[["cv_id", "fp_largest_ml", "hu_mean_largest", "in_liver_frac_largest"]], on="cv_id", how="left")
        sc = sc.merge(agg.reset_index(), on="cv_id", how="left")
    sc["negative"] = sc.gt_ml <= 0.5
    sc["has_fp"] = sc.fp_ml > 0.5
    sc["category"] = None
    mask = sc.negative & sc.has_fp
    sc.loc[mask, "category"] = sc[mask].fillna({"atlas_lesion_frac_max": 0, "hu_p90_max": 0}).apply(categorize, axis=1)
    sc.to_parquet(OUT / "fp_scans.parquet", index=False)
    comps.to_parquet(OUT / "fp_components.parquet", index=False)

    # ---------------------------------------------------------------- aggregate summary
    def rate(d, col):
        d = d[d[col].notna()] if col in d else d.iloc[0:0]
        return {"n": int(len(d)), "rate": round(float((d[col] >= (3 if "lirads" in col else 1)).mean()), 3) if len(d) else None}

    neg = sc[sc.negative]
    fpn, tn = neg[neg.has_fp], neg[~neg.has_fp]
    summ = {"model": f"{MODEL}+pp", "n_scans": int(len(sc)), "n_negative": int(len(neg)), "n_negative_with_fp": int(len(fpn)),
            "fp_volume_ml_negatives": {"median": round(float(fpn.fp_ml.median()), 2) if len(fpn) else None,
                                       "p75": round(float(fpn.fp_ml.quantile(0.75)), 2) if len(fpn) else None,
                                       ">=5 mL": int((fpn.fp_ml >= 5).sum()), ">=20 mL": int((fpn.fp_ml >= 20).sum())},
            "categories": fpn.category.value_counts().to_dict(),
            "categories_fp_ge_5ml": fpn[fpn.fp_ml >= 5].category.value_counts().to_dict(),
            "by_cohort": {c: {"negatives": int((neg.cohort == c).sum()), "with_fp": int((fpn.cohort == c).sum())} for c in ("C22", "C25")},
            "by_phase": {str(p): {"negatives": int((neg.phase == p).sum()), "with_fp": int((fpn.phase == p).sum())}
                         for p in neg.phase.dropna().unique()},
            "fp_vs_no_fp_negatives": {}}
    for col in ("rep_liver_lesion", "rep_liver_negative", "rep_benign", "rep_post_treatment", "rep_treatment_kw",
                "other_visit_lesion", "llm_metastasis", "llm_new_lesion", "llm_any_treatment", "llm_lirads", "rep_lirads"):
        if col in sc:
            summ["fp_vs_no_fp_negatives"][col] = {"with_fp": rate(fpn, col), "without_fp": rate(tn, col)}
    if len(comps):
        cpos = comps[comps.cv_id.isin(sc[~sc.negative].cv_id)]
        cneg = comps[comps.cv_id.isin(fpn.cv_id)]
        for name, d in (("negative_scans", cneg), ("positive_scans_extra", cpos)):
            summ[f"components_{name}"] = {
                "n": int(len(d)), "volume_ml_median": round(float(d.comp_ml.median()), 2) if len(d) else None,
                "hu_mean_median": round(float(d.hu_mean.median()), 1) if len(d) else None,
                "in_liver_frac_median": round(float(d.in_liver_frac.median()), 3) if len(d) else None,
                "atlas_agrees_frac": round(float((d.atlas_lesion_frac >= 0.3).mean()), 3) if len(d) else None}
        pos = sc[~sc.negative]
        summ["positive_scans_with_extra_component"] = {"n_pos": int(len(pos)), "with_extra": int((pos.fp_ml > 0.5).sum()),
                                                        "extra_ml_median": round(float(pos.loc[pos.fp_ml > 0.5, "fp_ml"].median()), 2)
                                                        if (pos.fp_ml > 0.5).any() else None}
    # specificity if category A scans were real lesions (sensitivity analysis only)
    a = int((fpn.category == "A_label_missing_likely").sum())
    summ["specificity_observed"] = round(float((~neg.has_fp).mean()), 3) if len(neg) else None
    summ["specificity_excluding_A"] = round(float((~neg.has_fp).sum() / max(1, len(neg) - a)), 3) if len(neg) else None
    (OUT / "fp_summary.json").write_text(json.dumps(summ, indent=2, default=float))
    log("FP_SUMMARY", json.dumps(summ, default=float)[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
