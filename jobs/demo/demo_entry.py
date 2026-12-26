#!/usr/bin/env python3
"""Build the data bundle for the local 3D viewer (web/), CPU job.

For a handful of test patients with >= 3 visits (4 C22 + 2 C25, deterministic choice):
  - CT resampled to 2.5 mm isotropic (RAS), HU clipped to [-1000, 1000], int16
  - expert lesion mask (1 liver lesion, 2 pancreatic lesion), T3L automatic liver-lesion mask after the
    pre-specified post-processing, organ mask (1 liver, 2 pancreas) from AtlasNet; all on the CT grid
  - optional (T4L_JOB): T4L automatic liver + pancreatic lesion mask (1 / 2), same post-processing per organ
  - visit table (relative day, phase, lesion list), pair table (automated RECIST, keyword report label,
    next-visit PD probability from LightGBM trained on train patients, top SHAP contributions)
De-identification: patient P01..P06, visits V1..Vn, days relative to the first visit, fresh NIfTI headers,
no report text, no CancerVerse IDs or dates in any file.
Output: /opt/ml/checkpoints/demo_bundle/ (data.json + *.nii.gz)
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "boto3>=1.35", "botocore>=1.35", "nibabel==5.2.1",
                "scipy", "pyarrow"], check=True)
import boto3  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from nibabel.processing import resample_from_to, resample_to_output  # noqa: E402
from scipy import ndimage  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REGION, BUCKET, ROOT = "ap-northeast-2", "<S3_BUCKET>", "students/P3_PROJECT/aws-p3-team03"
E = os.environ
CT = Path(E.get("SM_CHANNEL_CT", "/opt/ml/input/data/ct"))
SPLIT = Path(E.get("SM_CHANNEL_SPLIT", "/opt/ml/input/data/split"))
OUT = Path("/opt/ml/checkpoints/demo_bundle")
WORK = Path("/opt/ml/work")
VOX = 2.5
s3 = boto3.client("s3", region_name=REGION)
LIVER_LABELS, PANCREAS_LABELS = range(14, 32), range(6, 14)  # AtlasNet organ labels


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get(key, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        s3.download_file(BUCKET, key, str(dst))
    return dst


def wait_job(name, timeout_h):
    sm = boto3.client("sagemaker", region_name=REGION)
    t0 = time.time()
    while True:
        st = sm.describe_training_job(TrainingJobName=name)["TrainingJobStatus"]
        if st in ("Completed", "Failed", "Stopped") or time.time() - t0 > timeout_h * 3600:
            log("wait", name, st)
            return st
        time.sleep(180)


def pp_liver(m, organ, vml, labels=LIVER_LABELS):
    """Pre-specified post-processing; labels = organ labels (liver by default, PANCREAS_LABELS for pancreas)."""
    om = ndimage.binary_dilation(np.isin(organ, list(labels)), iterations=3)
    lab, n = ndimage.label(m, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return m
    idx = np.arange(1, n + 1)
    size = ndimage.sum_labels(np.ones_like(lab), lab, idx) * vml
    inside = ndimage.mean(om, lab, idx)
    return np.isin(lab, idx[(size >= 0.5) & (inside >= 0.5)])


def write(arr, affine, path, dtype):
    img = nib.Nifti1Image(arr.astype(dtype), affine)  # fresh header: no description, no original IDs
    img.set_data_dtype(dtype)
    nib.save(img, str(path))


def export_visit(cv, tag, t3l_dir, organ_dir, t4l_dir=None):
    ct = nib.as_closest_canonical(nib.load(str(CT / cv / "ct.nii.gz")))
    vml = float(np.prod(ct.header.get_zooms()[:3])) / 1000.0
    ct_lo = resample_to_output(ct, voxel_sizes=(VOX, VOX, VOX), order=1, cval=-1000)
    target = (ct_lo.shape, ct_lo.affine)
    data = np.clip(np.asanyarray(ct_lo.dataobj), -1000, 1000)
    write(np.round(data), ct_lo.affine, OUT / f"{tag}_ct.nii.gz", np.int16)

    def to_lo(arr, ref):
        img = nib.Nifti1Image(arr.astype(np.uint8), ref.affine)
        return np.asanyarray(resample_from_to(img, target, order=0).dataobj).astype(np.uint8)

    exp = np.zeros(ct.shape, np.uint8)
    for f, lab in (("liver_lesion.nii.gz", 1), ("pancreatic_lesion.nii.gz", 2)):
        p = CT / cv / f
        if p.exists():
            m = nib.as_closest_canonical(nib.load(str(p)))
            a = np.asanyarray(m.dataobj) > 0
            if a.shape == exp.shape:
                exp[a] = lab
    write(to_lo(exp, ct), ct_lo.affine, OUT / f"{tag}_expert.nii.gz", np.uint8)
    organ = nib.as_closest_canonical(nib.load(str(organ_dir / f"{cv}.nii.gz")))
    oa = np.asanyarray(organ.dataobj)
    org = np.zeros(oa.shape, np.uint8)
    org[(oa >= 14) & (oa <= 31)] = 1
    org[(oa >= 6) & (oa <= 13)] = 2
    write(to_lo(org, organ), ct_lo.affine, OUT / f"{tag}_organ.nii.gz", np.uint8)
    auto_ml = None
    tf = t3l_dir / f"{cv}.nii.gz"
    if tf.exists():
        t = nib.as_closest_canonical(nib.load(str(tf)))
        ta = np.asanyarray(t.dataobj) == 1
        if ta.shape == oa.shape:
            ta = pp_liver(ta, oa, vml)
        auto_ml = float(ta.sum() * vml)
        write(to_lo(ta.astype(np.uint8), t), ct_lo.affine, OUT / f"{tag}_t3l.nii.gz", np.uint8)
    t4 = {}
    tf4 = t4l_dir / f"{cv}.nii.gz" if t4l_dir else None
    if tf4 is not None and tf4.exists():
        im4 = nib.as_closest_canonical(nib.load(str(tf4)))
        a4 = np.asanyarray(im4.dataobj)
        if a4.shape == oa.shape:
            l1, l2 = pp_liver(a4 == 1, oa, vml), pp_liver(a4 == 2, oa, vml, PANCREAS_LABELS)
            comb = np.zeros(a4.shape, np.uint8)
            comb[l1] = 1
            comb[l2] = 2
            t4 = {"t4l_liver_lesion_ml": float(l1.sum() * vml), "t4l_pancreas_lesion_ml": float(l2.sum() * vml)}
            write(to_lo(comb, im4), ct_lo.affine, OUT / f"{tag}_t4l.nii.gz", np.uint8)
    return {"shape": list(ct_lo.shape), "auto_liver_lesion_ml": auto_ml, **t4}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scans = pd.read_csv(SPLIT / "scans.csv")
    exp_dir = WORK / "expert"
    for t in ("pairs", "lesions", "scans", "recist"):
        get(f"{ROOT}/02_results/liver/pipeline/{E['PIPE_JOB']}/expert/{t}.parquet", exp_dir / f"{t}.parquet")
    pairs = pd.read_parquet(exp_dir / "pairs.parquet")
    lesions = pd.read_parquet(exp_dir / "lesions.parquet")

    # deterministic patient choice: test, 3-5 dated visits, liver lesion at the first visit
    reps = scans[(scans.split == "test") & (scans.is_rep == 1) & (scans.visit_idx >= 0)]
    first_les = set(lesions[(lesions.organ == "liver") & (lesions.visit_idx == 0)].patient_id)
    cand = reps.groupby("patient_id").agg(n=("cv_id", "size"), cohort=("cohort", "first")).reset_index()
    cand = cand[(cand.n >= 3) & (cand.n <= 5) & cand.patient_id.isin(first_les)].sort_values(["cohort", "patient_id"])
    chosen = pd.concat([cand[cand.cohort == "C22"].head(int(E.get("N_C22", "4"))),
                        cand[cand.cohort == "C25"].head(int(E.get("N_C25", "2")))])
    log("chosen patients:", len(chosen))

    # next-visit PD model (LightGBM on train pairs, G1+G2+G3) -> probabilities and SHAP for demo pairs
    import model_entry as M  # installs lightgbm/shap
    import shap

    df = M.prepare(pairs)
    d = df[df["liv_response"].isin(["CR", "PR", "SD", "PD"])]
    g = M.feature_groups(d, "liv")
    feats = g["G1"] + g["G2"] + g["G3"]
    tr = d[d.split == "train"]
    model = M.lgb_model("clf")
    model.fit(tr[feats].astype(float), tr["liv_label_pd"])
    expl = shap.TreeExplainer(model)

    t3l_dir, organ_dir = WORK / "t3l", WORK / "organs"
    t4l_dir = WORK / "t4l" if E.get("T4L_JOB") else None
    if t4l_dir:
        wait_job(E["T4L_JOB"], float(E.get("WAIT_H", "14")))
    patients = []
    for i, row in enumerate(chosen.itertuples(), start=1):
        pid = row.patient_id
        alias = f"P{i:02d}"
        vis = reps[reps.patient_id == pid].sort_values("visit_idx")
        day0 = pd.Timestamp(vis.exam_date.iloc[0])
        for cv in vis.cv_id:
            get(f"{ROOT}/02_results/seg/{E['SEG_JOB']}/pred/T1/{cv}.nii.gz", organ_dir / f"{cv}.nii.gz")
            try:
                get(f"{ROOT}/02_results/seg/{E['LONG_JOB']}/pred/T3L/{cv}.nii.gz", t3l_dir / f"{cv}.nii.gz")
            except Exception:  # noqa: BLE001
                pass
            if t4l_dir:
                try:
                    get(f"{ROOT}/02_results/seg/{E['T4L_JOB']}/pred/T4L/{cv}.nii.gz", t4l_dir / f"{cv}.nii.gz")
                except Exception:  # noqa: BLE001
                    pass
        visits = []
        with ThreadPoolExecutor(4) as ex:
            futs = {k: ex.submit(export_visit, v.cv_id, f"{alias}_V{k + 1}", t3l_dir, organ_dir, t4l_dir)
                    for k, v in enumerate(vis.itertuples())}
        for k, v in enumerate(vis.itertuples()):
            info = futs[k].result()
            les = lesions[(lesions.cv_id == v.cv_id)]
            visits.append({
                "v": k + 1, "day": int((pd.Timestamp(v.exam_date) - day0).days), "phase": v.phase,
                "files": {x: f"{alias}_V{k + 1}_{x}.nii.gz" for x in ("ct", "expert", "organ")
                          if (OUT / f"{alias}_V{k + 1}_{x}.nii.gz").exists()}
                | ({"t3l": f"{alias}_V{k + 1}_t3l.nii.gz"} if (OUT / f"{alias}_V{k + 1}_t3l.nii.gz").exists() else {})
                | ({"t4l": f"{alias}_V{k + 1}_t4l.nii.gz"} if (OUT / f"{alias}_V{k + 1}_t4l.nii.gz").exists() else {}),
                "auto_liver_lesion_ml": info["auto_liver_lesion_ml"],
                **{x: info[x] for x in ("t4l_liver_lesion_ml", "t4l_pancreas_lesion_ml") if x in info},
                "lesions": [{"id": int(r.lesion_id), "organ": r.organ, "volume_ml": round(float(r.volume_ml), 2),
                             "ld_mm": round(float(r.longest_axial_mm), 1),
                             "segment": None if pd.isna(r.get("segment")) else str(r.get("segment"))}
                            for _, r in les.sort_values("volume_ml", ascending=False).iterrows()],
            })
        prs = []
        pp = df[df.patient_id == pid].sort_values("visit_t")
        for _, r in pp.iterrows():
            k = int(vis.visit_idx.tolist().index(r.visit_t)) + 1 if r.visit_t in vis.visit_idx.tolist() else None
            item = {"from": k, "to": (k + 1) if k else None, "interval_days": int(r.interval_days),
                    "recist": r.get("liv_response"), "recist_nadir": r.get("liv_response_nadir"),
                    "sum_ld_t": r.get("liv_sum_ld_t"), "sum_ld_t1": r.get("liv_sum_ld_t1"),
                    "new_lesion": r.get("liv_new_lesion"), "vol_t": r.get("liv_vol_t"), "vol_t1": r.get("liv_vol_t1"),
                    "report_label": r.get("report_response"), "treatment_flag": int(r.get("treatment_flag", 0))}
            if r.get("liv_response") in ("CR", "PR", "SD", "PD"):
                x = pd.DataFrame([r[feats].astype(float).values], columns=feats)
                item["pd_prob"] = round(float(model.predict_proba(x)[0, 1]), 3)
                sv = expl.shap_values(x)
                sv = sv[1] if isinstance(sv, list) else sv
                top = sorted(zip(feats, np.ravel(sv), x.iloc[0].values), key=lambda z: -abs(z[1]))[:6]
                item["shap"] = [[f, round(float(s), 4), None if np.isnan(val) else round(float(val), 3)] for f, s, val in top]
            prs.append({k2: (None if isinstance(v2, float) and np.isnan(v2) else
                             (round(v2, 3) if isinstance(v2, float) else v2)) for k2, v2 in item.items()})
        patients.append({"id": alias, "cohort": row.cohort, "visits": visits, "pairs": prs})
        log("exported", alias, len(visits), "visits")
    meta = {"voxel_mm": VOX, "patients": patients,
            "notes": "De-identified demo bundle: aliases, relative days, no report text. Internal use only (CC BY-NC-ND 4.0)."}
    (OUT / "data.json").write_text(json.dumps(meta, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log("DEMO_DONE", len(patients))
    return 0


if __name__ == "__main__":
    sys.exit(main())
