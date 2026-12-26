#!/usr/bin/env python3
"""Unattended extras (CPU job).

A. Label-quality analysis for next-visit PD (runs immediately).
   The automated RECIST label agrees with the report only ~51% of the time. Variants:
     base            automated RECIST label, all evaluable pairs (as reported)
     kw_agree        pairs where automated RECIST and the keyword report label agree on PD vs not-PD
     llm_agree       same with the LLM (Nova) report label
     llm_label       target = LLM report label (PD vs not), all pairs with an LLM label
     clean_train     trained on llm_agree train pairs, tested on all base test pairs (deployable setting)
   Agreement subsets use the t+1 report to select pairs, so they measure label noise, not deployable accuracy.
B. Segmentation ensemble (waits for RepConTUR masks and T2L/T3L).
   Pre-specified primary rule (fixed before seeing results): ENS = union of RepConTUR (CT only) and T2L
   liver-lesion masks, then the same post-processing (components >= 0.5 mL, >= 50% inside the dilated liver).
   Other variants are reported for context only.
Output: /opt/ml/checkpoints/label_quality.json, ensemble_summary.json, ensemble_rows.parquet
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "boto3>=1.35", "botocore>=1.35", "nibabel==5.2.1"],
               check=True)
import boto3  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REGION, BUCKET, ROOT = "ap-northeast-2", "<S3_BUCKET>", "students/P3_PROJECT/aws-p3-team03"
OUT, WORK = Path("/opt/ml/checkpoints"), Path("/opt/ml/work")
E = os.environ
CT = Path(E.get("SM_CHANNEL_CT", "/opt/ml/input/data/ct"))
SPLIT = Path(E.get("SM_CHANNEL_SPLIT", "/opt/ml/input/data/split"))
sm, s3 = boto3.client("sagemaker", region_name=REGION), boto3.client("s3", region_name=REGION)
RESP = ["CR", "PR", "SD", "PD"]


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
    return len(keys)


def wait_job(name, timeout_h=14):
    t0 = time.time()
    while True:
        st = sm.describe_training_job(TrainingJobName=name)["TrainingJobStatus"]
        if st in ("Completed", "Failed", "Stopped"):
            log("finished:", name, st)
            return st
        if time.time() - t0 > timeout_h * 3600:
            return "Timeout"
        time.sleep(180)


# ---------------------------------------------------------------- A
def label_quality():
    expert, reports = WORK / "expert", WORK / "reports"
    download(f"{ROOT}/02_results/liver/pipeline/{E['PIPE_JOB']}/expert/", expert, ".parquet")
    download(f"{ROOT}/02_results/reports/{E['REPORTS_JOB']}/", reports, ".parquet")
    os.environ["SM_CHANNEL_REPORTS"] = str(reports)
    import model_entry as M  # installs lightgbm/shap on import

    import pandas as pd

    df = M.prepare(pd.read_parquet(next(expert.rglob("pairs.parquet"))))
    df, _ = M.add_report_features(df)
    out = {}
    for pre, d0 in (("liv", df), ("pan", df[df.cohort == "C25"])):
        col = f"{pre}_response"
        if col not in d0:
            continue
        d = d0[d0[col].isin(RESP)].copy()
        target = f"{pre}_label_pd"
        g = M.feature_groups(d, pre)
        fsets = {"G1+G2+G3": g["G1"] + g["G2"] + g["G3"]}
        if g["G4emb"]:
            fsets["G1+G2+G3+G4emb"] = g["G1"] + g["G2"] + g["G3"] + g["G4emb"]
        auto_pd = d[col] == "PD"
        subsets = {
            "base": (d, target),
            "kw_agree": (d[d.report_response.isin(RESP) & (auto_pd == (d.report_response == "PD"))], target),
            "llm_agree": (d[d.llm_response_t1.isin(RESP) & (auto_pd == (d.llm_response_t1 == "PD"))], target),
        }
        dl = d0[d0.llm_response_t1.isin(RESP)].copy()
        dl["llm_pd"] = (dl.llm_response_t1 == "PD").astype(int)
        subsets["llm_label"] = (dl, "llm_pd")
        res = {}
        for sname, (ds, tgt) in subsets.items():
            for fname, feats in fsets.items():
                tr, te = ds[ds.split == "train"], ds[ds.split == "test"]
                key = f"{sname}/{fname}"
                if len(tr) < 30 or len(te) < 10 or tr[tgt].nunique() < 2 or te[tgt].nunique() < 2:
                    res[key] = {"skipped": True, "n_train": len(tr), "n_test": len(te)}
                    continue
                r, _, _ = M.cv_and_test("clf", tr, te, feats, tgt, pre, "lgb", pre == "pan", key)
                res[key] = {"n_train": r["n_train"], "n_test": r["n_test"], "test_pos_rate": r.get("test_pos_rate"),
                            "cv_auroc": r["cv"]["auroc"], **{k: v for k, v in r["test"].items()}}
        # deployable: train on clean labels, test on every base test pair
        clean = subsets["llm_agree"][0]
        tr, te = clean[clean.split == "train"], d[d.split == "test"]
        for fname, feats in fsets.items():
            if len(tr) >= 30 and tr[target].nunique() == 2 and te[target].nunique() == 2:
                r, _, _ = M.cv_and_test("clf", tr, te, feats, target, pre, "lgb", pre == "pan", "clean_train")
                res[f"clean_train/{fname}"] = {"n_train": r["n_train"], "n_test": r["n_test"], **r["test"]}
        out[pre] = res
    (OUT / "label_quality.json").write_text(json.dumps(out, indent=2, default=float))
    log("LABEL_QUALITY", json.dumps(out, default=float)[:3000])


# ---------------------------------------------------------------- B
# Lesion masks are read as label 1 = liver lesion, 2 = pancreatic lesion (T2/T2L/T3L: liver only; T4/T4L/R1: both).
# Post-processing (pre-specified): keep components >= 0.5 mL that are >= 50% inside the organ dilated by 3 voxels
# (AtlasNet organ labels: liver 14-31, pancreas 6-13; same rule as postproc_entry.py "organ+min0.5").
ORGAN_LABELS = {"liver": range(14, 32), "pancreas": range(6, 14)}
GT_FILE = {"liver": "liver_lesion.nii.gz", "pancreas": "pancreatic_lesion.nii.gz"}
PRED_LABEL = {"liver": 1, "pancreas": 2}
# (name, mask a, mask b, op). ENS_R1uT2L_pp is the pre-specified primary; the rest are context only.
ENS_RULES = {
    "liver": [("ENS_R1uT2L_pp", "R1", "T2L", "or"), ("ENS_R1nT2L_pp", "R1", "T2L", "and"),
              ("ENS_R1uT3L_pp", "R1", "T3L", "or"), ("ENS_R1nT3L_pp", "R1", "T3L", "and"),
              ("ENS_R1uT4L_pp", "R1", "T4L", "or")],
    "pancreas": [("ENS_R1uT4_pp", "R1", "T4", "or"), ("ENS_R1uT4L_pp", "R1", "T4L", "or"),
                 ("ENS_R1nT4L_pp", "R1", "T4L", "and")],
}


def parse_sources(s):
    """"T2=jobA,R1=jobB" -> {"T2": "jobA", "R1": "jobB"}; predictions live in 02_results/seg/<job>/pred/<tag>/."""
    out = {}
    for item in (x.strip() for x in (s or "").split(",")):
        if item:
            tag, job = item.split("=", 1)
            out[tag.strip()] = job.strip()
    return out


def _eval_case(args):
    import nibabel as nib
    import numpy as np
    from scipy import ndimage

    cv, organ, dirs = args
    rows = []
    try:
        gp = CT / cv / GT_FILE[organ]
        if not gp.exists():
            return rows
        gimg = nib.load(str(gp))
        g = np.asanyarray(gimg.dataobj) > 0
        vml = float(np.prod(gimg.header.get_zooms()[:3])) / 1000.0
        org = np.asanyarray(nib.load(str(dirs["organs"] / f"{cv}.nii.gz")).dataobj)
        om = ndimage.binary_dilation(np.isin(org, list(ORGAN_LABELS[organ])), iterations=3)

        def pp(m):
            lab, n = ndimage.label(m, structure=np.ones((3, 3, 3), bool))
            if n == 0:
                return m
            idx = np.arange(1, n + 1)
            size = ndimage.sum_labels(np.ones_like(lab), lab, idx) * vml
            inside = ndimage.mean(om, lab, idx)
            return np.isin(lab, idx[(size >= 0.5) & (inside >= 0.5)])

        masks = {}
        for tag, d in dirs.items():
            if tag == "organs":
                continue
            f = d / f"{cv}.nii.gz"
            if f.exists():
                a = np.asanyarray(nib.load(str(f)).dataobj)
                if a.shape == g.shape:
                    masks[tag] = a == PRED_LABEL[organ]
                else:
                    rows.append({"cv_id": cv, "organ": organ, "variant": "error", "error": f"{tag} shape {a.shape} vs {g.shape}"})
        variants = {}
        for k, m in masks.items():
            variants[k] = m
            variants[f"{k}_pp"] = pp(m)
        for name, a, b, op in ENS_RULES[organ]:
            if a in masks and b in masks:
                variants[name] = pp(masks[a] | masks[b] if op == "or" else masks[a] & masks[b])
        for k, m in variants.items():
            s = m.sum() + g.sum()
            rows.append({"cv_id": cv, "organ": organ, "variant": k, "gt_ml": float(g.sum() * vml),
                         "pred_ml": float(m.sum() * vml), "tp_ml": float(np.logical_and(m, g).sum() * vml),
                         "dice": float(2 * np.logical_and(m, g).sum() / s) if s else float("nan")})
    except Exception as e:  # noqa: BLE001
        rows.append({"cv_id": cv, "organ": organ, "variant": "error", "error": str(e)[:200]})
    return rows


def ensemble():
    """Score lesion masks (raw, post-processed, ensembles) on the test_eval scans.
    ENS_WAIT     jobs to wait for (default REPCONTUR_JOB, LONG_JOB)
    ENS_LIVER    liver sources "TAG=job,..." (default T2, T2L, T3L, R1 from SEG_JOB / LONG_JOB / REPCONTUR_JOB)
    ENS_PANCREAS pancreas sources "TAG=job,..." scored on C25 scans (default none)
    ENS_OUT      output prefix (default "ensemble" -> ensemble_summary.json, ensemble_rows.parquet)"""
    import pandas as pd

    waits = [j.strip() for j in E.get("ENS_WAIT", "").split(",") if j.strip()] or [E["REPCONTUR_JOB"], E["LONG_JOB"]]
    status = {j: wait_job(j, float(E.get("WAIT_H", "14"))) for j in waits}
    liver = parse_sources(E.get("ENS_LIVER")) or {"T2": E["SEG_JOB"], "T2L": E["LONG_JOB"], "T3L": E["LONG_JOB"],
                                                  "R1": E["REPCONTUR_JOB"]}
    pan = parse_sources(E.get("ENS_PANCREAS"))
    organs_dir = WORK / "organs"
    download(f"{ROOT}/02_results/seg/{E['SEG_JOB']}/pred/T1/", organs_dir, ".nii.gz")
    srcdirs = {}
    for tag, job in list(liver.items()) + list(pan.items()):
        if tag in srcdirs:
            continue
        srcdirs[tag] = WORK / f"pred_{tag}"
        if download(f"{ROOT}/02_results/seg/{job}/pred/{tag}/", srcdirs[tag], ".nii.gz") == 0:
            log("WARNING no predictions for", tag, "in", job)
    scans = pd.read_csv(SPLIT / "scans.csv")
    test = scans[scans.test_eval == 1]
    tasks = []
    for organ, srcs in (("liver", liver), ("pancreas", pan)):
        if not srcs:
            continue
        cases = test.cv_id if organ == "liver" else test[test.cohort == "C25"].cv_id
        dirs = {"organs": organs_dir, **{t: srcdirs[t] for t in srcs}}
        tasks += [(c, organ, dirs) for c in cases if (organs_dir / f"{c}.nii.gz").exists()]
    log("evaluation tasks:", len(tasks))
    rows = []
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 4) - 2)) as ex:
        for r in ex.map(_eval_case, tasks, chunksize=4):
            rows.extend(r)
    df = pd.DataFrame(rows)
    prefix = E.get("ENS_OUT", "ensemble")
    df.to_parquet(OUT / f"{prefix}_rows.parquet", index=False)
    err = df[df.variant == "error"] if len(df) else df
    summ = {"wait_status": status, "primary": "ENS_R1uT2L_pp", "sources": {"liver": liver, "pancreas": pan},
            "n_errors": int(len(err)), "errors_sample": err.get("error", pd.Series(dtype=str)).head(5).tolist()}
    # liver keys stay unprefixed (compatible with ensemble_summary.json of 12-21); pancreas keys are "pancreas/<variant>"
    for (organ, v), g in df[df.variant != "error"].groupby(["organ", "variant"]):
        pos, neg = g[g.gt_ml > 0.5], g[g.gt_ml <= 0.5]
        if not len(pos):
            continue
        summ[v if organ == "liver" else f"pancreas/{v}"] = {
            "n_scans": int(len(g)), "dice_mean_pos": round(float(pos.dice.mean()), 4),
            "dice_median_pos": round(float(pos.dice.median()), 4),
            "pooled_dice_pos": round(float(2 * pos.tp_ml.sum() / (pos.pred_ml.sum() + pos.gt_ml.sum())), 4),
            "sens": round(float((pos.pred_ml > 0.5).mean()), 3),
            "spec": round(float((neg.pred_ml <= 0.5).mean()), 3) if len(neg) else None,
            "n_pos": int(len(pos)), "n_neg": int(len(neg))}
    (OUT / f"{prefix}_summary.json").write_text(json.dumps(summ, indent=2))
    log("ENSEMBLE", json.dumps(summ)[:4000])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if E.get("RUN_LABEL_QUALITY", "1") == "1":
        try:
            label_quality()
        except Exception:  # noqa: BLE001
            import traceback
            traceback.print_exc()
    ensemble()
    log("EXTRAS_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
