#!/usr/bin/env python3
"""False-positive post-processing check for automatic liver/pancreatic lesion masks (CPU job).

For each model's test predictions: keep only connected components that
  (a) are at least MIN_ML in volume, and/or
  (b) lie mostly inside the AtlasNet organ mask (liver labels 14-31; pancreas 6-13, dilated 5 mm),
then recompute scan-level Dice and scan-level detection (sensitivity / specificity at 0.5 mL).
The rule used downstream is fixed in advance as "organ+min0.5" (chosen before seeing test results);
the other rules are reported as a sensitivity analysis only, so the test set is not used for tuning.
Channels: ct (FastFile, GT), split, pred (02_results/seg/<SEG_JOB>/pred/), organs (pred/T1 organ maps)
Output: /opt/ml/checkpoints/postproc_summary.json, postproc_rows.parquet
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nibabel==5.2.1", "pandas", "pyarrow", "scipy"], check=True)

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage  # noqa: E402

CH = lambda n: Path(os.environ.get(f"SM_CHANNEL_{n.upper()}", f"/opt/ml/input/data/{n}"))  # noqa: E731
CT, SPLIT, PRED, ORG = CH("ct"), CH("split"), CH("pred"), CH("organs")
OUT = Path("/opt/ml/checkpoints")
MODELS = os.environ.get("MODELS", "T1,T2,T3,T4").split(",")
SETS = {"T1": {"liver": range(23, 32), "pancreas": range(10, 14)}, "T2": {"liver": [1]}, "T3": {"liver": [1]},
        "T4": {"liver": [1], "pancreas": [2]}}
ORGAN = {"liver": range(14, 32), "pancreas": range(6, 14)}
GT = {"liver": "liver_lesion.nii.gz", "pancreas": "pancreatic_lesion.nii.gz"}
RULES = [("none", 0.0, False), ("min0.5", 0.5, False), ("min1", 1.0, False), ("min2", 2.0, False),
         ("organ", 0.0, True), ("organ+min0.5", 0.5, True), ("organ+min1", 1.0, True)]


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else float("nan")


def one(args):
    model, cv = args
    rows = []
    try:
        pimg = nib.load(str(PRED / model / f"{cv}.nii.gz"))
        pred = np.asanyarray(pimg.dataobj)
        vml = float(np.prod(pimg.header.get_zooms()[:3])) / 1000.0
        org = np.asanyarray(nib.load(str(ORG / f"{cv}.nii.gz")).dataobj)
        for organ, vals in SETS[model].items():
            gp = CT / cv / GT[organ]
            if not gp.exists():
                continue
            g = np.asanyarray(nib.load(str(gp)).dataobj) > 0
            p = np.isin(pred, list(vals))
            om = ndimage.binary_dilation(np.isin(org, list(ORGAN[organ])), iterations=3)
            lab, n = ndimage.label(p, structure=np.ones((3, 3, 3), bool))
            idx = np.arange(1, n + 1)
            sizes = ndimage.sum_labels(np.ones_like(lab), lab, idx) * vml if n else np.array([])
            inside = ndimage.mean(om, lab, idx) if n else np.array([])
            for name, min_ml, need_organ in RULES:
                keep = idx[(sizes >= min_ml) & ((inside >= 0.5) if need_organ else True)] if n else []
                q = np.isin(lab, keep) if len(keep) else np.zeros_like(p)
                rows.append({"model": model, "cv_id": cv, "organ": organ, "rule": name, "gt_ml": float(g.sum() * vml),
                             "pred_ml": float(q.sum() * vml), "dice": dice(q, g)})
    except Exception as e:  # noqa: BLE001
        rows.append({"model": model, "cv_id": cv, "error": str(e)[:200]})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scans = pd.read_csv(SPLIT / "scans.csv")
    cases = scans[scans.test_eval == 1].cv_id.tolist()
    jobs = [(m, c) for m in MODELS for c in cases if (PRED / m / f"{c}.nii.gz").exists()]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(int(os.environ.get("NUM_PROC", "14"))) as ex:
        for r in ex.map(one, jobs, chunksize=4):
            rows.extend(r)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "postproc_rows.parquet", index=False)
    out = {}
    d = df.dropna(subset=["rule"])
    for (m, organ, rule), g in d.groupby(["model", "organ", "rule"]):
        pos, neg = g[g.gt_ml > 0.5], g[g.gt_ml <= 0.5]
        out[f"{m}/{organ}/{rule}"] = {
            "n": int(len(g)), "dice_mean_pos": round(float(pos.dice.mean()), 4), "dice_median_pos": round(float(pos.dice.median()), 4),
            "sens": round(float((pos.pred_ml > 0.5).mean()), 3) if len(pos) else None,
            "spec": round(float((neg.pred_ml <= 0.5).mean()), 3) if len(neg) else None,
            "n_pos": int(len(pos)), "n_neg": int(len(neg))}
    out["minutes"] = round((time.time() - t0) / 60, 1)
    (OUT / "postproc_summary.json").write_text(json.dumps(out, indent=2))
    print("POSTPROC_SUMMARY", json.dumps(out), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
