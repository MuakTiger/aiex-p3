#!/usr/bin/env python3
"""Check whether our fast inference worker (jobs/seg/infer_worker.py) lowers AtlasNet-Tumors Dice.

On 32 test scans with an expert liver lesion (8 per expert-volume bin), compare
  A  official nnUNetv2_predict_from_modelfolder, with mirroring TTA (GPU0+GPU1)
  B  official nnUNetv2_predict_from_modelfolder, --disable_tta        (GPU2)
  W  our worker (values read from metrics_T1_gpu3.jsonl)
A vs B = effect of TTA, B vs W = effect of our export shortcut (threshold at 1 mm, nearest resampling).
Channels: ct (FastFile), t1metrics (the T1 metrics jsonl). Output: /opt/ml/checkpoints/compare.csv, summary.json
"""
import json
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

CT = Path(os.environ.get("SM_CHANNEL_CT", "/opt/ml/input/data/ct"))
MET = Path(os.environ.get("SM_CHANNEL_T1METRICS", "/opt/ml/input/data/t1metrics"))
OUT = Path("/opt/ml/checkpoints")
WORK = Path("/opt/ml/work")
URL = "https://huggingface.co/AbdomenAtlas/AtlasNet/resolve/main/AbdomenAtlasNetTumors.zip"
SUB = "nnUnet_resencM_trained_lesion_3_organs"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nnunetv2==2.5.1", "nibabel==5.2.1", "pandas"], check=True)
    import nibabel as nib
    import numpy as np
    import pandas as pd

    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    model = WORK / SUB
    if not (model / "fold_all" / "checkpoint_final.pth").exists():
        z = WORK / "t.zip"
        log("download AtlasNet-Tumors")
        with urllib.request.urlopen(URL, timeout=300) as r, open(z, "wb") as f:
            shutil.copyfileobj(r, f, 16 << 20)
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                if "checkpoint_latest" not in n and "checkpoint_best" not in n:
                    zf.extract(n, WORK)
        z.unlink()

    rows = [json.loads(l.replace("NaN", "null")) for f in MET.rglob("*.jsonl") for l in f.read_text().splitlines() if l.strip()]
    w = pd.DataFrame(rows)
    w = w[(w.liver_lesion_gt_ml > 0) & w.liver_lesion_dice.notna()]
    w["bin"] = pd.cut(w.liver_lesion_gt_ml, [0, 5, 20, 100, 1e9], labels=["<5", "5-20", "20-100", ">=100"])
    rng = random.Random(0)
    pick = []
    for _, g in w.groupby("bin", observed=True):
        ids = sorted(g.cv_id)
        rng.shuffle(ids)
        pick += ids[:8]
    log("cases:", len(pick))
    inp = WORK / "in"
    inp.mkdir(exist_ok=True)
    for c in pick:
        l = inp / f"{c}_0000.nii.gz"
        if not l.exists():
            os.symlink(CT / c / "ct.nii.gz", l)

    env = dict(os.environ, nnUNet_raw=str(WORK / "raw"), nnUNet_preprocessed=str(WORK / "pre"), nnUNet_results=str(WORK / "res"))
    base = ["nnUNetv2_predict_from_modelfolder", "-i", str(inp), "-m", str(model), "-f", "all", "-chk", "checkpoint_final.pth",
            "-npp", "2", "-nps", "2"]
    procs = [
        subprocess.Popen(base + ["-o", str(WORK / "A"), "-num_parts", "2", "-part_id", "0", "-device", "cuda"],
                         env=dict(env, CUDA_VISIBLE_DEVICES="0")),
        subprocess.Popen(base + ["-o", str(WORK / "A"), "-num_parts", "2", "-part_id", "1", "-device", "cuda"],
                         env=dict(env, CUDA_VISIBLE_DEVICES="1")),
        subprocess.Popen(base + ["-o", str(WORK / "B"), "--disable_tta", "-device", "cuda"], env=dict(env, CUDA_VISIBLE_DEVICES="2")),
    ]
    rc = [p.wait() for p in procs]
    log("return codes", rc)

    lab = json.loads((model / "dataset.json").read_text())["labels"]["liver_lesion"]
    res = []
    for c in pick:
        gimg = nib.load(str(CT / c / "liver_lesion.nii.gz"))
        g = np.asanyarray(gimg.dataobj) > 0
        vml = float(np.prod(gimg.header.get_zooms()[:3])) / 1000
        r = {"cv_id": c, "gt_ml": g.sum() * vml}
        for k in ("A", "B"):
            f = WORK / k / f"{c}.nii.gz"
            if not f.exists():
                continue
            p = np.isin(np.asanyarray(nib.load(str(f)).dataobj), lab)
            s = p.sum() + g.sum()
            r[f"dice_{k}"] = float(2 * np.logical_and(p, g).sum() / s) if s else float("nan")
            r[f"pred_ml_{k}"] = p.sum() * vml
        ww = w[w.cv_id == c].iloc[0]
        r.update(dice_W=float(ww.liver_lesion_dice), pred_ml_W=float(ww.liver_lesion_pred_ml), bin=str(ww.bin))
        res.append(r)
    df = pd.DataFrame(res)
    df.to_csv(OUT / "compare.csv", index=False)
    summ = {"n": len(df), "return_codes": rc}
    for k in ("A", "B", "W"):
        if f"dice_{k}" in df:
            summ[f"dice_{k}_mean"] = round(float(df[f"dice_{k}"].mean()), 4)
            summ[f"pred_over_gt_{k}"] = round(float(df[f"pred_ml_{k}"].sum() / df.gt_ml.sum()), 3)
    summ["by_bin"] = df.groupby("bin")[[c for c in df.columns if c.startswith("dice_")]].mean().round(3).to_dict()
    (OUT / "summary.json").write_text(json.dumps(summ, indent=2))
    log("T1CHECK_SUMMARY", json.dumps(summ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
