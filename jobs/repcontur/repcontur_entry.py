#!/usr/bin/env python3
"""RepConTUR zero-shot tumor segmentation on test_eval scans (experiment: does the report help?).

R1 = RES  (CT + target phrase only)
R2 = GSEG (CT + the same scan's CancerVerse report + target phrase)
Targets: "liver tumor" for every scan, "pancreatic tumor" for C25 scans.
Dice is computed on RepConTUR's own 1 mm RAS grid: the ground-truth mask goes through the same
VoxTell eval transform as the CT, so prediction and ground truth share one grid.

Setup follows the model card (https://huggingface.co/Oncosoft-Research/RepConTUR): clone the repo,
create its uv environment, run the worker with that environment's python, one process per GPU.
Channels: ct (FastFile), split, meta. Output: /opt/ml/checkpoints/metrics_R_gpu*.jsonl, summary.json
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CT = Path(os.environ.get("SM_CHANNEL_CT", "/opt/ml/input/data/ct"))
SPLIT = Path(os.environ.get("SM_CHANNEL_SPLIT", "/opt/ml/input/data/split"))
META = Path(os.environ.get("SM_CHANNEL_META", "/opt/ml/input/data/meta"))
OUT = Path("/opt/ml/checkpoints")
REPO = Path("/opt/ml/work/RepConTUR")
SMOKE = os.environ.get("SMOKE", "0") == "1"
HERE = Path(__file__).resolve().parent


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sh(cmd, cwd=None, env=None):
    log("+", cmd)
    subprocess.run(cmd, shell=True, check=True, cwd=cwd, env=env, executable="/bin/bash")


def main():
    import pandas as pd

    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["nvidia-smi"], check=False)
    env = dict(os.environ)
    # SageMaker sets PYTHONPATH to the container's Python 3.10 site-packages; it breaks the 3.11 uv env
    for k in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(k, None)
    env["PATH"] = f"{Path.home()}/.local/bin:" + env["PATH"]
    env["HF_HOME"] = "/opt/ml/work/hf"
    if not (REPO / "setup_env.sh").exists():
        REPO.parent.mkdir(parents=True, exist_ok=True)
        sh(f"git clone --depth 1 https://github.com/Oncosoft-Research/RepConTUR.git {REPO}")
    sh("command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh", env=env)
    sh("bash setup_env.sh", cwd=REPO, env=env)
    py = REPO / "projects" / "repcontur" / ".venv" / "bin" / "python"
    sh(f"{py} -m pip --version || {py} -m ensurepip", env=env)
    sh(f"uv pip install --python {py} nibabel pandas scipy", cwd=REPO, env=env)

    scans = pd.read_csv(SPLIT / "scans.csv")
    meta = pd.read_csv(next(META.glob("*metadata*.csv")))
    rep = dict(zip(meta["CancerVerse ID"], meta["report"].fillna("")))
    cases = scans[scans.test_eval == 1][["cv_id", "cohort"]].values.tolist()
    if SMOKE:
        cases = [c for c in cases if c[1] == "C25"][:2] + [c for c in cases if c[1] == "C22"][:2]
    import torch

    n_gpu = max(1, torch.cuda.device_count())
    procs = []
    for g in range(n_gpu):
        shard = [{"cv_id": c, "cohort": h, "report": rep.get(c, "")} for c, h in cases[g::n_gpu]]
        f = Path(f"/opt/ml/work/shard_{g}.json")
        f.write_text(json.dumps(shard))
        e = dict(env, CUDA_VISIBLE_DEVICES=str(g), PYTHONPATH=str(REPO))
        cmd = [str(py), str(HERE / "repcontur_worker.py"), "--shard", str(f), "--ct-root", str(CT),
               "--out", str(OUT / f"metrics_R_gpu{g}.jsonl"), "--modes", os.environ.get("MODES", "RES,GSEG")]
        if os.environ.get("SAVE_MASKS", "0") == "1":
            cmd += ["--save-dir", str(OUT / "pred" / "R1")]
        log("start worker", g, len(shard))
        procs.append(subprocess.Popen(cmd, cwd=str(REPO), env=e))
    rc = [p.wait() for p in procs]
    rows = [json.loads(l) for f in OUT.glob("metrics_R_gpu*.jsonl") for l in f.read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    summary = {"return_codes": rc, "rows": len(df)}
    if len(df):
        for (mode, target), g in df.groupby(["mode", "target"]):
            s = g["dice"].dropna()
            summary[f"{mode}/{target}"] = {"n": int(len(g)), "dice_mean": round(float(s.mean()), 4) if len(s) else None,
                                           "dice_median": round(float(s.median()), 4) if len(s) else None,
                                           "n_failed": int(g.get("error", pd.Series(dtype=str)).notna().sum())}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    log("REPCONTUR_SUMMARY", json.dumps(summary))
    return 0 if all(r == 0 for r in rc) else 1


if __name__ == "__main__":
    sys.exit(main())
