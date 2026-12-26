#!/usr/bin/env python3
"""Orchestrator (CPU job): runs the downstream steps as soon as their inputs exist.

  1. wait for INFER_JOB (train-patient organ masks) and the T1 test predictions of SEG_JOB
  2. stage 3 with expert lesion masks (all multi-visit patients)            -> /opt/ml/checkpoints/expert/
  3. wait for REPORTS_JOB (optional), run the model job                      -> /opt/ml/checkpoints/results/
  4. wait for SEG_JOB to finish, pick the best automatic liver model by test Dice,
     stage 3 with those masks on test patients                              -> /opt/ml/checkpoints/<model>/
  5. rerun the model job with the automatic-mask pairs (experiment 5)       -> /opt/ml/checkpoints/results/
Each finished step writes a marker under /opt/ml/checkpoints/markers/ so a restart skips it.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "boto3>=1.35", "botocore>=1.35"], check=True)
import boto3  # noqa: E402

REGION = "ap-northeast-2"
BUCKET = "<S3_BUCKET>"
ROOT = "students/P3_PROJECT/aws-p3-team03"
OUT = Path("/opt/ml/checkpoints")
WORK = Path("/opt/ml/work")
HERE = Path(__file__).resolve().parent
SEG_JOB = os.environ["SEG_JOB"]
INFER_JOB = os.environ["INFER_JOB"]
REPORTS_JOB = os.environ.get("REPORTS_JOB", "")
N_TEST_EVAL = int(os.environ.get("N_TEST_EVAL", "427"))
sm = boto3.client("sagemaker", region_name=REGION)
s3 = boto3.client("s3", region_name=REGION)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def job_status(name):
    try:
        return sm.describe_training_job(TrainingJobName=name)["TrainingJobStatus"]
    except Exception as e:  # noqa: BLE001
        log("describe failed", name, e)
        return "Unknown"


def count(prefix, suffix=".nii.gz"):
    n, token = 0, None
    while True:
        kw = dict(Bucket=BUCKET, Prefix=prefix)
        if token:
            kw["ContinuationToken"] = token
        r = s3.list_objects_v2(**kw)
        n += sum(1 for o in r.get("Contents", []) if o["Key"].endswith(suffix))
        if not r.get("IsTruncated"):
            return n
        token = r["NextContinuationToken"]


def download(prefix, dst, suffix=""):
    dst.mkdir(parents=True, exist_ok=True)
    keys, token = [], None
    while True:
        kw = dict(Bucket=BUCKET, Prefix=prefix)
        if token:
            kw["ContinuationToken"] = token
        r = s3.list_objects_v2(**kw)
        keys += [o["Key"] for o in r.get("Contents", []) if o["Key"].endswith(suffix)]
        if not r.get("IsTruncated"):
            break
        token = r["NextContinuationToken"]
    from concurrent.futures import ThreadPoolExecutor

    def get(k):
        rel = k[len(prefix):].lstrip("/")
        p = dst / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            s3.download_file(BUCKET, k, str(p))

    with ThreadPoolExecutor(32) as ex:
        list(ex.map(get, keys))
    log(f"downloaded {len(keys)} files from {prefix}")
    return len(keys)


def wait(cond, what, every=120, timeout_h=14):
    t0 = time.time()
    while not cond():
        if time.time() - t0 > timeout_h * 3600:
            raise SystemExit(f"timeout waiting for {what}")
        log("waiting for", what)
        time.sleep(every)
    log("ready:", what)


def marker(name):
    return OUT / "markers" / name


def done(name):
    marker(name).parent.mkdir(parents=True, exist_ok=True)
    marker(name).write_text(time.strftime("%Y-%m-%dT%H:%M:%S"))


def run(script, env_extra):
    env = dict(os.environ)
    env.update({k: str(v) for k, v in env_extra.items()})
    log("+", script, json.dumps(env_extra, default=str))
    subprocess.run([sys.executable, str(HERE / script)], check=True, env=env)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seg_t1 = f"{ROOT}/02_results/seg/{SEG_JOB}/pred/T1/"
    infer_t1 = f"{ROOT}/02_results/seg/{INFER_JOB}/pred/T1/"
    organs_a, organs_b = WORK / "organs_a", WORK / "organs_b"
    workers = int(os.environ.get("NUM_WORKERS", "40"))

    # 1-2: stage 3 with expert masks
    if not marker("stage3_expert").exists():
        wait(lambda: job_status(INFER_JOB) in ("Completed", "Failed", "Stopped"), f"{INFER_JOB}")
        wait(lambda: count(seg_t1) >= N_TEST_EVAL - 5 or job_status(SEG_JOB) in ("Completed", "Failed", "Stopped"),
             "T1 test predictions")
        download(infer_t1, organs_b, ".nii.gz")
        download(seg_t1, organs_a, ".nii.gz")
        run("stage3_entry.py", {"SM_CHANNEL_ORGANS_A": organs_a, "SM_CHANNEL_ORGANS_B": organs_b, "MASK_SOURCE": "expert",
                                "PATIENTS": "all", "NUM_WORKERS": workers})
        done("stage3_expert")

    # 3: model job with expert pairs (+ reports if available)
    rep_dir = WORK / "reports"
    if REPORTS_JOB and not rep_dir.exists():
        wait(lambda: job_status(REPORTS_JOB) in ("Completed", "Failed", "Stopped"), REPORTS_JOB, timeout_h=3)
        download(f"{ROOT}/02_results/reports/{REPORTS_JOB}/", rep_dir, ".parquet")
    menv = {"SM_CHANNEL_STAGE3": OUT / "expert", "SM_CHANNEL_FUTUREMASK": OUT / "expert" / "futuremask"}
    if rep_dir.exists():
        menv["SM_CHANNEL_REPORTS"] = rep_dir
    if not marker("model_expert").exists():
        run("model_entry.py", menv)
        done("model_expert")

    # 4: automatic masks on test patients
    wait(lambda: job_status(SEG_JOB) in ("Completed", "Failed", "Stopped"), SEG_JOB, every=300)
    try:
        obj = s3.get_object(Bucket=BUCKET, Key=f"{ROOT}/02_results/seg/{SEG_JOB}/seg_summary.json")
        seg_sum = json.loads(obj["Body"].read())
    except Exception as e:  # noqa: BLE001
        log("no seg_summary.json:", e)
        seg_sum = {}
    cands = {k: v.get("liver_lesion_dice_mean") or 0 for k, v in seg_sum.items() if k in ("T1", "T2", "T3", "T4")}
    best = max(cands, key=cands.get) if cands else "T1"
    log("segmentation summary:", json.dumps(seg_sum), "best liver model:", best)
    (OUT / "best_auto_model.json").write_text(json.dumps({"best": best, "dice": cands}, indent=2))
    if not marker(f"stage3_{best}").exists():
        auto_dir = WORK / f"auto_{best}"
        download(f"{ROOT}/02_results/seg/{SEG_JOB}/pred/{best}/", auto_dir, ".nii.gz")
        run("stage3_entry.py", {"SM_CHANNEL_ORGANS_A": organs_a, "SM_CHANNEL_ORGANS_B": organs_b, "MASK_SOURCE": best,
                                "PATIENTS": "test", "SM_CHANNEL_AUTOSEG": auto_dir, "NUM_WORKERS": workers})
        done(f"stage3_{best}")
    # 5: model rerun with experiment 5
    if not marker("model_auto").exists():
        run("model_entry.py", dict(menv, SM_CHANNEL_STAGE3AUTO=OUT / best))
        done("model_auto")
    log("PIPELINE_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
