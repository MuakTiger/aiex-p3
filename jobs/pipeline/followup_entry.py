#!/usr/bin/env python3
"""Unattended follow-up (CPU job): experiment 5 with the better automatic masks.

  1. wait for REPCONTUR_JOB (RepConTUR CT-only masks on the original grid, pred/R1/)
     -> stage 3 on test patients with MASK_SOURCE=R1 -> model job with stage3auto = R1   -> results_R1/
  2. wait for LONG_JOB (T2L / T3L) -> pick the better of T2L/T3L by test Dice
     -> stage 3 on test patients with that mask -> model job                            -> results_<best>/
Expert stage 3 tables, future masks and report features are taken from PIPE_JOB / REPORTS_JOB outputs.
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "boto3>=1.35", "botocore>=1.35"], check=True)
import boto3  # noqa: E402

REGION, BUCKET = "ap-northeast-2", "<S3_BUCKET>"
ROOT = "students/P3_PROJECT/aws-p3-team03"
OUT, WORK, HERE = Path("/opt/ml/checkpoints"), Path("/opt/ml/work"), Path(__file__).resolve().parent
E = os.environ
sm, s3 = boto3.client("sagemaker", region_name=REGION), boto3.client("s3", region_name=REGION)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def status(name):
    try:
        return sm.describe_training_job(TrainingJobName=name)["TrainingJobStatus"]
    except Exception as e:  # noqa: BLE001
        log("describe failed", name, e)
        return "Unknown"


def wait_job(name, timeout_h=14):
    t0 = time.time()
    while status(name) not in ("Completed", "Failed", "Stopped"):
        if time.time() - t0 > timeout_h * 3600:
            raise SystemExit(f"timeout {name}")
        time.sleep(180)
    log("finished:", name, status(name))


def download(prefix, dst, suffix=""):
    dst.mkdir(parents=True, exist_ok=True)
    keys, token = [], None
    while True:
        kw = dict(Bucket=BUCKET, Prefix=prefix, **({"ContinuationToken": token} if token else {}))
        r = s3.list_objects_v2(**kw)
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


def run(script, extra):
    env = dict(os.environ, **{k: str(v) for k, v in extra.items()})
    log("+", script, json.dumps(extra, default=str))
    r = subprocess.run([sys.executable, str(HERE / script)], env=env)
    log(script, "rc", r.returncode)
    return r.returncode


def experiment5(tag, pred_prefix, organs_a, organs_b, expert, reports):
    auto = WORK / f"auto_{tag}"
    if download(pred_prefix, auto, ".nii.gz") == 0:
        log("no predictions for", tag)
        return
    run("stage3_entry.py", {"SM_CHANNEL_ORGANS_A": organs_a, "SM_CHANNEL_ORGANS_B": organs_b, "MASK_SOURCE": tag,
                            "PATIENTS": "test", "SM_CHANNEL_AUTOSEG": auto, "NUM_WORKERS": E.get("NUM_WORKERS", "14")})
    res = OUT / f"results_{tag}"
    res.mkdir(parents=True, exist_ok=True)
    # model_entry writes under /opt/ml/checkpoints/results; move it aside after each run
    run("model_entry.py", {"SM_CHANNEL_STAGE3": expert, "SM_CHANNEL_FUTUREMASK": expert / "futuremask",
                           "SM_CHANNEL_REPORTS": reports, "SM_CHANNEL_STAGE3AUTO": OUT / tag})
    src = OUT / "results"
    if src.exists():
        for f in src.glob("*"):
            f.replace(res / f.name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    organs_a, organs_b = WORK / "organs_a", WORK / "organs_b"
    download(f"{ROOT}/02_results/seg/{E['SEG_JOB']}/pred/T1/", organs_a, ".nii.gz")
    download(f"{ROOT}/02_results/seg/{E['INFER_JOB']}/pred/T1/", organs_b, ".nii.gz")
    expert = WORK / "expert"
    download(f"{ROOT}/02_results/liver/pipeline/{E['PIPE_JOB']}/expert/", expert)
    reports = WORK / "reports"
    download(f"{ROOT}/02_results/reports/{E['REPORTS_JOB']}/", reports, ".parquet")

    # EXP5_SETS="R1=<job>,T4L=<job>": run experiment 5 only for these mask sets (pred/<tag>/ of each job), then stop
    sets = [x.split("=", 1) for x in (s.strip() for s in E.get("EXP5_SETS", "").split(",")) if x]
    if sets:
        for tag, job in sets:
            wait_job(job, float(E.get("WAIT_H", "14")))
            experiment5(tag, f"{ROOT}/02_results/seg/{job}/pred/{tag}/", organs_a, organs_b, expert, reports)
        log("FOLLOWUP_DONE")
        return 0

    if E.get("SKIP_R1", "0") != "1":
        wait_job(E["REPCONTUR_JOB"])
        experiment5("R1", f"{ROOT}/02_results/seg/{E['REPCONTUR_JOB']}/pred/R1/", organs_a, organs_b, expert, reports)

    wait_job(E["LONG_JOB"])
    best, dice = None, -1
    try:
        summ = json.loads(s3.get_object(Bucket=BUCKET, Key=f"{ROOT}/02_results/seg/{E['LONG_JOB']}/seg_summary.json")["Body"].read())
        for k, v in summ.items():
            d = v.get("liver_lesion_dice_mean") or -1
            if d > dice:
                best, dice = k, d
        (OUT / "long_seg_summary.json").write_text(json.dumps(summ, indent=2))
    except Exception as e:  # noqa: BLE001
        log("no long seg summary", e)
    if best:
        log("best long model", best, dice)
        experiment5(best, f"{ROOT}/02_results/seg/{E['LONG_JOB']}/pred/{best}/", organs_a, organs_b, expert, reports)
    log("FOLLOWUP_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
