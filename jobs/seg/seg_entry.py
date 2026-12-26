#!/usr/bin/env python3
"""Stage 2 segmentation job (SageMaker training job).

MODE=train_eval  (one instance, 4 GPUs)
  GPU0  T2  nnU-Net ResEnc M (AtlasNet plans), liver lesion, from scratch
  GPU1  T3  same data, initialised from AtlasNet-Tumors
  GPU2  T4  liver + pancreatic lesion, initialised from AtlasNet-Tumors
  GPU3  T1  AtlasNet-Tumors as is, inference on test_eval scans (also gives organ masks)
  then  T2/T3/T4 inference on test_eval scans, metrics summary
MODE=infer
  AtlasNet-Tumors inference on representative scans of train patients (organ masks for stage 3),
  sharded over every GPU on the instance.

All three trained models use the AtlasNet-Tumors plans (architecture, 1 mm spacing, CT normalisation),
so T2 vs T3 isolates the effect of pre-training, and T3 vs T4 isolates the effect of adding pancreas.
Every model trains for the same number of epochs (EPOCHS, default 100).
Training cases: scans.csv seg_train == 1 (train patients only). Test patients are never used.
MSD pancreas is not used here (its liver lesions are unlabelled); this is recorded in summary.json.

Channels: ct (FastFile, cancerverse/ct/), split (02_results/split/)
Output:   /opt/ml/checkpoints (continuously synced to S3)
"""
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CT = Path(os.environ.get("SM_CHANNEL_CT", "/opt/ml/input/data/ct"))
SPLIT = Path(os.environ.get("SM_CHANNEL_SPLIT", "/opt/ml/input/data/split"))
OUT = Path("/opt/ml/checkpoints")
MODE = os.environ.get("MODE", "train_eval")
EPOCHS = int(os.environ.get("EPOCHS", "100"))
SMOKE = os.environ.get("SMOKE", "0") == "1"
PLANS = "nnUNetPlannerResEncM_torchres_isotropic"
ATLAS_URL = "https://huggingface.co/AbdomenAtlas/AtlasNet/resolve/main/AbdomenAtlasNetTumors.zip"
ATLAS_SUB = "nnUnet_resencM_trained_lesion_3_organs"
DS = {"601": "Dataset601_CVLiverLesion", "602": "Dataset602_CVLiverPancLesion"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run(cmd, env=None):
    log("+", " ".join(map(str, cmd)))
    subprocess.run([str(c) for c in cmd], check=True, env=env)


def start(cmd, env, tag, log_dir):
    """Start a subprocess; stream its output with a prefix and keep a log file under OUT/logs."""
    log_dir.mkdir(parents=True, exist_ok=True)
    logf = open(log_dir / f"{tag}.log", "a")
    log(f"[{tag}] +", " ".join(map(str, cmd)))
    p = subprocess.Popen([str(c) for c in cmd], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    def pump():
        for line in p.stdout:
            logf.write(line)
            logf.flush()
            if any(k in line for k in ("epoch", "Epoch", "INFER_DONE", "FAILED", "Error", "error", "Traceback", "cases", "/")):
                print(f"[{tag}] {line.rstrip()}", flush=True)
        logf.close()

    threading.Thread(target=pump, daemon=True).start()
    return p


def pick_work_dir():
    cands = [Path(os.environ["WORK_DIR"])] if "WORK_DIR" in os.environ else [Path("/opt/ml/work"), Path("/tmp/work")]
    best, free = None, -1
    for c in cands:
        try:
            c.mkdir(parents=True, exist_ok=True)
            f = shutil.disk_usage(c).free
            log(f"work candidate {c}: {f / 1e9:.0f} GB free")
            if f > free:
                best, free = c, f
        except OSError as e:
            log("work candidate failed", c, e)
    return best


def download(url, dst):
    for attempt in range(5):
        try:
            log("download", url, "->", dst)
            with urllib.request.urlopen(url, timeout=300) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f, 16 << 20)
            return
        except Exception as e:  # noqa: BLE001
            log("download failed", e)
            time.sleep(20)
    raise SystemExit(f"download failed: {url}")


def get_atlasnet(work):
    root = work / "atlasnet_tumors"
    model = root / ATLAS_SUB
    if (model / "fold_all" / "checkpoint_final.pth").exists():
        return model
    root.mkdir(parents=True, exist_ok=True)
    z = root / "tumors.zip"
    download(ATLAS_URL, z)
    with zipfile.ZipFile(z) as f:
        for n in f.namelist():
            if "checkpoint_latest" in n or "checkpoint_best" in n:
                continue
            f.extract(n, root)
    z.unlink()
    return model


def nn_env(work, results_root, gpu=None, n_da=None):
    env = dict(os.environ)
    env.update(nnUNet_raw=str(work / "raw"), nnUNet_preprocessed=str(work / "preprocessed"),
               nnUNet_results=str(results_root), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if n_da is not None:
        env["nnUNet_n_proc_DA"] = str(n_da)
    return env


def build_raw(work, ds_name, cases, labels, with_pancreas):
    import nibabel as nib
    import numpy as np

    d = work / "raw" / ds_name
    (d / "imagesTr").mkdir(parents=True, exist_ok=True)
    (d / "labelsTr").mkdir(parents=True, exist_ok=True)

    def one(cv):
        link = d / "imagesTr" / f"{cv}_0000.nii.gz"
        if not link.exists():
            os.symlink(CT / cv / "ct.nii.gz", link)
        lab = d / "labelsTr" / f"{cv}.nii.gz"
        if lab.exists():
            return 0
        li = nib.load(str(CT / cv / "liver_lesion.nii.gz"))
        arr = (np.asanyarray(li.dataobj) > 0).astype(np.uint8)
        if with_pancreas:
            pp = CT / cv / "pancreatic_lesion.nii.gz"
            if pp.exists():
                pa = np.asanyarray(nib.load(str(pp)).dataobj) > 0
                if pa.shape == arr.shape:
                    arr[pa] = 2
        img = nib.Nifti1Image(arr, li.affine, li.header)
        img.set_data_dtype(np.uint8)
        nib.save(img, str(lab))
        return int(arr.any())

    with ThreadPoolExecutor(16) as ex:
        pos = sum(ex.map(one, cases))
    dj = {"channel_names": {"0": "CT"}, "labels": labels, "numTraining": len(cases), "file_ending": ".nii.gz",
          "overwrite_image_reader_writer": "NibabelIOWithReorient", "name": ds_name}
    (d / "dataset.json").write_text(json.dumps(dj, indent=2))
    log(f"{ds_name}: {len(cases)} cases, {pos} with lesion voxels")


def setup_preprocessed(work, atlas_model, ds_name, cases, patient_of, n_val):
    pre = work / "preprocessed" / ds_name
    pre.mkdir(parents=True, exist_ok=True)
    plans = json.loads((atlas_model / "plans.json").read_text())
    plans["dataset_name"] = ds_name
    plans["plans_name"] = PLANS
    plans["image_reader_writer"] = "NibabelIOWithReorient"
    (pre / f"{PLANS}.json").write_text(json.dumps(plans, indent=2))
    shutil.copy(work / "raw" / ds_name / "dataset.json", pre / "dataset.json")
    # the trainer only copies this file into its output folder; AtlasNet's is used as a placeholder
    shutil.copy(atlas_model / "dataset_fingerprint.json", pre / "dataset_fingerprint.json")
    patients = sorted({patient_of[c] for c in cases})
    random.Random(0).shuffle(patients)
    val_p, val = set(), []
    for p in patients:
        if len(val) >= n_val:
            break
        val_p.add(p)
        val += [c for c in cases if patient_of[c] == p]
    train = [c for c in cases if patient_of[c] not in val_p]
    (pre / "splits_final.json").write_text(json.dumps([{"train": sorted(train), "val": sorted(val)}], indent=1))
    return plans["configurations"]["3d_fullres"]["data_identifier"]


def derive_601(work, src, dst):
    """Liver-only dataset from the liver+pancreas one: link image arrays, rewrite label arrays."""
    import numpy as np

    dst.mkdir(parents=True, exist_ok=True)
    ids = sorted(f.name[:-4] for f in src.glob("*.npz"))

    import pickle

    def one(i):
        for ext in (".npz", ".npy"):
            t = dst / f"{i}{ext}"
            if not t.exists():
                os.symlink(src / f"{i}{ext}", t)
        pk = dst / f"{i}.pkl"
        if not pk.exists():
            # drop pancreatic-lesion foreground locations so oversampling only targets liver lesions
            props = pickle.load(open(src / f"{i}.pkl", "rb"))
            cl = props.get("class_locations", {})
            props["class_locations"] = {k: v for k, v in cl.items() if k == 1}
            pickle.dump(props, open(pk, "wb"))
        seg_t = dst / f"{i}_seg.npy"
        if not seg_t.exists():
            s = np.load(src / f"{i}_seg.npy")
            s[s == 2] = 0
            np.save(seg_t, s)

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(one, ids))
    gt = dst.parent / "gt_segmentations"
    gt.mkdir(exist_ok=True)
    for f in (work / "raw" / DS["601"] / "labelsTr").glob("*.nii.gz"):
        if not (gt / f.name).exists():
            shutil.copy(f, gt / f.name)
    log(f"derived {DS['601']}: {len(ids)} cases")


CUSTOM_TRAINERS = '''
import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_500ep(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.num_epochs = 500


class nnUNetTrainer_500ep_lr1e3(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.num_epochs = 500
        self.initial_lr = 1e-3
'''


def install_custom_trainers():
    import nnunetv2

    f = Path(nnunetv2.__path__[0]) / "training" / "nnUNetTrainer" / "variants" / "p3_custom_trainers.py"
    f.write_text(CUSTOM_TRAINERS)
    log("custom trainers installed:", f)


def prepare_data(work, atlas, seg_cases, patient_of, n_cpu, logs, n_val):
    """Raw datasets 601/602, AtlasNet plans, preprocessing (602 once, 601 derived)."""
    build_raw(work, DS["601"], seg_cases, {"background": 0, "liver_lesion": 1}, with_pancreas=False)
    build_raw(work, DS["602"], seg_cases, {"background": 0, "liver_lesion": 1, "pancreatic_lesion": 2}, with_pancreas=True)
    data_id = {k: setup_preprocessed(work, atlas, DS[k], seg_cases, patient_of, n_val) for k in DS}
    p = start(["nnUNetv2_preprocess", "-d", "602", "-plans_name", PLANS, "-c", "3d_fullres", "-np", max(4, n_cpu - 8)],
              nn_env(work, work / "res"), "preprocess_602", logs)
    if p.wait() != 0:
        raise SystemExit("preprocessing failed")
    from nnunetv2.training.dataloading.utils import unpack_dataset
    src = work / "preprocessed" / DS["602"] / data_id["602"]
    unpack_dataset(str(src), True, False, n_cpu - 4)
    derive_601(work, src, work / "preprocessed" / DS["601"] / data_id["601"])
    log("preprocessing and unpacking done")
    return data_id


def train_long(work, atlas, scans, patient_of, n_cpu, logs):
    """500-epoch models, one GPU each; LONG_RUNS selects them (default "T2L,T3L").
    T2L: continue T2 (100 epochs) to 500 epochs. T3L: AtlasNet weights, lr 1e-3, 500 epochs.
    T4L: like T3L on the liver + pancreatic lesion dataset (602), the 500-epoch version of T4.
    Each model runs test inference on its own GPU as soon as its training ends."""
    seg_cases = scans[scans.seg_train == 1].cv_id.tolist()
    test_cases = scans[scans.test_eval == 1].cv_id.tolist()
    if SMOKE:
        seg_cases, test_cases = seg_cases[:12], test_cases[:4]
    tf = work / "cases_test_eval.txt"
    tf.write_text("\n".join(test_cases))
    prepare_data(work, atlas, seg_cases, patient_of, n_cpu, logs, 4 if SMOKE else 30)
    install_custom_trainers()
    defs = {"T2L": ("601", "nnUNetTrainer_500ep", "continue"),
            "T3L": ("601", "nnUNetTrainer_500ep_lr1e3", "atlas"),
            "T4L": ("602", "nnUNetTrainer_500ep_lr1e3", "atlas")}
    wanted = [t.strip() for t in os.environ.get("LONG_RUNS", "T2L,T3L").split(",") if t.strip()]
    unknown = [t for t in wanted if t not in defs]
    if unknown or not wanted:
        raise SystemExit(f"LONG_RUNS: unknown {unknown}, allowed {sorted(defs)}")
    runs = {tag: (defs[tag][0], gpu, "nnUNetTrainer_5epochs" if SMOKE else defs[tag][1], defs[tag][2])
            for gpu, tag in enumerate(wanted)}
    log("long runs:", runs)
    n_da = max(4, min(24, (n_cpu - 8) // len(runs)))
    procs = {}
    for tag, (k, gpu, trainer, init) in runs.items():
        res_root = OUT / f"nnUNet_results_{tag}"
        fold_dir = res_root / DS[k] / f"{trainer}__{PLANS}__3d_fullres" / "fold_0"
        if (fold_dir / "checkpoint_final.pth").exists():
            continue
        cmd = ["nnUNetv2_train", k, "3d_fullres", "0", "-p", PLANS, "-tr", trainer]
        if (fold_dir / "checkpoint_latest.pth").exists():
            cmd.append("--c")
        elif init == "continue":
            # nnU-Net resumes from checkpoint_latest.pth with the new trainer's 500-epoch schedule (epoch 100 -> 500)
            t2_ckpt = next(Path(os.environ.get("SM_CHANNEL_T2CKPT", "/opt/ml/input/data/t2ckpt")).rglob("checkpoint_final.pth"))
            fold_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy(t2_ckpt, fold_dir / "checkpoint_latest.pth")
            cmd.append("--c")
        else:
            cmd += ["-pretrained_weights", atlas / "fold_all" / "checkpoint_final.pth"]
        procs[tag] = (start(cmd, nn_env(work, res_root, gpu=gpu, n_da=n_da), f"train_{tag}", logs), gpu, k, trainer)
    infers = []
    pending = dict(procs)
    while pending:
        for tag, (p, gpu, k, trainer) in list(pending.items()):
            if p.poll() is None:
                continue
            log(f"[{tag}] training finished rc={p.returncode}")
            model_dir = OUT / f"nnUNet_results_{tag}" / DS[k] / f"{trainer}__{PLANS}__3d_fullres"
            if (model_dir / "fold_0" / "checkpoint_final.pth").exists():
                import torch

                # a single long run leaves the other GPUs idle: shard its test inference over all of them
                gpus = list(range(torch.cuda.device_count())) if len(runs) == 1 else [gpu]
                for g in gpus:
                    cf = work / f"cases_test_{tag}_gpu{g}.txt"
                    cf.write_text("\n".join(test_cases[gpus.index(g)::len(gpus)]))
                    infers.append(start(infer_cmd(model_dir, "0", cf, OUT / "pred" / tag, tag, g, 10 if len(gpus) == 1 else 6),
                                        nn_env(work, work / "res"), f"infer_{tag}_gpu{g}", logs))
            del pending[tag]
        time.sleep(30)
    for p in infers:
        p.wait()
    summarize(list(runs))
    log("TRAIN_LONG_DONE")
    return 0


def infer_cmd(model_dir, fold, cases_file, out_dir, tag, gpu, n_prep):
    return [sys.executable, HERE / "infer_worker.py", "--model-dir", model_dir, "--fold", fold,
            "--checkpoint", "checkpoint_final.pth", "--cases", cases_file, "--ct-root", CT,
            "--out-dir", out_dir, "--tag", tag, "--gpu", gpu, "--n-prep", n_prep]


def summarize(tags):
    import pandas as pd

    res = {}
    for tag in tags:
        files = list((OUT / "pred").glob(f"metrics_{tag}_gpu*.jsonl"))
        rows = [json.loads(l) for f in files for l in f.read_text().splitlines() if l.strip()]
        if not rows:
            continue
        df = pd.DataFrame(rows)
        r = {"n_cases": len(df)}
        for name in ("liver_lesion", "pancreatic_lesion"):
            col = f"{name}_dice"
            if col in df:
                s = df[col].dropna()
                r[f"{name}_dice_mean"] = round(float(s.mean()), 4) if len(s) else None
                r[f"{name}_dice_median"] = round(float(s.median()), 4) if len(s) else None
                r[f"{name}_n_with_gt_or_pred"] = int(len(s))
        res[tag] = r
    (OUT / "seg_summary.json").write_text(json.dumps(res, indent=2))
    log("SEG_SUMMARY", json.dumps(res))


def main():
    run([sys.executable, "-m", "pip", "install", "-q", "nnunetv2==2.5.1", "nibabel==5.2.1", "pandas"])
    subprocess.run(["nvidia-smi"], check=False)
    subprocess.run(["df", "-h"], check=False)
    import pandas as pd
    import torch

    n_gpu = torch.cuda.device_count()
    n_cpu = os.cpu_count() or 8
    log(f"MODE={MODE} GPUs={n_gpu} CPUs={n_cpu} EPOCHS={EPOCHS} SMOKE={SMOKE}")
    work = pick_work_dir()
    OUT.mkdir(parents=True, exist_ok=True)
    logs = OUT / "logs"
    scans = pd.read_csv(SPLIT / "scans.csv")
    patient_of = dict(zip(scans.cv_id, scans.patient_id))
    atlas = get_atlasnet(work)
    log("AtlasNet model:", atlas, sorted(p.name for p in atlas.iterdir()))

    if MODE == "train_long":
        return train_long(work, atlas, scans, patient_of, n_cpu, logs)

    if MODE == "infer":
        reps = scans[(scans.is_rep == 1) & (scans.test_eval == 0)].copy()
        reps["multi"] = (reps.n_visits >= 2).astype(int)
        reps = reps.sort_values(["multi", "cv_id"], ascending=[False, True])
        cases = reps.cv_id.tolist()
        if SMOKE:
            cases = cases[: 2 * n_gpu]
        procs = []
        # each preprocessing worker holds a full CT plus its 1 mm resampled copy (~4-5 GB);
        # 11 per GPU ran out of memory on ml.g5.12xlarge (192 GB)
        n_prep = int(os.environ.get("N_PREP", "4"))
        for g in range(n_gpu):
            f = work / f"cases_T1_gpu{g}.txt"
            f.write_text("\n".join(cases[g::n_gpu]))
            procs.append(start(infer_cmd(atlas, "all", f, OUT / "pred" / "T1", "T1", g, n_prep),
                               nn_env(work, work / "res"), f"T1_gpu{g}", logs))
        rc = [p.wait() for p in procs]
        summarize(["T1"])
        log("INFER_JOB_DONE", rc)
        return 0 if all(r == 0 for r in rc) else 1

    # ---------------- train_eval ----------------
    assert n_gpu >= 4, f"train_eval needs 4 GPUs, found {n_gpu}"
    seg_cases = scans[scans.seg_train == 1].cv_id.tolist()
    test_cases = scans[scans.test_eval == 1].cv_id.tolist()
    if SMOKE:
        seg_cases, test_cases = seg_cases[:12], test_cases[:4]
    assert not set(seg_cases) & set(scans[scans.split == "test"].cv_id), "test scans in training set"
    tf = work / "cases_test_eval.txt"
    tf.write_text("\n".join(test_cases))

    # GPU3: T1 zero-shot inference starts right away
    p_t1 = start(infer_cmd(atlas, "all", tf, OUT / "pred" / "T1", "T1", 3, 6), nn_env(work, work / "res"), "T1_gpu3", logs)

    build_raw(work, DS["601"], seg_cases, {"background": 0, "liver_lesion": 1}, with_pancreas=False)
    build_raw(work, DS["602"], seg_cases, {"background": 0, "liver_lesion": 1, "pancreatic_lesion": 2}, with_pancreas=True)
    n_val = 4 if SMOKE else 30
    data_id = {k: setup_preprocessed(work, atlas, DS[k], seg_cases, patient_of, n_val) for k in DS}

    # Images are preprocessed once (dataset 602). Dataset 601 reuses 602's image arrays through symlinks;
    # only its label arrays differ (pancreatic lesion label 2 -> background). Saves ~400 GB and ~1 h CPU.
    p = start(["nnUNetv2_preprocess", "-d", "602", "-plans_name", PLANS, "-c", "3d_fullres", "-np", max(4, n_cpu - 8)],
              nn_env(work, work / "res"), "preprocess_602", logs)
    if p.wait() != 0:
        raise SystemExit("preprocessing failed")
    from nnunetv2.training.dataloading.utils import unpack_dataset
    src = work / "preprocessed" / DS["602"] / data_id["602"]
    unpack_dataset(str(src), True, False, n_cpu - 4)
    derive_601(work, src, work / "preprocessed" / DS["601"] / data_id["601"])
    log("preprocessing and unpacking done")

    trainer = "nnUNetTrainer_1epoch" if SMOKE else f"nnUNetTrainer_{EPOCHS}epochs"
    ckpt = atlas / "fold_all" / "checkpoint_final.pth"
    runs = {"T2": ("601", 0, None), "T3": ("601", 1, ckpt), "T4": ("602", 2, ckpt)}
    n_da = max(4, (n_cpu - 10) // 3)
    procs = {}
    for tag, (k, gpu, pre_w) in runs.items():
        res_root = OUT / f"nnUNet_results_{tag}"
        fold_dir = res_root / DS[k] / f"{trainer}__{PLANS}__3d_fullres" / "fold_0"
        if (fold_dir / "checkpoint_final.pth").exists():
            log(f"[{tag}] already trained")
            continue
        cmd = ["nnUNetv2_train", k, "3d_fullres", "0", "-p", PLANS, "-tr", trainer]
        if (fold_dir / "checkpoint_latest.pth").exists():
            cmd.append("--c")
        elif pre_w is not None:
            cmd += ["-pretrained_weights", pre_w]
        procs[tag] = start(cmd, nn_env(work, res_root, gpu=gpu, n_da=n_da), f"train_{tag}", logs)
    train_rc = {tag: p.wait() for tag, p in procs.items()}
    log("training return codes:", train_rc)

    infer = []
    for tag, (k, gpu, _) in runs.items():
        model_dir = OUT / f"nnUNet_results_{tag}" / DS[k] / f"{trainer}__{PLANS}__3d_fullres"
        if not (model_dir / "fold_0" / "checkpoint_final.pth").exists():
            log(f"[{tag}] no final checkpoint, skipping inference")
            continue
        infer.append(start(infer_cmd(model_dir, "0", tf, OUT / "pred" / tag, tag, gpu, 8),
                           nn_env(work, work / "res"), f"infer_{tag}", logs))
    for p in infer + [p_t1]:
        p.wait()
    summarize(["T1", "T2", "T3", "T4"])
    meta = {"seg_train_cases": len(seg_cases), "test_eval_cases": len(test_cases), "epochs": EPOCHS,
            "trainer": trainer, "plans": PLANS, "msd_used": False, "train_rc": train_rc,
            "note": "MSD pancreas not used: its liver lesions are unlabelled"}
    (OUT / "run_info.json").write_text(json.dumps(meta, indent=2))
    log("TRAIN_EVAL_DONE", json.dumps(meta))
    return 0


if __name__ == "__main__":
    sys.exit(main())
