#!/usr/bin/env python3
"""GPU inference worker for an nnU-Net v2 model folder, one GPU per process.

Differences from nnUNetv2_predict, chosen for speed and memory on large CTs:
  - no test-time mirroring
  - logits are turned into a label map on the GPU (argmax, or region thresholds for region models)
  - the label map is resampled back with nearest neighbour, instead of resampling every class
    probability map (that step ran out of memory for the team's earlier jobs)
  - CPU preprocessing runs in a process pool ahead of the GPU

When ground truth exists (CancerVerse liver_lesion / pancreatic_lesion), per-case Dice and volumes are
appended to <out_dir>/../metrics_<tag>_gpu<gpu>.jsonl.

Usage:
  python infer_worker.py --model-dir DIR --fold all --checkpoint checkpoint_final.pth \
      --cases cases.txt --ct-root /opt/ml/input/data/ct --out-dir OUT --tag T1 --gpu 0 --n-prep 6
"""
import argparse
import json
import multiprocessing
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

_CTX = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _init(model_dir):
    import torch
    from batchgenerators.utilities.file_and_folder_operations import load_json
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    torch.set_num_threads(1)
    plans = load_json(str(Path(model_dir) / "plans.json"))
    dj = load_json(str(Path(model_dir) / "dataset.json"))
    pm = PlansManager(plans)
    cm = pm.get_configuration("3d_fullres")
    _CTX.update(pm=pm, cm=cm, dj=dj, pp=cm.preprocessor_class(verbose=False))


def _prep(ct_path):
    c = _CTX
    data, _, props = c["pp"].run_case([ct_path], None, c["pm"], c["cm"], c["dj"])
    return data.astype(np.float32, copy=False), props


def label_sets(dataset_json):
    """Map output label values to structures, for region-based and plain label models."""
    out = {}
    for name in ("liver_lesion", "pancreatic_lesion", "kidney_lesion", "liver", "pancreas"):
        v = dataset_json["labels"].get(name)
        if v is None:
            continue
        out[name] = set(v) if isinstance(v, (list, tuple)) else {int(v)}
    return out


def _dice(a, b):
    sa, sb = int(a.sum()), int(b.sum())
    if sa + sb == 0:
        return float("nan")
    return 2.0 * int(np.logical_and(a, b).sum()) / (sa + sb)


def write_and_eval(rw, full, props, out_path, cv_id, ct_root, sets, metrics_file, tag):
    import nibabel as nib

    tmp = str(out_path) + ".tmp.nii.gz"
    rw.write_seg(full, tmp, props)
    os.replace(tmp, out_path)
    row = {"cv_id": cv_id, "model": tag}
    try:
        pred_img = nib.load(str(out_path))
        pred = np.asanyarray(pred_img.dataobj)
        vox_ml = float(np.prod(pred_img.header.get_zooms()[:3])) / 1000.0
        for name, gt_file in (("liver_lesion", "liver_lesion.nii.gz"), ("pancreatic_lesion", "pancreatic_lesion.nii.gz")):
            if name not in sets:
                continue
            p = np.isin(pred, list(sets[name]))
            row[f"{name}_pred_ml"] = round(p.sum() * vox_ml, 3)
            gt_path = Path(ct_root) / cv_id / gt_file
            if gt_path.exists():
                g = np.asanyarray(nib.load(str(gt_path)).dataobj) > 0
                if g.shape == p.shape:
                    row[f"{name}_gt_ml"] = round(g.sum() * vox_ml, 3)
                    row[f"{name}_dice"] = _dice(p, g)
                else:
                    row[f"{name}_note"] = f"shape {g.shape} vs {p.shape}"
    except Exception as e:  # noqa: BLE001
        row["error"] = str(e)[:200]
    # JSON lines: columns differ between cases (pancreatic GT exists only for C25)
    with open(metrics_file, "a") as f:
        f.write(json.dumps(row) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--fold", default="all")
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    ap.add_argument("--cases", required=True, help="text file, one CV id per line")
    ap.add_argument("--ct-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--n-prep", type=int, default=6)
    a = ap.parse_args()

    import torch
    from acvl_utils.cropping_and_padding.bounding_boxes import bounding_box_to_slice
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    fold = a.fold if a.fold == "all" else int(a.fold)
    dev = torch.device("cuda", a.gpu)
    torch.cuda.set_device(dev)
    pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                           perform_everything_on_device=True, device=dev, verbose=False,
                           verbose_preprocessing=False, allow_tqdm=False)
    pred.initialize_from_trained_model_folder(a.model_dir, use_folds=(fold,), checkpoint_name=a.checkpoint)
    pred.network.load_state_dict(pred.list_of_parameters[0])
    pred.network.to(dev).eval()
    lm = pred.label_manager
    rw = pred.plans_manager.image_reader_writer_class()
    sets = label_sets(pred.dataset_json)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = out_dir.parent / f"metrics_{a.tag}_gpu{a.gpu}.jsonl"

    cases = [c.strip() for c in Path(a.cases).read_text().split() if c.strip()]
    todo = [c for c in cases if not (out_dir / f"{c}.nii.gz").exists()]
    log(f"[{a.tag} gpu{a.gpu}] cases {len(cases)}, todo {len(todo)}, regions={lm.has_regions}")

    t0 = time.time()
    done = 0
    # spawn: the parent already holds a CUDA context, children only do CPU preprocessing
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(a.n_prep, mp_context=ctx, initializer=_init, initargs=(a.model_dir,)) as pool, \
            ThreadPoolExecutor(2) as writer:
        it = iter(todo)
        pending = []

        def submit_next():
            c = next(it, None)
            if c is not None:
                pending.append((c, pool.submit(_prep, str(Path(a.ct_root) / c / "ct.nii.gz"))))

        for _ in range(a.n_prep + 1):
            submit_next()
        writes = []
        while pending:
            cv, fut = pending.pop(0)
            submit_next()
            try:
                data, props = fut.result()
                with torch.inference_mode():
                    logits = pred.predict_sliding_window_return_logits(torch.from_numpy(data))
                    logits = logits.to(dev)
                    if lm.has_regions:
                        seg = torch.zeros(logits.shape[1:], dtype=torch.uint8, device=dev)
                        for i, cls in enumerate(lm.regions_class_order):
                            seg[logits[i] > 0] = cls
                    else:
                        seg = logits.argmax(0).to(torch.uint8)
                    del logits
                    target = [int(s) for s in props["shape_after_cropping_and_before_resampling"]]
                    seg_rs = torch.nn.functional.interpolate(seg[None, None].float(), size=target, mode="nearest")
                    seg_rs = seg_rs[0, 0].to(torch.uint8).cpu().numpy()
                    del seg
                full = np.zeros(props["shape_before_cropping"], dtype=np.uint8)
                full[bounding_box_to_slice(props["bbox_used_for_cropping"])] = seg_rs
                full = full.transpose(pred.plans_manager.transpose_backward)
                writes.append(writer.submit(write_and_eval, rw, full, props, out_dir / f"{cv}.nii.gz", cv,
                                            a.ct_root, sets, metrics_file, a.tag))
                done += 1
                if done % 10 == 0:
                    rate = (time.time() - t0) / done
                    log(f"[{a.tag} gpu{a.gpu}] {done}/{len(todo)} ({rate:.1f} s/case)")
            except Exception:  # noqa: BLE001
                log(f"[{a.tag} gpu{a.gpu}] FAILED {cv}")
                traceback.print_exc()
                torch.cuda.empty_cache()
        for w in writes:
            try:
                w.result()
            except Exception:  # noqa: BLE001
                traceback.print_exc()
    log(f"[{a.tag} gpu{a.gpu}] INFER_DONE {done} cases in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
