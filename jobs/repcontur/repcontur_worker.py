"""RepConTUR worker (runs inside the RepConTUR uv environment, cwd = repo root, one GPU)."""
import argparse
import json
import time
import traceback
from pathlib import Path

import nibabel as nib
import numpy as np

from monai.data import MetaTensor
from projects.repcontur.gradio.app import build_runtime, load_case, strip_response
from projects.repcontur.gradio.task_prompts import Task, build_task_prompt

TARGETS = {"liver": ("liver tumor", "liver_lesion.nii.gz"), "pancreas": ("pancreatic tumor", "pancreatic_lesion.nii.gz")}
MAX_REPORT_CHARS = 4000


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else float("nan")


def gt_on_grid(runtime, ct_path, gt_path):
    img = nib.load(str(ct_path), mmap=False)
    raw = np.asarray(img.dataobj).astype(np.float32)
    gt = (np.asarray(nib.load(str(gt_path)).dataobj) > 0).astype(np.uint8)
    t = runtime.grounding_preprocessor.eval_transform({"image": MetaTensor(raw, affine=img.affine),
                                                         "label": MetaTensor(gt, affine=img.affine)})
    lab = t["label"].as_tensor().numpy()
    return lab[0] > 0 if lab.ndim == 4 else lab > 0


def save_original_grid(masks, grid_affine, ct_path, out_path):
    """Combine RES masks (1 = liver tumor, 2 = pancreatic tumor) on RepConTUR's 1 mm RAS grid and resample
    them with nearest neighbour onto the original CT grid (same shape/affine as ct.nii.gz)."""
    from nibabel.processing import resample_from_to

    ct = nib.load(str(ct_path))
    combo = None
    for label, m in masks.items():
        if m is None:
            continue
        combo = np.zeros(m.shape, np.uint8) if combo is None else combo
        combo[m] = label
    if combo is None:
        return None
    # prediction_mask is (D', H', W') but grounding_affine maps (W', H', D') indices (VoxTell eval transform ends
    # with Transposed CWHD -> CDHW, which leaves the affine unchanged); RepConTUR's own save_mask_nifti transposes too.
    combo = np.ascontiguousarray(combo.transpose(2, 1, 0))
    img = nib.Nifti1Image(combo, np.asarray(grid_affine, dtype=np.float64))
    out = resample_from_to(img, (ct.shape[:3], ct.affine), order=0)
    arr = np.asarray(out.dataobj).astype(np.uint8)
    o = nib.Nifti1Image(arr, ct.affine)
    o.set_data_dtype(np.uint8)
    tmp = str(out_path) + ".tmp.nii.gz"
    nib.save(o, tmp)
    Path(tmp).replace(out_path)
    return arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", required=True)
    ap.add_argument("--ct-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--modes", default="RES,GSEG")
    ap.add_argument("--save-dir", default="")
    a = ap.parse_args()
    modes = [m for m in a.modes.split(",") if m]
    save_dir = Path(a.save_dir) if a.save_dir else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
    shard = json.loads(Path(a.shard).read_text())
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {(r["cv_id"], r["mode"], r["target"]) for r in map(json.loads, out.read_text().splitlines()) if r}
    runtime = build_runtime("Oncosoft-Research/RepConTUR")
    t0 = time.time()
    for k, item in enumerate(shard):
        cv, cohort = item["cv_id"], item["cohort"]
        ct_path = Path(a.ct_root) / cv / "ct.nii.gz"
        organs = ["liver"] + (["pancreas"] if cohort == "C25" else [])
        if save_dir and (save_dir / f"{cv}.nii.gz").exists():
            continue
        try:
            case = load_case(runtime, str(ct_path))
        except Exception as e:  # noqa: BLE001
            with open(out, "a") as f:
                f.write(json.dumps({"cv_id": cv, "mode": "load", "target": "-", "error": str(e)[:200]}) + "\n")
            continue
        res_masks = {}
        for organ in organs:
            phrase, gt_file = TARGETS[organ]
            gt_path = Path(a.ct_root) / cv / gt_file
            gt = gt_on_grid(runtime, ct_path, gt_path) if gt_path.exists() else None
            all_modes = (("RES", Task.RES, ""), ("GSEG", Task.GSEG, item["report"][:MAX_REPORT_CHARS]))
            for mode, task, report in [x for x in all_modes if x[0] in modes]:
                if (cv, mode, phrase) in done and not save_dir:
                    continue
                row = {"cv_id": cv, "cohort": cohort, "mode": mode, "target": phrase}
                try:
                    prompt = runtime.image_token_string + "\n" + build_task_prompt(task, phrase, report)
                    ids = runtime.tokenizer.encode(f"<|user|>\n{prompt}<|end|>\n<|assistant|>\n", add_special_tokens=False)
                    o = runtime.model.predict_volume(pixel_values=case.pixel_values.cuda(), input_ids=ids,
                                                     g_pixel_values=case.grounding_volume)
                    row["text"] = strip_response(o["prediction"], runtime.model.template)[:60]
                    m = o.get("prediction_mask")
                    m = np.zeros(gt.shape, bool) if m is None and gt is not None else np.asarray(m) > 0
                    if mode == "RES":
                        res_masks[1 if organ == "liver" else 2] = m
                    row["pred_vox"] = int(m.sum())
                    if gt is not None:
                        row["gt_vox"] = int(gt.sum())
                        row["dice"] = dice(m, gt) if m.shape == gt.shape else float("nan")
                        if m.shape != gt.shape:
                            row["note"] = f"shape {m.shape} vs {gt.shape}"
                except Exception as e:  # noqa: BLE001
                    row["error"] = str(e)[:300]
                    traceback.print_exc()
                with open(out, "a") as f:
                    f.write(json.dumps(row) + "\n")
        if save_dir and res_masks:
            try:
                arr = save_original_grid(res_masks, case.grounding_affine, ct_path, save_dir / f"{cv}.nii.gz")
                # sanity check: Dice in the original grid against the expert liver mask
                gp = Path(a.ct_root) / cv / TARGETS["liver"][1]
                if arr is not None and gp.exists():
                    g = np.asarray(nib.load(str(gp)).dataobj) > 0
                    if g.shape == arr.shape:
                        d_orig = dice(arr == 1, g)
                        with open(out, "a") as f:
                            f.write(json.dumps({"cv_id": cv, "cohort": cohort, "mode": "RES_orig", "target": "liver tumor",
                                                "pred_vox": int((arr == 1).sum()), "gt_vox": int(g.sum()),
                                                "dice": d_orig}) + "\n")
                        print(f"RES_ORIG {cv} gt_vox={int(g.sum())} pred_vox={int((arr == 1).sum())} dice={d_orig:.3f}", flush=True)
                    else:
                        print(f"RES_ORIG {cv} shape mismatch {arr.shape} vs {g.shape}", flush=True)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                with open(out, "a") as f:
                    f.write(json.dumps({"cv_id": cv, "mode": "save", "target": "-", "error": str(e)[:200]}) + "\n")
        if (k + 1) % 5 == 0:
            print(f"{time.strftime('%H:%M:%S')} {k + 1}/{len(shard)} ({(time.time() - t0) / (k + 1):.1f} s/case)", flush=True)
    print("WORKER_DONE", flush=True)


if __name__ == "__main__":
    main()
