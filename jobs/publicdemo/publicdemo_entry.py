#!/usr/bin/env python3
"""Run the trained T4L model on public CT that may be redistributed: TCIA HCC-TACE-Seg (CC BY 4.0).

Per patient: the pre-TACE study (has expert liver/tumour segmentation) and the post-TACE study (no labels).
Patients are the first N ids, fixed before looking at any result.

Channels: model = nnU-Net trainer folder of T4L (plans.json, dataset.json, fold_0/checkpoint_final.pth)
Env: PATIENTS (comma separated)
Output (/opt/ml/checkpoints):
  cases/<id>_<pre|post>/{ct, organs, t4l, t4lpp[, expert]}.nii.gz   original grid
  bundle/                                                          2.5 mm viewer bundle (data.json + NIfTI)
  metrics.json
"""
import io
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nnunetv2==2.5.1", "nibabel==5.2.1", "pydicom==2.4.4"], check=True)

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pydicom  # noqa: E402
import SimpleITK as sitk  # noqa: E402
from scipy import ndimage  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = Path("/opt/ml/checkpoints")
MODEL = Path(os.environ.get("SM_CHANNEL_MODEL", "/opt/ml/input/data/model"))
WORK = Path("/opt/ml/work")
PATIENTS = os.environ.get("PATIENTS", ",".join(f"HCC_{i:03d}" for i in range(1, 11))).split(",")
NBIA = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
COLLECTION = "HCC-TACE-Seg"
ATLAS_URL = "https://huggingface.co/AbdomenAtlas/AtlasNet/resolve/main/AbdomenAtlasNetTumors.zip"
ATLAS_SUB = "nnUnet_resencM_trained_lesion_3_organs"
LIVER, PANCREAS, T1_LIVER_LESION = range(14, 32), range(6, 14), range(23, 32)  # AtlasNet output values

TRAINERS = '''
import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
class nnUNetTrainer_500ep_lr1e3(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.num_epochs = 500
        self.initial_lr = 1e-3
'''


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=600) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            log("download failed", attempt, url[:120], e)
            time.sleep(15)
    raise RuntimeError("download failed: " + url)


def get_series(uid):
    d = WORK / "dicom" / uid
    if not d.exists():
        zipfile.ZipFile(io.BytesIO(fetch(f"{NBIA}getImage?SeriesInstanceUID={uid}"))).extractall(d)
    return sorted(d.glob("*.dcm"))


def stacks(files):
    """Split one series into single volumes (multi-phase series repeat slice positions)."""
    rows = []
    for f in files:
        h = pydicom.dcmread(f, stop_before_pixels=True)
        o = np.array(h.ImageOrientationPatient, float)
        n = np.cross(o[:3], o[3:])
        pos = float(np.dot(np.array(h.ImagePositionPatient, float), n))
        rows.append((int(getattr(h, "AcquisitionNumber", 0) or 0), int(getattr(h, "InstanceNumber", 0) or 0), round(pos, 1), f, str(h.SOPInstanceUID)))
    groups = defaultdict(list)
    seen = defaultdict(int)
    for acq, inst, pos, f, sop in sorted(rows, key=lambda r: (r[0], r[1])):
        k = seen[(acq, pos)]  # k-th time this position appears inside the acquisition
        seen[(acq, pos)] += 1
        groups[(acq, k)].append((pos, f, sop))
    return [sorted(v, key=lambda r: r[0]) for _, v in sorted(groups.items()) if len(v) >= 20]


def read_ct(stack):
    r = sitk.ImageSeriesReader()
    r.SetFileNames([str(f) for _, f, _ in stack])
    return sitk.Cast(sitk.Clamp(r.Execute(), sitk.sitkFloat32, -1024, 3000), sitk.sitkInt16)


def seg_masks(ds, ct):
    """DICOM SEG -> {segment label: uint8 array on the CT grid}."""
    names = {int(s.SegmentNumber): str(getattr(s, "SegmentDescription", "") or s.SegmentLabel) for s in ds.SegmentSequence}
    shared = ds.SharedFunctionalGroupsSequence[0]
    px = ds.pixel_array
    if px.ndim == 2:
        px = px[None]
    frames = defaultdict(dict)
    orient = spacing = None
    for i, fg in enumerate(ds.PerFrameFunctionalGroupsSequence):
        num = int(fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        o = (fg if "PlaneOrientationSequence" in fg else shared).PlaneOrientationSequence[0].ImageOrientationPatient
        m = (fg if "PixelMeasuresSequence" in fg else shared).PixelMeasuresSequence[0]
        orient, spacing = np.array(o, float), [float(v) for v in m.PixelSpacing]
        frames[num][tuple(float(v) for v in fg.PlanePositionSequence[0].ImagePositionPatient)] = px[i]
    row, col = orient[:3], orient[3:]
    normal = np.cross(row, col)
    out = {}
    for num, planes in frames.items():
        items = sorted(planes.items(), key=lambda kv: np.dot(kv[0], normal))
        z = np.array([np.dot(p, normal) for p, _ in items])
        dz = float(np.median(np.diff(z))) if len(z) > 1 else float(ct.GetSpacing()[2])
        idx = np.rint((z - z[0]) / dz).astype(int)
        vol = np.zeros((idx[-1] + 1, *items[0][1].shape), np.uint8)
        for k, (_, plane) in zip(idx, items):
            vol[k] |= (plane > 0).astype(np.uint8)
        img = sitk.GetImageFromArray(vol)
        img.SetOrigin(items[0][0])
        img.SetSpacing((spacing[1], spacing[0], abs(dz)))
        img.SetDirection(np.column_stack([row, col, normal]).ravel().tolist())
        res = sitk.Resample(img, ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        out[names[num]] = sitk.GetArrayFromImage(res)
    return out


def prepare(pid, series):
    """Write cases/<pid>_pre and _post CT (and expert masks). Returns the info record."""
    seg = [s for s in series if s["Modality"] == "SEG"][0]
    ds = pydicom.dcmread(get_series(seg["SeriesInstanceUID"])[0])
    ref = ds.ReferencedSeriesSequence[0]
    ref_uid = str(ref.SeriesInstanceUID)
    ref_sops = {str(x.ReferencedSOPInstanceUID) for x in getattr(ref, "ReferencedInstanceSequence", [])}
    pre_meta = [s for s in series if s["SeriesInstanceUID"] == ref_uid][0]
    pre_stacks = stacks(get_series(ref_uid))
    k = max(range(len(pre_stacks)), key=lambda i: len(ref_sops & {r[2] for r in pre_stacks[i]}))
    ct = read_ct(pre_stacks[k])
    info = {"patient": pid, "pre": {"date": pre_meta["StudyDate"][:10], "series": pre_meta.get("SeriesDescription"), "stack": k,
                                    "n_stacks": len(pre_stacks), "referenced_slices": len(ref_sops & {r[2] for r in pre_stacks[k]})}}
    d = WORK / "ct" / f"{pid}_pre"
    d.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(ct, str(d / "ct.nii.gz"))
    masks = seg_masks(ds, ct)
    info["pre"]["segments"] = sorted(masks)
    tumor = np.zeros(ct.GetSize()[::-1], np.uint8)
    liver = np.zeros_like(tumor)
    for name, m in masks.items():
        low = name.lower()
        if any(w in low for w in ("mass", "tumor", "tumour", "necrosis")):
            tumor |= m
        elif "liver" in low:
            liver |= m
    for arr, fname in ((tumor, "liver_lesion.nii.gz"), (liver, "expert_liver.nii.gz")):
        img = sitk.GetImageFromArray(arr)
        img.CopyInformation(ct)
        sitk.WriteImage(img, str(d / fname))

    post = [s for s in series if s["Modality"] == "CT" and s["StudyInstanceUID"] != pre_meta["StudyInstanceUID"]]
    norm = lambda s: (s.get("SeriesDescription") or "").lower().replace("recon 2:", "").strip()
    same = [s for s in post if norm(s) == norm(pre_meta)]
    cand = same or [s for s in post if "pre" not in norm(s)] or post
    pm = max(cand, key=lambda s: int(s.get("ImageCount") or 0))
    post_stacks = stacks(get_series(pm["SeriesInstanceUID"]))
    j = k if len(post_stacks) == len(pre_stacks) else len(post_stacks) - 1
    d = WORK / "ct" / f"{pid}_post"
    d.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(read_ct(post_stacks[j]), str(d / "ct.nii.gz"))
    info["post"] = {"date": pm["StudyDate"][:10], "series": pm.get("SeriesDescription"), "stack": j, "n_stacks": len(post_stacks)}
    info["interval_days"] = int((np.datetime64(info["post"]["date"]) - np.datetime64(info["pre"]["date"])).astype(int))
    return info


def infer(model_dir, fold, tag, cases):
    (WORK / "cases.txt").write_text("\n".join(cases))
    subprocess.run([sys.executable, str(HERE / "infer_worker.py"), "--model-dir", str(model_dir), "--fold", fold,
                    "--cases", str(WORK / "cases.txt"), "--ct-root", str(WORK / "ct"), "--out-dir", str(WORK / "pred" / tag),
                    "--tag", tag, "--gpu", "0", "--n-prep", "3"], check=True)


def postprocess(pred, organs, vml):
    """Same rule as the study: keep components >= 0.5 mL lying at least half inside the dilated organ mask."""
    out = np.zeros_like(pred)
    for value, organ in ((1, LIVER), (2, PANCREAS)):
        p = pred == value
        om = ndimage.binary_dilation(np.isin(organs, list(organ)), iterations=3)
        lab, n = ndimage.label(p, structure=np.ones((3, 3, 3), bool))
        if not n:
            continue
        idx = np.arange(1, n + 1)
        keep = idx[(ndimage.sum_labels(np.ones_like(lab), lab, idx) * vml >= 0.5) & (ndimage.mean(om, lab, idx) >= 0.5)]
        out[np.isin(lab, keep)] = value
    return out


def dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return round(float(2 * np.logical_and(a, b).sum() / s), 4) if s else None


def lesions(mask, zooms):
    """Volume (mL) and longest in-plane diameter (mm) of each connected component of an (x, y, z) mask."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3, 3), bool))
    out = []
    for i in range(1, n + 1):
        c = lab == i
        ld = 0.0
        for z in np.flatnonzero(c.any(axis=(0, 1))):
            p = np.argwhere(c[:, :, z]) * np.array(zooms[:2])
            if len(p) > 3000:
                p = p[:: len(p) // 3000 + 1]
            ld = max(ld, float(np.sqrt(((p[:, None] - p[None]) ** 2).sum(-1)).max()))
        out.append({"volume_ml": round(float(c.sum() * np.prod(zooms[:3]) / 1000), 2), "ld_mm": round(ld, 1)})
    out.sort(key=lambda x: -x["volume_ml"])
    return [{"id": i + 1, "organ": "liver", "segment": "", **x} for i, x in enumerate(out)]


def to_bundle(path_in, path_out, order, spacing=2.5):
    img = nib.as_closest_canonical(nib.load(str(path_in)))
    zooms = img.header.get_zooms()[:3]
    data = np.asanyarray(img.dataobj)
    new = ndimage.zoom(data, [z / spacing for z in zooms], order=order)
    aff = img.affine.copy()
    aff[:3, :3] = img.affine[:3, :3] / np.array(zooms) * spacing
    out = nib.Nifti1Image(new.astype(np.int16 if order else np.uint8), aff)
    out.header.set_xyzt_units("mm")
    nib.save(out, str(path_out))


def main():
    for d in (WORK, OUT / "cases", OUT / "bundle"):
        d.mkdir(parents=True, exist_ok=True)
    import nnunetv2

    (Path(nnunetv2.__path__[0]) / "training" / "nnUNetTrainer" / "variants" / "p3_custom_trainers.py").write_text(TRAINERS)

    all_series = json.loads(fetch(f"{NBIA}getSeries?Collection={COLLECTION}"))
    licenses = sorted({s.get("LicenseName") for s in all_series})
    log("licenses", licenses)
    records, failed = [], {}
    for pid in PATIENTS:
        try:
            records.append(prepare(pid, [s for s in all_series if s["PatientID"] == pid]))
            log("prepared", json.dumps(records[-1]))
        except Exception as e:  # noqa: BLE001
            failed[pid] = str(e)[:300]
            log("FAILED prepare", pid)
            traceback.print_exc()
    cases = [f"{r['patient']}_{v}" for r in records for v in ("pre", "post")]

    atlas_root = WORK / "atlas"
    atlas_root.mkdir(exist_ok=True)
    zipfile.ZipFile(io.BytesIO(fetch(ATLAS_URL))).extractall(atlas_root)
    infer(atlas_root / ATLAS_SUB, "all", "T1", cases)
    infer(MODEL, "0", "T4L", cases)

    for r in records:
        pid = r["patient"]
        for v in ("pre", "post"):
            c = f"{pid}_{v}"
            dst = OUT / "cases" / c
            dst.mkdir(exist_ok=True)
            ct_img = nib.load(str(WORK / "ct" / c / "ct.nii.gz"))
            zooms = ct_img.header.get_zooms()[:3]
            vml = float(np.prod(zooms)) / 1000
            t4l = np.asanyarray(nib.load(str(WORK / "pred" / "T4L" / f"{c}.nii.gz")).dataobj).astype(np.uint8)
            t1 = np.asanyarray(nib.load(str(WORK / "pred" / "T1" / f"{c}.nii.gz")).dataobj)
            pp = postprocess(t4l, t1, vml)
            organ = np.where(np.isin(t1, list(LIVER)), 1, np.where(np.isin(t1, list(PANCREAS)), 2, 0)).astype(np.uint8)
            shutil.copy(WORK / "ct" / c / "ct.nii.gz", dst / "ct.nii.gz")
            for name, arr in (("t4l", t4l), ("t4lpp", pp), ("organs", organ)):
                nib.save(nib.Nifti1Image(arr.astype(np.uint8), ct_img.affine), str(dst / f"{name}.nii.gz"))
            m = {"t4l_ml": round(float((t4l == 1).sum() * vml), 2), "t4lpp_ml": round(float((pp == 1).sum() * vml), 2),
                 "liver_ml": round(float((organ == 1).sum() * vml), 1), "lesions_t4lpp": lesions(pp == 1, zooms)}
            if v == "pre":
                ex = np.asanyarray(nib.load(str(WORK / "ct" / c / "liver_lesion.nii.gz")).dataobj) > 0
                shutil.copy(WORK / "ct" / c / "liver_lesion.nii.gz", dst / "expert.nii.gz")
                shutil.copy(WORK / "ct" / c / "expert_liver.nii.gz", dst / "expert_liver.nii.gz")
                m.update(expert_ml=round(float(ex.sum() * vml), 2), dice_t4l=dice(t4l == 1, ex), dice_t4lpp=dice(pp == 1, ex),
                         dice_t1_pretrained=dice(np.isin(t1, list(T1_LIVER_LESION)), ex), lesions_expert=lesions(ex, zooms))
            r[v]["metrics"] = m
            log(c, json.dumps({k: val for k, val in m.items() if not k.startswith("lesions")}))

    # viewer bundle (same layout as the team viewer's web/data)
    manifest = {"public": "TCIA HCC-TACE-Seg, CC BY 4.0", "patients": []}
    for r in records:
        pid = r["patient"]
        visits = []
        for n, v in enumerate(("pre", "post"), 1):
            src = OUT / "cases" / f"{pid}_{v}"
            files = {}
            for key, name, order in (("ct", "ct", 1), ("organ", "organs", 0), ("t4l", "t4lpp", 0), ("expert", "expert", 0)):
                if (src / f"{name}.nii.gz").exists():
                    files[key] = f"{pid}_V{n}_{key}.nii.gz"
                    to_bundle(src / f"{name}.nii.gz", OUT / "bundle" / files[key], order)
            visits.append({"v": n, "day": 0 if n == 1 else r["interval_days"], "phase": "", "files": files,
                           "lesions": r[v]["metrics"].get("lesions_expert", [])})
        manifest["patients"].append({"id": pid, "cohort": "C22", "visits": visits, "pairs": [
            {"from": 1, "to": 2, "interval_days": r["interval_days"], "recist": None,
             "vol_t": r["pre"]["metrics"]["t4lpp_ml"], "vol_t1": r["post"]["metrics"]["t4lpp_ml"]}]})
    (OUT / "bundle" / "data.json").write_text(json.dumps(manifest, indent=1))
    pre = [r["pre"]["metrics"] for r in records]
    summary = {k: {"mean": round(float(np.mean([m[k] or 0 for m in pre])), 4), "median": round(float(np.median([m[k] or 0 for m in pre])), 4)}
               for k in ("dice_t1_pretrained", "dice_t4l", "dice_t4lpp")} if pre else {}
    (OUT / "metrics.json").write_text(json.dumps({"collection": COLLECTION, "licenses": licenses, "n": len(records), "failed": failed,
                                                  "summary_pre": summary, "records": records}, indent=1))
    log("SUMMARY", json.dumps(summary), "failed", json.dumps(failed))
    log("PUBLICDEMO_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
