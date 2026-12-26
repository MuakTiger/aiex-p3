#!/usr/bin/env python3
"""Stage 3a-3b: registration, lesion matching, RECIST reading, and the visit-pair table (CPU job).


Per patient with >= 2 dated visits (representative scans), for each consecutive pair (t -> t+1):
  1. split lesion masks into components and measure them (native resolution)
  2. register t onto t+1 at 2 mm, cropped around the organ:
       liver    affine on smoothed organ masks, then SyN on CT with lesions excluded from the metric
       pancreas affine on smoothed organ masks (C25)
  3. map t lesion centroids into t+1 space, match with the Hungarian algorithm
  4. RECIST 1.1 approximation (pairwise and nadir-based), report-based response for validation
  5. features at visit t and labels at t+1 -> pairs.parquet
  6. future-mask arrays (2 mm, t+1 crop grid) -> futuremask/*.npz, with "no change" and
     volume-oracle Dice baselines

Env: MASK_SOURCE=expert|T1|T2|T3|T4 (lesion masks), PATIENTS=all|test, NUM_WORKERS, DEFORM=1|0
Channels: ct, split, meta, organs_a, organs_b (AtlasNet label maps), autoseg (optional, MASK_SOURCE!=expert)
Output: /opt/ml/checkpoints/<MASK_SOURCE>/ (synced to S3)
"""
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "antspyx==0.5.4", "scikit-image", "pyarrow", "pandas", "scipy"],
               check=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lesions as L  # noqa: E402
import reports as R  # noqa: E402

CH = lambda n, d: Path(os.environ.get(f"SM_CHANNEL_{n.upper()}", f"/opt/ml/input/data/{d}"))  # noqa: E731
CT, SPLIT, META = CH("ct", "ct"), CH("split", "split"), CH("meta", "meta")
ORGAN_DIRS = [p for p in (CH("organs_a", "organs_a"), CH("organs_b", "organs_b")) if p.exists()]
AUTOSEG = CH("autoseg", "autoseg")
MASK_SOURCE = os.environ.get("MASK_SOURCE", "expert")
PATIENTS = os.environ.get("PATIENTS", "all")
DEFORM = os.environ.get("DEFORM", "1") == "1"
OUT = Path("/opt/ml/checkpoints") / MASK_SOURCE
GRID = 2.0
NEW_MIN_MM = 10.0
TARGET_MIN_MM = 10.0
AUTO_SETS = {"T1": {"liver": set(range(23, 32)), "pancreas": set(range(10, 14))},
             "T2": {"liver": {1}}, "T3": {"liver": {1}}, "T4": {"liver": {1}, "pancreas": {2}},
             "T2L": {"liver": {1}}, "T3L": {"liver": {1}}, "R1": {"liver": {1}, "pancreas": {2}},
             "T4L": {"liver": {1}, "pancreas": {2}}}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- loading
def load_visit(ants, cv, cohort):
    """Load CT, organ map, lesion label arrays and per-lesion rows for one scan."""
    ct = ants.image_read(str(CT / cv / "ct.nii.gz"))
    ct_arr = ct.numpy().astype(np.float32)
    organ_img = None
    for d in ORGAN_DIRS:
        f = d / f"{cv}.nii.gz"
        if f.exists():
            organ_img = ants.image_read(str(f), pixeltype="unsigned char")
            break
    organ_arr = organ_img.numpy().astype(np.uint8) if organ_img is not None else None
    if organ_arr is not None and organ_arr.shape != ct_arr.shape:
        organ_img, organ_arr = None, None
    masks = {}
    if MASK_SOURCE == "expert":
        masks["liver"] = _read_mask(ants, CT / cv / "liver_lesion.nii.gz", ct_arr.shape)
        if cohort == "C25":
            masks["pancreas"] = _read_mask(ants, CT / cv / "pancreatic_lesion.nii.gz", ct_arr.shape)
    else:
        f = AUTOSEG / f"{cv}.nii.gz"
        if f.exists():
            a = ants.image_read(str(f), pixeltype="unsigned char").numpy()
            for organ, vals in AUTO_SETS[MASK_SOURCE].items():
                if organ == "pancreas" and cohort != "C25":
                    continue
                m = np.isin(a, list(vals))
                if os.environ.get("AUTO_PP", "0") == "1" and organ_arr is not None and m.shape == organ_arr.shape:
                    m = postprocess(m, organ_arr, organ, L.voxel_ml(ct))
                masks[organ] = m
    v = {"cv": cv, "ct": ct, "ct_arr": ct_arr, "organ_img": organ_img, "organ_arr": organ_arr, "lab": {}, "rows": {}}
    for organ, m in masks.items():
        if m is None:
            continue
        lab, ids = L.split_lesions(m, ct)
        v["lab"][organ] = lab
        v["rows"][organ] = L.measure(lab, ids, ct, ct_arr, organ_arr, organ)
    if organ_arr is not None:
        vml = L.voxel_ml(ct)
        v["liver_ml"] = float(np.isin(organ_arr, list(L.ORGAN_LABELS["liver"])).sum() * vml)
        v["pancreas_ml"] = float(np.isin(organ_arr, list(L.ORGAN_LABELS["pancreas"])).sum() * vml)
    return v


def postprocess(m, organ_arr, organ, vml):
    """Pre-specified false-positive rule (same as jobs/postproc): keep components >= 0.5 mL that lie
    >= 50% inside the organ mask dilated by 3 voxels."""
    from scipy import ndimage

    om = ndimage.binary_dilation(np.isin(organ_arr, list(L.ORGAN_LABELS[organ])), iterations=3)
    lab, n = ndimage.label(m, structure=np.ones((3, 3, 3), bool))
    if n == 0:
        return m
    idx = np.arange(1, n + 1)
    size = ndimage.sum_labels(np.ones_like(lab), lab, idx) * vml
    inside = ndimage.mean(om, lab, idx)
    return np.isin(lab, idx[(size >= 0.5) & (inside >= 0.5)])


def _read_mask(ants, path, shape):
    if not path.exists():
        return None
    a = ants.image_read(str(path), pixeltype="unsigned char").numpy() > 0
    return a if a.shape == shape else None


# ---------------------------------------------------------------- registration
def organ_mask_img(ants, v, organ):
    if v["organ_arr"] is None:
        return None
    m = np.isin(v["organ_arr"], list(L.ORGAN_LABELS[organ]))
    if organ in v["lab"]:
        m |= v["lab"][organ] > 0  # lesions are part of the organ
    if m.sum() < 1000:
        return None
    return ants.from_numpy(m.astype(np.float32), origin=v["ct"].origin, spacing=v["ct"].spacing, direction=v["ct"].direction)


def crop_grid(ants, v, organ):
    """2 mm CT cropped around the dilated organ mask, plus organ / lesion-label images on that grid."""
    from scipy import ndimage

    om = organ_mask_img(ants, v, organ)
    if om is None:
        return None
    ct2 = ants.resample_image(v["ct"], (GRID, GRID, GRID), False, 0)
    om2 = ants.resample_image_to_target(om, ct2, interp_type="nearestNeighbor")
    dil = ndimage.binary_dilation(om2.numpy() > 0.5, iterations=10).astype(np.float32)
    dil_img = ants.from_numpy(dil, origin=ct2.origin, spacing=ct2.spacing, direction=ct2.direction)
    ctc = ants.crop_image(ct2, dil_img, 1)
    clipped = np.clip(ctc.numpy(), -200, 300).astype(np.float32)
    ctc = ants.from_numpy(clipped, origin=ctc.origin, spacing=ctc.spacing, direction=ctc.direction)
    orc = ants.resample_image_to_target(om, ctc, interp_type="nearestNeighbor")
    labc = None
    if organ in v["lab"]:
        li = ants.from_numpy(v["lab"][organ].astype(np.float32), origin=v["ct"].origin, spacing=v["ct"].spacing,
                             direction=v["ct"].direction)
        labc = ants.resample_image_to_target(li, ctc, interp_type="nearestNeighbor")
    return {"ct": ctc, "organ": orc, "lab": labc}


def _dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else float("nan")


def register(ants, g0, g1, deform):
    """Moving g0 (visit t) onto fixed g1 (visit t+1). Returns transforms and QC."""
    from scipy import ndimage

    f_s = ants.smooth_image(g1["organ"], 2.0, sigma_in_physical_coordinates=True)
    m_s = ants.smooth_image(g0["organ"], 2.0, sigma_in_physical_coordinates=True)
    aff = ants.registration(fixed=f_s, moving=m_s, type_of_transform="Affine", aff_metric="meansquares")
    qc = {}
    w = ants.apply_transforms(g1["ct"], g0["organ"], aff["fwdtransforms"], interpolator="nearestNeighbor")
    qc["organ_dice_affine"] = _dice(w.numpy() > 0.5, g1["organ"].numpy() > 0.5)
    fwd, inv, inv_flags, method = aff["fwdtransforms"], aff["invtransforms"], [True], "affine"
    if deform:
        try:
            def metric_mask(g):
                o = g["organ"].numpy() > 0.5
                les = (g["lab"].numpy() > 0) if g["lab"] is not None else np.zeros_like(o)
                m = ndimage.binary_dilation(o, iterations=3) & ~ndimage.binary_dilation(les, iterations=2)
                return ants.from_numpy(m.astype(np.float32), origin=g["ct"].origin, spacing=g["ct"].spacing,
                                       direction=g["ct"].direction)
            syn = ants.registration(fixed=g1["ct"], moving=g0["ct"], type_of_transform="SyNOnly",
                                    initial_transform=aff["fwdtransforms"][0], mask=metric_mask(g1),
                                    moving_mask=metric_mask(g0), syn_metric="mattes", reg_iterations=(40, 20, 0))
            w2 = ants.apply_transforms(g1["ct"], g0["organ"], syn["fwdtransforms"], interpolator="nearestNeighbor")
            d2 = _dice(w2.numpy() > 0.5, g1["organ"].numpy() > 0.5)
            qc["organ_dice_syn"] = d2
            if not np.isnan(d2) and d2 >= qc["organ_dice_affine"] - 0.01:
                fwd, method = syn["fwdtransforms"], "syn"
                inv, inv_flags = syn["invtransforms"], [True, False]
        except Exception as e:  # noqa: BLE001
            qc["syn_error"] = str(e)[:200]
    qc["method"] = method
    qc["organ_dice_final"] = qc.get("organ_dice_syn") if method == "syn" else qc["organ_dice_affine"]
    return {"fwd": fwd, "inv": inv, "inv_flags": inv_flags}, qc


def map_points(ants, tr, rows):
    if not rows:
        return np.zeros((0, 3))
    n = len(rows)
    xs = [r["centroid_x"] for r in rows]
    ys = [r["centroid_y"] for r in rows]
    zs = [r["centroid_z"] for r in rows]
    if n == 1:
        # ANTsPy squeezes a single point to shape (3,) and fails ("Length of values (3) does not match
        # length of index (1)"); duplicate it and keep the first row
        xs, ys, zs = xs * 2, ys * 2, zs * 2
    pts = pd.DataFrame({"x": xs, "y": ys, "z": zs})
    out = ants.apply_transforms_to_points(3, pts, tr["inv"], whichtoinvert=tr["inv_flags"])
    return out[["x", "y", "z"]].to_numpy()[:n]


# ---------------------------------------------------------------- matching and RECIST
def match(rows0, pts0_mapped, rows1):
    from scipy.optimize import linear_sum_assignment

    n0, n1 = len(rows0), len(rows1)
    pairs, status0, status1 = [], ["vanished"] * n0, ["new"] * n1
    if n0 and n1:
        c1 = np.array([[r["centroid_x"], r["centroid_y"], r["centroid_z"]] for r in rows1])
        cost = np.full((n0, n1), 1e6)
        for i in range(n0):
            for j in range(n1):
                d = float(np.linalg.norm(pts0_mapped[i] - c1[j]))
                lim = 10.0 + 0.5 * max(rows0[i]["longest_axial_mm"], rows1[j]["longest_axial_mm"])
                if d <= lim:
                    cost[i, j] = d
        ri, ci = linear_sum_assignment(cost)
        for i, j in zip(ri, ci):
            if cost[i, j] < 1e6:
                pairs.append((i, j, float(cost[i, j])))
                status0[i], status1[j] = "matched", "matched"
    return pairs, status0, status1


def recist_pair(rows0, rows1, pairs, status1):
    ld0 = {i: r["longest_axial_mm"] for i, r in enumerate(rows0)}
    targets = sorted([i for i in ld0 if ld0[i] >= TARGET_MIN_MM], key=lambda i: -ld0[i])[:2]
    m = {i: j for i, j, _ in pairs}
    s0 = sum(ld0[i] for i in targets)
    s1 = sum(rows1[m[i]]["longest_axial_mm"] if i in m else 0.0 for i in targets)
    new = any(st == "new" and rows1[j]["longest_axial_mm"] >= NEW_MIN_MM for j, st in enumerate(status1))
    if not targets:
        resp = "PD" if new else "NE"
    elif new:
        resp = "PD"
    elif s1 == 0 and not any(st == "matched" for st in status1):
        resp = "CR"
    elif s1 - s0 >= max(0.2 * s0, 5.0):
        resp = "PD"
    elif s1 - s0 <= -0.3 * s0:
        resp = "PR"
    else:
        resp = "SD"
    return dict(n_targets=len(targets), sum_ld_t=s0, sum_ld_t1=s1, new_lesion=int(new), response=resp,
                target_idx=targets)


# ---------------------------------------------------------------- future-mask baselines
def scale_mask(mask, ratio, region):
    """Grow/shrink a binary mask to ratio x its volume via the signed distance (restricted to region)."""
    from scipy import ndimage

    v = int(mask.sum())
    target = int(round(v * ratio))
    if v == 0 or target <= 0:
        return np.zeros_like(mask)
    sd = ndimage.distance_transform_edt(~mask) - ndimage.distance_transform_edt(mask)
    vals = np.sort(sd[region | mask])
    target = min(target, len(vals))
    thr = vals[target - 1]
    return (sd <= thr) & (region | mask)


# ---------------------------------------------------------------- per patient
def process_patient(args):
    pid, visits, cohort, meta_rows = args
    import ants

    os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "2")
    res = {"lesions": [], "matches": [], "registration": [], "recist": [], "pairs": [], "scans": []}
    organs = ["liver"] + (["pancreas"] if cohort == "C25" else [])
    prev, prev_info = None, {}
    chain = {o: None for o in organs}  # nadir tracking: target lesion indices at the current visit
    sums_hist = {o: [] for o in organs}
    for k, vis in enumerate(visits):
        cv = vis["cv_id"]
        try:
            cur = load_visit(ants, cv, cohort)
        except Exception as e:  # noqa: BLE001
            res["scans"].append({"patient_id": pid, "cv_id": cv, "error": str(e)[:200]})
            prev = None
            continue
        rep = meta_rows.get(cv, {})
        scan = {"patient_id": pid, "cv_id": cv, "visit_idx": vis["visit_idx"], "exam_date": vis["exam_date"],
                "liver_ml": cur.get("liver_ml"), "pancreas_ml": cur.get("pancreas_ml"),
                "organ_mask": int(cur["organ_arr"] is not None)}
        for organ in organs:
            rows = cur["rows"].get(organ, [])
            scan[f"{organ}_n_lesions"] = len(rows)
            scan[f"{organ}_lesion_ml"] = float(sum(r["volume_ml"] for r in rows))
            if rows and "in_organ_frac" in rows[0]:
                vols = np.array([r["volume_ml"] for r in rows])
                scan[f"{organ}_lesion_in_organ"] = float(np.average([r["in_organ_frac"] for r in rows], weights=vols))
            for r in rows:
                res["lesions"].append({"patient_id": pid, "cv_id": cv, "visit_idx": vis["visit_idx"],
                                       "mask_source": MASK_SOURCE, **r})
        res["scans"].append(scan)
        if prev is not None:
            p, pv = prev, visits[k - 1]
            dt = (pd.Timestamp(vis["exam_date"]) - pd.Timestamp(pv["exam_date"])).days
            row = {"patient_id": pid, "cohort": cohort, "cv_t": p["cv"], "cv_t1": cv, "visit_t": pv["visit_idx"],
                   "interval_days": dt, "mask_source": MASK_SOURCE}
            rep0, rep1 = meta_rows.get(p["cv"], {}), rep
            row.update({f"t_{k2}": v2 for k2, v2 in R.keyword_features(rep0.get("report", "")).items()})
            row["tx_hist_t"] = R.treatment_flag(rep0.get("report", ""), cohort)
            row["tx_any_t1"] = R.treatment_flag(rep1.get("report", ""), cohort)
            row["surgery_t1"] = R.surgery_flag(rep1.get("report", ""))
            row["treatment_flag"] = int(row["tx_hist_t"] or row["tx_any_t1"])
            rr, rsrc = R.response_from_report(rep1.get("report", ""))
            row["report_response"], row["report_response_src"] = rr, rsrc
            row.update(age=rep0.get("age"), sex=rep0.get("sex"), phase_t=rep0.get("phase"), icd=rep0.get("icd10_code"),
                       liver_ml_t=p.get("liver_ml"), pancreas_ml_t=p.get("pancreas_ml"))
            for organ in organs:
                rows0, rows1 = p["rows"].get(organ, []), cur["rows"].get(organ, [])
                pre = organ[:3]
                v0 = float(sum(r["volume_ml"] for r in rows0))
                v1 = float(sum(r["volume_ml"] for r in rows1))
                big = max(rows0, key=lambda r: r["volume_ml"]) if rows0 else None
                row.update({f"{pre}_n_t": len(rows0), f"{pre}_vol_t": v0, f"{pre}_vol_t1": v1,
                            f"{pre}_log_vol_ratio": float(np.log((v1 + 0.1) / (v0 + 0.1))),
                            f"{pre}_max_ld_t": max([r["longest_axial_mm"] for r in rows0], default=0.0),
                            f"{pre}_max_vol_t": big["volume_ml"] if big else 0.0,
                            f"{pre}_sph_t": big["sphericity"] if big else np.nan,
                            f"{pre}_hu_mean_t": big.get("hu_mean") if big else np.nan,
                            f"{pre}_hu_std_t": big.get("hu_std") if big else np.nan,
                            f"{pre}_n_segments_t": len({r.get("segment") for r in rows0 if r.get("segment")}),
                            f"{pre}_segment_t": big.get("segment") if big else None})
                organ_ml = p.get(f"{organ}_ml")
                row[f"{pre}_burden_t"] = v0 / organ_ml if organ_ml else np.nan
                if big is not None and organ in p["lab"]:
                    lab = p["lab"][organ]
                    row.update({f"{pre}_{k2}_t": v2 for k2, v2 in
                                L.glcm_features(p["ct_arr"], lab == big["lesion_id"], L.axial_axis(p["ct"])).items()})
                pi = prev_info.get(organ)
                row[f"{pre}_prior_log_vol_ratio"] = pi["lvr"] if pi else np.nan
                row[f"{pre}_prior_rate_per_100d"] = pi["lvr"] / max(pi["dt"], 1) * 100 if pi else np.nan
                prev_info[organ] = {"lvr": row[f"{pre}_log_vol_ratio"], "dt": dt}

                # registration + matching
                reg_row = {"patient_id": pid, "visit_t": pv["visit_idx"], "organ": organ, "cv_t": p["cv"], "cv_t1": cv}
                if not rows0 and not rows1:
                    reg_row["method"] = "skipped_no_lesions"
                    res["registration"].append(reg_row)
                    row[f"{pre}_response"] = "NE"
                    continue
                try:
                    g0, g1 = crop_grid(ants, p, organ), crop_grid(ants, cur, organ)
                    if g0 is None or g1 is None:
                        raise RuntimeError("organ mask missing")
                    tr, qc = register(ants, g0, g1, DEFORM and organ == "liver")
                    reg_row.update(qc)
                    pts = map_points(ants, tr, rows0)
                except Exception as e:  # noqa: BLE001
                    reg_row["method"] = "failed"
                    reg_row["error"] = str(e)[:200]
                    tr, g0, g1 = None, None, None
                    pts = np.array([[r["centroid_x"], r["centroid_y"], r["centroid_z"]] for r in rows0]).reshape(-1, 3)
                res["registration"].append(reg_row)
                pairs, st0, st1 = match(rows0, pts, rows1)
                for i, j, c in pairs:
                    res["matches"].append({"patient_id": pid, "visit_t": pv["visit_idx"], "organ": organ,
                                           "lesion_id_t": rows0[i]["lesion_id"], "lesion_id_t1": rows1[j]["lesion_id"],
                                           "cost_mm": c, "status": "matched"})
                for i, s in enumerate(st0):
                    if s != "matched":
                        res["matches"].append({"patient_id": pid, "visit_t": pv["visit_idx"], "organ": organ,
                                               "lesion_id_t": rows0[i]["lesion_id"], "status": s})
                for j, s in enumerate(st1):
                    if s != "matched":
                        res["matches"].append({"patient_id": pid, "visit_t": pv["visit_idx"], "organ": organ,
                                               "lesion_id_t1": rows1[j]["lesion_id"], "status": s})
                rc = recist_pair(rows0, rows1, pairs, st1)
                # nadir-based: targets fixed at the first visit with measurable lesions, followed via matches
                if chain[organ] is None and rc["target_idx"]:
                    chain[organ] = list(rc["target_idx"])
                    sums_hist[organ] = [rc["sum_ld_t"]]
                nadir_resp = None
                if chain[organ] is not None:
                    m = {i: j for i, j, _ in pairs}
                    nxt = [m.get(i) for i in chain[organ]]
                    s_now = sum(rows1[j]["longest_axial_mm"] for j in nxt if j is not None)
                    nadir = min(sums_hist[organ])
                    base = sums_hist[organ][0]
                    if rc["new_lesion"] or (s_now - nadir >= max(0.2 * nadir, 5.0)):
                        nadir_resp = "PD"
                    elif s_now == 0:
                        nadir_resp = "CR"
                    elif s_now <= 0.7 * base:
                        nadir_resp = "PR"
                    else:
                        nadir_resp = "SD"
                    sums_hist[organ].append(s_now)
                    chain[organ] = [j for j in nxt if j is not None] or None
                res["recist"].append({"patient_id": pid, "visit_t": pv["visit_idx"], "organ": organ,
                                      "mask_source": MASK_SOURCE, **{k2: v2 for k2, v2 in rc.items() if k2 != "target_idx"},
                                      "response_nadir": nadir_resp, "report_response": rr,
                                      "treatment_flag": row["treatment_flag"]})
                row.update({f"{pre}_response": rc["response"], f"{pre}_response_nadir": nadir_resp,
                            f"{pre}_sum_ld_t": rc["sum_ld_t"], f"{pre}_sum_ld_t1": rc["sum_ld_t1"],
                            f"{pre}_new_lesion": rc["new_lesion"], f"{pre}_n_targets": rc["n_targets"],
                            f"{pre}_label_pd": int(rc["response"] == "PD"),
                            f"{pre}_reg_method": reg_row.get("method"), f"{pre}_reg_dice": reg_row.get("organ_dice_final")})
                # future-mask arrays and baselines (t+1 crop grid)
                if tr is not None and g0["lab"] is not None and g1["lab"] is not None:
                    w = ants.apply_transforms(g1["ct"], g0["lab"], tr["fwd"], interpolator="nearestNeighbor").numpy() > 0
                    y = g1["lab"].numpy() > 0
                    region = g1["organ"].numpy() > 0.5
                    ratio = (v1 + 1e-6) / (v0 + 1e-6)
                    row[f"{pre}_fm_dice_nochange"] = _dice(w, y)
                    row[f"{pre}_fm_dice_oracle_scaled"] = _dice(scale_mask(w, ratio, region), y) if w.any() else np.nan
                    fm = OUT / "futuremask"
                    fm.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(fm / f"{pid}_{pv['visit_idx']}_{organ}.npz", warped_t=w.astype(np.uint8),
                                        y_t1=y.astype(np.uint8), region=region.astype(np.uint8),
                                        spacing=np.array(g1["ct"].spacing))
            res["pairs"].append(row)
        prev = cur
    return res


def save_table(df, path):
    """Parquet with one type per column: object columns become numeric if they all parse, else strings.
    A pickle copy is written first so the table is never lost."""
    df.to_pickle(str(path).replace(".parquet", ".pkl"))
    for c in df.columns:
        if df[c].dtype == object:
            num = pd.to_numeric(df[c], errors="coerce")
            if num.notna().sum() == df[c].notna().sum():
                df[c] = num
            else:
                df[c] = df[c].map(lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
    df.to_parquet(path, index=False)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    scans = pd.read_csv(SPLIT / "scans.csv")
    meta = pd.read_csv(next(META.glob("*metadata*.csv")))
    meta = meta[meta["CancerVerse ID"].isin(scans.cv_id)]
    meta_rows = {r["CancerVerse ID"]: {"report": r["report"] if isinstance(r["report"], str) else "",
                                       "age": r["age"], "sex": r["sex"], "phase": r["phase"],
                                       "icd10_code": r["icd10_code"]} for _, r in meta.iterrows()}
    reps = scans[(scans.is_rep == 1) & (scans.visit_idx >= 0) & (scans.n_visits >= 2)]
    if PATIENTS == "test":
        reps = reps[reps.split == "test"]
    if MASK_SOURCE != "expert":
        reps = reps[reps.cv_id.map(lambda c: (AUTOSEG / f"{c}.nii.gz").exists())]
    jobs = []
    for pid, g in reps.groupby("patient_id"):
        g = g.sort_values("visit_idx")
        if len(g) < 2:
            continue
        jobs.append((pid, g.to_dict("records"), g.cohort.iloc[0], {c: meta_rows.get(c, {}) for c in g.cv_id}))
    jobs.sort(key=lambda j: -len(j[1]))  # long patients first
    if os.environ.get("PATIENT_IDS"):
        want = set(os.environ["PATIENT_IDS"].split(","))
        jobs = [j for j in jobs if str(j[0]) in want]
    if os.environ.get("LIMIT_PATIENTS"):
        def has_organs(j):
            return all(any((d / f"{v['cv_id']}.nii.gz").exists() for d in ORGAN_DIRS) for v in j[1])
        lim = int(os.environ["LIMIT_PATIENTS"])
        jobs = sorted(jobs, key=lambda j: (not has_organs(j), len(j[1])))[:lim]
    log(f"MASK_SOURCE={MASK_SOURCE} patients={len(jobs)} pairs={sum(len(j[1]) - 1 for j in jobs)} organ_dirs={ORGAN_DIRS}")
    n = int(os.environ.get("NUM_WORKERS", max(1, (os.cpu_count() or 4) // 2)))
    tables = {k: [] for k in ("lesions", "matches", "registration", "recist", "pairs", "scans")}
    errors = []
    # per-patient results are pickled as they finish (synced to S3), so a late failure loses nothing
    import pickle

    part = OUT / "partial"
    part.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    for f in part.glob("*.pkl"):
        try:
            r = pickle.loads(f.read_bytes())
            for k in tables:
                tables[k].extend(r[k])
            done_ids.add(f.stem)
        except Exception:  # noqa: BLE001
            pass
    todo = [j for j in jobs if str(j[0]) not in done_ids]
    log(f"resumed {len(done_ids)} patients, {len(todo)} to do")
    with ProcessPoolExecutor(n) as ex:
        futs = {ex.submit(process_patient, j): j[0] for j in todo}
        for i, f in enumerate(as_completed(futs)):
            try:
                r = f.result()
                (part / f"{futs[f]}.pkl").write_bytes(pickle.dumps(r))
                for k in tables:
                    tables[k].extend(r[k])
            except Exception:  # noqa: BLE001
                errors.append(futs[f])
                traceback.print_exc()
            if i % 20 == 0:
                log(f"patients {i + 1}/{len(todo)} ({(time.time() - t0) / 60:.1f} min)")
    split_of = dict(zip(scans.patient_id, scans.split))
    for k, rows in tables.items():
        df = pd.DataFrame(rows)
        if "patient_id" in df:
            df["split"] = df.patient_id.map(split_of)
        save_table(df, OUT / f"{k}.parquet")
        log(f"{k}: {len(df)} rows")
    pairs = pd.DataFrame(tables["pairs"])
    summary = {"mask_source": MASK_SOURCE, "patients": len(jobs), "failed_patients": errors, "pairs": len(pairs),
               "minutes": round((time.time() - t0) / 60, 1)}
    reg = pd.DataFrame(tables["registration"])
    if len(reg):
        summary["registration_methods"] = reg.groupby(["organ", "method"]).size().astype(int).to_dict()
        summary["registration_methods"] = {f"{k[0]}/{k[1]}": v for k, v in summary["registration_methods"].items()}
        if "error" in reg:
            summary["registration_errors_sample"] = reg.error.dropna().astype(str).value_counts().head(5).to_dict()
        for c in ("organ_dice_affine", "organ_dice_syn", "organ_dice_final"):
            if c in reg:
                summary[c + "_median_by_organ"] = reg.groupby("organ")[c].median().round(3).to_dict()
    sc = pd.DataFrame(tables["scans"])
    if len(sc):
        summary["scans_with_organ_mask"] = int(sc.get("organ_mask", pd.Series(dtype=int)).fillna(0).sum())
        summary["scans_total"] = len(sc)
        if "liver_lesion_in_organ" in sc:
            summary["liver_lesion_in_organ_median"] = round(float(sc.liver_lesion_in_organ.median()), 3)
    for pre in ("liv", "pan"):
        col = f"{pre}_response"
        if col in pairs:
            summary[f"{pre}_response_counts"] = pairs[col].value_counts(dropna=False).to_dict()
            ok = pairs[pairs[col].isin(["CR", "PR", "SD", "PD"]) & pairs.report_response.notna()]
            if len(ok):
                summary[f"{pre}_agreement_with_report"] = round(float((ok[col] == ok.report_response).mean()), 3)
                summary[f"{pre}_pd_agreement_with_report"] = round(float(((ok[col] == "PD") == (ok.report_response == "PD")).mean()), 3)
                summary[f"{pre}_n_compared"] = int(len(ok))
        for c in (f"{pre}_fm_dice_nochange", f"{pre}_fm_dice_oracle_scaled", f"{pre}_reg_dice"):
            if c in pairs:
                summary[c + "_median"] = round(float(pairs[c].median()), 3) if pairs[c].notna().any() else None
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log("STAGE3_SUMMARY", json.dumps(summary, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
