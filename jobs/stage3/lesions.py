"""Lesion splitting and measurement on ANTs images (native resolution).

Conventions
- Arrays come from ants_image.numpy(): index order (i, j, k) as in the NIfTI file.
- The axial axis is the index axis whose direction is closest to the patient S-I axis.
- Longest axial diameter (LD): for each axial slice, the largest distance between two points of the
  lesion cross-section (convex hull vertices, voxel centres, in-plane spacing); LD is the maximum over
  slices. This is the RECIST 1.1 measurement on an automated mask.
"""
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

MIN_LESION_ML = 0.1
STRUCT26 = np.ones((3, 3, 3), dtype=bool)

# AtlasNet-Tumors label values (region model): see jobs/seg/infer_worker.py label_sets
ORGAN_LABELS = {
    "liver": set(range(14, 32)),
    "pancreas": set(range(6, 14)),
}
LIVER_SEGMENT_LABELS = {k: {14 + k, 23 + k} for k in range(1, 9)}
PANCREAS_PART_LABELS = {"head": {7, 11}, "body": {8, 12}, "tail": {9, 13}}


def axial_axis(img):
    d = np.array(img.direction).reshape(3, 3)
    return int(np.argmax(np.abs(d[2, :])))


def voxel_ml(img):
    return float(np.prod(img.spacing)) / 1000.0


def index_to_mm(img, idx):
    """Continuous index (i, j, k) -> physical point (ITK/LPS mm)."""
    d = np.array(img.direction).reshape(3, 3)
    return np.array(img.origin) + d @ (np.asarray(idx, float) * np.array(img.spacing))


def longest_axial_diameter(mask, spacing, ax):
    """mask: boolean 3D array of one lesion; returns LD in mm."""
    other = [a for a in range(3) if a != ax]
    sp = np.array([spacing[other[0]], spacing[other[1]]])
    best = 0.0
    idx = np.nonzero(mask.any(axis=tuple(other)))[0]
    for s in idx:
        sl = np.take(mask, s, axis=ax)
        pts = np.argwhere(sl).astype(float) * sp
        if len(pts) == 1:
            best = max(best, float(sp.min()))
            continue
        if len(pts) > 3:
            try:
                pts = pts[ConvexHull(pts).vertices]
            except QhullError:
                pass
        dd = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)).max()
        best = max(best, float(dd) + float(sp.min()))  # + one voxel: centre-to-centre -> edge-to-edge
    return best


def sphericity(mask, spacing):
    """Approximate sphericity from voxel faces (surface overestimated on a voxel grid)."""
    vol = mask.sum() * np.prod(spacing)
    if vol <= 0:
        return np.nan
    area = 0.0
    for ax in range(3):
        diff = np.diff(np.pad(mask, [(1, 1) if a == ax else (0, 0) for a in range(3)]).astype(np.int8), axis=ax)
        face = np.prod([spacing[a] for a in range(3) if a != ax])
        area += np.abs(diff).sum() * face
    return float((np.pi ** (1 / 3)) * (6 * vol) ** (2 / 3) / area) if area > 0 else np.nan


def split_lesions(mask_arr, img):
    """Connected components (26-connectivity), dropping components below MIN_LESION_ML.
    Returns (label_array int32, list of component ids)."""
    lab, n = ndimage.label(mask_arr > 0, structure=STRUCT26)
    if n == 0:
        return lab.astype(np.int32), []
    sizes = ndimage.sum_labels(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    keep = np.nonzero(sizes * voxel_ml(img) >= MIN_LESION_ML)[0] + 1
    out = np.zeros_like(lab, dtype=np.int32)
    for new, old in enumerate(keep, start=1):
        out[lab == old] = new
    return out, list(range(1, len(keep) + 1))


def majority_label(region_labels, groups):
    best, best_n = None, 0
    for name, vals in groups.items():
        n = int(np.isin(region_labels, list(vals)).sum())
        if n > best_n:
            best, best_n = name, n
    return best


def measure(lab, ids, img, ct_arr=None, organ_arr=None, organ="liver"):
    """Per-lesion measurements. organ_arr (AtlasNet label map) is optional."""
    ax = axial_axis(img)
    sp = img.spacing
    vml = voxel_ml(img)
    objs = ndimage.find_objects(lab)
    rows = []
    for cid in ids:
        sl = objs[cid - 1]
        if sl is None:
            continue
        # pad the bounding box by 3 voxels for location rings
        sl = tuple(slice(max(0, s.start - 3), min(lab.shape[i], s.stop + 3)) for i, s in enumerate(sl))
        m = lab[sl] == cid
        coords = np.argwhere(m).mean(0) + np.array([s.start for s in sl])
        r = dict(lesion_id=cid, organ=organ, volume_ml=float(m.sum() * vml),
                 longest_axial_mm=longest_axial_diameter(m, sp, ax), sphericity=sphericity(m, sp))
        c_mm = index_to_mm(img, coords)
        r.update(centroid_x=c_mm[0], centroid_y=c_mm[1], centroid_z=c_mm[2])
        if ct_arr is not None:
            hu = ct_arr[sl][m]
            r.update(hu_mean=float(hu.mean()), hu_std=float(hu.std()), hu_p10=float(np.percentile(hu, 10)),
                     hu_p90=float(np.percentile(hu, 90)))
        if organ_arr is not None:
            ring = ndimage.binary_dilation(m, iterations=2) & ~m
            region = organ_arr[sl][ring | m]
            if organ == "liver":
                seg = majority_label(region, LIVER_SEGMENT_LABELS)
                r["segment"] = f"S{seg}" if seg is not None else None  # string, same type as pancreas parts
                r["in_organ_frac"] = float(np.isin(organ_arr[sl][m], list(ORGAN_LABELS["liver"])).mean())
            else:
                r["segment"] = majority_label(region, PANCREAS_PART_LABELS)
                r["in_organ_frac"] = float(np.isin(organ_arr[sl][m], list(ORGAN_LABELS["pancreas"])).mean())
        rows.append(r)
    return rows


def glcm_features(ct_arr, lesion_mask, ax):
    """Texture of the largest axial cross-section (scikit-image GLCM, 32 grey levels, HU -100..250)."""
    from skimage.feature import graycomatrix, graycoprops

    areas = lesion_mask.sum(axis=tuple(a for a in range(3) if a != ax))
    if areas.max() < 9:
        return {}
    s = int(np.argmax(areas))
    img = np.take(ct_arr, s, axis=ax)
    msk = np.take(lesion_mask, s, axis=ax)
    rr, cc = np.nonzero(msk)
    patch = img[rr.min():rr.max() + 1, cc.min():cc.max() + 1]
    q = np.clip((patch + 100) / 350 * 31, 0, 31).astype(np.uint8)
    g = graycomatrix(q, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True, normed=True)
    return {f"glcm_{p}": float(graycoprops(g, p).mean()) for p in ("contrast", "homogeneity", "energy", "correlation")}
