"""Build a fully synthetic 3D abdomen phantom to try the viewer without any patient data.

Usage: python tools/synthetic/make_phantom.py <out_dir>

Writes <out_dir>/data/{data.json, *.nii.gz}  (same layout as web/data)
       <out_dir>/viewer/                     (copy of web/ with that data, ready to serve)

No patient data is read. Everything is drawn from geometric primitives, and the "automatic" masks are
deliberately perturbed copies of the synthetic ground truth. They are NOT model output.
Only numpy is required.
"""
import gzip
import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

VOX = 2.5
SHAPE = (144, 112, 120)  # x: patient left -> right, y: posterior -> anterior, z: inferior -> superior
ORIGIN = tuple(-VOX * (n - 1) / 2 for n in SHAPE)
AXES = [ORIGIN[a] + VOX * np.arange(SHAPE[a], dtype=np.float32) for a in range(3)]
X, Y, Z = np.meshgrid(*AXES, indexing="ij")
RNG = np.random.default_rng(3)


def noise(scale_vox, seed):
    """Smooth random field in [-1, 1]: a coarse random grid upsampled with trilinear interpolation."""
    r = np.random.default_rng(seed)
    low = r.uniform(-1, 1, [int(n / scale_vox) + 3 for n in SHAPE]).astype(np.float32)
    out = low
    for axis, n in enumerate(SHAPE):
        pos = np.arange(n, dtype=np.float32) / scale_vox
        i0 = pos.astype(int)
        w = (pos - i0).reshape([-1 if a == axis else 1 for a in range(3)])
        out = np.take(out, i0, axis=axis) * (1 - w) + np.take(out, i0 + 1, axis=axis) * w
    return out


N_BIG = noise(12, 11)
N_MID = noise(6, 12)
N_FINE = noise(2, 13)


def ellipsoid(c, r, rough=0.0, field=None):
    d = np.sqrt(((X - c[0]) / r[0]) ** 2 + ((Y - c[1]) / r[1]) ** 2 + ((Z - c[2]) / r[2]) ** 2)
    if rough:
        d = d + rough * (N_BIG if field is None else field)
    return d < 1


def tube(points, radii, rough=0.0):
    """Union of tapered capsules along a polyline."""
    mask = np.zeros(SHAPE, bool)
    for (a, ra), (b, rb) in zip(zip(points, radii), zip(points[1:], radii[1:])):
        a, b = np.array(a, np.float32), np.array(b, np.float32)
        ab = b - a
        t = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1] + (Z - a[2]) * ab[2]) / float(ab @ ab), 0, 1)
        d = np.sqrt((X - a[0] - t * ab[0]) ** 2 + (Y - a[1] - t * ab[1]) ** 2 + (Z - a[2] - t * ab[2]) ** 2)
        mask |= d < (ra + (rb - ra) * t) * (1 + rough * N_MID)
    return mask


# ---------------------------------------------------------------- anatomy (shared by all visits)
E_BODY = np.sqrt((X / (165 - 8 * np.cos(Z / 95))) ** 2 + (Y / 118) ** 2)
BODY = E_BODY < 1
INNER = E_BODY < 0.83


def build_anatomy():
    a = {}
    liver = (ellipsoid((62, 0, 55), (80, 72, 60), 0.07) | ellipsoid((8, 34, 66), (64, 36, 30), 0.07)
             | ellipsoid((78, -8, 24), (44, 46, 40), 0.08))
    liver &= ~ellipsoid((-4, -46, 40), (34, 34, 95))
    a["liver"] = liver & (E_BODY < 0.86)
    a["gallbladder"] = ellipsoid((48, 46, 2), (13, 15, 24), 0.05)
    a["spleen"] = ellipsoid((-96, -30, 56), (28, 40, 46), 0.08) & INNER
    a["pancreas"] = tube([(30, 8, -10), (14, 20, 6), (-12, 18, 14), (-40, 2, 22), (-70, -18, 36)],
                         [17, 12, 13, 12, 9], 0.16)
    kidneys = np.zeros(SHAPE, bool)
    medulla = np.zeros(SHAPE, bool)
    for s in (-1, 1):
        k = ellipsoid((s * 70, -48, -18), (25, 21, 52), 0.04) & ~ellipsoid((s * 45, -44, -18), (18, 16, 17))
        kidneys |= k
        medulla |= k & ellipsoid((s * 68, -48, -18), (15, 12, 34), 0.25, N_MID)
    a["kidneys"], a["medulla"] = kidneys, medulla
    a["stomach"] = ellipsoid((-52, 30, 52), (38, 30, 36), 0.08) & ~a["liver"] & INNER

    aorta = tube([(-12, -36, -160), (-12, -36, 60), (-8, -28, 160)], [11, 11, 11])
    ivc = tube([(18, -30, -160), (20, -28, 10), (30, -14, 70), (20, -4, 110)], [11, 11, 12, 12])
    portal = tube([(14, 8, 8), (30, 2, 30), (52, -2, 48)], [7, 7, 5]) | tube([(30, 2, 30), (16, 22, 56)], [5, 3.5])
    hepatic = tube([(28, -12, 78), (70, 0, 74), (104, 6, 58)], [6, 4, 2.5]) | tube([(28, -12, 78), (58, 24, 92)], [5, 2.5])
    a["vessels"] = aorta | ivc | portal | hepatic

    vertebrae = np.zeros(SHAPE, bool)
    cortex = np.zeros(SHAPE, bool)
    arch = np.zeros(SHAPE, bool)
    for zc in np.arange(-136, 150, 34):
        r = np.sqrt((X / 23) ** 2 + ((Y + 62) / 19) ** 2)
        body = (r < 1) & (np.abs(Z - zc) < 13.5)
        vertebrae |= body
        cortex |= body & ((r > 0.78) | (np.abs(Z - zc) > 10))
        ring = np.sqrt(X ** 2 + (Y + 86) ** 2)
        arch |= (ring > 9) & (ring < 15) & (np.abs(Z - zc) < 8)
        arch |= ellipsoid((0, -106, zc - 6), (4.5, 12, 6))
        for s in (-1, 1):
            arch |= tube([(s * 12, -88, zc), (s * 36, -86, zc + 2)], [4, 3])
    a["vertebrae"], a["cortex"], a["arch"] = vertebrae, cortex, arch

    ribs = np.zeros(SHAPE, bool)
    e_rib = np.sqrt((X / 146) ** 2 + (Y / 100) ** 2)
    for z0 in (8, 36, 64, 92, 120):
        zc = z0 - 0.34 * (Y + 40)  # ribs run downward toward the front
        ribs |= (np.abs(e_rib - 1) < 0.042) & (np.abs(Z - zc) < 4.6) & (Y < 52) & ((np.abs(X) > 30) | (Y > -40))
    a["ribs"] = ribs

    taken = a["liver"] | a["spleen"] | a["pancreas"] | a["kidneys"] | a["stomach"] | a["vessels"] | vertebrae
    loops = []
    for _ in range(70):
        c = (RNG.uniform(-95, 95), RNG.uniform(-5, 70), RNG.uniform(-140, -5))
        r = RNG.uniform(10, 17)
        lum = ellipsoid(c, (r, r, r), 0.12, N_MID) & INNER & ~taken
        loops.append((lum, ellipsoid(c, (r * 0.72,) * 3, 0.12, N_MID) & lum, RNG.random()))
    a["bowel"] = loops
    return a


ANAT = build_anatomy()


def paint_ct(lesions):
    ct = np.full(SHAPE, -1000, np.float32)
    ct[BODY] = -105
    ct[(E_BODY > 0.98) & BODY] = 25
    ct[(E_BODY > 0.84) & (E_BODY < 0.93)] = 46
    ct[INNER] = -92
    ct[INNER & (N_MID > 0.45)] = -40
    for lum, core, kind in ANAT["bowel"]:
        ct[lum] = 48
        ct[core] = -820 if kind < 0.22 else (18 if kind < 0.8 else -35)
    ct[ANAT["stomach"]] = 55
    ct[ellipsoid((-52, 30, 50), (30, 23, 28), 0.08) & ANAT["stomach"]] = 12
    ct[ellipsoid((-52, 40, 70), (20, 16, 13)) & ANAT["stomach"]] = -880
    ct[ANAT["spleen"]] = 112
    ct[ANAT["liver"]] = 104
    ct[ANAT["gallbladder"]] = 8
    ct[ANAT["pancreas"]] = 92
    ct[ANAT["pancreas"] & (N_FINE > 0.35)] = 68
    ct[ANAT["kidneys"]] = 168
    ct[ANAT["medulla"]] = 108
    ct[ANAT["vessels"]] = 172
    ct[ANAT["arch"]] = 520
    ct[ANAT["vertebrae"]] = 260
    ct[ANAT["cortex"]] = 640
    ct[np.sqrt(X ** 2 + (Y + 86) ** 2) < 9] = 30
    ct[ANAT["ribs"]] = 560
    for les in lesions:
        m = lesion_mask(les)
        core = lesion_mask(dict(les, r=les["r"] * 0.62))
        ct[m] = 74 if les["organ"] == "liver" else 58
        ct[m & core] = 46 if les["organ"] == "liver" else 40
    body_noise = (N_FINE * 11 + RNG.normal(0, 6, SHAPE)).astype(np.float32)
    ct[BODY] += body_noise[BODY]
    return np.clip(np.rint(ct), -1000, 1500).astype(np.int16)


def lesion_mask(les, dr=1.0, shift=(0, 0, 0)):
    c = tuple(p + s for p, s in zip(les["c"], shift))
    r = les["r"] * dr
    m = ellipsoid(c, (r, r * 0.92, r * 0.95), 0.16, N_MID)
    host = ANAT["liver"] if les["organ"] == "liver" else ANAT["pancreas"] | ellipsoid(c, (r, r, r))
    return m & host


def ld_mm(mask):
    """Longest in-plane (axial) diameter over all slices, the way RECIST measures it."""
    best = 0.0
    for k in np.flatnonzero(mask.any(axis=(0, 1))):
        p = np.argwhere(mask[:, :, k]).astype(np.float32)
        d = np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1)).max()
        best = max(best, (float(d) + 1) * VOX)
    return best


def write_nii(path, data):
    code, bits = (4, 16) if data.dtype == np.int16 else (2, 8)
    h = bytearray(348)
    struct.pack_into("<i", h, 0, 348)
    struct.pack_into("<8h", h, 40, 3, *SHAPE, 1, 1, 1, 1)
    struct.pack_into("<hh", h, 70, code, bits)
    struct.pack_into("<8f", h, 76, 1, VOX, VOX, VOX, 1, 1, 1, 1)
    struct.pack_into("<fff", h, 108, 352, 1, 0)
    h[123] = 2  # millimetres
    struct.pack_into("<hh", h, 252, 0, 1)  # sform only
    for row in range(3):
        v = [0.0, 0.0, 0.0, ORIGIN[row]]
        v[row] = VOX
        struct.pack_into("<4f", h, 280 + 16 * row, *v)
    h[344:348] = b"n+1\x00"
    with gzip.open(path, "wb", compresslevel=6) as f:
        f.write(bytes(h) + b"\x00" * 4 + data.tobytes(order="F"))


# ---------------------------------------------------------------- synthetic patients
def L(i, organ, c, r):
    return {"id": i, "organ": organ, "c": c, "r": r}


PATIENTS = [
    {"id": "S01", "cohort": "C22", "visits": [
        {"day": 0, "phase": "arterial_late", "lesions": [L(1, "liver", (80, 14, 64), 13), L(2, "liver", (46, -18, 40), 8)]},
        {"day": 100, "phase": "portal_venous", "lesions": [L(1, "liver", (80, 14, 64), 23), L(2, "liver", (46, -18, 40), 12),
                                                          L(3, "liver", (94, 16, 26), 11)]},
        {"day": 335, "phase": "portal_venous", "lesions": [L(1, "liver", (80, 14, 64), 12), L(3, "liver", (94, 16, 26), 6)]},
    ]},
    {"id": "S02", "cohort": "C25", "visits": [
        {"day": 0, "phase": "portal_venous", "lesions": [L(1, "pancreas", (18, 18, 0), 11)]},
        {"day": 120, "phase": "portal_venous", "lesions": [L(1, "pancreas", (18, 18, 0), 15), L(2, "liver", (74, 24, 42), 9)]},
    ]},
]


def auto_masks(lesions, visit_no):
    """Stand-ins for automatic segmentation: shifted and rescaled truth, one miss, one false positive."""
    t3l = np.zeros(SHAPE, np.uint8)
    t4l = np.zeros(SHAPE, np.uint8)
    for les in lesions:
        if les["organ"] == "liver":
            if not (visit_no == 1 and les["id"] == 2):
                t3l[lesion_mask(les, 0.9, (2.5, -2.5, 0))] = 1
            t4l[lesion_mask(les, 1.03, (0, 2.5, 0))] = 1
        else:
            t4l[lesion_mask(les, 0.85, (-2.5, 0, 2.5))] = 2
    if visit_no == 1 and any(les["organ"] == "liver" for les in lesions):
        t3l[ellipsoid((30, 30, 70), (7, 7, 7)) & ANAT["liver"]] = 1
    return t3l, t4l


def main(out):
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    organ = np.zeros(SHAPE, np.uint8)
    organ[ANAT["liver"]] = 1
    organ[ANAT["pancreas"]] = 2
    manifest = {"synthetic": True, "patients": []}
    for p in PATIENTS:
        visits, measured = [], []
        for n, v in enumerate(p["visits"], 1):
            expert = np.zeros(SHAPE, np.uint8)
            info = {}
            for les in v["lesions"]:
                m = lesion_mask(les)
                expert[m] = 1 if les["organ"] == "liver" else 2
                info[les["id"]] = {"id": les["id"], "organ": les["organ"], "segment": "",
                                   "volume_ml": round(float(m.sum()) * VOX ** 3 / 1000, 2), "ld_mm": round(ld_mm(m), 1)}
            t3l, t4l = auto_masks(v["lesions"], n)
            files = {}
            for name, arr in (("ct", paint_ct(v["lesions"])), ("organ", organ), ("expert", expert), ("t3l", t3l), ("t4l", t4l)):
                files[name] = f"{p['id']}_V{n}_{name}.nii.gz"
                write_nii(data_dir / files[name], arr)
            visits.append({"v": n, "day": v["day"], "phase": v["phase"], "files": files, "lesions": list(info.values())})
            measured.append(info)

        pairs, nadir = [], None
        for n in range(1, len(measured)):
            a, b = measured[n - 1], measured[n]
            targets = [x["id"] for x in sorted(a.values(), key=lambda x: -x["ld_mm"]) if x["ld_mm"] >= 10][:2]
            s0 = sum(a[i]["ld_mm"] for i in targets)
            s1 = sum(b[i]["ld_mm"] for i in targets if i in b)
            nadir = s0 if nadir is None else min(nadir, s0)
            new = bool(set(b) - set(a))
            if new or (s1 >= 1.2 * nadir and s1 - nadir >= 5):
                recist = "PD"
            elif not b:
                recist = "CR"
            elif s1 <= 0.7 * s0:
                recist = "PR"
            else:
                recist = "SD"
            liver_ml = lambda d: round(sum(x["volume_ml"] for x in d.values() if x["organ"] == "liver"), 1)
            pairs.append({"from": n, "to": n + 1, "interval_days": p["visits"][n]["day"] - p["visits"][n - 1]["day"],
                          "recist": recist, "sum_ld_t": round(s0, 1), "sum_ld_t1": round(s1, 1),
                          "vol_t": liver_ml(a), "vol_t1": liver_ml(b), "new_lesion": new})
        manifest["patients"].append({"id": p["id"], "cohort": p["cohort"], "visits": visits, "pairs": pairs})
        print(p["id"], [(q["recist"], q["sum_ld_t"], q["sum_ld_t1"]) for q in pairs])

    (data_dir / "data.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    # viewer code plus the synthetic data in one folder, so web/data (which may hold licensed images) is never touched
    web = Path(__file__).resolve().parents[2] / "web"
    viewer = out / "viewer"
    if viewer.exists():
        shutil.rmtree(viewer)
    shutil.copytree(web, viewer, ignore=shutil.ignore_patterns("data"))
    shutil.copytree(data_dir, viewer / "data")
    print("wrote", data_dir, "and", viewer)
    print(f"view it:  python -m http.server 8000 --bind 127.0.0.1 --directory {viewer}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "build/synthetic"))
