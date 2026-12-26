#!/usr/bin/env python3
"""J0: check whether CancerVerse C22/C25 CT scans also appear in the TotalSegmentator v2 dataset.

Why: TotalSegmentator CTs (University Hospital Basel) are part of AbdomenAtlas 3.0, which trained
AtlasNet and RepConTUR. CancerVerse also has Basel data. Overlapping scans would inflate test results.

Method (runs as a SageMaker training job, CPU only):
  1. Download TotalSegmentator v2.0.1 from Zenodo and extract only meta.csv and */ct.nii.gz.
  2. For every CT (both datasets): reorient to RAS, record shape/spacing/physical extent, resample to
     a 4 mm grid, store the volume (int16) and an axial profile (mean HU of body voxels per slice).
  3. Candidate pairs: same sex and |age difference| <= 1, OR in-plane field of view within 3 mm.
  4. Score candidates by the best normalized cross-correlation of the axial profiles over z-shifts,
     then by 3D correlation of the 4 mm volumes at that shift. score3d >= MATCH_THRESHOLD is a match.

Inputs (channels): ct (FastFile, CancerVerse ct/ prefix), split (02_results/split/)
Output: /opt/ml/checkpoints (synced to S3): candidates.csv, matches.csv, summary.json
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "nibabel==5.2.1", "pandas", "scipy"], check=True)

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage  # noqa: E402

CT_DIR = Path(os.environ.get("SM_CHANNEL_CT", "/opt/ml/input/data/ct"))
SPLIT_DIR = Path(os.environ.get("SM_CHANNEL_SPLIT", "/opt/ml/input/data/split"))
OUT = Path("/opt/ml/checkpoints")
WORK = Path(os.environ.get("WORK_DIR", "/opt/ml/work"))
TS_URL = "https://zenodo.org/api/records/10047292/files/Totalsegmentator_dataset_v201.zip/content"
GRID_MM = 4.0
NPROC = int(os.environ.get("NUM_PROC", "14"))
MATCH_THRESHOLD = float(os.environ.get("MATCH_THRESHOLD", "0.95"))
MIN_OVERLAP_SLICES = 25  # 100 mm at 4 mm


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _content_length(url):
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        cr = r.headers.get("Content-Range", "")
        return int(cr.split("/")[-1])


def download(url, dst, n_threads=24, chunk=128 << 20):
    """Parallel HTTP range download. Zenodo serves ~1.7 MB/s per connection to this region."""
    from concurrent.futures import ThreadPoolExecutor

    size = _content_length(url)
    log(f"download {url} size {size / 1e9:.2f} GB with {n_threads} connections")
    with open(dst, "wb") as f:
        f.truncate(size)
    ranges = [(s, min(s + chunk, size) - 1) for s in range(0, size, chunk)]
    done = [0]

    def get(rg):
        a, b = rg
        for attempt in range(8):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    data = r.read()
                if len(data) != b - a + 1:
                    raise IOError(f"short read {len(data)} != {b - a + 1}")
                with open(dst, "r+b") as f:
                    f.seek(a)
                    f.write(data)
                done[0] += 1
                if done[0] % 10 == 0:
                    log(f"  chunks {done[0]}/{len(ranges)}")
                return
            except Exception as e:  # noqa: BLE001
                log(f"  range {a}-{b} attempt {attempt + 1} failed: {e}")
                time.sleep(10 * (attempt + 1))
        raise IOError(f"range {a}-{b} failed")

    with ThreadPoolExecutor(n_threads) as ex:
        list(ex.map(get, ranges))
    log("download complete")


def fingerprint(args):
    key, path, fp_dir = args
    try:
        img = nib.as_closest_canonical(nib.load(str(path)))
        zooms = [float(z) for z in img.header.get_zooms()[:3]]
        data = np.asanyarray(img.dataobj).astype(np.float32, copy=False)
        shape = list(data.shape[:3])
        small = ndimage.zoom(np.clip(data, -1000, 1000), [z / GRID_MM for z in zooms], order=1)
        del data
        body = small > -500
        cnt = body.sum(axis=(0, 1))
        prof = np.where(cnt > 0, (small * body).sum(axis=(0, 1)) / np.maximum(cnt, 1), -1000.0)
        np.save(fp_dir / f"{key}.npy", small.astype(np.int16))
        return dict(key=key, ok=True, shape=shape, zooms=zooms,
                    ext=[shape[i] * zooms[i] for i in range(3)], prof=prof.astype(np.float32).tolist())
    except Exception as e:  # noqa: BLE001
        return dict(key=key, ok=False, err=str(e)[:200])


def best_profile_ncc(a, b):
    a = np.asarray(a, np.float32)
    b = np.asarray(b, np.float32)
    best, best_s = -1.0, 0
    for s in range(-(len(b) - MIN_OVERLAP_SLICES), len(a) - MIN_OVERLAP_SLICES + 1):
        a0, b0 = max(0, s), max(0, -s)
        n = min(len(a) - a0, len(b) - b0)
        if n < MIN_OVERLAP_SLICES:
            continue
        x, y = a[a0:a0 + n], b[b0:b0 + n]
        sx, sy = x.std(), y.std()
        if sx < 1e-3 or sy < 1e-3:
            continue
        r = float(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy))
        if r > best:
            best, best_s = r, s
    return best, best_s


def volume_ncc(fp_dir, ka, kb, s):
    a = np.load(fp_dir / f"{ka}.npy").astype(np.float32)
    b = np.load(fp_dir / f"{kb}.npy").astype(np.float32)
    a0, b0 = max(0, s), max(0, -s)
    n = min(a.shape[2] - a0, b.shape[2] - b0)
    if n < MIN_OVERLAP_SLICES:
        return -1.0
    a, b = a[:, :, a0:a0 + n], b[:, :, b0:b0 + n]
    nx, ny = min(a.shape[0], b.shape[0]), min(a.shape[1], b.shape[1])

    def center(v):
        ox, oy = (v.shape[0] - nx) // 2, (v.shape[1] - ny) // 2
        return v[ox:ox + nx, oy:oy + ny]

    a, b = center(a).ravel(), center(b).ravel()
    sa, sb = a.std(), b.std()
    if sa < 1e-3 or sb < 1e-3:
        return -1.0
    return float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))


PROFILES = {}


def score_chunk(pairs):
    out = []
    for ck, tk, demo, fov in pairs:
        r1, s = best_profile_ncc(PROFILES[ck], PROFILES[tk])
        out.append(dict(cv_key=ck, ts_key=tk, demo_match=demo, fov_match=fov, profile_ncc=r1, z_shift=s))
    return out


def parse_age(v):
    try:
        return float(str(v).strip().rstrip("Yy"))
    except ValueError:
        return np.nan


def norm_sex(v):
    v = str(v).strip().lower()
    return "m" if v.startswith("m") else ("f" if v.startswith("f") else "")


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["df", "-h"], check=False)
    fp_dir = WORK / "fp"
    fp_dir.mkdir(parents=True, exist_ok=True)

    scans = pd.read_csv(SPLIT_DIR / "scans.csv")
    log("CancerVerse scans:", len(scans))

    # 1) TotalSegmentator: download and extract CTs + meta
    zpath = WORK / "ts.zip"
    download(TS_URL, zpath)
    ts_dir = WORK / "ts"
    ts_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.endswith("/ct.nii.gz") or n.endswith("meta.csv")]
        log("TS entries to extract:", len(names))
        for n in names:
            target = ts_dir / n
            if not target.exists():
                z.extract(n, ts_dir)
    zpath.unlink()
    meta_files = list(ts_dir.rglob("meta.csv"))
    ts_meta = pd.read_csv(meta_files[0], sep=None, engine="python", encoding="utf-8-sig")
    ts_meta.columns = [c.strip().lstrip("\ufeff") for c in ts_meta.columns]
    log("TS meta columns:", list(ts_meta.columns), "rows:", len(ts_meta))
    ts_cts = sorted(ts_dir.rglob("ct.nii.gz"))
    log("TS CTs:", len(ts_cts))

    # 2) fingerprints (persisted to OUT so a restarted job reuses them)
    jobs = [(f"TS_{p.parent.name}", p, fp_dir) for p in ts_cts]
    jobs += [(f"CV_{r.cv_id}", CT_DIR / r.cv_id / "ct.nii.gz", fp_dir) for r in scans.itertuples()]
    fp_json = WORK / "fingerprints.json"
    fps = json.loads(fp_json.read_text()) if fp_json.exists() else {}
    jobs = [j for j in jobs if not (j[0] in fps and fps[j[0]].get("ok") and (fp_dir / f"{j[0]}.npy").exists())]
    log("fingerprints to compute:", len(jobs), "reused:", len(fps))
    with ProcessPoolExecutor(NPROC) as ex:
        futs = [ex.submit(fingerprint, j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            r = f.result()
            fps[r["key"]] = r
            if i % 200 == 0:
                log(f"fingerprints {i}/{len(jobs)}")
    fp_json.write_text(json.dumps(fps))
    bad = [k for k, v in fps.items() if not v["ok"]]
    log("fingerprint failures:", len(bad), bad[:5])

    # 3) candidates
    id_col = next(c for c in ts_meta.columns if c.lower() in ("image_id", "subject", "id"))
    ts_info = {}
    for d in ts_meta.to_dict("records"):
        ts_info[f"TS_{d[id_col]}"] = (norm_sex(d.get("gender", d.get("sex", ""))), parse_age(d.get("age", np.nan)))
    cv_info = {f"CV_{r.cv_id}": (norm_sex(r.sex), parse_age(r.age)) for r in scans.itertuples()}

    ts_keys = [k for k in fps if k.startswith("TS_") and fps[k]["ok"]]
    cv_keys = [k for k in fps if k.startswith("CV_") and fps[k]["ok"]]
    rows = []
    for ck in cv_keys:
        csex, cage = cv_info[ck]
        cext = fps[ck]["ext"]
        for tk in ts_keys:
            tsex, tage = ts_info.get(tk, ("", np.nan))
            text = fps[tk]["ext"]
            demo = bool(csex and csex == tsex and not np.isnan(cage) and not np.isnan(tage) and abs(cage - tage) <= 1)
            fov = abs(cext[0] - text[0]) <= 3 and abs(cext[1] - text[1]) <= 3
            if demo or fov:
                rows.append((ck, tk, demo, fov))
    log("candidate pairs:", len(rows))

    global PROFILES
    PROFILES = {k: v["prof"] for k, v in fps.items() if v.get("ok")}
    chunks = [rows[i:i + 2000] for i in range(0, len(rows), 2000)]
    scored = []
    with ProcessPoolExecutor(NPROC) as ex:  # fork: workers inherit PROFILES
        for part in ex.map(score_chunk, chunks):
            scored.extend(part)
    cand = pd.DataFrame(scored)
    top = cand[cand.profile_ncc >= 0.9].copy()
    log("pairs with profile_ncc >= 0.9:", len(top))
    top["volume_ncc"] = [volume_ncc(fp_dir, r.cv_key, r.ts_key, int(r.z_shift)) for r in top.itertuples()]
    cand = cand.merge(top[["cv_key", "ts_key", "volume_ncc"]], on=["cv_key", "ts_key"], how="left")
    cand["cv_id"] = cand.cv_key.str[3:]
    cand = cand.merge(scans[["cv_id", "patient_id", "cohort", "split"]], on="cv_id", how="left")
    cand.sort_values(["volume_ncc", "profile_ncc"], ascending=False).head(5000).to_csv(OUT / "candidates.csv", index=False)
    matches = cand[cand.volume_ncc >= MATCH_THRESHOLD]
    matches.to_csv(OUT / "matches.csv", index=False)
    summary = dict(
        cv_scans=len(cv_keys), ts_scans=len(ts_keys), candidate_pairs=len(cand),
        profile_ncc_ge_0_9=int((cand.profile_ncc >= 0.9).sum()), match_threshold=MATCH_THRESHOLD,
        matched_cv_scans=int(matches.cv_id.nunique()), matched_patients=int(matches.patient_id.nunique()),
        matched_test_patients=sorted(matches[matches.split == "test"].patient_id.unique().tolist()),
        matched_by_cohort=matches.groupby("cohort").cv_id.nunique().to_dict(),
        fingerprint_failures=bad[:50],
        top_volume_ncc=cand.volume_ncc.dropna().sort_values(ascending=False).head(20).round(4).tolist(),
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    log("SUMMARY", json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
