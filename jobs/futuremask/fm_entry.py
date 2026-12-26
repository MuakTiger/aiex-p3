#!/usr/bin/env python3
"""Learning-based future tumor mask prediction (liver), one self-contained GPU job.

Phase A (CPU): for every consecutive visit pair of multi-visit patients (expert lesion masks), register
  t -> t+1 exactly as stage 3 does (liver-guided affine + tumor-excluded SyN), then express everything in
  the visit-t space (2 mm crop around the liver): CT_t, tumor_t, liver_t, and the target tumor_{t+1}
  warped back into t space. The model never sees the t+1 image; registration only moves the label.
Phase B (GPU): 3D U-Net variants trained concurrently (one process each):
  V1 = tumor_t + liver_t,  V2 = + CT_t,  V3 = + CT_t + interval channel
  Train patients only (10% of them held out for early stopping); test pairs evaluated once.
Baseline in the same space: "no change" (tumor_t as the prediction).
Output: /opt/ml/checkpoints/fm_results.json, fm_test_pairs.parquet
"""
import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage3_entry as S  # noqa: E402  (installs antspyx etc. on import)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "monai==1.3.2"], check=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path("/opt/ml/checkpoints")
WORK = OUT / "fm_data"  # exported pairs are synced to S3, so a training failure never loses the export
SIZE = 128  # 2 mm grid -> 256 mm cube
EPOCHS = int(os.environ.get("FM_EPOCHS", "60"))
SMOKE = os.environ.get("SMOKE", "0") == "1"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fit_cube(a, center, fill=0):
    """Crop/pad array a to SIZE^3 around center (voxel index)."""
    out = np.full((SIZE,) * 3, fill, dtype=a.dtype)
    src, dst = [], []
    for ax in range(3):
        c = int(round(center[ax]))
        lo = c - SIZE // 2
        s0, s1 = max(0, lo), min(a.shape[ax], lo + SIZE)
        d0 = s0 - lo
        src.append(slice(s0, s1))
        dst.append(slice(d0, d0 + (s1 - s0)))
    out[tuple(dst)] = a[tuple(src)]
    return out


def export_patient(args):
    pid, visits, cohort, split = args
    import ants

    os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "2")
    done = []
    prev = None
    for k, vis in enumerate(visits):
        try:
            cur = S.load_visit(ants, vis["cv_id"], cohort)
        except Exception:  # noqa: BLE001
            prev = None
            continue
        if prev is not None and ("liver" in prev["lab"] or "liver" in cur["lab"]):
            pv = visits[k - 1]
            f = WORK / f"{pid}_{pv['visit_idx']}.npz"
            if not f.exists():
                try:
                    g0, g1 = S.crop_grid(ants, prev, "liver"), S.crop_grid(ants, cur, "liver")
                    if g0 is not None and g1 is not None and g0["lab"] is not None and g1["lab"] is not None:
                        tr, qc = S.register(ants, g0, g1, True)
                        y1 = ants.from_numpy((g1["lab"].numpy() > 0).astype(np.float32), origin=g1["ct"].origin,
                                             spacing=g1["ct"].spacing, direction=g1["ct"].direction)
                        y = ants.apply_transforms(g0["ct"], y1, tr["inv"], whichtoinvert=tr["inv_flags"],
                                                  interpolator="nearestNeighbor").numpy() > 0.5
                        liver = g0["organ"].numpy() > 0.5
                        center = np.argwhere(liver).mean(0) if liver.any() else np.array(liver.shape) / 2
                        dt = (pd.Timestamp(vis["exam_date"]) - pd.Timestamp(pv["exam_date"])).days
                        np.savez_compressed(f, ct=fit_cube(g0["ct"].numpy().astype(np.float16), center, -200),
                                            m=fit_cube((g0["lab"].numpy() > 0).astype(np.uint8), center),
                                            liver=fit_cube(liver.astype(np.uint8), center),
                                            y=fit_cube(y.astype(np.uint8), center), dt=dt,
                                            reg_dice=qc.get("organ_dice_final", np.nan), method=qc.get("method", ""))
                        done.append(f.name)
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
            else:
                done.append(f.name)
        prev = cur
    return [(pid, n, split, cohort) for n in done]


def export_all():
    WORK.mkdir(parents=True, exist_ok=True)
    scans = pd.read_csv(S.SPLIT / "scans.csv")
    reps = scans[(scans.is_rep == 1) & (scans.visit_idx >= 0) & (scans.n_visits >= 2)]
    jobs = []
    for pid, g in reps.groupby("patient_id"):
        g = g.sort_values("visit_idx")
        jobs.append((pid, g.to_dict("records"), g.cohort.iloc[0], g.split.iloc[0]))
    jobs.sort(key=lambda j: -len(j[1]))
    if SMOKE:
        jobs = jobs[-6:]
    n = max(1, (os.cpu_count() or 4) - 2)
    log(f"export: {len(jobs)} patients with {n} workers")
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(n) as ex:
        futs = [ex.submit(export_patient, j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            try:
                rows.extend(f.result())
            except Exception:  # noqa: BLE001
                traceback.print_exc()
            if i % 20 == 0:
                log(f"  exported patients {i + 1}/{len(jobs)} ({(time.time() - t0) / 60:.1f} min)")
    idx = pd.DataFrame(rows, columns=["patient_id", "file", "split", "cohort"])
    idx.to_csv(WORK / "index.csv", index=False)
    log(f"export done: {len(idx)} pairs ({(idx.split == 'train').sum()} train, {(idx.split == 'test').sum()} test)")
    return idx


TRAIN_SCRIPT = r'''
import json, sys, time, numpy as np, pandas as pd, torch
from monai.networks.nets import UNet
from monai.losses import DiceCELoss
variant, work, out, epochs = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
torch.manual_seed(0); np.random.seed(0)
idx = pd.read_csv(f"{work}/index.csv")
def load(r):
    # compact storage (float16 CT, uint8 masks); float tensors are built per batch
    z = np.load(f"{work}/{r.file}")
    ct = z["ct"].astype(np.float16) if variant in ("V2", "V3") else None
    return ct, z["m"].astype(np.uint8), z["liver"].astype(np.uint8), z["y"].astype(np.uint8), float(z["dt"])
def make_x(item):
    ct, m, liver, y, dt = item
    ch = [m.astype(np.float32), liver.astype(np.float32)]
    if ct is not None:
        ch.insert(0, (np.clip(ct.astype(np.float32), -200, 300) - 50) / 125)
    if variant == "V3":
        ch.append(np.full(m.shape, dt / 365.0, np.float32))
    return np.stack(ch), y.astype(np.float32)[None], m[None]
tr_p = sorted(idx[idx.split == "train"].patient_id.unique()); rng = np.random.default_rng(0); rng.shuffle(tr_p)
val_p = set(tr_p[: max(1, len(tr_p) // 10)])
sets = {"train": idx[(idx.split == "train") & ~idx.patient_id.isin(val_p)], "val": idx[idx.patient_id.isin(val_p)],
        "test": idx[idx.split == "test"]}
data = {k: [load(r) for r in v.itertuples()] for k, v in sets.items()}
cin = make_x(data["train"][0])[0].shape[0]
dev = torch.device("cuda")
net = UNet(3, cin, 1, channels=(16, 32, 64, 128, 256), strides=(2, 2, 2, 2), num_res_units=2).to(dev)
opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
loss_fn = DiceCELoss(sigmoid=True)
scaler = torch.cuda.amp.GradScaler()
def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")
@torch.no_grad()
def predict(items):
    net.eval(); outp = []
    for it in items:
        x, _, _ = make_x(it)
        with torch.autocast("cuda"):
            p = torch.sigmoid(net(torch.from_numpy(x)[None].to(dev)))[0, 0].float().cpu().numpy() > 0.5
        outp.append(p)
    net.train(); return outp
best, best_ep, t0 = -1, -1, time.time()
for ep in range(epochs):
    order = np.random.permutation(len(data["train"]))
    for i in range(0, len(order), 2):
        xb, yb = [], []
        for j in order[i:i + 2]:
            x, y, _ = make_x(data["train"][j])
            for ax in (1, 2, 3):
                if np.random.rand() < 0.5:
                    x, y = np.flip(x, ax), np.flip(y, ax)
            xb.append(np.ascontiguousarray(x)); yb.append(np.ascontiguousarray(y))
        xb, yb = torch.from_numpy(np.stack(xb)).to(dev), torch.from_numpy(np.stack(yb)).to(dev)
        with torch.autocast("cuda"):
            loss = loss_fn(net(xb), yb)
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
    sched.step()
    if ep % 5 == 4 or ep == epochs - 1:
        pv = predict(data["val"])
        vd = np.nanmean([dice(p, it[3] > 0) for p, it in zip(pv, data["val"])])
        print(f"[{variant}] epoch {ep + 1} val dice {vd:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if vd > best:
            best, best_ep = vd, ep + 1
            torch.save(net.state_dict(), f"{out}/fm_{variant}.pt")
net.load_state_dict(torch.load(f"{out}/fm_{variant}.pt"))
pt = predict(data["test"])
rows = []
for r, p, it in zip(sets["test"].itertuples(), pt, data["test"]):
    yy, mm = it[3] > 0, it[1] > 0
    rows.append({"file": r.file, "patient_id": r.patient_id, "cohort": r.cohort, "variant": variant,
                 "dice_model": dice(p, yy), "dice_nochange": dice(mm, yy), "vol_t": int(mm.sum()),
                 "vol_t1": int(yy.sum()), "vol_pred": int(p.sum())})
pd.DataFrame(rows).to_parquet(f"{out}/fm_test_{variant}.parquet", index=False)
json.dump({"variant": variant, "best_val_dice": best, "best_epoch": best_ep, "n_train": len(data["train"]),
           "n_val": len(data["val"]), "n_test": len(data["test"])}, open(f"{out}/fm_train_{variant}.json", "w"))
print(f"[{variant}] DONE best val {best:.4f} at epoch {best_ep}", flush=True)
'''


def summarize():
    from scipy.stats import wilcoxon

    res = {}
    for v in ("V1", "V2", "V3"):
        f = OUT / f"fm_test_{v}.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f)
        both = d.dropna(subset=["dice_model", "dice_nochange"])
        les_t = both[both.vol_t > 0]
        r = {"n_pairs": len(both), "model_mean": both.dice_model.mean(), "model_median": both.dice_model.median(),
             "nochange_mean": both.dice_nochange.mean(), "nochange_median": both.dice_nochange.median(),
             "with_lesion_at_t": {"n": len(les_t), "model_mean": les_t.dice_model.mean(), "nochange_mean": les_t.dice_nochange.mean()}}
        try:
            r["wilcoxon_p"] = float(wilcoxon(both.dice_model, both.dice_nochange).pvalue)
        except Exception:  # noqa: BLE001
            r["wilcoxon_p"] = None
        tj = OUT / f"fm_train_{v}.json"
        if tj.exists():
            r["train"] = json.loads(tj.read_text())
        res[v] = {k: (round(x, 4) if isinstance(x, float) else x) for k, x in r.items()}
    (OUT / "fm_results.json").write_text(json.dumps(res, indent=2, default=float))
    log("FM_RESULTS", json.dumps(res, default=float))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    idx_f = WORK / "index.csv"
    idx = pd.read_csv(idx_f) if idx_f.exists() else export_all()
    shutil_copy = OUT / "fm_index.csv"
    idx.to_csv(shutil_copy, index=False)
    script = WORK / "fm_train.py"
    script.write_text(TRAIN_SCRIPT)
    epochs = 3 if SMOKE else EPOCHS
    procs = [subprocess.Popen([sys.executable, str(script), v, str(WORK), str(OUT), str(epochs)]) for v in ("V1", "V2", "V3")]
    rc = [p.wait() for p in procs]
    log("training return codes", rc)
    summarize()
    return 0


if __name__ == "__main__":
    sys.exit(main())
