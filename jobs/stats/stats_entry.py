#!/usr/bin/env python3
"""Paired statistical comparisons and presentation figures (CPU job).

Segmentation (per-scan rows on the test_eval scans; positive scan = GT lesion > 0.5 mL)
  - mean Dice difference (B - A) over the positive scans both variants have, 95% patient-cluster bootstrap CI
  - Wilcoxon signed-rank p on the per-scan differences (scan level), Holm-adjusted within each family
  - pooled Dice difference with the same bootstrap
  - specificity on negative scans (predicted <= 0.5 mL) with an exact McNemar test
Prediction (test pairs, patient-cluster bootstrap of paired AUROC differences)
  - experiment 5: the same liver model (G1+G2+G3+G4, LightGBM, trained on expert-mask train pairs, as in
    model_entry.experiment_auto_masks) scored with expert-mask features vs automatic-mask features
  - feature groups: LightGBM per feature set, the differences listed in PRED_COMPARISONS
The comparison lists below were fixed before the 12-22 rerun results (R1 fixed, T4L) were available.

Environment
  POSTPROC_JOB   seg/<job>/postproc_rows.parquet (T1-T4, raw and "organ+min0.5")
  ENS_JOBS       "job:prefix,..." -> liver/extras/<job>/<prefix>_rows.parquet; later entries win on duplicates
  ENS_DROP_R1    jobs whose R1-based variants are invalid (R1 grid bug of 12-21)
  EXP5_AUTO      "TAG=path,..." with path relative to 02_results (stage 3 output folder holding pairs.parquet)
  PIPE_JOB, REPORTS_JOB, WAIT ("jobA,jobB"), WAIT_H, N_BOOT
Output: /opt/ml/checkpoints/stats.json, figures/*.png
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "boto3>=1.35", "botocore>=1.35"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "pyarrow", "scipy", "scikit-learn", "matplotlib"], check=True)
import boto3  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REGION, BUCKET, ROOT = "ap-northeast-2", "<S3_BUCKET>", "students/P3_PROJECT/aws-p3-team03"
OUT, WORK = Path("/opt/ml/checkpoints"), Path("/opt/ml/work")
E = os.environ
SPLIT = Path(E.get("SM_CHANNEL_SPLIT", "/opt/ml/input/data/split"))
SEED = 0
N_BOOT = int(E.get("N_BOOT", "2000"))
RESP = ["CR", "PR", "SD", "PD"]
sm, s3 = boto3.client("sagemaker", region_name=REGION), boto3.client("s3", region_name=REGION)

# (id, organ, A, B, question)
SEG_COMPARISONS = [
    ("C1", "liver", "T2L", "T3L", "pretraining at 500 epochs"),
    ("C2", "liver", "T2", "T3", "pretraining at 100 epochs"),
    ("C3", "liver", "T2", "T2L", "longer training, from scratch"),
    ("C4", "liver", "T3", "T3L", "longer training + lr 1e-3, fine-tune"),
    ("C5", "liver", "T3", "T4", "adding pancreas labels, 100 epochs (exp 1)"),
    ("C6", "liver", "T3L", "T4L", "adding pancreas labels, 500 epochs (exp 1)"),
    ("C7", "liver", "T3L", "T3L_pp", "post-processing"),
    ("C8", "liver", "T2L_pp", "ENS_R1uT2L_pp", "pre-specified ensemble vs its own base"),
    ("C9", "liver", "T3L_pp", "ENS_R1uT3L_pp", "ensemble with the best model (context)"),
    ("C10", "liver", "T3L", "R1", "zero-shot RepConTUR vs fine-tuned nnU-Net"),
    ("P1", "pancreas", "T4", "T4L", "500 vs 100 epochs"),
    ("P2", "pancreas", "T4_pp", "T4L_pp", "500 vs 100 epochs, post-processed"),
    ("P3", "pancreas", "T4L", "R1", "zero-shot RepConTUR vs fine-tuned nnU-Net"),
    ("P4", "pancreas", "T4L_pp", "R1_pp", "same, post-processed"),
    ("P5", "pancreas", "R1_pp", "ENS_R1uT4L_pp", "ensemble vs RepConTUR"),
]
# (id, organ prefix, A feature set, B feature set)
PRED_COMPARISONS = [
    ("M1", "liv", "G1", "G1+G2"), ("M2", "liv", "G1+G2+G3", "G1+G2+G3+G4"),
    ("M3", "liv", "G1+G2+G3", "G1+G2+G3+G4llm"), ("M4", "liv", "G1+G2+G3", "G1+G2+G3+G4emb"),
    ("M5", "pan", "G1", "G1+G2"), ("M6", "pan", "G1+G2+G3", "G1+G2+G3+G4emb"),
]
LIVER_FIG = ["T1", "T2", "T3", "T4", "T2L", "T3L", "T4L", "T3L_pp", "R1", "R1_pp", "ENS_R1uT2L_pp", "ENS_R1uT3L_pp"]
PAN_FIG = ["T1", "T4", "T4_pp", "T4L", "T4L_pp", "R1", "R1_pp", "ENS_R1uT4L_pp"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def wait_job(name, timeout_h):
    t0 = time.time()
    while True:
        st = sm.describe_training_job(TrainingJobName=name)["TrainingJobStatus"]
        if st in ("Completed", "Failed", "Stopped"):
            log("finished:", name, st)
            return st
        if time.time() - t0 > timeout_h * 3600:
            return "Timeout"
        time.sleep(180)


def get(key, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        s3.download_file(BUCKET, key, str(dst))
        return True
    except Exception as e:  # noqa: BLE001
        log("missing", key, str(e)[:80])
        return False


def download(prefix, dst, suffix=""):
    dst.mkdir(parents=True, exist_ok=True)
    n, token = 0, None
    while True:
        r = s3.list_objects_v2(Bucket=BUCKET, Prefix=prefix, **({"ContinuationToken": token} if token else {}))
        for o in r.get("Contents", []):
            if o["Key"].endswith(suffix):
                p = dst / o["Key"][len(prefix):].lstrip("/")
                p.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(BUCKET, o["Key"], str(p))
                n += 1
        if not r.get("IsTruncated"):
            return n
        token = r["NextContinuationToken"]


def items(s, sep="="):
    return [tuple(x.split(sep, 1)) for x in (y.strip() for y in (s or "").split(",")) if x]


# ------------------------------------------------------------------ segmentation rows
def load_seg_rows():
    import numpy as np
    import pandas as pd

    frames = []
    pj = E.get("POSTPROC_JOB")
    if pj and get(f"{ROOT}/02_results/seg/{pj}/postproc_rows.parquet", WORK / "postproc_rows.parquet"):
        d = pd.read_parquet(WORK / "postproc_rows.parquet")
        d = d[d.get("rule").isin(["none", "organ+min0.5"])].copy()
        d["variant"] = np.where(d.rule == "none", d.model, d.model + "_pp")
        frames.append(d.assign(src=0))
    drop = {j.strip() for j in E.get("ENS_DROP_R1", "").split(",") if j.strip()}
    for i, (job, prefix) in enumerate(items(E.get("ENS_JOBS"), ":"), start=1):
        f = WORK / f"{job}_{prefix}_rows.parquet"
        if not get(f"{ROOT}/02_results/liver/extras/{job}/{prefix}_rows.parquet", f):
            continue
        d = pd.read_parquet(f)
        if "organ" not in d:
            d["organ"] = "liver"
        d = d[d.variant != "error"]
        if job in drop:
            d = d[~d.variant.str.contains("R1")]
        frames.append(d.assign(src=i))
    rows = pd.concat(frames, ignore_index=True)[["organ", "variant", "cv_id", "gt_ml", "pred_ml", "dice", "src"]]
    rows = rows.sort_values("src").drop_duplicates(["organ", "variant", "cv_id"], keep="last")
    # true-positive volume from Dice (rows from the postproc job do not store it); Dice is NaN only when both are empty
    rows["tp_ml"] = rows.dice.fillna(0.0) * (rows.pred_ml + rows.gt_ml) / 2.0
    log("segmentation rows:", len(rows), rows.groupby(["organ", "variant"]).size().to_dict())
    return rows


def boot_indices(groups, n, seed=SEED):
    import numpy as np

    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    by = [np.nonzero(groups == g)[0] for g in ug]
    for _ in range(n):
        yield np.concatenate([by[k] for k in rng.integers(0, len(ug), len(ug))])


def ci(a):
    import numpy as np

    a = np.asarray(a, float)
    a = a[~np.isnan(a)]
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else None


def mean_ci(rows, organ, variant, pid):
    """Mean and pooled Dice of one variant on its positive scans with patient-cluster bootstrap CIs."""
    import numpy as np

    r = rows[(rows.organ == organ) & (rows.variant == variant) & (rows.gt_ml > 0.5)]
    if len(r) < 5:
        return None
    d, tp, s = r.dice.to_numpy(), r.tp_ml.to_numpy(), (r.pred_ml + r.gt_ml).to_numpy()
    g = pid.reindex(r.cv_id).to_numpy()
    bm, bp = [], []
    for ix in boot_indices(g, N_BOOT):
        bm.append(d[ix].mean())
        bp.append(2 * tp[ix].sum() / s[ix].sum())
    return {"n_pos": int(len(r)), "dice_mean": float(d.mean()), "dice_mean_ci": ci(bm),
            "pooled": float(2 * tp.sum() / s.sum()), "pooled_ci": ci(bp)}


def compare_seg(rows, organ, a, b, pid):
    import numpy as np
    from scipy import stats

    ra = rows[(rows.organ == organ) & (rows.variant == a)].set_index("cv_id")
    rb = rows[(rows.organ == organ) & (rows.variant == b)].set_index("cv_id")
    common = ra.index.intersection(rb.index)
    if len(common) < 10:
        return {"skipped": f"{a}: {len(ra)} rows, {b}: {len(rb)} rows, common {len(common)}"}
    ra, rb = ra.loc[common], rb.loc[common]
    pos = (ra.gt_ml > 0.5).to_numpy()
    da, db = ra.dice.to_numpy()[pos], rb.dice.to_numpy()[pos]
    ta, tb = ra.tp_ml.to_numpy()[pos], rb.tp_ml.to_numpy()[pos]
    sa, sb = (ra.pred_ml + ra.gt_ml).to_numpy()[pos], (rb.pred_ml + rb.gt_ml).to_numpy()[pos]
    g = pid.reindex(common[pos]).to_numpy()
    diff = db - da
    res = {"n_pos": int(pos.sum()), "n_patients": int(len(np.unique(g))), "mean_a": float(da.mean()), "mean_b": float(db.mean()),
           "diff": float(diff.mean()), "median_diff": float(np.median(diff)),
           "b_better_scans": int((diff > 0).sum()), "a_better_scans": int((diff < 0).sum()),
           "pooled_a": float(2 * ta.sum() / sa.sum()), "pooled_b": float(2 * tb.sum() / sb.sum())}
    res["pooled_diff"] = res["pooled_b"] - res["pooled_a"]
    try:
        p = float(stats.wilcoxon(db, da).pvalue)
    except ValueError:  # all differences zero
        p = 1.0
    res["wilcoxon_p"] = p if np.isfinite(p) else 1.0
    bd, bpd = [], []
    for ix in boot_indices(g, N_BOOT):
        bd.append(diff[ix].mean())
        bpd.append(2 * tb[ix].sum() / sb[ix].sum() - 2 * ta[ix].sum() / sa[ix].sum())
    res["diff_ci"], res["pooled_diff_ci"] = ci(bd), ci(bpd)
    neg = ~pos
    if neg.sum() >= 5:
        ca = (ra.pred_ml.to_numpy()[neg] <= 0.5)
        cb = (rb.pred_ml.to_numpy()[neg] <= 0.5)
        n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
        res.update({"n_neg": int(neg.sum()), "spec_a": float(ca.mean()), "spec_b": float(cb.mean()),
                    "mcnemar_p": float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0})
    return res


def holm(ps):
    """Holm step-down adjusted p-values, same order as the input; None stays None."""
    idx = [i for i, p in enumerate(ps) if p is not None]
    order = sorted(idx, key=lambda i: ps[i])
    adj, running = [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * ps[i]))
        adj[i] = running
    return adj


# ------------------------------------------------------------------ prediction
def auc(y, p):
    from sklearn.metrics import roc_auc_score

    return roc_auc_score(y, p) if len(set(y)) == 2 else float("nan")


def paired_auc(y, pa, pb, groups):
    """AUROC of A and B on the same pairs, B - A with a patient-cluster bootstrap CI and a two-sided bootstrap p."""
    import numpy as np

    y, pa, pb, groups = map(np.asarray, (y, pa, pb, groups))
    d = []
    for ix in boot_indices(groups, N_BOOT):
        if len(set(y[ix])) == 2:
            d.append(auc(y[ix], pb[ix]) - auc(y[ix], pa[ix]))
    d = np.asarray(d)
    return {"n": int(len(y)), "auroc_a": float(auc(y, pa)), "auroc_b": float(auc(y, pb)),
            "diff": float(auc(y, pb) - auc(y, pa)), "diff_ci": ci(d),
            "p_boot": float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if len(d) else None}


def prediction_stats():
    import pandas as pd

    expert, reports = WORK / "expert_pairs.parquet", WORK / "reports"
    get(f"{ROOT}/02_results/liver/pipeline/{E['PIPE_JOB']}/expert/pairs.parquet", expert)
    download(f"{ROOT}/02_results/reports/{E['REPORTS_JOB']}/", reports, ".parquet")
    os.environ["SM_CHANNEL_REPORTS"] = str(reports)
    import model_entry as M  # installs lightgbm, shap, sklearn on import

    df = M.prepare(pd.read_parquet(expert))
    df, _ = M.add_report_features(df)
    out = {"feature_sets": {}, "comparisons": {}, "exp5": {}}
    preds = {}
    for pre, coh in (("liv", None), ("pan", ["C25"])):
        target = f"{pre}_label_pd"
        d = df[df[f"{pre}_response"].isin(RESP)]
        if coh:
            d = d[d.cohort.isin(coh)]
        d = d[d[target].notna()]
        tr, te = d[d.split == "train"], d[d.split == "test"]
        g = M.feature_groups(d, pre)
        img = g["G1"] + g["G2"]
        fsets = {"G1": g["G1"], "G1+G2": img, "G1+G2+G3": img + g["G3"], "G1+G2+G3+G4": img + g["G3"] + g["G4"]}
        if g["G4llm"]:
            fsets["G1+G2+G3+G4llm"] = img + g["G3"] + g["G4llm"]
        if g["G4emb"]:
            fsets["G1+G2+G3+G4emb"] = img + g["G3"] + g["G4emb"]
        for fs, feats in fsets.items():
            m = M.lgb_model("clf", small=(pre == "pan"))
            m.fit(tr[feats].astype(float), tr[target].to_numpy())
            p = m.predict_proba(te[feats].astype(float))[:, 1]
            preds[(pre, fs)] = p
            b = M.bootstrap("clf", te[target].to_numpy(), p, te.patient_id.to_numpy())
            out["feature_sets"][f"{pre}/{fs}"] = {"auroc": float(auc(te[target], p)), "auroc_ci": b.get("auroc_ci"), "n": int(len(te))}
            if pre == "liv" and fs == "G1+G2+G3+G4":
                exp_pack = (m, feats, tr, te, target)
        for cid, cpre, a, b in PRED_COMPARISONS:
            if cpre == pre and (pre, a) in preds and (pre, b) in preds:
                out["comparisons"][cid] = {"organ": pre, "a": a, "b": b,
                                           **paired_auc(te[target], preds[(pre, a)], preds[(pre, b)], te.patient_id)}
    # experiment 5: expert vs automatic-mask features through the same model
    m, feats, tr, te, target = exp_pack
    key = ["patient_id", "visit_t"]
    auto_p = {}
    for tag, path in items(E.get("EXP5_AUTO")):
        f = WORK / f"auto_{tag}_pairs.parquet"
        if not get(f"{ROOT}/02_results/{path}/pairs.parquet", f):
            continue
        a = M.prepare(pd.read_parquet(f))
        a = a[a.split == "test"].reindex(columns=key + feats)
        j = te[key + [target] + feats].merge(a, on=key, how="inner", suffixes=("", "__auto"))
        if len(j) < 10:
            continue
        p_exp = m.predict_proba(j[feats].astype(float))[:, 1]
        xa = j[[c + "__auto" for c in feats]].astype(float)
        xa.columns = feats
        p_auto = m.predict_proba(xa)[:, 1]
        out["exp5"][f"expert_vs_{tag}"] = {"a": "expert", "b": tag, **paired_auc(j[target], p_exp, p_auto, j.patient_id)}
        auto_p[tag] = j[key + [target]].assign(p=p_auto)
    tags = list(auto_p)
    for i in range(len(tags)):
        for k in range(i + 1, len(tags)):
            x = auto_p[tags[i]].merge(auto_p[tags[k]][key + ["p"]], on=key, suffixes=("_a", "_b"))
            if len(x) >= 10:
                out["exp5"][f"{tags[i]}_vs_{tags[k]}"] = {"a": tags[i], "b": tags[k],
                                                         **paired_auc(x[target], x.p_a, x.p_b, x.patient_id)}
    return out


# ------------------------------------------------------------------ figures
def figures(seg_ci, pred, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)

    def bars(items_, title, ylabel, fname, ylim=(0, 1)):
        items_ = [(k, v) for k, v in items_ if v]
        if not items_:
            return
        fig, ax = plt.subplots(figsize=(max(5, 0.8 * len(items_) + 2), 4))
        xs = range(len(items_))
        vals = [v[0] for _, v in items_]
        lo = [v[0] - v[1][0] for _, v in items_]
        hi = [v[1][1] - v[0] for _, v in items_]
        ax.bar(xs, vals, yerr=[lo, hi], capsize=3, color="#4c78a8")
        for x, v, top in zip(xs, vals, hi):
            ax.text(x, v + top + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=8)  # above the CI whisker
        ax.set_xticks(list(xs))
        ax.set_xticklabels([k for k, _ in items_], rotation=35, ha="right", fontsize=8)
        ax.set_ylim(*ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / fname, dpi=160)
        plt.close(fig)

    for organ, order, fname in (("liver", LIVER_FIG, "seg_liver_dice.png"), ("pancreas", PAN_FIG, "seg_pancreas_dice.png")):
        s = seg_ci.get(organ, {})
        bars([(k, (s[k]["dice_mean"], s[k]["dice_mean_ci"])) for k in order if k in s],
             f"{organ} lesion Dice (test scans with lesion > 0.5 mL, mean, 95% patient bootstrap CI)", "Dice", fname)
    if pred:
        fs = pred.get("feature_sets", {})
        for pre, fname, name in (("liv", "pred_liver_auroc.png", "liver"), ("pan", "pred_pancreas_auroc.png", "pancreas")):
            bars([(k.split("/", 1)[1], (v["auroc"], v["auroc_ci"])) for k, v in fs.items() if k.startswith(pre + "/") and v.get("auroc_ci")],
                 f"next-visit PD, {name} (LightGBM, test AUROC, 95% CI)", "AUROC", fname, (0.3, 1.0))
        e5 = pred.get("exp5", {})
        it = []
        first = next((v for k, v in e5.items() if k.startswith("expert_vs_")), None)
        if first:
            it.append(("expert masks", (first["auroc_a"], [first["auroc_a"], first["auroc_a"]])))
        for k, v in e5.items():
            if k.startswith("expert_vs_"):
                it.append((f"{v['b']} masks", (v["auroc_b"], [v["auroc_b"], v["auroc_b"]])))
        bars(it, "experiment 5: same liver PD model, features from expert vs automatic masks (test AUROC)", "AUROC",
             "exp5_auroc.png", (0.3, 1.0))


def main():
    import pandas as pd

    OUT.mkdir(parents=True, exist_ok=True)
    status = {j: wait_job(j, float(E.get("WAIT_H", "14"))) for j in (x.strip() for x in E.get("WAIT", "").split(",")) if j}
    scans = pd.read_csv(SPLIT / "scans.csv")
    pid = scans.drop_duplicates("cv_id").set_index("cv_id").patient_id
    res = {"wait_status": status, "n_boot": N_BOOT, "positive_definition": "GT lesion > 0.5 mL",
           "seg_variants": {}, "seg_comparisons": {}}
    rows = load_seg_rows()
    for organ in ("liver", "pancreas"):
        res["seg_variants"][organ] = {}
        for v in sorted(rows[rows.organ == organ].variant.unique()):
            r = mean_ci(rows, organ, v, pid)
            if r:
                res["seg_variants"][organ][v] = r
    for cid, organ, a, b, q in SEG_COMPARISONS:
        res["seg_comparisons"][cid] = {"organ": organ, "a": a, "b": b, "question": q, **compare_seg(rows, organ, a, b, pid)}
        log(cid, json.dumps(res["seg_comparisons"][cid], default=float)[:300])
    for organ in ("liver", "pancreas"):
        ids = [c for c, v in res["seg_comparisons"].items() if v["organ"] == organ and "wilcoxon_p" in v]
        for c, p in zip(ids, holm([res["seg_comparisons"][c]["wilcoxon_p"] for c in ids])):
            res["seg_comparisons"][c]["wilcoxon_p_holm"] = p
    try:
        res["prediction"] = prediction_stats()
        ids = list(res["prediction"]["comparisons"])
        for c, p in zip(ids, holm([res["prediction"]["comparisons"][c]["p_boot"] for c in ids])):
            res["prediction"]["comparisons"][c]["p_boot_holm"] = p
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        res["prediction"] = {"error": str(e)[:300]}
    (OUT / "stats.json").write_text(json.dumps(res, indent=2, default=float))
    try:
        figures(res["seg_variants"], res.get("prediction") if "error" not in res.get("prediction", {}) else None, OUT / "figures")
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
    log("STATS_DONE", json.dumps(res["seg_comparisons"], default=float)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
