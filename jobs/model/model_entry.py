#!/usr/bin/env python3
"""Stage 3c + 4: next-visit prediction and comparison experiments (CPU job).


Input channels
  stage3      pairs.parquet from the stage 3 job with expert masks (train + test patients)
  stage3auto  optional, pairs.parquet from stage 3 with automatic masks (test patients) -> experiment 5
  futuremask  optional, futuremask/*.npz from the expert stage 3 job -> future-mask Dice with predicted volume
Targets (per organ prefix liv / pan)
  classification  <pre>_label_pd   (pairwise RECIST PD at t+1; NE pairs excluded)
  regression      <pre>_log_vol_ratio  (pairs with a lesion at t)
Protocol
  model selection: 5-fold StratifiedGroupKFold on train patients (groups = patient_id)
  final numbers: fit on all train pairs, evaluate once on test pairs, 1000 patient-level bootstrap resamples
Output: /opt/ml/checkpoints/results/*.json, figures/*.png, predictions/*.parquet
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lightgbm==4.3.0", "shap==0.45.1", "scikit-learn",
                "pandas", "pyarrow", "matplotlib", "scipy"], check=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CH = lambda n: Path(os.environ.get(f"SM_CHANNEL_{n.upper()}", f"/opt/ml/input/data/{n}"))  # noqa: E731
OUT = Path("/opt/ml/checkpoints")
SEED = 0
N_BOOT = int(os.environ.get("N_BOOT", "1000"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def find(ch, name):
    fs = list(CH(ch).rglob(name)) if CH(ch).exists() else []
    return fs[0] if fs else None


# ------------------------------------------------------------------ features
def feature_groups(df, pre):
    g1 = [f"{pre}_n_t", f"{pre}_vol_t", f"{pre}_max_ld_t", f"{pre}_max_vol_t", f"{pre}_sph_t", f"{pre}_burden_t",
          f"{pre}_n_segments_t", f"{pre}_prior_log_vol_ratio", f"{pre}_prior_rate_per_100d", f"{pre}_sum_ld_t",
          f"{pre}_n_targets", "interval_days", "liver_ml_t" if pre == "liv" else "pancreas_ml_t"]
    g2 = [f"{pre}_hu_mean_t", f"{pre}_hu_std_t"] + [c for c in df.columns if c.startswith(f"{pre}_glcm_")]
    g3 = ["age", "sex_m", "phase_pv", "phase_art", "icd_sub", "tx_hist_t"]
    g4 = [c for c in df.columns if c.startswith("t_kw_")]
    g4llm = [c for c in df.columns if c.startswith("t_llm_")]
    g4emb = [c for c in df.columns if c.startswith("t_emb_pc")]
    other = "pan" if pre == "liv" else "liv"
    g5 = [c.replace(f"{pre}_", f"{other}_", 1) for c in g1 if c.startswith(f"{pre}_")]
    keep = lambda cols: [c for c in cols if c in df.columns]  # noqa: E731
    return {"G1": keep(g1), "G2": keep(g2), "G3": keep(g3), "G4": keep(g4), "G4llm": keep(g4llm),
            "G4emb": keep(g4emb), "G5": keep(g5)}


def add_report_features(df):
    """Join Bedrock outputs. Visit-t report -> inputs (LLM findings, embedding PCs fit on train);
    visit-t+1 report -> validation columns only (llm_response_t1, llm_tx_t1)."""
    lf, ef = find("reports", "llm_labels.parquet"), find("reports", "embeddings.parquet")
    info = {}
    if lf is not None:
        ll = pd.read_parquet(lf)
        keep = {"llm_cirrhosis": "t_llm_cirrhosis", "llm_portal_vein_involvement": "t_llm_portal_vein",
                "llm_ascites": "t_llm_ascites", "llm_lirads": "t_llm_lirads", "llm_metastasis": "t_llm_metastasis",
                "llm_lymphadenopathy": "t_llm_lymph"}
        t = ll[["cv_id"] + [c for c in keep if c in ll]].rename(columns=keep)
        for c in t.columns[1:]:
            t[c] = pd.to_numeric(t[c], errors="coerce")
        t["t_llm_tx"] = ll.get("llm_treatments", pd.Series("", index=ll.index)).fillna("").astype(str).str.len().gt(0).astype(float)
        df = df.merge(t.rename(columns={"cv_id": "cv_t"}), on="cv_t", how="left")
        t1 = pd.DataFrame({"cv_t1": ll.cv_id, "llm_response_t1": ll.get("llm_response_vs_prior"),
                           "llm_tx_t1": ll.get("llm_treatments", pd.Series("", index=ll.index)).fillna("").astype(str).str.len().gt(0).astype(int)})
        df = df.merge(t1, on="cv_t1", how="left")
        info["llm_rows"] = len(ll)
    if ef is not None:
        from sklearn.decomposition import PCA

        em = pd.read_parquet(ef)
        cols = [c for c in em.columns if c.startswith("emb_")]
        train_cv = set(df.loc[df.split == "train", "cv_t"])
        fit = em[em.cv_id.isin(train_cv)]
        if len(fit) >= 20:
            pca = PCA(n_components=16, random_state=SEED).fit(fit[cols].to_numpy())
            pcs = pd.DataFrame(pca.transform(em[cols].to_numpy()), columns=[f"t_emb_pc{i}" for i in range(16)])
            pcs["cv_t"] = em.cv_id.to_numpy()
            df = df.merge(pcs, on="cv_t", how="left")
            info["emb_explained_var"] = float(pca.explained_variance_ratio_.sum())
    return df, info


def prepare(df):
    df = df.copy()
    df["sex_m"] = (df["sex"].astype(str).str.upper().str.startswith("M")).astype(float)
    ph = df["phase_t"].astype(str)
    df["phase_pv"] = ph.isin(["portal_venous", "venous"]).astype(float)
    df["phase_art"] = ph.str.contains("arterial").astype(float)
    icd = df["icd"].astype(str).str.extract(r"C2[25]\.(\d)")[0]
    df["icd_sub"] = pd.to_numeric(icd, errors="coerce")
    df["age"] = pd.to_numeric(df["age"].astype(str).str.extract(r"(\d+\.?\d*)")[0], errors="coerce")
    return df


# ------------------------------------------------------------------ models and metrics
def lgb_model(task, small=False):
    import lightgbm as lgb

    kw = dict(n_estimators=300, learning_rate=0.03, num_leaves=7 if small else 15, min_child_samples=15 if small else 20,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1)
    return lgb.LGBMClassifier(**kw) if task == "clf" else lgb.LGBMRegressor(**kw)


def logreg(task):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    est = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced") if task == "clf" else Ridge(alpha=1.0)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)


def metrics(task, y, p):
    from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, roc_auc_score

    y, p = np.asarray(y), np.asarray(p)
    if task == "clf":
        if len(np.unique(y)) < 2:
            return {"auroc": np.nan, "auprc": np.nan, "brier": np.nan}
        return {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p), "brier": brier_score_loss(y, np.clip(p, 0, 1))}
    return {"mae": mean_absolute_error(y, p), "corr": float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else np.nan}


def bootstrap(task, y, p, groups, n=N_BOOT):
    rng = np.random.default_rng(SEED)
    ug = np.unique(groups)
    idx_by = {g: np.nonzero(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        s = np.concatenate([idx_by[g] for g in rng.choice(ug, len(ug), replace=True)])
        vals.append(metrics(task, y[s], p[s]))
    out = {}
    for k in vals[0]:
        a = np.array([v[k] for v in vals], float)
        a = a[~np.isnan(a)]
        out[k + "_ci"] = [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else None
    return out


def baseline_scores(task, df, pre):
    """'no change' and 'prior growth extrapolation'."""
    prior = df[f"{pre}_prior_rate_per_100d"].fillna(0.0).to_numpy() * df["interval_days"].to_numpy() / 100.0
    if task == "reg":
        return {"no_change": np.zeros(len(df)), "extrapolate": prior}
    return {"no_change": np.full(len(df), 0.5), "extrapolate": 1 / (1 + np.exp(-4 * prior))}


def cv_and_test(task, tr, te, feats, target, pre, model="lgb", small=False, label=""):
    from sklearn.model_selection import StratifiedGroupKFold

    Xtr, ytr, gtr = tr[feats].astype(float), tr[target].to_numpy(), tr.patient_id.to_numpy()
    strat = ytr if task == "clf" else pd.qcut(ytr, 4, labels=False, duplicates="drop")
    folds = []
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for a, b in skf.split(Xtr, strat, gtr):
        m = lgb_model(task, small) if model == "lgb" else logreg(task)
        m.fit(Xtr.iloc[a], ytr[a])
        p = m.predict_proba(Xtr.iloc[b])[:, 1] if task == "clf" else m.predict(Xtr.iloc[b])
        folds.append(metrics(task, ytr[b], p))
    m = lgb_model(task, small) if model == "lgb" else logreg(task)
    m.fit(Xtr, ytr)
    Xte, yte = te[feats].astype(float), te[target].to_numpy()
    p = m.predict_proba(Xte)[:, 1] if task == "clf" else m.predict(Xte)
    res = {"label": label, "model": model, "n_features": len(feats), "n_train": len(tr), "n_test": len(te),
           "n_train_patients": int(tr.patient_id.nunique()), "n_test_patients": int(te.patient_id.nunique()),
           "cv": {k: [float(np.nanmean([f[k] for f in folds])), float(np.nanstd([f[k] for f in folds]))] for k in folds[0]},
           "test": metrics(task, yte, p)}
    if task == "clf":
        res["test_pos_rate"] = float(np.mean(yte))
    res["test"].update(bootstrap(task, yte, p, te.patient_id.to_numpy()))
    return res, m, p


# ------------------------------------------------------------------ experiments
def run_target(df, pre, task, cohort_filter=None):
    target = f"{pre}_label_pd" if task == "clf" else f"{pre}_log_vol_ratio"
    d = df.copy()
    if task == "clf":
        d = d[d[f"{pre}_response"].isin(["CR", "PR", "SD", "PD"])]
    else:
        d = d[d[f"{pre}_vol_t"] > 0]
    if cohort_filter:
        d = d[d.cohort.isin(cohort_filter)]
    d = d[d[target].notna()]
    tr, te = d[d.split == "train"], d[d.split == "test"]
    groups = feature_groups(d, pre)
    small = pre == "pan" or (cohort_filter == ["C25"])
    out = {"target": target, "task": task, "cohorts": cohort_filter or "all", "n_train": len(tr), "n_test": len(te)}
    if len(tr) < 30 or len(te) < 10 or (task == "clf" and (tr[target].nunique() < 2 or te[target].nunique() < 2)):
        out["skipped"] = "too few samples"
        return out, None
    base = {}
    for name, s in baseline_scores(task, te, pre).items():
        r = metrics(task, te[target].to_numpy(), s)
        r.update(bootstrap(task, te[target].to_numpy(), s, te.patient_id.to_numpy()))
        base[name] = r
    out["baselines_test"] = base
    runs = {}
    img = groups["G1"] + groups["G2"]
    fsets = {"G1": groups["G1"], "G1+G2": img, "G1+G2+G3": img + groups["G3"],
             "G1+G2+G3+G4": img + groups["G3"] + groups["G4"]}
    if groups["G4llm"]:
        fsets["G1+G2+G3+G4llm"] = img + groups["G3"] + groups["G4llm"]
    if groups["G4emb"]:
        fsets["G1+G2+G3+G4emb"] = img + groups["G3"] + groups["G4emb"]
    best = None
    for fs_name, feats in fsets.items():
        for model in ("lgb", "logreg"):
            r, m, p = cv_and_test(task, tr, te, feats, target, pre, model, small, f"{fs_name}/{model}")
            runs[f"{fs_name}/{model}"] = r
            if fs_name == "G1+G2+G3+G4" and model == "lgb":
                best = (m, feats, p)
    out["runs"] = runs
    return out, (best, tr, te, target)


def experiment_treatment(df, pre):
    """Experiment 4: include treated intervals / exclude them / add the visit-t treatment flag."""
    res = {}
    d = df[df[f"{pre}_response"].isin(["CR", "PR", "SD", "PD"])]
    g = feature_groups(d, pre)
    feats = g["G1"] + g["G2"]
    tr, te = d[d.split == "train"], d[d.split == "test"]
    for name, trs, tes, fs in (("include", tr, te, feats),
                               ("exclude", tr[tr.treatment_flag == 0], te[te.treatment_flag == 0], feats),
                               ("flag_feature", tr, te, feats + ["tx_hist_t"])):
        if len(trs) < 30 or tes[f"{pre}_label_pd"].nunique() < 2:
            res[name] = {"skipped": True, "n_train": len(trs), "n_test": len(tes)}
            continue
        r, _, _ = cv_and_test("clf", trs, tes, fs, f"{pre}_label_pd", pre, "lgb", pre == "pan", name)
        res[name] = r
    res["treated_fraction"] = float(d.treatment_flag.mean())
    return res


def experiment_data_scope(df):
    """Experiment 2: liver PD, train on C22 only vs C22 + C25 liver metastases; test on C22."""
    d = df[df["liv_response"].isin(["CR", "PR", "SD", "PD"])]
    g = feature_groups(d, "liv")
    feats = g["G1"] + g["G2"] + g["G3"]
    te = d[(d.split == "test") & (d.cohort == "C22")]
    res = {}
    for name, tr in (("C22_only", d[(d.split == "train") & (d.cohort == "C22")]), ("C22+C25", d[d.split == "train"])):
        r, _, _ = cv_and_test("clf", tr, te, feats, "liv_label_pd", "liv", "lgb", False, name)
        res[name] = r
    return res


def experiment_pancreas_info(df):
    """Experiment 3: C25 liver-metastasis PD with liver features vs + pancreas features."""
    d = df[(df.cohort == "C25") & df["liv_response"].isin(["CR", "PR", "SD", "PD"])]
    g = feature_groups(d, "liv")
    base = g["G1"] + g["G3"]
    tr, te = d[d.split == "train"], d[d.split == "test"]
    res = {"n_train": len(tr), "n_test": len(te)}
    if len(tr) < 30 or te["liv_label_pd"].nunique() < 2:
        res["skipped"] = "too few C25 liver pairs"
        return res
    for name, feats in (("liver_only", base), ("plus_pancreas", base + g["G5"])):
        for model in ("lgb", "logreg"):
            r, _, _ = cv_and_test("clf", tr, te, feats, "liv_label_pd", "liv", model, True, f"{name}/{model}")
            res[f"{name}/{model}"] = r
    return res


def experiment_auto_masks(df, auto, model_pack):
    """Experiment 5: same trained model, test features from expert masks vs automatic masks."""
    (m, feats, _), tr, te, target = model_pack
    a = prepare(auto)
    a = a[a.split == "test"]
    key = ["patient_id", "visit_t"]
    # automatic-mask pairs can lack a feature column (e.g. no texture when no lesion is large enough)
    joined = te[key + [target]].merge(a.reindex(columns=key + feats), on=key, how="inner")
    res = {"n_pairs_joined": len(joined)}
    if len(joined) < 10 or joined[target].nunique() < 2:
        res["skipped"] = True
        return res
    p_auto = m.predict_proba(joined[feats].astype(float))[:, 1]
    e = te.merge(joined[key], on=key)
    p_exp = m.predict_proba(e[feats].astype(float))[:, 1]
    res["expert_masks"] = metrics("clf", e[target], p_exp)
    res["auto_masks"] = metrics("clf", joined[target], p_auto)
    res["auto_masks"].update(bootstrap("clf", joined[target].to_numpy(), p_auto, joined.patient_id.to_numpy()))
    # agreement of automated RECIST between mask sources
    if "liv_response" in a:
        j2 = te[key + ["liv_response"]].merge(a[key + ["liv_response"]], on=key, suffixes=("_expert", "_auto"))
        res["recist_agreement"] = float((j2.liv_response_expert == j2.liv_response_auto).mean())
    return res


def shap_summary(model_pack, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    (m, feats, _), tr, te, target = model_pack
    X = te[feats].astype(float)
    sv = shap.TreeExplainer(m).shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]
    imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    imp.round(5).to_json(OUT / "results" / f"shap_{name}.json")
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    top = imp.head(15)[::-1]
    plt.figure(figsize=(6, 5))
    plt.barh(top.index, top.values)
    plt.xlabel("mean |SHAP| (test pairs)")
    plt.title(name)
    plt.tight_layout()
    plt.savefig(OUT / "figures" / f"shap_{name}.png", dpi=150)
    plt.close()
    return imp.head(10).round(4).to_dict()


def future_mask_dice(model_pack, fm_dir, pre):
    """Rule-based future mask: scale the registered t mask to the predicted volume ratio."""
    from scipy import ndimage

    (_, _, _), tr, te, target = model_pack
    organ = "liver" if pre == "liv" else "pancreas"
    reg_feats = feature_groups(te, pre)
    feats = reg_feats["G1"] + reg_feats["G2"] + reg_feats["G3"]
    d = pd.concat([tr, te])
    d = d[d[f"{pre}_vol_t"] > 0]
    trr, ter = d[d.split == "train"], d[d.split == "test"]
    m = lgb_model("reg")
    m.fit(trr[feats].astype(float), trr[f"{pre}_log_vol_ratio"])
    pred = m.predict(ter[feats].astype(float))
    rows = []
    for (_, r), lr in zip(ter.iterrows(), pred):
        f = fm_dir / f"{r.patient_id}_{r.visit_t}_{organ}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        w, y, region = z["warped_t"] > 0, z["y_t1"] > 0, z["region"] > 0
        v0, v1 = r[f"{pre}_vol_t"], r[f"{pre}_vol_t1"]
        ratio_pred = (np.exp(lr) * (v0 + 0.1) - 0.1) / max(v0, 1e-6)

        def dice(a, b):
            s = a.sum() + b.sum()
            return 2 * np.logical_and(a, b).sum() / s if s else np.nan

        def scale(mask, ratio):
            v = int(mask.sum())
            t = int(round(v * max(ratio, 0)))
            if v == 0 or t <= 0:
                return np.zeros_like(mask)
            sd = ndimage.distance_transform_edt(~mask) - ndimage.distance_transform_edt(mask)
            vals = np.sort(sd[region | mask])
            return (sd <= vals[min(t, len(vals)) - 1]) & (region | mask)

        rows.append({"patient_id": r.patient_id, "visit_t": r.visit_t, "dice_nochange": dice(w, y),
                     "dice_pred_scaled": dice(scale(w, ratio_pred), y),
                     "dice_oracle_scaled": dice(scale(w, (v1 + 1e-6) / (v0 + 1e-6)), y)})
    df = pd.DataFrame(rows)
    (OUT / "predictions").mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "predictions" / f"futuremask_{pre}.parquet", index=False)
    return {c: [float(df[c].median()), float(df[c].mean())] for c in df.columns if c.startswith("dice")} | {"n": len(df)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results").mkdir(exist_ok=True)
    pf = find("stage3", "pairs.parquet")
    df = prepare(pd.read_parquet(pf))
    df, rinfo = add_report_features(df)
    log("pairs:", len(df), "from", pf, rinfo)
    summary = {"pairs": len(df), "train_pairs": int((df.split == "train").sum()), "test_pairs": int((df.split == "test").sum()),
               "report_features": rinfo}
    # validation of automated RECIST against report-derived labels (keyword and LLM)
    val = {}
    for pre in ("liv", "pan"):
        col = f"{pre}_response"
        if col not in df:
            continue
        d = df[df[col].isin(["CR", "PR", "SD", "PD"])]
        for src in ("report_response", "llm_response_t1"):
            if src in d:
                e = d[d[src].isin(["CR", "PR", "SD", "PD"])]
                if len(e):
                    val[f"{pre}_vs_{src}"] = {"n": int(len(e)), "agreement": round(float((e[col] == e[src]).mean()), 3),
                                              "pd_agreement": round(float(((e[col] == "PD") == (e[src] == "PD")).mean()), 3),
                                              "crosstab": pd.crosstab(e[col], e[src]).to_dict()}
    if "report_response" in df and "llm_response_t1" in df:
        e = df[df.report_response.notna() & df.llm_response_t1.isin(["CR", "PR", "SD", "PD"])]
        val["keyword_vs_llm"] = {"n": int(len(e)), "agreement": round(float((e.report_response == e.llm_response_t1).mean()), 3) if len(e) else None}
    if "tx_any_t1" in df and "llm_tx_t1" in df:
        e = df[df.llm_tx_t1.notna()]
        val["treatment_keyword_vs_llm"] = {"n": int(len(e)), "agreement": round(float((e.tx_any_t1 == e.llm_tx_t1).mean()), 3) if len(e) else None}
    (OUT / "results" / "recist_validation.json").write_text(json.dumps(val, indent=2, default=str))
    summary["recist_validation"] = {k: {kk: vv for kk, vv in v.items() if kk != "crosstab"} for k, v in val.items()}
    packs = {}
    for pre, task, coh in (("liv", "clf", None), ("liv", "reg", None), ("pan", "clf", ["C25"]), ("pan", "reg", ["C25"])):
        if f"{pre}_response" not in df:
            continue
        name = f"{pre}_{task}"
        try:
            r, pack = run_target(df, pre, task, coh)
        except Exception as e:  # noqa: BLE001
            r, pack = {"error": str(e)[:300]}, None
            log(name, "failed", e)
        (OUT / "results" / f"{name}.json").write_text(json.dumps(r, indent=2, default=float))
        summary[name] = {k: v["test"] for k, v in r.get("runs", {}).items()} or r.get("skipped")
        if pack:
            packs[name] = pack
        log(name, json.dumps(summary[name], default=float)[:800])
    for name in ("liv_clf", "pan_clf"):
        if name in packs:
            try:
                summary[f"shap_{name}"] = shap_summary(packs[name], name)
            except Exception as e:  # noqa: BLE001
                summary[f"shap_{name}"] = {"error": str(e)[:300]}
    for name, fn in (("exp2_data_scope", lambda: experiment_data_scope(df)),
                     ("exp3_pancreas_info", lambda: experiment_pancreas_info(df)),
                     ("exp4_treatment_liv", lambda: experiment_treatment(df, "liv")),
                     ("exp4_treatment_pan", lambda: experiment_treatment(df[df.cohort == "C25"], "pan"))):
        try:
            r = fn()
            (OUT / "results" / f"{name}.json").write_text(json.dumps(r, indent=2, default=float))
            summary[name] = r
        except Exception as e:  # noqa: BLE001
            summary[name] = {"error": str(e)[:300]}
    af = find("stage3auto", "pairs.parquet")
    if af is not None and "liv_clf" in packs:
        try:
            r = experiment_auto_masks(df, pd.read_parquet(af), packs["liv_clf"])
        except Exception as e:  # noqa: BLE001
            r = {"error": str(e)[:300]}
        (OUT / "results" / "exp5_auto_masks.json").write_text(json.dumps(r, indent=2, default=float))
        summary["exp5_auto_masks"] = r
    fm = CH("futuremask")
    if fm.exists() and "liv_clf" in packs:
        fmd = next((p for p in fm.rglob("futuremask") if p.is_dir()), fm)
        try:
            summary["future_mask_liv"] = future_mask_dice(packs["liv_clf"], fmd, "liv")
        except Exception as e:  # noqa: BLE001
            summary["future_mask_liv"] = {"error": str(e)[:300]}
    (OUT / "results" / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log("MODEL_SUMMARY", json.dumps(summary, default=str)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
