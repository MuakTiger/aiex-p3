#!/usr/bin/env python3
"""Report processing with Amazon Bedrock (CPU job): LLM extraction + text embeddings for C22/C25 reports.

1. LLM (Amazon Nova) reads each report and returns JSON: response versus prior (CR/PR/SD/PD/none),
   new lesion, treatments mentioned, and clinical findings. Used to validate automated RECIST and
   as a second treatment flag (compared with the keyword method in jobs/stage3/reports.py).
2. Titan Text Embeddings v2 (256-d) for each report -> G4 embedding features (visit-t report only).
Reports stay inside the team's AWS account (Bedrock in ap-northeast-2).
Channels: split, meta. Output: /opt/ml/checkpoints/llm_labels.parquet, embeddings.parquet, summary.json
"""
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "boto3>=1.35", "botocore>=1.35", "pyarrow", "pandas"],
               check=True)

import boto3  # noqa: E402
import pandas as pd  # noqa: E402
from botocore.config import Config  # noqa: E402

SPLIT = Path(os.environ.get("SM_CHANNEL_SPLIT", "/opt/ml/input/data/split"))
META = Path(os.environ.get("SM_CHANNEL_META", "/opt/ml/input/data/meta"))
OUT = Path("/opt/ml/checkpoints")
REGION = "ap-northeast-2"
# Anthropic models need an account-level use-case form on this account; Amazon Nova does not.
LLM_IDS = [m for m in os.environ.get("LLM_IDS", "").split(",") if m] or [
    "apac.amazon.nova-pro-v1:0", "amazon.nova-pro-v1:0", "apac.amazon.nova-lite-v1:0", "amazon.nova-lite-v1:0",
    "global.amazon.nova-2-lite-v1:0", "apac.amazon.nova-2-lite-v1:0", "amazon.nova-2-lite-v1:0"]
EMB_ID = "amazon.titan-embed-text-v2:0"
THREADS = int(os.environ.get("THREADS", "8"))
LIMIT = int(os.environ.get("LIMIT", "0"))

PROMPT = """You read one radiology report of an abdominal CT. Answer only from the report text.
Return a single JSON object with these keys:
"response_vs_prior": one of "CR","PR","SD","PD","none" - the overall tumor response compared with the prior exam
  as stated or clearly implied by the report ("none" if there is no comparison or no tumor assessment).
"explicit_recist": true if the report states a RECIST category.
"new_lesion": true/false - a new tumor lesion or new metastasis is described.
"treatments": list of treatments mentioned as done or ongoing (e.g. "TACE","ablation","resection","chemotherapy",
  "Whipple","stent","radiotherapy","immunotherapy","transplant"); [] if none.
"cirrhosis": true/false, "portal_vein_involvement": true/false, "ascites": true/false,
"lirads": highest LI-RADS category as an integer or null,
"metastasis": true/false (any distant metastasis described), "lymphadenopathy": true/false.
Report:
<<<
{report}
>>>
JSON:"""


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def client():
    return boto3.client("bedrock-runtime", region_name=REGION, config=Config(retries={"max_attempts": 10, "mode": "adaptive"},
                                                                             read_timeout=120))


def pick_llm(rt):
    for mid in LLM_IDS:
        try:
            rt.converse(modelId=mid, messages=[{"role": "user", "content": [{"text": "Reply with OK."}]}],
                        inferenceConfig={"maxTokens": 30})
            log("LLM model:", mid)
            return mid
        except Exception as e:  # noqa: BLE001
            log("model not usable:", mid, str(e)[:160])
    raise SystemExit("no usable LLM model id")


def llm_one(rt, mid, cv, text):
    if not text.strip():
        return {"cv_id": cv, "llm_error": "empty report"}
    try:
        cfg = {"maxTokens": 400}
        if "nova" in mid:       # Claude 5 models reject `temperature` ("deprecated for this model")
            cfg["temperature"] = 0
        r = rt.converse(modelId=mid, messages=[{"role": "user", "content": [{"text": PROMPT.replace("{report}", text[:8000])}]}],
                        inferenceConfig=cfg)
        # some models put a reasoning block before the answer: keep only the text blocks
        out = "".join(b.get("text", "") for b in r["output"]["message"]["content"])
        m = re.search(r"\{.*\}", out, flags=re.S)
        d = json.loads(m.group(0)) if m else {}
        d["treatments"] = ",".join(d.get("treatments") or [])
        return {"cv_id": cv, **{f"llm_{k}": v for k, v in d.items()}}
    except Exception as e:  # noqa: BLE001
        return {"cv_id": cv, "llm_error": str(e)[:200]}


def emb_one(rt, cv, text):
    try:
        r = rt.invoke_model(modelId=EMB_ID, body=json.dumps({"inputText": (text or " ")[:20000], "dimensions": 256,
                                                              "normalize": True}))
        return {"cv_id": cv, "emb": json.loads(r["body"].read())["embedding"]}
    except Exception as e:  # noqa: BLE001
        return {"cv_id": cv, "emb_error": str(e)[:200]}


BOOL_KEYS = ("explicit_recist", "new_lesion", "cirrhosis", "portal_vein_involvement", "ascites", "metastasis",
             "lymphadenopathy")


def _to_bool(v):
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, str) and v.strip().lower() in ("true", "yes"):
        return 1.0
    if isinstance(v, str) and v.strip().lower() in ("false", "no"):
        return 0.0
    return float("nan")


def normalize(df):
    """One type per column so parquet can store it (LLM JSON values vary)."""
    for k in BOOL_KEYS:
        c = f"llm_{k}"
        if c in df:
            df[c] = df[c].map(_to_bool)
    if "llm_lirads" in df:
        df["llm_lirads"] = pd.to_numeric(df["llm_lirads"].astype(str).str.extract(r"(\d)")[0], errors="coerce")
    if "llm_response_vs_prior" in df:
        df["llm_response_vs_prior"] = df["llm_response_vs_prior"].astype(str).str.upper().str.strip()
        df.loc[~df["llm_response_vs_prior"].isin(["CR", "PR", "SD", "PD"]), "llm_response_vs_prior"] = "none"
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].map(lambda v: None if v is None or (isinstance(v, float) and v != v) else str(v))
    return df


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scans = pd.read_csv(SPLIT / "scans.csv")
    meta = pd.read_csv(next(META.glob("*metadata*.csv")))
    meta = meta[meta["CancerVerse ID"].isin(scans.cv_id)]
    items = list(zip(meta["CancerVerse ID"], meta["report"].fillna("").astype(str)))
    if LIMIT:
        items = items[:LIMIT]
    rt = client()
    mid = pick_llm(rt)
    t0 = time.time()
    with ThreadPoolExecutor(THREADS) as ex:
        llm = list(ex.map(lambda x: llm_one(rt, mid, *x), items))
    log(f"LLM done {len(llm)} in {(time.time() - t0) / 60:.1f} min")
    emb = []
    if os.environ.get("SKIP_EMB", "0") != "1":     # embeddings do not depend on the LLM; skip when only re-extracting labels
        with ThreadPoolExecutor(THREADS) as ex:
            emb = list(ex.map(lambda x: emb_one(rt, *x), items))
        log(f"embeddings done {len(emb)}")
    ldf = normalize(pd.DataFrame(llm))
    ldf.to_parquet(OUT / "llm_labels.parquet", index=False)
    edf = pd.DataFrame([e for e in emb if "emb" in e])
    if len(edf):
        E = pd.DataFrame(edf.emb.tolist(), columns=[f"emb_{i}" for i in range(len(edf.emb.iloc[0]))])
        pd.concat([edf[["cv_id"]], E], axis=1).to_parquet(OUT / "embeddings.parquet", index=False)
    summary = {"model": mid, "reports": len(items), "llm_errors": int(ldf.get("llm_error", pd.Series(dtype=str)).notna().sum()),
               "emb_ok": len(edf), "minutes": round((time.time() - t0) / 60, 1)}
    if "llm_response_vs_prior" in ldf:
        summary["response_counts"] = ldf.llm_response_vs_prior.value_counts(dropna=False).to_dict()
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log("REPORTS_SUMMARY", json.dumps(summary, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
