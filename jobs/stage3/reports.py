"""Keyword extraction from CancerVerse radiology reports (English).

Used for (a) treatment flags, (b) a report-based response label to validate automated RECIST,
(c) report keyword features at visit t (G4). Only the visit-t report may be used as a model input.
"""
import re

TREATMENT = {
    "C22": r"\b(TACE|chemoemboli\w*|transarterial|radioemboli\w*|SIRT|Y-?90|ablat\w*|RFA|MWA|microwave|resect\w*|"
           r"hepatectom\w*|segmentectom\w*|transplant\w*|sorafenib|lenvatinib|atezolizumab|bevacizumab|"
           r"immunotherap\w*|SBRT|radiotherap\w*|lipiodol)\b",
    "C25": r"\b(whipple|pancreat\w*duodenectom\w*|pancreatectom\w*|FOLFIRINOX|gemcitabine|nab-paclitaxel|"
           r"chemotherap\w*|chemo|SBRT|radiotherap\w*|stent\w*|neoadjuvant|resect\w*)\b",
}
SURGERY = r"\b(whipple|pancreat\w*duodenectom\w*|pancreatectom\w*|hepatectom\w*|resect\w*|segmentectom\w*|transplant\w*)\b"

RESPONSE_EXPLICIT = [
    ("CR", r"complete (remission|response)"),
    ("PR", r"partial (remission|response)"),
    ("PD", r"progressive disease|progression of disease|disease progression"),
    ("SD", r"stable disease"),
]
RESPONSE_KEYWORDS = [
    ("PD", r"\b(progress\w*|new (lesion|lesions|metasta\w*|foci|focus|nodule\w*)|increas\w* in (size|number)|enlarg\w*|growing|growth)\b"),
    ("PR", r"\b(regress\w*|decreas\w* in size|smaller|shrink\w*|reduction in size|reduced in size|partial response)\b"),
    ("SD", r"\b(stable|unchanged|no significant change|constant|similar (size|extent)|no change|largely unchanged)\b"),
]
FEATURES = {
    "kw_cirrhosis": r"\bcirrho\w*",
    "kw_portal_vein": r"portal vein (thromb\w*|invasion|infiltrat\w*|tumou?r thromb\w*)",
    "kw_ascites": r"\bascites\b",
    "kw_lirads5": r"LI-?RADS\s*5",
    "kw_multifocal": r"\b(multifocal|multiple (lesions|nodules|foci))\b",
    "kw_metastasis": r"\bmetasta\w*",
    "kw_lymph": r"\blymph\w* (node|nodes|adenopathy)|lymphadenopathy",
    "kw_washout": r"\bwash-?out\b",
    "kw_vascular_invasion": r"(vascular|vessel|arter\w*|venous) (invasion|infiltrat\w*|encasement)|encas\w*",
}


def _has(pattern, text):
    return bool(re.search(pattern, text or "", flags=re.IGNORECASE))


def treatment_flag(text, cohort):
    return int(_has(TREATMENT.get(cohort, TREATMENT["C22"]), text))


def surgery_flag(text):
    return int(_has(SURGERY, text))


def response_from_report(text):
    """Returns (label, source): explicit RECIST-style statement first, then keyword hierarchy PD > PR > SD."""
    t = text or ""
    for lab, pat in RESPONSE_EXPLICIT:
        if _has(pat, t):
            return lab, "explicit"
    for lab, pat in RESPONSE_KEYWORDS:
        if _has(pat, t):
            return lab, "keyword"
    return None, None


def keyword_features(text):
    return {k: int(_has(p, text)) for k, p in FEATURES.items()}
