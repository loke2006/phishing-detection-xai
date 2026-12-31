"""Score the shipped model on an independent legitimate arm.

The legitimate arm of the 1,300-URL test set is a Tranco sample, and the
training label-noise filter uses the Tranco list, so the false-positive rate
measured there is optimistic. This scores the same shipped pickles on a
popularity list the model was not cleaned against.

Usage: python3 code/arm_score.py work/arm_umbrella.csv umbrella
"""
import json
import sys
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
sys.path.insert(0, "harness_original")
sys.path.insert(0, "..")
from common import fetch_page, html_features  # noqa: E402
from backend.feature_extraction.registrable import split_host, lexical_features  # noqa: E402

D = Path("work")
rdap = json.loads((D / "rdap_store.json").read_text())
dns = json.loads((D / "dns_store.json").read_text())
models = joblib.load("../backend/model/trained_models.pkl")
imp = joblib.load("../backend/model/imputer.pkl")
sc = joblib.load("../backend/model/scaler.pkl")
# The served order, duplicated here so this script does not import the app.
FEATURES = ["https_enabled", "has_external_form_submit", "iframe_count",
            "domain_age_days", "days_to_expiry", "rdap_available",
            "dns_a_count", "dns_has_mx", "dns_status_ok", "dns_status_nodata",
            "dns_status_nxdomain", "dns_status_servfail", "dns_status_error",
            "reg_digit_count", "reg_hyphen_count", "reg_tld_cheap", "reg_punycode",
            "domain_age_missing"]
SCALED = {"KNN", "SVM", "Logistic Regression", "Stacking"}
WORKERS = int(os.environ.get("WORKERS", "12"))


def domain_block(reg):
    r = rdap.get(f"reg:{reg}") or rdap.get(reg) or {}
    d = dns.get(reg) or {}
    s = d.get("a_status")
    return {"domain_age_days": r.get("age_days"), "days_to_expiry": r.get("days_to_expiry"),
            "rdap_available": 1.0 if r.get("ok") else 0.0, "dns_a_count": d.get("a_count"),
            "dns_has_mx": d.get("has_mx"), "dns_status_ok": 1.0 if s == "ok" else 0.0,
            "dns_status_nodata": 1.0 if s == "nodata" else 0.0,
            "dns_status_nxdomain": 1.0 if s == "nxdomain" else 0.0,
            "dns_status_servfail": 1.0 if s == "servfail" else 0.0,
            "dns_status_error": 1.0 if s in ("timeout", "blocked", "http_error", "refused") else 0.0}


def one(row):
    url = f"https://{row['domain']}/"
    html, status, final_url, err = fetch_page(url)
    feats = html_features(html, final_url or url) if html else {}
    host, reg = split_host(url)
    v = {"https_enabled": 1.0}
    v.update({k: feats.get(k) for k in ("has_external_form_submit", "iframe_count")})
    v.update(domain_block(reg))
    v.update(lexical_features(reg))
    v["domain_age_missing"] = 1.0 if v.get("domain_age_days") is None else 0.0
    return {"domain": row["domain"], "reg": reg, "page_ok": html is not None,
            "http_status": status, **{f: v.get(f) for f in FEATURES}}


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main(csv_path, tag):
    rows = pd.read_csv(csv_path).to_dict("records")
    with ThreadPoolExecutor(WORKERS) as ex:
        out = list(ex.map(one, rows))
    df = pd.DataFrame(out)
    X = df[FEATURES].astype(float)
    X = X.replace([np.inf, -np.inf], np.nan)
    Xi = imp.transform(X)
    Xs = sc.transform(Xi)
    preds = {}
    for name, m in models.items():
        p = m.predict_proba(Xs if name in SCALED else Xi)[:, list(m.classes_).index(0)]
        preds[name] = (p > 0.5).astype(int)
    vote = (sum(preds[n] for n in preds) > 3).astype(int)
    n = len(df)
    for name, yh in [("Random Forest", preds["Random Forest"]), ("majority_vote", vote)]:
        k = int(yh.sum())
        lo, hi = wilson(k, n)
        print(f"{tag} {name:14s} flagged {k}/{n} = {k/n:.3%}  (95% CI {lo:.3%} to {hi:.3%})")
    print(f"{tag} page fetch ok: {int(df.page_ok.sum())}/{n}")
    df["flagged_vote"] = vote
    df.to_csv(f"out/arm_{tag}.csv", index=False)
    json.dump({"arm": tag, "n": n, "flagged_rf": int(preds["Random Forest"].sum()),
               "flagged_vote": int(vote.sum()),
               "fpr_rf": float(preds["Random Forest"].mean()), "fpr_vote": float(vote.mean()),
               "page_ok": int(df.page_ok.sum())},
              open(f"out/arm_{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
