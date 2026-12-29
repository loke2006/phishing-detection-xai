"""Stage C: build the 16 features from the collected lookups, run the six served
models, and compute the live metrics.

Uses backend/model/predictor.py (build_feature_vector + predict) so the feature
vector and the model inputs are exactly what the FastAPI backend builds.

Writes out/predictions.csv and out/metrics.json.
"""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from common import ROOT, jsonl_read, nan_to_none

from backend.model.predictor import FEATURES, build_feature_vector, predict  # noqa: E402

OUT = ROOT / "out"
MODELS = ["KNN", "SVM", "Logistic Regression", "Random Forest", "Decision Tree", "Stacking"]


def domain_features_for(rec, rdap):
    host = rec.get("host") or ""
    r = rdap.get(host, {})
    ok = bool(r.get("ok"))
    return {
        "domain_name": host,
        "resolved_ip": rec.get("resolved_ip"),
        "domain_age_days": r.get("domain_age_days") if ok else None,
        "registration_date": r.get("registration_date") if ok else None,
        "expiration_date": r.get("expiration_date") if ok else None,
        "registration_data_available": ok,
    }


def build_rows():
    net = {r["uid"]: r for r in jsonl_read(OUT / "net.jsonl")}
    rdap = json.loads((OUT / "rdap.json").read_text()) if (OUT / "rdap.json").exists() else {}
    test = list(csv.DictReader(open(ROOT / "data" / "testset.csv", newline="")))

    rows, missing = [], []
    for t in test:
        rec = net.get(t["uid"])
        if rec is None:
            missing.append(t["uid"])
            continue
        df_ = domain_features_for(rec, rdap)
        fv = build_feature_vector(rec["url_features"], rec["html_features"] or {},
                                  df_, rec["ssl_features"])
        fv = nan_to_none(fv)
        p = predict({k: (np.nan if v is None else v) for k, v in fv.items()})
        if not p.get("available"):
            raise SystemExit(f"predictor unavailable: {p.get('error')}")
        per = {m["model"]: m for m in p["models"]}
        row = {
            "uid": t["uid"], "source": t["source"], "url": t["url"],
            "label": int(t["label"]), "host": rec.get("host"),
            "domain": t.get("domain", ""), "final_url": rec.get("final_url"),
            "page_ok": rec["page_ok"], "http_status": rec.get("http_status"),
            "page_error": rec.get("page_error"),
            "dns_ok": bool(rec.get("resolved_ip")),
            "rdap_ok": bool(rdap.get(rec.get("host"), {}).get("ok")),
            "rdap_status": rdap.get(rec.get("host"), {}).get("status"),
            "tls_status": rec["ssl_features"].get("certificate_check_status"),
            "verdict": p["verdict"], "phishing_votes": p["phishing_votes"],
            "mean_phishing_prob": p["phishing_probability"],
        }
        row.update({f"feat_{k}": v for k, v in fv.items()})
        for m in MODELS:
            row[f"pred_{m}"] = 1 if per[m]["prediction"] == "PHISHING" else 0  # 1 = says phishing
            row[f"prob_{m}"] = per[m]["phishing_probability"]
        rows.append(row)
    return rows, missing


def metrics(y, yhat):
    """y, yhat: 1 = phishing (positive class)."""
    tp = int(((y == 1) & (yhat == 1)).sum())
    fp = int(((y == 0) & (yhat == 1)).sum())
    tn = int(((y == 0) & (yhat == 0)).sum())
    fn = int(((y == 1) & (yhat == 0)).sum())
    n = tp + fp + tn + fn
    prec_p = tp / (tp + fp) if tp + fp else float("nan")
    rec_p = tp / (tp + fn) if tp + fn else float("nan")
    prec_l = tn / (tn + fn) if tn + fn else float("nan")
    rec_l = tn / (tn + fp) if tn + fp else float("nan")
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    return {"n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": (tp + tn) / n if n else float("nan"),
            "phishing_precision": prec_p, "phishing_recall": rec_p,
            "legit_precision": prec_l, "legit_recall": rec_l,
            "fpr_legit": fpr}


def block(df, name):
    ytrue = (df.label.values == 0).astype(int)  # 1 = phishing, the positive class
    out = {"subset": name, "n": len(df),
           "n_phishing": int((df.label == 0).sum()), "n_legit": int((df.label == 1).sum())}
    for m in MODELS:
        out[m] = metrics(ytrue, df[f"pred_{m}"].values)
    out["majority_vote"] = metrics(ytrue, (df.verdict == "PHISHING").astype(int).values)
    return out


def main():
    rows, missing = build_rows()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "predictions.csv", index=False)
    print(f"scored {len(df)} URLs, {len(missing)} missing from net.jsonl")
    print(df.groupby("source").size().to_dict())

    res = {"generated_from": str(OUT / "predictions.csv"),
           "models": MODELS,
           "sources": {}}
    for src in ["phishtank", "openphish", "tranco", "tranco_www"]:
        d = df[df.source == src]
        if len(d):
            res["sources"][src] = block(d, src)

    phish = df[df.label == 0]
    legit = df[df.source == "tranco"]
    res["combined"] = {
        "phishing_pooled": block(phish, "phishing (PhishTank + OpenPhish)"),
        "legit_bare_domain": block(legit, "Tranco https://<domain>/"),
        "legit_www": block(df[df.source == "tranco_www"], "Tranco https://www.<domain>/"),
    }
    # pooled balanced view: all phishing vs bare-domain legit
    pooled = pd.concat([phish, legit])
    res["pooled_balanced"] = block(pooled, "pooled: phishing vs Tranco bare")

    # subsets that isolate the information gaps
    res["subsets"] = {}
    for name, mask in {
        "page_fetched": df.page_ok,
        "page_fetched_and_rdap": df.page_ok & df.rdap_ok,
        "all_lookups_ok": df.page_ok & df.rdap_ok & df.dns_ok & (df.tls_status == "verified"),
    }.items():
        d = df[mask]
        if len(d):
            res["subsets"][name] = {"n": int(len(d)),
                                    "n_phishing": int((d.label == 0).sum()),
                                    "n_legit": int((d.label == 1).sum()),
                                    "random_forest": metrics((d.label.values == 0).astype(int), d["pred_Random Forest"].values),
                                    "majority_vote": metrics((d.label.values == 0).astype(int), (d.verdict == "PHISHING").astype(int).values)}

    # www sensitivity on the same domains
    bare = df[df.source == "tranco"].set_index("domain")
    www = df[df.source == "tranco_www"].set_index("domain")
    common_hosts = [h for h in bare.index if h in www.index]
    agree = int((bare.loc[common_hosts, "verdict"].values == www.loc[common_hosts, "verdict"].values).sum())
    res["www_sensitivity"] = {
        "domains": len(common_hosts),
        "verdict_identical": agree,
        "verdict_changed": len(common_hosts) - agree,
        "flagged_phishing_bare": int((bare.loc[common_hosts, "verdict"] == "PHISHING").sum()),
        "flagged_phishing_www": int((www.loc[common_hosts, "verdict"] == "PHISHING").sum()),
        "www_page_ok": int(www.loc[common_hosts, "page_ok"].sum()),
    }

    # information gaps
    gaps = {}
    for src, d in df.groupby("source"):
        gaps[src] = {
            "n": int(len(d)),
            "page_missing": int((~d.page_ok).sum()),
            "dns_missing": int((~d.dns_ok).sum()),
            "rdap_missing": int((~d.rdap_ok).sum()),
            "tls_verified": int((d.tls_status == "verified").sum()),
            "tls_failed": int((d.tls_status == "verification_failed").sum()),
            "tls_unavailable": int((d.tls_status == "unavailable").sum()),
            "not_https": int((d.tls_status == "not_https").sum()),
            "domain_age_missing_feature": int(d.feat_domain_age_missing.fillna(1).sum()),
            "http_status": dict(Counter(str(s) for s in d.http_status.fillna("none"))),
        }
    res["gaps"] = gaps
    # as-served analysis: a browser shows the URL after redirects, so a bare-domain
    # input that redirects to www. is analysed by the extension as www.<domain>.
    def final_host(u):
        try:
            return (__import__("urllib.parse", fromlist=["urlparse"]).urlparse(str(u)).hostname or "").lower()
        except Exception:
            return ""
    t = df[df.source == "tranco"].copy()
    t["final_host"] = t.final_url.map(final_host) if "final_url" in t else ""
    t["redirected_to_www"] = t.apply(
        lambda r: bool(r["final_host"].startswith("www.")) and not str(r["host"]).startswith("www."), axis=1)
    res["as_served"] = {
        "n": int(len(t)),
        "redirected_to_www": int(t.redirected_to_www.sum()),
        "no_www_redirect": int((~t.redirected_to_www).sum()),
        "fpr_random_forest_no_redirect": metrics(
            (t.loc[~t.redirected_to_www, "label"].values == 0).astype(int),
            t.loc[~t.redirected_to_www, "pred_Random Forest"].values),
        "fpr_vote_no_redirect": metrics(
            (t.loc[~t.redirected_to_www, "label"].values == 0).astype(int),
            (t.loc[~t.redirected_to_www, "verdict"] == "PHISHING").astype(int).values),
        "fpr_random_forest_redirected": metrics(
            (t.loc[t.redirected_to_www, "label"].values == 0).astype(int),
            t.loc[t.redirected_to_www, "pred_Random Forest"].values),
    }
    # what separates the two URL forms, in feature space
    feats = ["url_length", "dot_count", "digit_count", "suspicious_keyword_count"]
    res["url_form_features"] = {
        "tranco_bare": {f: float(t[f"feat_{f}"].mean()) for f in feats},
        "tranco_www": {f: float(df[df.source == "tranco_www"][f"feat_{f}"].mean()) for f in feats},
        "phishtank": {f: float(df[df.source == "phishtank"][f"feat_{f}"].mean()) for f in feats},
        "openphish": {f: float(df[df.source == "openphish"][f"feat_{f}"].mean()) for f in feats},
    }

    res["feature_missing_counts"] = {f: int(df[f"feat_{f}"].isna().sum()) for f in FEATURES}
    res["feature_missing_by_source"] = {
        src: {f: int(d[f"feat_{f}"].isna().sum()) for f in FEATURES}
        for src, d in df.groupby("source")}

    (OUT / "metrics.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res["sources"].items()}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
