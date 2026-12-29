"""Live metrics for A (as shipped), B (old features retrained), B_no_url, C (fixed).
Identical 1,300-URL test set, identical subset definitions as the original harness.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path("out")
D = Path("work")
pred = pd.read_csv("data/predictions.csv")
te = pd.read_csv(D / "test_base.csv")
pred = pred.merge(te[["uid", "reg"]], on="uid", how="left")
dns = json.loads((D / "dns_store.json").read_text())
pred["dns_status"] = pred.reg.map(lambda r: (dns.get(r) or {}).get("a_status"))

long = pd.read_csv(OUT / "test_predictions_long.csv")
MODELS = ["KNN", "SVM", "Logistic Regression", "Random Forest", "Decision Tree", "Stacking"]
meta = json.loads((OUT / "train_sets.json").read_text())

y = (pred.label == 0).astype(int).values  # 1 = phishing


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def block(yh, mask=None, name=""):
    yy, hh = (y, yh) if mask is None else (y[mask], yh[mask])
    tp = int(((yy == 1) & (hh == 1)).sum()); fp = int(((yy == 0) & (hh == 1)).sum())
    tn = int(((yy == 0) & (hh == 0)).sum()); fn = int(((yy == 1) & (hh == 0)).sum())
    n = tp + fp + tn + fn
    acc = (tp + tn) / n if n else None
    rec = tp / (tp + fn) if (tp + fn) else None
    fpr = fp / (fp + tn) if (fp + tn) else None
    lo, hi = wilson(tp + tn, n) if n else (None, None)
    rlo, rhi = wilson(tp, tp + fn) if (tp + fn) else (None, None)
    flo, fhi = wilson(fp, fp + tn) if (fp + tn) else (None, None)
    return {"name": name, "n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn, "accuracy": acc,
            "accuracy_ci": [lo, hi], "phishing_recall": rec, "recall_ci": [rlo, rhi],
            "fpr": fpr, "fpr_ci": [flo, fhi],
            "n_phishing": int((yy == 1).sum()), "n_legit": int((yy == 0).sum())}


def get_pred(setname, model):
    d = long[(long.set == setname) & (long.model == model)].set_index("uid")
    return d.loc[pred.uid, "pred"].values.astype(int)


results = {}
for setname in ["B_old", "B_no_url_shape", "C_fixed", "C_cert"]:
    results[setname] = {}
    for model in MODELS + ["majority_vote"]:
        yh = get_pred(setname, model)
        r = {}
        r["all_phishing"] = block(yh, pred.label == 0, "all collected phishing")
        r["reachable_phishing"] = block(yh, (pred.label == 0) & pred.page_ok,
                                         "phishing reachable at eval")
        r["fpr_bare"] = block(yh, pred.source == "tranco", "Tranco bare")
        r["fpr_www"] = block(yh, pred.source == "tranco_www", "Tranco www")
        full = (pred.page_ok & pred.rdap_ok & pred.dns_ok & (pred.tls_status == "verified")).values
        r["all_lookups_ok"] = block(yh, full, "page+rdap+dns+tls all ok")
        r["page_ok"] = block(yh, pred.page_ok.values, "page fetched")
        r["pooled_bare"] = block(yh, (pred.source.isin(["tranco"])) | (pred.label == 0),
                                 "pooled: 700 phishing vs 300 bare")
        # paired www vs bare on the same 300 domains
        b = pd.DataFrame({"reg": pred[pred.source == "tranco"].reg.values,
                          "y": yh[pred.source == "tranco"]})
        w = pd.DataFrame({"reg": pred[pred.source == "tranco_www"].reg.values,
                          "y": yh[pred.source == "tranco_www"]})
        m = b.merge(w, on="reg", suffixes=("_bare", "_www"))
        n01 = int(((m.y_bare == 0) & (m.y_www == 1)).sum())   # legit bare, phishing with www
        n10 = int(((m.y_bare == 1) & (m.y_www == 0)).sum())
        if n01 + n10:
            chi2 = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
            p = float(stats.chi2.sf(chi2, 1))
        else:
            p = None
        r["www_paired"] = {"domains": int(len(m)), "flips": int((m.y_bare != m.y_www).sum()),
                           "bare_phish_www_legit": n10, "bare_legit_www_phish": n01,
                           "mcnemar_p": p,
                           "fpr_bare": float(m.y_bare.mean()), "fpr_www": float(m.y_www.mean())}
        # DNS status breakdown of false positives on Tranco
        tr = pred[pred.source == "tranco"].copy()
        tr["yh"] = yh[pred.source == "tranco"]
        r["fpr_by_dns_status"] = {k: {"n": int(len(g)), "fpr": float(g.yh.mean())}
                                  for k, g in tr.groupby(tr.dns_status.fillna("none"))}
        results[setname][model] = r

# as-shipped (A) numbers come straight from the original metrics.json
A = json.loads(Path("data/metrics.json").read_text())


def a_block(src, model="Random Forest"):
    m = A["sources"][src][model]
    return {"n": m["n"], "accuracy": m["accuracy"], "fpr": m["fpr_legit"],
            "phishing_recall": m["phishing_recall"]}


as_shipped = {
    "RF": {"phishtank": a_block("phishtank"), "openphish": a_block("openphish"),
           "tranco_bare": a_block("tranco"), "tranco_www": a_block("tranco_www"),
           "all_lookups_ok": A["subsets"]["all_lookups_ok"]["random_forest"],
           "vote_all_lookups_ok": A["subsets"]["all_lookups_ok"]["majority_vote"],
           "vote_tranco_bare": a_block("tranco", "majority_vote"),
           "vote_tranco_www": a_block("tranco_www", "majority_vote"),
           "vote_phishtank": a_block("phishtank", "majority_vote"),
           "vote_openphish": a_block("openphish", "majority_vote")},
    "www_sensitivity": A["www_sensitivity"],
}

# reachability accounting
reach = {
    "phishtank_total": int((pred.source == "phishtank").sum()),
    "phishtank_reachable": int(((pred.source == "phishtank") & pred.page_ok).sum()),
    "openphish_total": int((pred.source == "openphish").sum()),
    "openphish_reachable": int(((pred.source == "openphish") & pred.page_ok).sum()),
    "tranco_total": int((pred.source == "tranco").sum()),
    "tranco_reachable": int(((pred.source == "tranco") & pred.page_ok).sum()),
}
dns_counts = pred.groupby([pred.dns_status.fillna("none"), "source"]).size().unstack(fill_value=0)

# certificate evidence, evaluated on its own (not as part of a model)
cert = {}
for lab, name in [(1, "phishing"), (0, "legit")]:
    d = pred[y == lab]
    cert[name] = {"n": int(len(d)),
                  "https_share": float(d.feat_https_enabled.fillna(0).mean()),
                  "cert_valid_share_of_those_with_tls": float(
                      d.feat_certificate_valid.dropna().mean()) if d.feat_certificate_valid.notna().any() else None,
                  "cert_valid_observed": int(d.feat_certificate_valid.notna().sum())}
cert["auc_certificate_valid"] = float(
    pd.Series(pred.feat_certificate_valid.fillna(pred.feat_certificate_valid.median())).corr(
        pd.Series(y), method="spearman")) if pred.feat_certificate_valid.notna().any() else None

per_source = {}
for setname in ["B_old", "B_no_url_shape", "C_fixed", "C_cert"]:
    per_source[setname] = {}
    for model in MODELS + ["majority_vote"]:
        yh = get_pred(setname, model)
        per_source[setname][model] = {
            src: {"n": int((pred.source == src).sum()),
                  "accuracy": float((yh[pred.source.values == src] == y[pred.source.values == src]).mean())}
            for src in ["phishtank", "openphish", "tranco", "tranco_www"]}

MASKS = {"all_phishing": pred.label == 0, "phishtank": pred.source == "phishtank",
         "openphish": pred.source == "openphish", "fpr_bare": pred.source == "tranco",
         "fpr_www": pred.source == "tranco_www",
         "reachable_phishing": (pred.label == 0) & pred.page_ok,
         "pooled_bare": (pred.label == 0) | (pred.source == "tranco"),
         "all_lookups_ok": (pred.page_ok & pred.rdap_ok & pred.dns_ok
                            & (pred.tls_status == "verified")).values}
_b = pred[pred.source == "tranco"].set_index("domain")
_w = pred[pred.source == "tranco_www"].set_index("domain")
_common = [d for d in _b.index if d in _w.index]
_shipped_www = {
    "domains": int(len(_common)),
    "flips": int((_b.loc[_common, "verdict"].values != _w.loc[_common, "verdict"].values).sum()),
    "rf_flips": int((_b.loc[_common, "pred_Random Forest"].values
                     != _w.loc[_common, "pred_Random Forest"].values).sum())}

ship_rf = pred["pred_Random Forest"].values.astype(int)
ship_vote = (pred.verdict == "PHISHING").values.astype(int)
as_shipped_recomputed = {
    "RF": {k: block(ship_rf, m, k) for k, m in MASKS.items()},
    "vote": {k: block(ship_vote, m, k) for k, m in MASKS.items()},
}
out = {"as_shipped": as_shipped, "as_shipped_recomputed": as_shipped_recomputed, "as_shipped_www_flips": _shipped_www,
       "per_source": per_source, "retrained": results, "training_sets": meta,
       "reachability": reach, "dns_status_counts": dns_counts.to_dict(),
       "certificate_standalone": cert,
       "test_set": {"n": int(len(pred)),
                    "phishing": int((pred.label == 0).sum()),
                    "legit": int((pred.label == 1).sum())}}
json.dump(out, open(OUT / "metrics_fixed.json", "w"), indent=1, default=str)

pd.set_option("display.width", 220)
print("=== C_fixed (Random Forest) ===")
for k, v in results["C_fixed"]["Random Forest"].items():
    if k != "fpr_by_dns_status":
        print(f"  {k:20s}", {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                             for kk, vv in v.items() if kk in ("n", "accuracy", "phishing_recall", "fpr")})
print("\n=== B_old (Random Forest) ===")
for k, v in results["B_old"]["Random Forest"].items():
    if k != "fpr_by_dns_status":
        print(f"  {k:20s}", {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                             for kk, vv in v.items() if kk in ("n", "accuracy", "phishing_recall", "fpr")})
print("\n=== C_fixed majority vote ===")
for k, v in results["C_fixed"]["majority_vote"].items():
    if k != "fpr_by_dns_status":
        print(f"  {k:20s}", {kk: (round(vv, 3) if isinstance(vv, float) else vv)
                             for kk, vv in v.items() if kk in ("n", "accuracy", "phishing_recall", "fpr")})
print("\nwww paired (RF):", {s: results[s]["Random Forest"]["www_paired"] for s in results})
print("\nreach:", reach)
print("dns:", dns_counts.to_string())
print("cert:", cert)
