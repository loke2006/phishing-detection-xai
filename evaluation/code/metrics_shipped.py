"""Metrics for the model that actually ships, in the shape report.py expects.

Reads the shipped model's test predictions (out/ship_test_predictions_20k.csv)
and writes results/metrics_shipped.json, plus a C_shipped entry merged into
results/metrics_fixed.json so the existing report code can read it.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT = Path("out")
RES = Path("results")
D = Path("work")
pred = pd.read_csv("data/predictions.csv").merge(
    pd.read_csv(D / "test_base.csv")[["uid", "reg"]], on="uid", how="left")
ship = pd.read_csv(OUT / "ship_test_predictions_20k.csv")
# predictions.csv already has pred_* columns for the as-shipped model, so the
# shipped model's predictions are merged under their own prefix
ship = ship.rename(columns={c: f"ship_{c}" for c in ship.columns if c != "uid"})
pred = pred.merge(ship, on="uid", how="left")

y = (pred.label == 0).astype(int).values          # 1 = phishing
MODELS = ["KNN", "SVM", "Logistic Regression", "Random Forest", "Decision Tree", "Stacking"]
# The popularity list is not in the repository (it is 22 MB and it is Tranco's to
# distribute), so a clone can recompute the headline table without it and only the
# hosting split needs it. Point TRANCO_LIST at a Tranco top-1M CSV to include that.
_tranco_path = Path(os.environ.get("TRANCO_LIST", "/tmp/lists/tranco-1m.csv"))
if _tranco_path.exists():
    tranco = pd.read_csv(_tranco_path, header=None, names=["rank", "domain"])
    POPULAR = set(tranco.domain.str.lower())
else:
    POPULAR = set()
    print(f"hosting split skipped: no popularity list at {_tranco_path}. "
          f"Set TRANCO_LIST to a Tranco top-1M CSV to compute it.")


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def block(yh, mask, name):
    yy, hh = y[mask], yh[mask]
    tp = int(((yy == 1) & (hh == 1)).sum()); fp = int(((yy == 0) & (hh == 1)).sum())
    tn = int(((yy == 0) & (hh == 0)).sum()); fn = int(((yy == 1) & (hh == 0)).sum())
    n = tp + fp + tn + fn
    lo, hi = wilson(tp + tn, n) if n else (None, None)
    rlo, rhi = wilson(tp, tp + fn) if (tp + fn) else (None, None)
    flo, fhi = wilson(fp, fp + tn) if (fp + tn) else (None, None)
    return {"name": name, "n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": (tp + tn) / n if n else None, "accuracy_ci": [lo, hi],
            "phishing_recall": tp / (tp + fn) if (tp + fn) else None, "recall_ci": [rlo, rhi],
            "fpr": fp / (fp + tn) if (fp + tn) else None, "fpr_ci": [flo, fhi],
            "n_phishing": int((yy == 1).sum()), "n_legit": int((yy == 0).sum())}


MASK = {"all_phishing": pred.label.values == 0,
        "reachable_phishing": (pred.label.values == 0) & pred.page_ok.values,
        "fpr_bare": pred.source.values == "tranco",
        "fpr_www": pred.source.values == "tranco_www",
        "all_lookups_ok": (pred.page_ok & pred.rdap_ok & pred.dns_ok
                           & (pred.tls_status == "verified")).values,
        "page_ok": pred.page_ok.values,
        "pooled_bare": (pred.label.values == 0) | (pred.source.values == "tranco")}

results = {}
for model in MODELS + ["majority_vote"]:
    col = "ship_pred_vote" if model == "majority_vote" else f"ship_pred_{model}"
    yh = pred[col].values.astype(int)
    r = {k: block(yh, m, k) for k, m in MASK.items()}
    b = pd.DataFrame({"reg": pred[pred.source == "tranco"].reg.values, "y": yh[pred.source == "tranco"]})
    w = pd.DataFrame({"reg": pred[pred.source == "tranco_www"].reg.values, "y": yh[pred.source == "tranco_www"]})
    m = b.merge(w, on="reg", suffixes=("_bare", "_www"))
    n01 = int(((m.y_bare == 0) & (m.y_www == 1)).sum())
    n10 = int(((m.y_bare == 1) & (m.y_www == 0)).sum())
    p = float(stats.chi2.sf((abs(n01 - n10) - 1) ** 2 / (n01 + n10), 1)) if n01 + n10 else None
    r["www_paired"] = {"domains": int(len(m)), "flips": int((m.y_bare != m.y_www).sum()),
                       "bare_phish_www_legit": n10, "bare_legit_www_phish": n01, "mcnemar_p": p,
                       "fpr_bare": float(m.y_bare.mean()), "fpr_www": float(m.y_www.mean())}
    results[model] = r

# where the phishing lives - needs the popularity list, so it is skipped without one
hosting = None
if POPULAR:
    ph = pred[pred.label.values == 0].copy()
    ph["popular"] = ph.reg.str.lower().isin(POPULAR)
    vote = pred["ship_pred_vote"].values.astype(int)
    ph["yh"] = vote[pred.label.values == 0]
    hosting = {
        "all": {"n": int(len(ph)), "recall": float(ph.yh.mean())},
        "own_domain": {"n": int((~ph.popular).sum()), "recall": float(ph.yh[~ph.popular].mean())},
        "platform_hosted": {"n": int(ph.popular.sum()), "recall": float(ph.yh[ph.popular].mean())},
        "platform_share_of_phishing": float(ph.popular.mean()),
        "top_platforms": ph[ph.popular].reg.value_counts().head(10).to_dict(),
    }

arms = {}
for tag in ("umbrella", "majestic"):
    p = RES / f"arm_{tag}.json"
    if p.exists():
        arms[tag] = json.loads(p.read_text())

per_source = {}
for m in MODELS + ["majority_vote"]:
    col = "ship_pred_vote" if m == "majority_vote" else f"ship_pred_{m}"
    yh = pred[col].values.astype(int)
    per_source[m] = {src: {"n": int((pred.source == src).sum()),
                           "accuracy": float((yh[pred.source.values == src] == y[pred.source.values == src]).mean())}
                     for src in ("phishtank", "openphish", "tranco", "tranco_www")}

out = {"features": list(pred.filter(like="ship_pred_").columns), "test_set": {"n": int(len(pred))},
       "retrained": {"C_shipped": results},
       "arms": arms, "per_source": {"C_shipped": per_source},
       "training_source": "PhiUSIIL (UCI 967) stratified 20,000-row draw, seed 42, live RDAP+DNS, "
                          "phishing rows on Tranco top-1M domains removed"}
if hosting:
    out["hosting_split"] = hosting
(RES / "metrics_shipped.json").write_text(json.dumps(out, indent=1, default=str))

mf = json.loads((RES / "metrics_fixed.json").read_text())
mf["retrained"]["C_shipped"] = results
if hosting:
    mf["hosting_split"] = hosting
mf.setdefault("per_source", {})["C_shipped"] = per_source
mf["arms"] = arms
(RES / "metrics_fixed.json").write_text(json.dumps(mf, indent=1, default=str))

v = results["majority_vote"]; rf = results["Random Forest"]
print("SHIPPED MODEL (majority vote)")
for k in ("all_phishing", "reachable_phishing", "fpr_bare", "fpr_www", "all_lookups_ok", "pooled_bare"):
    b = v[k]
    print(f"  {k:20s} n={b['n']:4d} recall {b['phishing_recall']} fpr {b['fpr']} acc {b['accuracy']:.4f}")
print(f"  www flips {v['www_paired']['flips']} of {v['www_paired']['domains']}")
if hosting:
    print(f"hosting: own-domain recall {hosting['own_domain']['recall']:.3f} (n={hosting['own_domain']['n']}), "
          f"platform-hosted {hosting['platform_hosted']['recall']:.3f} (n={hosting['platform_hosted']['n']})")
print("arms:", {k: v_["fpr_vote"] for k, v_ in arms.items()})
print("wrote results/metrics_shipped.json and merged C_shipped into metrics_fixed.json")
