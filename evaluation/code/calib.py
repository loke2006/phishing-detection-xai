"""Calibration pass.

Thresholds are chosen on the held-out validation split (1,000 rows taken from the
training draw, never used in fitting). The live test set is only ever scored.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

OUT = Path("out")
D = Path("work")
MODELS = ["KNN", "SVM", "Logistic Regression", "Random Forest", "Decision Tree", "Stacking"]


def reliability(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    ece = 0.0
    for i in range(bins):
        m = (p > edges[i]) & (p <= edges[i + 1]) if i else (p >= 0) & (p <= edges[1])
        n = int(m.sum())
        if n == 0:
            rows.append({"bin": f"{edges[i]:.1f}-{edges[i+1]:.1f}", "n": 0,
                         "mean_p": None, "frac_pos": None})
            continue
        mp, fp = float(p[m].mean()), float(y[m].mean())
        rows.append({"bin": f"{edges[i]:.1f}-{edges[i+1]:.1f}", "n": n, "mean_p": mp, "frac_pos": fp})
        ece += n / len(p) * abs(mp - fp)
    return rows, float(ece)


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def choose_threshold(p, y):
    """y = 1 for phishing. Returns candidate operating points."""
    ths = np.unique(np.round(np.concatenate([np.linspace(0.01, 0.99, 197), [0.5]]), 4))
    best_j, best_f1, best_acc = None, None, None
    for t in ths:
        yh = (p >= t).astype(int)
        tp = int(((y == 1) & (yh == 1)).sum()); fn = int(((y == 1) & (yh == 0)).sum())
        fp = int(((y == 0) & (yh == 1)).sum()); tn = int(((y == 0) & (yh == 0)).sum())
        tpr = tp / (tp + fn) if tp + fn else 0
        fpr = fp / (fp + tn) if fp + tn else 0
        j = tpr - fpr
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0
        acc = (tp + tn) / len(y)
        for name, val, store in (("youden", j, "best_j"), ("f1", f1, "best_f1"), ("acc", acc, "best_acc")):
            cur = {"threshold": float(t), "tpr": tpr, "fpr": fpr, "j": j, "f1": f1, "accuracy": acc}
            if name == "youden" and (best_j is None or j > best_j["j"]):
                best_j = cur
            if name == "f1" and (best_f1 is None or f1 > best_f1["f1"]):
                best_f1 = cur
            if name == "acc" and (best_acc is None or acc > best_acc["accuracy"]):
                best_acc = cur
    # FPR-constrained: highest TPR with validation FPR <= 0.10
    cons = None
    for t in ths:
        yh = (p >= t).astype(int)
        tp = int(((y == 1) & (yh == 1)).sum()); fn = int(((y == 1) & (yh == 0)).sum())
        fp = int(((y == 0) & (yh == 1)).sum()); tn = int(((y == 0) & (yh == 0)).sum())
        fpr = fp / (fp + tn) if fp + tn else 0
        tpr = tp / (tp + fn) if tp + fn else 0
        if fpr <= 0.10:
            cur = {"threshold": float(t), "tpr": tpr, "fpr": fpr,
                   "accuracy": (tp + tn) / len(y)}
            if cons is None or tpr > cons["tpr"]:
                cons = cur
    return {"youden": best_j, "f1": best_f1, "accuracy": best_acc, "fpr_le_10pct": cons}


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def block(y, yh, mask, name):
    yy, hh = y[mask], yh[mask]
    tp = int(((yy == 1) & (hh == 1)).sum()); fp = int(((yy == 0) & (hh == 1)).sum())
    tn = int(((yy == 0) & (hh == 0)).sum()); fn = int(((yy == 1) & (hh == 0)).sum())
    n = tp + fp + tn + fn
    return {"name": name, "n": n, "accuracy": (tp + tn) / n if n else None,
            "accuracy_ci": list(wilson(tp + tn, n)) if n else None,
            "phishing_recall": tp / (tp + fn) if (tp + fn) else None,
            "recall_ci": list(wilson(tp, tp + fn)) if (tp + fn) else None,
            "fpr": fp / (fp + tn) if (fp + tn) else None,
            "fpr_ci": list(wilson(fp, fp + tn)) if (fp + tn) else None,
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def main():
    pred = pd.read_csv("data/predictions.csv")
    te = pd.read_csv(D / "test_base.csv")
    pred = pred.merge(te[["uid", "reg"]], on="uid", how="left")
    y_test = (pred.label == 0).astype(int).values
    full = (pred.page_ok & pred.rdap_ok & pred.dns_ok & (pred.tls_status == "verified")).values
    masks = {"all_phishing": pred.label == 0, "reachable_phishing": (pred.label == 0) & pred.page_ok,
             "fpr_bare": pred.source == "tranco", "fpr_www": pred.source == "tranco_www",
             "all_lookups_ok": full,
             "pooled_bare": (pred.label == 0) | (pred.source == "tranco")}
    masks = {k: np.asarray(v) for k, v in masks.items()}

    res = {}
    for tag in ["C_fixed", "B_old", "C_cert"]:
        vp = np.array(json.load(open(OUT / f"val_probs_{tag}.json"))["p"])
        vy = np.array(json.load(open(OUT / f"val_probs_{tag}.json"))["y"])  # 1 = phishing
        tp_ = pd.read_csv(OUT / "test_predictions_long.csv")
        d = tp_[(tp_.set == tag) & (tp_.model == "Random Forest")].set_index("uid").loc[pred.uid]
        pt = d["prob"].values.astype(float)
        rel_v, ece_v = reliability(vp, vy)
        rel_t, ece_t = reliability(pt, y_test)
        th = choose_threshold(vp, vy)
        # the shipped operating point and the two candidates
        points = {"default_0.5": 0.5, "validation_youden": th["youden"]["threshold"],
                  "validation_f1": th["f1"]["threshold"],
                  "validation_fpr_le_10pct": (th["fpr_le_10pct"] or {}).get("threshold")}
        at = {}
        for pname, t in points.items():
            if t is None:
                continue
            yh = (pt >= t).astype(int)
            at[pname] = {"threshold": t, **{k: block(y_test, yh, m, k) for k, m in masks.items()}}
        res[tag] = {"validation": {"n": int(len(vy)), "brier": brier(vp, vy), "ece": ece_v,
                                   "reliability": rel_v, "thresholds": th,
                                   "auc": float(__import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(vy, vp))},
                    "test": {"brier": brier(pt, y_test), "ece": ece_t, "reliability": rel_t,
                             "base_rate_phishing": float(y_test.mean())},
                    "operating_points": at}
    json.dump(res, open(OUT / "calibration.json", "w"), indent=1, default=str)

    for tag in res:
        v = res[tag]["validation"]
        print(f"\n=== {tag} ===")
        print(f"validation: n={v['n']} Brier {v['brier']:.4f} ECE {v['ece']:.4f} AUC {v['auc']:.4f}")
        print(f"test:       Brier {res[tag]['test']['brier']:.4f} ECE {res[tag]['test']['ece']:.4f} "
              f"(base rate {res[tag]['test']['base_rate_phishing']:.2f})")
        for k, t in v["thresholds"].items():
            if t:
                print(f"  {k:16s} thr {t['threshold']:.2f}  val TPR {t['tpr']:.3f} FPR {t['fpr']:.3f} acc {t['accuracy']:.3f}")
        for pn, ops in res[tag]["operating_points"].items():
            a = ops["all_phishing"]; b = ops["fpr_bare"]; c = ops["fpr_www"]; f = ops["all_lookups_ok"]
            print(f"  @{pn} thr {ops['threshold']:.2f}: recall(all) {a['phishing_recall']:.3f} "
                  f"FPR bare {b['fpr']:.3f} FPR www {c['fpr']:.3f} 253acc {f['accuracy']:.3f}")


if __name__ == "__main__":
    main()
