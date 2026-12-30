#!/usr/bin/env python3
"""Retrain the shipped 16-feature pipeline on an external training file and score it on the
identical live test set.

This is the script behind the "old, real file" column of the before/after table. That column
is trained on the author's original backend-aligned training file (5,000 rows, 16 features
plus a label) rather than on a reconstructed draw from PhiUSIIL, so it reproduces the shipped
model instead of standing in for it.

Protocol, identical to train_and_score.py so the two columns are comparable:
  stratified 80/20 split, seed 42
  median imputer fitted on the training half only
  StandardScaler for KNN, SVM, Logistic Regression and Stacking
  the same six models and hyperparameters
  majority vote across the six, Random Forest as the tie-break
  decision threshold 0.5 on P(legitimate), so p < 0.5 means phishing

Inputs
  --train-csv     the training file. Must carry the 16 feature columns below plus `label`.
  --predictions   the per-URL dump for the 1,300-URL live test set, default data/predictions.csv
                  (uid, source, label, the feat_* columns). Committed on this branch.
Output
  --out           metrics JSON, default out/metrics_real_training.json

Usage, from the evaluation/ directory:

    python code/train_real_file.py --train-csv C:\\path\\to\\backend_aligned_final_5000.csv

Sanity check on success: Random Forest validation accuracy is 0.9910, the paper's
in-distribution headline, and the live block matches metrics_fixed.json retrained.B_old.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

FEATS = ["url_length", "dot_count", "digit_count", "suspicious_keyword_count",
         "has_external_form_submit", "hidden_input_signal", "javascript_count", "iframe_count",
         "domain_age_days", "resolved_ip_missing", "domain_age_missing",
         "registration_data_available", "https_enabled", "certificate_valid",
         "certificate_valid_missing", "certificate_expiry_date_missing"]
MODELS = ["KNN", "SVM", "Logistic Regression", "Random Forest", "Decision Tree", "Stacking"]
SCALED = {"KNN", "SVM", "Logistic Regression", "Stacking"}


def build_models():
    m = {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="rbf", probability=True, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }
    stack = StackingClassifier(
        estimators=[("knn", KNeighborsClassifier(n_neighbors=5)),
                    ("svm", SVC(kernel="rbf", probability=True, random_state=42)),
                    ("rf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))],
        final_estimator=LogisticRegression(max_iter=2000), cv=5, n_jobs=-1)
    m["Stacking"] = stack
    return m


def block(y, h, mask, name):
    yy, hh = y[mask], h[mask]
    tp = int(((yy == 1) & (hh == 1)).sum())
    fp = int(((yy == 0) & (hh == 1)).sum())
    tn = int(((yy == 0) & (hh == 0)).sum())
    fn = int(((yy == 1) & (hh == 0)).sum())
    n = tp + fp + tn + fn
    return {"name": name, "n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": (tp + tn) / n if n else None,
            "phishing_recall": tp / (tp + fn) if (tp + fn) else None,
            "fpr": fp / (fp + tn) if (fp + tn) else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train-csv", required=True, help="training file: 16 features plus label")
    ap.add_argument("--predictions", default="data/predictions.csv",
                    help="per-URL dump for the 1,300-URL live test set")
    ap.add_argument("--out", default="out/metrics_real_training.json")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.20)
    args = ap.parse_args()

    train_path = Path(args.train_csv)
    pred_path = Path(args.predictions)
    if not train_path.exists():
        sys.exit(f"no training file at {train_path}")
    if not pred_path.exists():
        sys.exit(f"no per-URL dump at {pred_path}. It is committed at "
                 f"evaluation/data/predictions.csv on this branch; run from evaluation/.")

    d = pd.read_csv(train_path)
    missing = [c for c in FEATS + ["label"] if c not in d.columns]
    if missing:
        sys.exit(f"{train_path} is missing {len(missing)} column(s): {', '.join(missing)}\n"
                 f"expected the 16 shipped features plus label")
    pred = pd.read_csv(pred_path)
    feat_cols = [f"feat_{f}" for f in FEATS]
    missing = [c for c in feat_cols + ["label", "source", "domain"] if c not in pred.columns]
    if missing:
        sys.exit(f"{pred_path} is missing {len(missing)} column(s): {', '.join(missing)}")

    X = d[FEATS].astype(float)
    y = d["label"].astype(int).values            # 1 = legitimate, the file's convention
    XT = pred[feat_cols].rename(columns=lambda c: c[5:]).astype(float)
    y_test = (pred["label"] == 0).astype(int).values   # 1 = phishing, for the live blocks

    print(f"training file {train_path}: {len(d):,} rows, "
          f"{int((y == 0).sum()):,} phishing / {int((y == 1).sum()):,} legitimate")
    print(f"live test set {pred_path}: {len(pred):,} rows\n")

    Xa, Xb, ya, yb = train_test_split(X, y, test_size=args.test_size,
                                      random_state=args.seed, stratify=y)
    imp = SimpleImputer(strategy="median").fit(Xa)
    sc = StandardScaler().fit(imp.transform(Xa))

    val, fitted = {}, {}
    for name, m in build_models().items():
        Xi = sc.transform(imp.transform(Xa)) if name in SCALED else imp.transform(Xa)
        m.fit(Xi, ya)
        fitted[name] = m
        Xv = sc.transform(imp.transform(Xb)) if name in SCALED else imp.transform(Xb)
        p = m.predict_proba(Xv)[:, list(m.classes_).index(1)]
        val[name] = {"accuracy": float((p.round() == yb).mean()),
                     "auc": float(roc_auc_score(yb, p))}

    probs = {}
    for name, m in fitted.items():
        Xi = sc.transform(imp.transform(XT)) if name in SCALED else imp.transform(XT)
        probs[name] = m.predict_proba(Xi)[:, list(m.classes_).index(1)]   # P(legitimate)
    votes = sum((probs[n] < 0.5).astype(int) for n in MODELS)
    probs["majority_vote"] = (votes > 3).astype(int)

    full = (pred["page_ok"] & pred["rdap_ok"] & pred["dns_ok"]
            & (pred["tls_status"] == "verified")).values
    MASKS = {"all_phishing": (pred["label"] == 0).values,
             "phishtank": (pred["source"] == "phishtank").values,
             "openphish": (pred["source"] == "openphish").values,
             "reachable_phishing": ((pred["label"] == 0) & pred["page_ok"]).values,
             "fpr_bare": (pred["source"] == "tranco").values,
             "fpr_www": (pred["source"] == "tranco_www").values,
             "all_lookups_ok": full,
             "pooled_bare": ((pred["label"] == 0) | (pred["source"] == "tranco")).values}

    out = {"training_file": str(train_path), "n_train": int(len(d)),
           "seed": args.seed, "validation": val, "blocks": {}}
    for name in MODELS + ["majority_vote"]:
        yh = ((probs[name] < 0.5).astype(int) if name != "majority_vote" else probs[name])
        out["blocks"][name] = {k: block(y_test, yh, np.asarray(m), k) for k, m in MASKS.items()}

    bi = pred.index[pred["source"] == "tranco"].to_numpy()
    wi = pred.index[pred["source"] == "tranco_www"].to_numpy()
    from scipy import stats as _st
    for name in MODELS + ["majority_vote"]:
        yh = ((probs[name] < 0.5).astype(int) if name != "majority_vote" else probs[name])
        n01 = int(((yh[bi] == 0) & (yh[wi] == 1)).sum())
        n10 = int(((yh[bi] == 1) & (yh[wi] == 0)).sum())
        mp = (float(_st.chi2.sf((abs(n01 - n10) - 1) ** 2 / (n01 + n10), 1))
              if n01 + n10 else None)
        out["blocks"][name]["www_paired"] = {
            "mcnemar_p": mp,
            "flips": int((yh[bi] != yh[wi]).sum()),
            "bare_phish_www_legit": int(((yh[bi] == 1) & (yh[wi] == 0)).sum()),
            "bare_legit_www_phish": int(((yh[bi] == 0) & (yh[wi] == 1)).sum()),
            "fpr_bare": float(yh[bi].mean()), "fpr_www": float(yh[wi].mean())}

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(outp, "w"), indent=1, default=str)

    print("validation, held out from the training file:")
    for m in MODELS:
        print(f"  {m:20s} acc {val[m]['accuracy']:.4f}  auc {val[m]['auc']:.4f}")
    if val["Random Forest"]["accuracy"] < 0.60:
        print("  NOTE: accuracy far below the paper's 0.9910. Check that this is the 16-feature "
              "backend-aligned file and not a raw PhiUSIIL CSV.")
    rf = out["blocks"]["Random Forest"]
    print("\nlive test set, Random Forest, trained on that file:")
    for k in ["all_phishing", "reachable_phishing", "fpr_bare", "fpr_www",
              "all_lookups_ok", "pooled_bare", "phishtank", "openphish"]:
        v = rf[k]
        rec = "n/a" if v["phishing_recall"] is None else f"{100 * v['phishing_recall']:.1f}%"
        fpr = "n/a" if v["fpr"] is None else f"{100 * v['fpr']:.1f}%"
        print(f"  {k:20s} n {v['n']:4d}  acc {v['accuracy']:.4f}  recall {rec:>6}  fpr {fpr:>6}")
    print(f"  verdict flips bare vs www: {rf['www_paired']['flips']}/300 (Random Forest), "
          f"{out['blocks']['majority_vote']['www_paired']['flips']}/300 (majority vote)")
    print(f"\nwrote {outp}")


if __name__ == "__main__":
    main()
