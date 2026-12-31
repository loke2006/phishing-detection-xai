"""Train the shipped model (feature set A) and export the three pickles.

Feature set A, in the exact order the backend serves them.

reg_len and reg_label_len are deliberately absent. They taught the model that
a short domain label is phishing, because the training legitimate domains are
long and the phishing ones are short, which is the url_length artefact
reproduced at the registrable domain: google.com and github.com both have a
six-character label. Dropping them costs recall and removes the artefact.
  URL (1), page DOM facts (2), registrable-domain RDAP (3), DNS (7),
  registrable-domain spelling (6), missing-value indicator (1).

Trained on the 20,000-row stratified PhiUSIIL draw (seed 42) enriched with the
live RDAP and DNS evidence in work/. The RBF SVM and the KNN are fitted on a
stratified subsample (SUBSAMPLE rows) because a full RBF kernel matrix does not
fit in this machine's memory; every other model sees all training rows. Scored on the fixed 1,300-URL live test
set so the paper's numbers come from the same artefacts that ship.

Writes backend/model/{trained_models,imputer,scaler}.pkl and out/ship_metrics.json.
"""
import json
import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import sys
sys.path.insert(0, "..")
from backend.model.gapfill import GapImputer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
D = Path("work")
OUT = Path("out")
OUT.mkdir(exist_ok=True)
MODEL_DIR = Path("../backend/model")

rdap = json.loads((D / "rdap_store.json").read_text())
dns = json.loads((D / "dns_store.json").read_text())

tr = pd.read_csv(D / "train20k.csv")

# ---------------------------------------------------------------- label noise
# Aggregating a URL to its registrable domain turns phishing URLs hosted on
# legitimate platforms into phishing-labelled popular domains: a phishing page
# on firebaseapp.com becomes "firebaseapp.com is phishing", and google.com
# itself appears in the phishing class through its redirect URLs. The label was
# a property of the URL, not of the domain, so those rows cannot teach a
# domain-level model anything true. Drop them and say how many.
TRanco = None
_pl = Path("/tmp/lists/tranco-1m.csv")
if _pl.exists():
    _t = pd.read_csv(_pl, header=None, names=["rank", "domain"])
    _popular = set(_t.domain.str.lower())
    _mask = (tr.label == 0) & tr.reg.str.lower().isin(_popular)
    print(f"label-noise filter: dropping {int(_mask.sum())} phishing rows whose registrable "
          f"domain is in the Tranco top-1M ({int(_mask.sum())/max(1,(tr.label==0).sum()):.1%} "
          f"of the phishing class)")
    tr = tr[~_mask].reset_index(drop=True)
else:
    print("label-noise filter: Tranco list not found, no rows dropped")
te = pd.read_csv(D / "test_base.csv")
pred = pd.read_csv("data/predictions.csv").merge(te[["uid", "reg"]], on="uid", how="left")

CHEAP_TLD = {"xyz", "top", "shop", "site", "online", "club", "live", "info", "biz", "icu",
             "cam", "rest", "fun", "store", "vip", "work", "link", "click", "buzz",
             "monster", "sbs", "cf", "gq", "tk", "ml", "ga", "support", "fit", "cyou"}

FEATURES = [
    # URL
    "https_enabled",
    # page DOM facts
    "has_external_form_submit", "iframe_count",
    # registrable domain, RDAP
    "domain_age_days", "days_to_expiry", "rdap_available",
    # registrable domain, DNS
    "dns_a_count", "dns_has_mx", "dns_status_ok", "dns_status_nodata",
    "dns_status_nxdomain", "dns_status_servfail", "dns_status_error",
    # registrable domain, spelling (no length features: see the note below)
    "reg_digit_count", "reg_hyphen_count", "reg_tld_cheap", "reg_punycode",
    # missing-data indicator
    "domain_age_missing",
]

SCALED = {"KNN", "SVM", "Logistic Regression", "Stacking"}

# The two models whose training cost grows with the square of the rows.
SUBSAMPLED = {"KNN", "SVM"}
SUBSAMPLE = 6000


def domain_block(reg):
    r = rdap.get(f"reg:{reg}") or rdap.get(reg) or {}
    d = dns.get(reg) or {}
    status = d.get("a_status")
    return {
        "domain_age_days": r.get("age_days"),
        "days_to_expiry": r.get("days_to_expiry"),
        "rdap_available": 1.0 if r.get("ok") else 0.0,
        "dns_a_count": d.get("a_count"),
        "dns_has_mx": d.get("has_mx"),
        "dns_status_ok": 1.0 if status == "ok" else 0.0,
        "dns_status_nodata": 1.0 if status == "nodata" else 0.0,
        "dns_status_nxdomain": 1.0 if status == "nxdomain" else 0.0,
        "dns_status_servfail": 1.0 if status == "servfail" else 0.0,
        "dns_status_error": 1.0 if status in ("timeout", "blocked", "http_error", "refused") else 0.0,
    }


def lex_block(reg):
    reg = str(reg or "")
    label = reg.split(".")[0] if reg else ""
    tld = reg.rsplit(".", 1)[-1] if "." in reg else ""
    return {
        "reg_len": len(reg) if reg else None,
        "reg_label_len": len(label) if label else None,
        "reg_digit_count": sum(c.isdigit() for c in label),
        "reg_hyphen_count": label.count("-"),
        "reg_tld_cheap": 1.0 if tld in CHEAP_TLD else 0.0,
        "reg_punycode": 1.0 if "xn--" in reg else 0.0,
    }


dom_tr = pd.DataFrame([domain_block(r) for r in tr.reg])
lex_tr = pd.DataFrame([lex_block(r) for r in tr.reg])
dom_te = pd.DataFrame([domain_block(r) for r in pred.reg])
lex_te = pd.DataFrame([lex_block(r) for r in pred.reg])

Xtr = pd.concat([tr, dom_tr, lex_tr], axis=1)
Xte = pd.concat([pred[[f"feat_{f}" for f in ["has_external_form_submit", "iframe_count",
                                            "https_enabled"]]].reset_index(drop=True),
                 dom_te.reset_index(drop=True), lex_te.reset_index(drop=True)], axis=1)
Xte.columns = ["has_external_form_submit", "iframe_count", "https_enabled"] + \
    list(dom_te.columns) + list(lex_te.columns)
for X in (Xtr, Xte):
    X["domain_age_missing"] = X.domain_age_days.isna().astype(float)
    # cap the two open-ended age features: the phishing signal is "young", and
    # leaving the top end open let the trees read a 29-year-old domain as bad
    X["domain_age_days"] = X["domain_age_days"].clip(upper=3650)
    X["days_to_expiry"] = X["days_to_expiry"].clip(-365, 3650)

Xtr = Xtr[FEATURES].astype(float)
Xte = Xte[FEATURES].astype(float)

ytr = (tr.label == 1).astype(int).values        # 1 = legitimate (training convention)
y = (pred.label == 0).astype(int).values        # 1 = phishing (test convention)
src = pred.source.values

Xa, Xb, ya, yb = train_test_split(Xtr, ytr, test_size=0.20, random_state=42, stratify=ytr)
imp = GapImputer().fit(Xa)
sc = StandardScaler().fit(imp.transform(Xa))

models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(kernel="rbf", probability=True, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
}

val = {}
_rng = np.random.RandomState(7)
sub_idx = None
for name, m in models.items():
    Xi = sc.transform(imp.transform(Xa)) if name in SCALED else imp.transform(Xa)
    ya_fit = ya
    if name in SUBSAMPLED:
        if sub_idx is None:
            per_class = SUBSAMPLE // 2
            parts = []
            for cls in (0, 1):
                pool = np.flatnonzero(ya == cls)
                parts.append(_rng.choice(pool, size=min(per_class, len(pool)), replace=False))
            sub_idx = np.sort(np.concatenate(parts))
        Xi = Xi[sub_idx]
        ya_fit = ya[sub_idx]
    m.fit(Xi, ya_fit)
    Xv = sc.transform(imp.transform(Xb)) if name in SCALED else imp.transform(Xb)
    p = m.predict_proba(Xv)[:, list(m.classes_).index(0)]
    yh = (p > 0.5).astype(int)
    val[name] = {"accuracy": float((yh == (1 - yb)).mean()),
                 "phishing_recall": float((yh[yb == 0] == 1).mean()),
                 "fpr": float((yh[yb == 1] == 1).mean()),
                 "auc": float(roc_auc_score((yb == 0).astype(int), p)), "n": int(len(yb))}
    print(f"{name:22s} val acc {val[name]['accuracy']:.4f} recall {val[name]['phishing_recall']:.4f} "
          f"fpr {val[name]['fpr']:.4f} auc {val[name]['auc']:.4f}", flush=True)

stack = StackingClassifier(
    estimators=[("knn", KNeighborsClassifier(n_neighbors=5)),
                ("svm", SVC(kernel="rbf", probability=True, random_state=42)),
                ("rf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))],
    final_estimator=LogisticRegression(max_iter=2000), cv=5, n_jobs=-1)
_stack_idx = sub_idx if sub_idx is not None else np.arange(len(ya))
stack.fit(sc.transform(imp.transform(Xa))[_stack_idx], ya[_stack_idx])
p = stack.predict_proba(sc.transform(imp.transform(Xb)))[:, list(stack.classes_).index(0)]
yh = (p > 0.5).astype(int)
models["Stacking"] = stack
val["Stacking"] = {"accuracy": float((yh == (1 - yb)).mean()),
                   "phishing_recall": float((yh[yb == 0] == 1).mean()),
                   "fpr": float((yh[yb == 1] == 1).mean()),
                   "auc": float(roc_auc_score((yb == 0).astype(int), p)), "n": int(len(yb))}
print(f"{'Stacking':22s} val acc {val['Stacking']['accuracy']:.4f} "
      f"recall {val['Stacking']['phishing_recall']:.4f} fpr {val['Stacking']['fpr']:.4f}", flush=True)

# holdout probabilities for the calibration section
_rf = models["Random Forest"]
_pv = _rf.predict_proba(imp.transform(Xb))[:, list(_rf.classes_).index(0)]
json.dump({"p": _pv.tolist(), "y": (1 - yb).tolist()}, open(OUT / "val_probs_C_shipped.json", "w"))

Xte_i = imp.transform(Xte)
Xte_s = sc.transform(Xte_i)
probs, preds = {}, {}
for name, m in models.items():
    p = m.predict_proba(Xte_s if name in SCALED else Xte_i)[:, list(m.classes_).index(0)]
    probs[name] = p
    preds[name] = (p > 0.5).astype(int)
votes = sum(preds[n] for n in models)
vote = (votes > 3).astype(int)


def block(yh):
    ph, legit = y == 1, y == 0
    bare = legit & (src == "tranco")
    www = legit & (src == "tranco_www")
    page_ok = pred.page_ok.values
    lookups = page_ok & pred.dns_ok.values & pred.rdap_ok.values & (pred.tls_status.values == "verified")
    return {"n": int(len(yh)),
            "recall_all_700": float((yh[ph] == 1).mean()),
            "recall_reachable": float((yh[ph & page_ok] == 1).mean()),
            "fpr_bare": float((yh[bare] == 1).mean()),
            "fpr_www": float((yh[www] == 1).mean()),
            "accuracy_all": float((yh == y).mean()),
            "accuracy_all_lookups_ok": float((yh[lookups] == y[lookups]).mean()),
            "n_all_lookups_ok": int(lookups.sum()),
            "flips_bare_vs_www": int((yh[bare] != yh[www]).sum())}


live = {name: block(preds[name]) for name in preds}
live["majority_vote"] = block(vote)

rf = models["Random Forest"]
groups = {"page": ["has_external_form_submit", "iframe_count"],
          "domain": [f for f in FEATURES if f.startswith(("domain_age", "days_to", "rdap_", "dns_"))],
          "lexical": [f for f in FEATURES if f.startswith("reg_")],
          "transport": ["https_enabled"]}
mass = pd.Series(0.0, index=FEATURES)
share = {g: 0.0 for g in groups}
if not os.environ.get("NO_SHAP"):
    expl = shap.TreeExplainer(rf)
    sv = expl.shap_values(Xte_i, check_additivity=False)
    if isinstance(sv, list):
        sv = sv[list(rf.classes_).index(0)]
    if sv.ndim == 3:
        sv = sv[:, :, list(rf.classes_).index(0)]
    mass = pd.Series(np.abs(sv).mean(axis=0), index=FEATURES)
    share = {g: float(mass[f].sum() / mass.sum()) for g, f in groups.items()}

MODEL_DIR.mkdir(parents=True, exist_ok=True)
joblib.dump(models, MODEL_DIR / "trained_models.pkl")
joblib.dump(imp, MODEL_DIR / "imputer.pkl")
joblib.dump(sc, MODEL_DIR / "scaler.pkl")

import sklearn
out = {"features": FEATURES, "feature_order_note": "served in this order by backend/model/predictor.py",
       "training_rows": int(len(Xtr)), "training_source": "PhiUSIIL (UCI 967) stratified 20,000-row draw, seed 42, live RDAP+DNS enrichment",
       "sklearn_version": sklearn.__version__, "validation": val, "live": live,
       "shap_mass_share": share, "shap_mass_abs": {f: float(v) for f, v in mass.items()},
       "test_set": {"n": 1300, "phishing": 700, "legit": 600}}
out["subsample"] = {"models": sorted(SUBSAMPLED), "rows": int(SUBSAMPLE),
                    "training_rows": int(len(Xa)), "seed": 7}
json.dump(out, open(OUT / "ship_metrics_20k.json", "w"), indent=1)
pd.DataFrame({"uid": pred.uid, **{f"pred_{k}": v for k, v in preds.items()},
              "pred_vote": vote, **{f"prob_{k}": v for k, v in probs.items()}}).to_csv(
    OUT / "ship_test_predictions_20k.csv", index=False)

print()
print(json.dumps({"live": live["majority_vote"], "rf": live["Random Forest"],
                  "shap_share": share}, indent=1))
print("wrote", MODEL_DIR, "and", OUT / "ship_metrics.json")
