"""Build B (old feature set) and C (fixed feature set) on identical training rows,
train the same six models, and score the identical 1,300-URL live test set.

Indicators are computed BEFORE imputation and a per-feature constant check is
reported for every feature set.
"""
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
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

MODELS = ["KNN", "SVM", "Logistic Regression", "Random Forest", "Decision Tree", "Stacking"]
SCALED = {"KNN", "SVM", "Logistic Regression", "Stacking"}

rdap = json.loads((D / "rdap_store.json").read_text())
tls = json.loads((D / "tls_store.json").read_text())
dns = json.loads((D / "dns_store.json").read_text())
tr = pd.read_csv(D / "train_base.csv")
te = pd.read_csv(D / "test_base.csv")
pred = pd.read_csv("data/predictions.csv")
pred = pred.merge(te[["uid", "reg"]], on="uid", how="left")

DNS_CATS = ["ok", "nodata", "nxdomain", "servfail", "refused", "timeout", "blocked", "http_error"]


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
        "dns_status_no_lookup": 1.0 if status is None else 0.0,
    }


def host_rdap(host):
    r = rdap.get(f"host:{host}") or {}
    if not r and host in rdap:
        r = rdap[host]
    return {"domain_age_days_host": r.get("age_days"),
            "rdap_available_host": 1.0 if r.get("ok") else 0.0}


# ------------------------------------------------------------ training matrices
rows_dom = [domain_block(r) for r in tr.reg]
rows_host = [host_rdap(h) for h in tr.host]
dom_tr = pd.DataFrame(rows_dom)
host_tr = pd.DataFrame(rows_host)

B_FEATS = ["url_length", "dot_count", "digit_count", "suspicious_keyword_count",
           "has_external_form_submit", "hidden_input_signal", "javascript_count", "iframe_count",
           "domain_age_days_host", "rdap_available_host", "https_enabled"]
C_FEATS = ["has_external_form_submit", "hidden_input_signal", "javascript_count", "iframe_count",
           "domain_age_days", "days_to_expiry", "rdap_available",
           "dns_a_count", "dns_has_mx", "dns_status_ok", "dns_status_nodata",
           "dns_status_nxdomain", "dns_status_servfail", "dns_status_error",
           "https_enabled"]
B_NOURL = [f for f in B_FEATS if f not in ("url_length", "dot_count", "digit_count",
                                           "suspicious_keyword_count")]

def cert_block(host):
    r = tls.get(host) or {}
    valid = r.get("certificate_valid")
    return {"certificate_valid": None if valid is None else float(valid),
            "certificate_valid_missing": 0.0 if valid is not None else 1.0,
            "certificate_expiry_date_missing":
                0.0 if r.get("certificate_expiry_date") else 1.0,
            "certificate_days_to_expiry": r.get("certificate_days_to_expiry")}


cert_tr = pd.DataFrame([cert_block(h) for h in tr.host])
Xtr_B = pd.concat([tr, host_tr], axis=1)[B_FEATS].astype(float)
Xtr_C = pd.concat([tr, dom_tr], axis=1)[C_FEATS].astype(float)
# indicators computed BEFORE imputation
Xtr_B["domain_age_missing_host"] = Xtr_B["domain_age_days_host"].isna().astype(float)
Xtr_C["domain_age_missing"] = Xtr_C["domain_age_days"].isna().astype(float)
B_FEATS = B_FEATS + ["domain_age_missing_host"]
C_FEATS = C_FEATS + ["domain_age_missing"]
Xtr_B = Xtr_B[B_FEATS]
Xtr_C = Xtr_C[C_FEATS]
CERT_FEATS = ["certificate_valid", "certificate_valid_missing", "certificate_expiry_date_missing"]
Xtr_CC = pd.concat([Xtr_C, cert_tr[CERT_FEATS]], axis=1).astype(float)

ytr = (tr.label == 1).astype(int).values  # 1 = legit (training convention)

# ------------------------------------------------------------ test matrices
TE_B = pred[[f"feat_{f}" for f in
             ["url_length", "dot_count", "digit_count", "suspicious_keyword_count",
              "has_external_form_submit", "hidden_input_signal", "javascript_count",
              "iframe_count", "domain_age_days", "registration_data_available",
              "https_enabled"]]].copy()
TE_B.columns = ["url_length", "dot_count", "digit_count", "suspicious_keyword_count",
                "has_external_form_submit", "hidden_input_signal", "javascript_count",
                "iframe_count", "domain_age_days_host", "rdap_available_host", "https_enabled"]
TE_B["domain_age_missing_host"] = TE_B["domain_age_days_host"].isna().astype(float)
TE_B = TE_B[B_FEATS].astype(float)

dom_te = pd.DataFrame([domain_block(r) for r in pred.reg])
TE_C = pd.concat([pred[[f"feat_{f}" for f in
                        ["has_external_form_submit", "hidden_input_signal",
                         "javascript_count", "iframe_count", "https_enabled"]]].reset_index(drop=True),
                  dom_te.reset_index(drop=True)], axis=1)
TE_C.columns = ["has_external_form_submit", "hidden_input_signal", "javascript_count",
                "iframe_count", "https_enabled"] + list(dom_te.columns)
TE_C["domain_age_missing"] = TE_C["domain_age_days"].isna().astype(float)
TE_C = TE_C[C_FEATS]
TE_CC = pd.concat([TE_C.reset_index(drop=True),
                   pred[["feat_certificate_valid", "feat_certificate_valid_missing",
                         "feat_certificate_expiry_date_missing"]].rename(
                       columns=lambda c: c.replace("feat_", "")).reset_index(drop=True)], axis=1)
TE_CC = TE_CC[C_FEATS + CERT_FEATS].astype(float).astype(float)

# ------------------------------------------------------------ constant check
const = {}
for name, X in [("B_old_features", Xtr_B), ("C_fixed_features", Xtr_C),
                ("C_plus_certificate", Xtr_CC)]:
    const[name] = {f: {"nunique": int(X[f].nunique(dropna=True)),
                       "n_missing": int(X[f].isna().sum()),
                       "constant": bool(X[f].nunique(dropna=True) <= 1)} for f in X.columns}
print("constant check:")
for name, d in const.items():
    cs = [f for f, v in d.items() if v["constant"]]
    print(f"  {name}: {len(cs)} constant features {cs}")
    for f, v in d.items():
        print(f"    {f:28s} nunique {v['nunique']:6d} missing {v['n_missing']:5d}")


def make_models():
    return {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="rbf", probability=True, random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }


def fit_all(X, y, seed=42):
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.20, random_state=seed, stratify=y)
    imp = SimpleImputer(strategy="median").fit(Xa)
    sc = StandardScaler().fit(imp.transform(Xa))
    models, val, valp = {}, {}, {}
    for name, m in make_models().items():
        Xi = sc.transform(imp.transform(Xa)) if name in SCALED else imp.transform(Xa)
        m.fit(Xi, ya)
        models[name] = m
        Xv = sc.transform(imp.transform(Xb)) if name in SCALED else imp.transform(Xb)
        p = m.predict_proba(Xv)[:, list(m.classes_).index(0)]
        yh = (p > 0.5).astype(int)
        valp[name] = p
        val[name] = {"accuracy": float((yh == (1 - yb)).mean()),
                     "phishing_recall": float((yh[yb == 0] == 1).mean()),
                     "fpr": float((yh[yb == 1] == 1).mean()),
                     "auc": float(roc_auc_score((yb == 0).astype(int), p)),
                     "n": int(len(yb))}
    stack = StackingClassifier(
        estimators=[("knn", KNeighborsClassifier(n_neighbors=5)),
                    ("svm", SVC(kernel="rbf", probability=True, random_state=42)),
                    ("rf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1))],
        final_estimator=LogisticRegression(max_iter=2000), cv=5, n_jobs=-1)
    stack.fit(sc.transform(imp.transform(Xa)), ya)
    models["Stacking"] = stack
    p = stack.predict_proba(sc.transform(imp.transform(Xb)))[:, list(stack.classes_).index(0)]
    yh = (p > 0.5).astype(int)
    valp["Stacking"] = p
    val["Stacking"] = {"accuracy": float((yh == (1 - yb)).mean()),
                       "phishing_recall": float((yh[yb == 0] == 1).mean()),
                       "fpr": float((yh[yb == 1] == 1).mean()),
                       "auc": float(roc_auc_score((yb == 0).astype(int), p)), "n": int(len(yb))}
    return models, imp, sc, val, valp, (Xa, Xb, ya, yb)


def predict_all(models, imp, sc, X):
    out = {}
    for name, m in models.items():
        Xi = sc.transform(imp.transform(X)) if name in SCALED else imp.transform(X)
        p = m.predict_proba(Xi)[:, list(m.classes_).index(0)]
        out[name] = {"phishing_probability": p, "prediction": (p > 0.5).astype(int)}
    votes = sum(out[n]["prediction"] for n in MODELS)
    out["majority_vote"] = {"prediction": (votes > 3).astype(int), "votes": votes}
    return out


sets = {}
for tag, Xtr_, Xte_, feats in [("B_old", Xtr_B, TE_B, B_FEATS),
                               ("B_no_url_shape", Xtr_B[B_NOURL + ["domain_age_missing_host"]],
                                TE_B[B_NOURL + ["domain_age_missing_host"]],
                                B_NOURL + ["domain_age_missing_host"]),
                               ("C_fixed", Xtr_C, TE_C, C_FEATS),
                               ("C_cert", Xtr_CC, TE_CC, C_FEATS + CERT_FEATS)]:
    models, imp, sc, val, valp, _ = fit_all(Xtr_, ytr)
    pr = predict_all(models, imp, sc, Xte_)
    joblib.dump({"models": models, "imputer": imp, "scaler": sc, "features": feats},
                OUT / f"model_{tag}.joblib")
    Xa, Xb, ya, yb = _
    json.dump({"p": valp["Random Forest"].tolist(), "y": (1 - yb).tolist()},
              open(OUT / f"val_probs_{tag}.json", "w"))
    json.dump({m: valp[m].tolist() for m in MODELS}, open(OUT / f"val_probs_all_{tag}.json", "w"))
    sets[tag] = {"features": feats, "validation": val, "test_pred": pr}
    print(f"\n{tag}: validation (n=1000 held out from the training rows)")
    for m in MODELS:
        v = val[m]
        print(f"  {m:22s} acc {v['accuracy']:.3f} recall {v['phishing_recall']:.3f} fpr {v['fpr']:.3f} auc {v['auc']:.3f}")

json.dump(const, open(OUT / "constant_check.json", "w"), indent=1)
# stash test predictions
rows = []
for tag, s in sets.items():
    for m in MODELS + ["majority_vote"]:
        for i, uid in enumerate(pred.uid):
            rows.append({"set": tag, "model": m, "uid": uid,
                         "pred": int(s["test_pred"][m]["prediction"][i]),
                         "prob": float(s["test_pred"][m].get("phishing_probability", np.nan)[i])
                         if m != "majority_vote" else np.nan})
pd.DataFrame(rows).to_csv(OUT / "test_predictions_long.csv", index=False)
json.dump({k: {"features": v["features"], "validation": v["validation"]} for k, v in sets.items()},
          open(OUT / "train_sets.json", "w"), indent=1)
print("\nwrote", OUT)
