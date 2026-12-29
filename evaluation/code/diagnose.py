"""Diagnosis: which features carry the shortcut?

Two evidence bases:
  A. Live set (predictions.csv): per-feature class separation, form sensitivity,
     single-feature rules, block ablations trained on PhiUSIIL.
  B. PhiUSIIL training data: same statistics on the training distribution.

Outputs JSON + a readable text dump.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score

OUT = Path("out")
OUT.mkdir(parents=True, exist_ok=True)

pred = pd.read_csv("data/predictions.csv")
FEATS = [c[5:] for c in pred.columns if c.startswith("feat_")]
URLF = ["url_length", "dot_count", "digit_count", "suspicious_keyword_count"]
HTMLF = ["has_external_form_submit", "hidden_input_signal", "javascript_count", "iframe_count"]
DOMF = ["domain_age_days", "resolved_ip_missing", "domain_age_missing", "registration_data_available"]
SSLF = ["https_enabled", "certificate_valid", "certificate_valid_missing", "certificate_expiry_date_missing"]

res = {}
report = []


def say(s=""):
    report.append(s)
    print(s)


# ---------------------------------------------------------------- A. live set
phish = pred[pred.label == 0]
bare = pred[pred.source == "tranco"].set_index("domain")
www = pred[pred.source == "tranco_www"].set_index("domain")
say("=" * 78)
say("A. LIVE SET: per-feature separation, phishing (700) vs Tranco bare (300)")
say("=" * 78)
say(f"{'feature':32s}{'phish mean':>11s}{'legit mean':>11s}{'AUC':>7s}{'best-thr acc':>14s}{'miss ph':>9s}{'miss lg':>9s}")
per_feat = {}
pooled = pd.concat([phish.assign(y=1), pred[pred.source == "tranco"].assign(y=0)])
for f in FEATS:
    pv = phish[f"feat_{f}"].astype(float)
    lv = pred[pred.source == "tranco"][f"feat_{f}"].astype(float)
    # AUC treating "higher = phishing" as the direction; report max(auc,1-auc)
    m = pooled[[f"feat_{f}", "y"]].dropna()
    auc = roc_auc_score(m.y, m[f"feat_{f}"]) if m.y.nunique() == 2 and m[f"feat_{f}"].nunique() > 1 else float("nan")
    dirn = "up" if (auc == auc and auc >= 0.5) else "down"
    auc_abs = max(auc, 1 - auc) if auc == auc else float("nan")
    # best single threshold accuracy on the pooled live set
    best = (float("nan"), float("nan"))
    if m.y.nunique() == 2 and m[f"feat_{f}"].nunique() > 1:
        vals = np.unique(m[f"feat_{f}"].values)
        cands = np.unique(np.concatenate([vals, (vals[:-1] + vals[1:]) / 2]))
        accs = []
        for t in cands:
            for sgn in (1, -1):
                yh = (sgn * m[f"feat_{f}"].values >= sgn * t).astype(int)
                accs.append(((yh == m.y.values).mean(), t, sgn))
        accs.sort(reverse=True)
        best = (accs[0][0], accs[0][1], accs[0][2])
    per_feat[f] = {
        "phish_mean": float(pv.mean()), "legit_mean": float(lv.mean()),
        "phish_median": float(pv.median()), "legit_median": float(lv.median()),
        "auc": None if auc != auc else float(auc), "auc_dir": dirn,
        "auc_abs": None if auc_abs != auc_abs else float(auc_abs),
        "best_threshold": None if best[0] != best[0] else {"acc": best[0], "thr": float(best[1]), "sign": int(best[2])},
        "missing_phish": int(pv.isna().sum()), "missing_legit": int(lv.isna().sum()),
    }
    say(f"{f:32s}{pv.mean():11.3f}{lv.mean():11.3f}{(auc_abs if auc_abs==auc_abs else -1):7.3f}"
        f"{(best[0] if best[0]==best[0] else -1):14.3f}{int(pv.isna().sum()):9d}{int(lv.isna().sum()):9d}")
res["live_per_feature"] = per_feat

say()
say("A2. FORM SENSITIVITY: same 300 domains, https://<d>/ vs https://www.<d>/")
say(f"{'feature':32s}{'bare':>10s}{'www':>10s}{'changed rows':>14s}")
form = {}
for f in FEATS:
    b = bare[f"feat_{f}"].astype(float)
    w = www.loc[bare.index, f"feat_{f}"].astype(float)
    diff = (b.fillna(-999) != w.fillna(-999)).sum()
    form[f] = {"bare_mean": float(b.mean()), "www_mean": float(w.mean()), "rows_changed": int(diff)}
    say(f"{f:32s}{b.mean():10.3f}{w.mean():10.3f}{int(diff):14d}")
res["form_sensitivity"] = form

say()
say("A3. SINGLE-FEATURE RULES vs the shipped Random Forest (pooled: 700 phishing vs 300 bare legit)")
y = pooled.y.values
rf = pooled["pred_Random Forest"].values
say(f"{'rule':46s}{'accuracy':>10s}{'recall_ph':>11s}{'FPR':>8s}")
rules = {}
def score(name, yh):
    tp = ((y == 1) & (yh == 1)).sum(); fp = ((y == 0) & (yh == 1)).sum()
    tn = ((y == 0) & (yh == 0)).sum(); fn = ((y == 1) & (yh == 0)).sum()
    rules[name] = {"accuracy": (tp + tn) / len(y), "recall_phish": tp / (tp + fn) if tp + fn else None,
                   "fpr": fp / (fp + tn) if fp + tn else None}
    say(f"{name:46s}{(tp+tn)/len(y):10.3f}{tp/(tp+fn):11.3f}{fp/(fp+tn):8.3f}")

score("shipped Random Forest (16 features)", rf)
score("shipped majority vote", (pooled.verdict == "PHISHING").astype(int).values)
for f, thr, sgn in [("dot_count", 1.5, 1), ("url_length", 30, 1), ("url_length", 25, 1),
                    ("digit_count", 0.5, 1), ("digit_count", 2.5, 1),
                    ("suspicious_keyword_count", 0.5, 1)]:
    v = pooled[f"feat_{f}"].fillna(0).values
    score(f"{f} {'>=' if sgn>0 else '<='} {thr} (one feature, no training)", (sgn * v >= sgn * thr).astype(int))
res["single_feature_rules"] = rules

# ------------------------------------------------- B. block ablations on PhiUSIIL
say()
say("=" * 78)
say("B. BLOCK ABLATIONS: Random Forest trained on PhiUSIIL subsets, scored on the live set")
say("=" * 78)
full = pd.read_csv("data/PhiUSIIL_Phishing_URL_Dataset.csv", low_memory=False)
KW = ["login", "signin", "verify", "verification", "account", "update", "secure", "security",
      "password", "bank", "confirm", "credential", "wallet", "payment", "recover", "unlock",
      "suspend", "suspended", "alert"]
u = full.URL.fillna("").astype(str)
ul = u.str.lower()
train = pd.DataFrame({
    "url_length": full.URLLength.astype(float),
    "dot_count": u.str.count(r"\.").astype(float),
    "digit_count": u.str.count(r"\d").astype(float),
    "suspicious_keyword_count": sum(ul.str.count(r"\b" + k + r"\b") for k in KW).astype(float),
    "has_external_form_submit": pd.to_numeric(full.HasExternalFormSubmit, errors="coerce"),
    "hidden_input_signal": pd.to_numeric(full.HasHiddenFields, errors="coerce"),
    "javascript_count": pd.to_numeric(full.NoOfJS, errors="coerce"),
    "iframe_count": pd.to_numeric(full.NoOfiFrame, errors="coerce"),
    "label": pd.to_numeric(full.label, errors="coerce"),
})
train["label"] = train.label.astype(int)
# 5000-row stratified draw, same size as the original training set, seed 42
rng = np.random.RandomState(42)
idx = []
for lab, g in train.groupby("label"):
    idx += list(rng.choice(g.index.values, size=int(round(5000 * len(g) / len(train))), replace=False))
train5k = train.loc[sorted(idx)].reset_index(drop=True)
say(f"PhiUSIIL rows: {len(train)}, stratified 5000-row draw: {len(train5k)} "
    f"(phishing {int((train5k.label==0).sum())}, legit {int((train5k.label==1).sum())})")
res["train_sample"] = {"n": int(len(train5k)), "phishing": int((train5k.label == 0).sum()),
                       "legit": int((train5k.label == 1).sum()), "seed": 42}

live = pred.copy()
blocks = {
    "URL shape only (4)": URLF,
    "HTML only (4)": HTMLF,
    "URL + HTML (8)": URLF + HTMLF,
    "no URL shape (HTML+DOMAIN+SSL n/a, 4)": HTMLF,
}
abl = {}
for name, feats in blocks.items():
    Xtr = train5k[feats]
    ytr = (train5k.label == 1).astype(int)  # 1 = legit, matching training convention
    imp = SimpleImputer(strategy="median").fit(Xtr)
    rf_ = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1).fit(imp.transform(Xtr), ytr)
    Xte = live[[f"feat_{f}" for f in feats]].rename(columns={f"feat_{f}": f for f in feats})
    p = rf_.predict(imp.transform(Xte))  # 1 = legit
    yh = (p == 0).astype(int)  # 1 = says phishing
    live["_yh"] = yh
    ph = live[live.label == 0]
    tr_ = live[live.source == "tranco"]
    tw_ = live[live.source == "tranco_www"]
    acc = float((yh == (live.label == 0).astype(int)).mean())
    yha = np.asarray(yh)
    rec = float((yha[ph.index.to_numpy()] == 1).mean())
    fpr_b = float((yha[tr_.index.to_numpy()] == 1).mean())
    fpr_w = float((yha[tw_.index.to_numpy()] == 1).mean())
    flips = int((np.asarray(yh)[tr_.index.to_numpy()] != np.asarray(yh)[tw_.index.to_numpy()]).sum())
    abl[name] = {"features": feats, "live_accuracy": acc, "phish_recall": rec,
                 "fpr_bare": fpr_b, "fpr_www": fpr_w, "flips_bare_vs_www": flips}
    say(f"{name:40s} acc {acc:.3f}  recall {rec:.3f}  FPR bare {fpr_b:.3f}  FPR www {fpr_w:.3f}  flips {abl[name]['flips_bare_vs_www']}/300")
res["block_ablations"] = abl

# per-feature univariate AUC on the training distribution
say()
say("B2. PhiUSIIL training distribution: univariate AUC of each URL-shape feature")
tr_auc = {}
for f in URLF + HTMLF:
    v = train5k[f]
    a = roc_auc_score((train5k.label == 1).astype(int), v.fillna(v.median()))
    tr_auc[f] = {"auc_legit_direction": float(a), "auc_abs": float(max(a, 1 - a)),
                 "phish_mean": float(v[train5k.label == 0].mean()),
                 "legit_mean": float(v[train5k.label == 1].mean())}
    say(f"  {f:28s} AUC {max(a,1-a):.3f}  phish {v[train5k.label==0].mean():9.3f}  legit {v[train5k.label==1].mean():9.3f}")
res["training_univariate"] = tr_auc

# shipped model importances
import joblib
models = joblib.load("./backend/model/trained_models.pkl")
rf_shipped = models["Random Forest"]
imp_ = pd.Series(rf_shipped.feature_importances_, index=FEATS).sort_values(ascending=False)
say()
say("B3. Shipped Random Forest feature_importances_ (16 features, trained on the original 5000)")
impd = {}
for k, v in imp_.items():
    impd[k] = float(v)
    say(f"  {k:32s}{v:.4f}")
res["shipped_rf_importance"] = impd
# correlation of the 4 URL features with the www marker in the training data
say()
say("B4. PhiUSIIL: URL-shape features by 'has www' (the dataset artifact)")
hasw = u.str.contains("://www\.")
for f in URLF:
    say(f"  {f:28s} with-www {train5k[f][hasw[train5k.index]].mean():9.3f}   without {train5k[f][~hasw[train5k.index]].mean():9.3f}")
res["phiusiil_www_artifact"] = {
    "legit_urls_with_www": float(u[full.label == 1].str.contains("://www\.").mean()),
    "phish_urls_with_www": float(u[full.label == 0].str.contains("://www\.").mean()),
    "legit_urls_https": float(u[full.label == 1].str.startswith("https").mean()),
    "phish_urls_https": float(u[full.label == 0].str.startswith("https").mean()),
    "legit_javascript_mean": float(pd.to_numeric(full.NoOfJS[full.label == 1], errors="coerce").mean()),
    "phish_javascript_mean": float(pd.to_numeric(full.NoOfJS[full.label == 0], errors="coerce").mean()),
    "legit_iframe_mean": float(pd.to_numeric(full.NoOfiFrame[full.label == 1], errors="coerce").mean()),
    "phish_iframe_mean": float(pd.to_numeric(full.NoOfiFrame[full.label == 0], errors="coerce").mean()),
    "legit_hidden_mean": float(pd.to_numeric(full.HasHiddenFields[full.label == 1], errors="coerce").mean()),
    "phish_hidden_mean": float(pd.to_numeric(full.HasHiddenFields[full.label == 0], errors="coerce").mean()),
    "legit_extform_mean": float(pd.to_numeric(full.HasExternalFormSubmit[full.label == 1], errors="coerce").mean()),
    "phish_extform_mean": float(pd.to_numeric(full.HasExternalFormSubmit[full.label == 0], errors="coerce").mean()),
}
say(f"  legit URLs containing '://www.': {res['phiusiil_www_artifact']['legit_urls_with_www']:.3f}")
say(f"  legit NoOfJS mean {res['phiusiil_www_artifact']['legit_javascript_mean']:.1f} vs phishing {res['phiusiil_www_artifact']['phish_javascript_mean']:.2f}")

(OUT / "diagnosis.json").write_text(json.dumps(res, indent=1, default=str))
(OUT / "diagnosis.txt").write_text("\n".join(report))
print("\nwrote", OUT)
