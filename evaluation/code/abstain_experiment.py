"""Does the abstention rule cost a correct verdict, and can the domain block flip one?

Frozen shipped pickles only. Nothing is retrained.

  A. the shipped demo page: what the model says with the domain block absent, and
     what it would say with a domain block spliced in.
  B. the 1,300 live rows with the whole RDAP+DNS block masked to missing, against
     the same rows with the block intact.
  C. his exact vector: IP host, RDAP absent, DNS lookup errored (which is what
     triggers the abstention).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

REPO = Path("/workspace/pdx")
sys.path.insert(0, str(REPO))
EV = REPO / "evaluation"
D = EV / "work"

from backend.model.gapfill import GapImputer  # noqa: E402
from backend.model.predictor import FEATURES, SCALED_MODELS, BEST_MODEL, evidence_gap  # noqa: E402

models = joblib.load(REPO / "backend/model/trained_models.pkl")
imputer = joblib.load(REPO / "backend/model/imputer.pkl")
scaler = joblib.load(REPO / "backend/model/scaler.pkl")

DOMAIN_COLS = ["domain_age_days", "days_to_expiry", "rdap_available", "dns_a_count",
               "dns_has_mx", "dns_status_ok", "dns_status_nodata", "dns_status_nxdomain",
               "dns_status_servfail", "dns_status_error"]


def predict_frame(frame):
    """Per-model phishing probabilities for every row, exactly as predictor.predict does."""
    X = frame[FEATURES].replace([np.inf, -np.inf], np.nan)
    Xi = imputer.transform(X)
    Xs = scaler.transform(Xi)
    probs = {}
    for name, model in models.items():
        p = model.predict_proba(Xs if name in SCALED_MODELS else Xi)
        classes = list(model.classes_)
        probs[name] = 1.0 - p[:, classes.index(1)]
    votes = np.sum([(v > 0.5).astype(int) for v in probs.values()], axis=0)
    verdict = np.where(votes > 3, "PHISHING",
                       np.where(votes < 3, "LEGITIMATE",
                                np.where(probs[BEST_MODEL] > 0.5, "PHISHING", "LEGITIMATE")))
    mean = np.mean(list(probs.values()), axis=0)
    return probs, votes, verdict, mean


# ------------------------------------------------------------------ A. demo page
base = {"https_enabled": 0.0, "has_external_form_submit": 1.0, "iframe_count": 0.0,
        "reg_digit_count": 3.0, "reg_hyphen_count": 0.0, "reg_tld_cheap": 0.0,
        "reg_punycode": 0.0, "domain_age_missing": 1.0}
for c in DOMAIN_COLS:
    base[c] = np.nan
# the live backend's own reading of the page: the IP resolves to NXDOMAIN, RDAP has no bootstrap
live = dict(base)
live.update({"rdap_available": 0.0, "dns_status_nxdomain": 1.0, "dns_status_error": 0.0,
             "dns_status_ok": 0.0, "dns_status_nodata": 0.0, "dns_status_servfail": 0.0})
# his reading: the DNS lookup itself errored, which is what trips the abstention
his = dict(live)
his.update({"dns_status_nxdomain": 0.0, "dns_status_error": 1.0})

print("=== A. the shipped demo page ===")
for label, vec in (("domain block absent, DNS says NXDOMAIN (my machine)", live),
                   ("domain block absent, DNS lookup errored (his machine)", his)):
    probs, votes, verdict, mean = predict_frame(pd.DataFrame([vec]))
    print(f"  {label}")
    print(f"    gap: {evidence_gap(vec)}")
    print(f"    {int(votes[0])}/6 {verdict[0]:10s} mean p={mean[0]:.4f}  "
          + " ".join(f"{k}={v[0]:.3f}" for k, v in probs.items()))

pred = pd.read_csv(EV / "data/predictions.csv").merge(
    pd.read_csv(D / "test_base.csv")[["uid", "reg"]], on="uid", how="left")
rdap = json.loads((D / "rdap_store.json").read_text())
dns = json.loads((D / "dns_store.json").read_text())


def domain_block(reg):
    r = rdap.get(f"reg:{reg}") or rdap.get(reg) or {}
    d = dns.get(reg) or {}
    status = d.get("a_status")
    return {"domain_age_days": r.get("age_days"), "days_to_expiry": r.get("days_to_expiry"),
            "rdap_available": 1.0 if r.get("ok") else 0.0,
            "dns_a_count": d.get("a_count"), "dns_has_mx": d.get("has_mx"),
            "dns_status_ok": 1.0 if status == "ok" else 0.0,
            "dns_status_nodata": 1.0 if status == "nodata" else 0.0,
            "dns_status_nxdomain": 1.0 if status == "nxdomain" else 0.0,
            "dns_status_servfail": 1.0 if status == "servfail" else 0.0,
            "dns_status_error": 1.0 if status in ("timeout", "blocked", "http_error", "refused") else 0.0}


dom = pd.DataFrame([domain_block(r) for r in pred.reg])
phish_dom = dom[pred.label.values == 0]
legit_dom = dom[pred.label.values == 1]

print("\n  with a domain block spliced into the live reading:")
for label, block in (
        ("typical phishing domain (median of the 700 phishing rows)", phish_dom[DOMAIN_COLS].median()),
        ("typical legitimate domain (median of the 600 legitimate rows)", legit_dom[DOMAIN_COLS].median()),
        ("young, no mail, resolving", pd.Series({"domain_age_days": 30, "days_to_expiry": 300,
                                                 "rdap_available": 1.0, "dns_a_count": 1, "dns_has_mx": 0,
                                                 "dns_status_ok": 1.0, "dns_status_nodata": 0.0,
                                                 "dns_status_nxdomain": 0.0, "dns_status_servfail": 0.0,
                                                 "dns_status_error": 0.0}))):
    f = dict(live)
    f.update({k: float(v) for k, v in block.items()})
    f["domain_age_missing"] = 1.0 if pd.isna(f.get("domain_age_days")) else 0.0
    probs, votes, verdict, mean = predict_frame(pd.DataFrame([f]))
    print(f"    {label:58s} {int(votes[0])}/6 {verdict[0]:10s} mean p={mean[0]:.4f}")

# ------------------------------------------------- B. mask the block on 1,300 rows
CHEAP_TLD = {"xyz", "top", "shop", "site", "online", "club", "live", "info", "biz", "icu",
             "cam", "rest", "fun", "store", "vip", "work", "link", "click", "buzz",
             "monster", "sbs", "cf", "gq", "tk", "ml", "ga", "support", "fit", "cyou"}


def lex_block(reg):
    reg = str(reg or "")
    label = reg.split(".")[0] if reg else ""
    tld = reg.rsplit(".", 1)[-1] if "." in reg else ""
    return {"reg_digit_count": sum(c.isdigit() for c in label),
            "reg_hyphen_count": label.count("-"),
            "reg_tld_cheap": 1.0 if tld in CHEAP_TLD else 0.0,
            "reg_punycode": 1.0 if "xn--" in reg else 0.0}


lex = pd.DataFrame([lex_block(r) for r in pred.reg])
X = pd.concat([
    pred[["feat_has_external_form_submit", "feat_iframe_count", "feat_https_enabled"]].reset_index(drop=True),
    dom[DOMAIN_COLS].reset_index(drop=True), lex.reset_index(drop=True)], axis=1)
X.columns = ["has_external_form_submit", "iframe_count", "https_enabled"] + DOMAIN_COLS + list(lex.columns)
X["domain_age_missing"] = X.domain_age_days.isna().astype(float)
X["domain_age_days"] = X.domain_age_days.clip(upper=3650)
X["days_to_expiry"] = X.days_to_expiry.clip(-365, 3650)
X = X[FEATURES].astype(float)

fp, fv, fver, fmean = predict_frame(X)
Xm = X.copy()
Xm[DOMAIN_COLS] = np.nan
Xm["domain_age_missing"] = 1.0
mp, mv, mver, mmean = predict_frame(Xm)

y = (pred.label.values == 0).astype(int)          # 1 = phishing
tranco = pred.source.values == "tranco"


def phish_share(mask, verdict):
    return float(np.mean(verdict[mask] == "PHISHING"))


print("\n=== B. 1,300 live rows: full block vs the whole RDAP+DNS block masked ===")
print(f"  recall, 700 phishing : {phish_share(y == 1, fver):.3f} -> {phish_share(y == 1, mver):.3f}")
print(f"  FPR, 300 bare Tranco : {phish_share((y == 0) & tranco, fver):.3f} -> {phish_share((y == 0) & tranco, mver):.3f}")
flips = fver != mver
print(f"  verdicts changed     : {int(flips.sum())} of 1300 "
      f"(phishing->legit {int(((fver=='PHISHING') & (mver=='LEGITIMATE')).sum())}, "
      f"legit->phishing {int(((fver=='LEGITIMATE') & (mver=='PHISHING')).sum())})")

frf, mrf = fp[BEST_MODEL], mp[BEST_MODEL]
decisive = np.abs(frf - 0.5) > 0.4
near = np.abs(frf - 0.5) <= 0.1
print(f"\n  full-block RF decisive (p>0.9 or <0.1): {int(decisive.sum())} rows, "
      f"verdict changed when masked: {int(flips[decisive].sum())}")
print(f"  full-block RF within 0.4-0.6          : {int(near.sum())} rows, "
      f"verdict changed when masked: {int(flips[near].sum())}")
print(f"\n  masked RF probability: p10 {np.percentile(mrf,10):.3f} median {np.median(mrf):.3f} "
      f"p90 {np.percentile(mrf,90):.3f}")
print(f"  masked RF, 700 phishing : median {np.median(mrf[y==1]):.3f}, share >0.5 {np.mean(mrf[y==1] > 0.5):.3f}")
print(f"  masked RF, 300 Tranco   : median {np.median(mrf[(y==0)&tranco]):.3f}, share >0.5 {np.mean(mrf[(y==0)&tranco] > 0.5):.3f}")
print(f"  masked RF, 400 PhishTank: share >0.5 {np.mean(mrf[(y==1)&(pred.source.values=='phishtank')] > 0.5):.3f}")
print(f"  masked RF, 300 OpenPhish: share >0.5 {np.mean(mrf[(y==1)&(pred.source.values=='openphish')] > 0.5):.3f}")
print(f"  masked votes: {dict(zip(*[a.tolist() for a in np.unique(mv, return_counts=True)]))}")
print(f"  full   votes: {dict(zip(*[a.tolist() for a in np.unique(fv, return_counts=True)]))}")

# rows where the vote under masking is split 3/3 or 4/2 -- the cases a margin rule would still abstain on
split = (mv == 3) | (mv == 4)
print(f"\n  masked rows with a 3/3 or 4/2 vote: {int(split.sum())} of 1300; "
      f"of them, verdict agreed with the full block: {int(np.mean(fver[split] == mver[split]) * 100):.0f}%")
print(f"  masked rows with a 5/6 or 6/0 vote: {int(((mv >= 5) | (mv <= 1)).sum())}; "
      f"verdict agreed with the full block: {int(np.mean(fver[(mv >= 5) | (mv <= 1)] == mver[(mv >= 5) | (mv <= 1)]) * 100):.0f}%")

# ------------------------------------------------- C. what a margin rule would do
print("\n=== C. how a rule keyed on the masked evidence would behave ===")
report_phish = mv >= 4
report_legit = mv <= 2
print(f"  masked vote >=4/6 PHISHING: {int(report_phish.sum())} rows; "
      f"the full-block verdict was PHISHING for {np.mean(fver[report_phish]=='PHISHING'):.1%} of them")
print(f"  masked vote <=2/6 PHISHING: {int(report_legit.sum())} rows; "
      f"the full-block verdict was LEGITIMATE for {np.mean(fver[report_legit]=='LEGITIMATE'):.1%} of them")
print(f"  masked vote 3/6 (split)   : {int((mv==3).sum())} rows")
prec = np.mean(y[report_phish] == 1) if report_phish.any() else float('nan')
print(f"  of the rows a >=4/6 masked vote would call PHISHING, {prec:.1%} really are phishing")

# how often does the current rule fire on the 1,300 live rows?
gaps = []
for _, row in X.iterrows():
    gaps.append(evidence_gap({k: (None if pd.isna(v) else v) for k, v in row.items()}) is not None)
gaps = np.array(gaps)
print(f"\n  the rule as written fires on {int(gaps.sum())} of 1,300 live rows "
      f"({int(gaps.sum())/13:.1f}%); of those, {int((y[gaps]==1).sum())} are phishing "
      f"and {int((y[gaps]==0).sum())} legitimate")
