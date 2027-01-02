"""
Loads the six trained models and predicts whether a website is phishing or
legitimate, then explains the vote.

Expected files in this folder: trained_models.pkl, imputer.pkl, scaler.pkl,
exported by evaluation/code/train_ship.py.

Label convention from training (PhiUSIIL): 0 = Phishing, 1 = Legitimate.

Feature set (the one the paper's results are measured on):

  URL                 https_enabled
  page DOM facts      has_external_form_submit, iframe_count
  registrable domain  domain_age_days, days_to_expiry, rdap_available,
                      dns_a_count, dns_has_mx, dns_status_ok, dns_status_nodata,
                      dns_status_nxdomain, dns_status_servfail, dns_status_error,
                      reg_digit_count, reg_hyphen_count, reg_tld_cheap,
                      reg_punycode
  missing indicator   domain_age_missing

Every domain feature is computed on the registrable domain, so the bare and
www forms of a host are served identical features.
"""

from pathlib import Path

import ipaddress

import joblib
import numpy as np
import pandas as pd

from backend.feature_extraction.registrable import lexical_features
from backend.xai.shap_explainer import consensus, explain_all


MODEL_DIR = Path(__file__).resolve().parent

# Exact order used during training (evaluation/code/train_ship.py).
FEATURES = [
    # URL
    "https_enabled",
    # page DOM facts
    "has_external_form_submit",
    "iframe_count",
    # registrable domain: RDAP
    "domain_age_days",
    "days_to_expiry",
    "rdap_available",
    # registrable domain: DNS
    "dns_a_count",
    "dns_has_mx",
    "dns_status_ok",
    "dns_status_nodata",
    "dns_status_nxdomain",
    "dns_status_servfail",
    "dns_status_error",
    # registrable domain: spelling
    # (no length features: a short label is not evidence, and length was the
    # artefact the whole fix exists to remove)
    "reg_digit_count",
    "reg_hyphen_count",
    "reg_tld_cheap",
    "reg_punycode",
    # missing-data indicator
    "domain_age_missing",
]

# These models were trained on scaled features; the tree models on imputed only.
SCALED_MODELS = {"KNN", "SVM", "Logistic Regression", "Stacking"}

BEST_MODEL = "Random Forest"

# The features that describe the registrable domain, as opposed to the page.
DOMAIN_FEATURES = (
    "domain_age_days", "days_to_expiry", "rdap_available", "dns_a_count", "dns_has_mx",
    "dns_status_ok", "dns_status_nodata", "dns_status_nxdomain", "dns_status_servfail",
    "dns_status_error", "reg_digit_count", "reg_hyphen_count", "reg_tld_cheap", "reg_punycode",
)

_models = None
_imputer = None
_scaler = None
_load_error = None


def _load():
    global _models, _imputer, _scaler, _load_error

    if _models is not None or _load_error is not None:
        return

    try:
        _models = joblib.load(MODEL_DIR / "trained_models.pkl")
        _imputer = joblib.load(MODEL_DIR / "imputer.pkl")
        _scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    except Exception as error:
        _load_error = f"Could not load model files from {MODEL_DIR}: {error}"
        print(_load_error)


def build_feature_vector(html_features, domain_features, url_features=None):
    """
    Map the extractor outputs onto the twenty training features.

    Unknown values stay NaN so the training imputer fills them, exactly as the
    evaluation did. Nothing is filled in here that the training pipeline would
    not have had.
    """

    html = html_features or {}
    domain = domain_features or {}
    url = url_features or {}

    def num(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return np.nan

    registrable = domain.get("registrable_domain") or ""
    statuses = domain.get("dns_statuses") or {}

    vector = {
        "https_enabled": num(url.get("https_enabled")),
        "has_external_form_submit": num(html.get("has_external_form_submit")),
        "iframe_count": num(html.get("iframe_count")),

        "domain_age_days": num(domain.get("domain_age_days")),
        "days_to_expiry": num(domain.get("days_to_expiry")),
        "rdap_available": num(domain.get("rdap_available")),

        "dns_a_count": num(domain.get("dns_a_count")),
        "dns_has_mx": num(domain.get("dns_has_mx")),
        "dns_status_ok": num(statuses.get("ok")),
        "dns_status_nodata": num(statuses.get("nodata")),
        "dns_status_nxdomain": num(statuses.get("nxdomain")),
        "dns_status_servfail": num(statuses.get("servfail")),
        "dns_status_error": num(statuses.get("error")),
    }

    vector.update({k: num(v) for k, v in lexical_features(registrable).items()})

    age = vector.get("domain_age_days")
    vector["domain_age_missing"] = 1.0 if (age is None or (isinstance(age, float) and np.isnan(age))) else 0.0

    return {feature: vector.get(feature, np.nan) for feature in FEATURES}


def has_registrable_domain(host) -> bool:
    """Can this host have a registrable domain at all?

    An IP literal, localhost, a single-label intranet name and a file:// page have
    none. That is not a lookup that failed; it is a lookup that does not apply.
    """
    h = str(host or "").strip().strip("[]").lower().rstrip(".")
    if not h:
        return False
    try:
        ipaddress.ip_address(h)
        return False
    except ValueError:
        pass
    if h == "localhost" or h.endswith(".localhost"):
        return False
    return "." in h


def evidence_gap(feature_vector: dict, host: str = ""):
    """What evidence is missing, and does its absence forbid a verdict?

    Three things look alike in the features and must not be treated the same:

      * a negative answer - the domain does not exist, or exists with no
        address record. That is evidence, and it is evidence of trouble.
      * no answer - the RDAP lookup failed and the DNS lookup failed or timed
        out. That is not evidence of anything, and a detector that treats it
        as guilt flags every site behind a flaky resolver.
      * not applicable - the page is served from an IP address, from localhost or
        from a single-label name, so there is no registrable domain and therefore
        no registration or DNS record to find. Nothing is missing.

    Returns None when there is nothing to report, otherwise a dict with the
    human-readable `missing` line and `vetoes`: True only when the absence
    could plausibly reverse the verdict, which predict() weighs against the
    evidence that is present.
    """
    def val(name, default=float("nan")):
        try:
            v = float(feature_vector.get(name))
            return default if np.isnan(v) else v
        except (TypeError, ValueError):
            return default

    rdap_missing = val("rdap_available", 0.0) < 0.5
    lookup_failed = val("dns_status_error", 0.0) >= 0.5 or val("dns_status_servfail", 0.0) >= 0.5
    domain_absent = val("dns_status_nxdomain", 0.0) >= 0.5 or val("dns_status_nodata", 0.0) >= 0.5

    if rdap_missing and not has_registrable_domain(host):
        return {"missing": ("This page has no registrable domain - it is served from an IP "
                            "address or a local name - so there is no registration or DNS record "
                            "to weigh. The verdict rests on the URL and the page itself."),
                "vetoes": False}

    if rdap_missing and lookup_failed and not domain_absent:
        return {"missing": ("The registration and DNS lookups both failed for this domain, so "
                            "the domain features are unknown rather than negative."),
                "vetoes": True}

    return None


def predict(feature_vector: dict, keywords=None, host: str = "") -> dict:
    _load()

    if _load_error:
        return {"available": False, "error": _load_error}

    X = pd.DataFrame([feature_vector])[FEATURES]
    X = X.replace([np.inf, -np.inf], np.nan)

    X_imputed = _imputer.transform(X)
    X_scaled = _scaler.transform(X_imputed)

    # The reference page for every SHAP baseline: all features at their
    # training medians, i.e. the page the imputer would build from no data.
    median_row = np.asarray(_imputer.statistics_, dtype=float).reshape(1, -1)

    # Every model is explained, because the verdict is a vote over all six.
    explanations, reference = explain_all(
        _models, FEATURES, X_imputed, X_scaled, feature_vector, median_row,
        _scaler, keywords or [], SCALED_MODELS,
    )

    per_model = []

    for name, model in _models.items():
        X_in = X_scaled if name in SCALED_MODELS else X_imputed

        proba = model.predict_proba(X_in)[0]
        classes = list(model.classes_)
        legit_prob = float(proba[classes.index(1)])
        phishing_prob = 1.0 - legit_prob

        label = "PHISHING" if phishing_prob > 0.5 else "LEGITIMATE"

        per_model.append({
            "model": name,
            "prediction": label,
            "phishing_probability": round(phishing_prob, 4),
            "confidence": round(max(phishing_prob, legit_prob) * 100, 2),
            "explanation": explanations.get(
                name, {"available": False, "error": "model was not explained"}
            ),
        })

    phishing_votes = sum(r["prediction"] == "PHISHING" for r in per_model)
    legitimate_votes = len(per_model) - phishing_votes

    if phishing_votes > legitimate_votes:
        verdict = "PHISHING"
    elif legitimate_votes > phishing_votes:
        verdict = "LEGITIMATE"
    else:
        best = next((r for r in per_model if r["model"] == BEST_MODEL), None)
        verdict = best["prediction"] if best else "UNCERTAIN"

    avg_phishing_prob = float(np.mean([r["phishing_probability"] for r in per_model]))

    domain_applicable = has_registrable_domain(host)
    decision_explanation = consensus(
        explanations, per_model, verdict, len(per_model),
        # With no registrable domain there is nothing for the DNS and registration
        # rows to describe, so they are kept out of the summary and the lists.
        exclude_features=() if domain_applicable else DOMAIN_FEATURES,
    )

    # A failed measurement still withholds the verdict: a legitimate site whose
    # RDAP or DNS lookup failed transiently must not be called phishing, and that
    # is the worst error this system can make. An inapplicable lookup is different
    # and does not withhold anything; see evidence_gap().
    gap = evidence_gap(feature_vector, host)
    abstained = bool(gap and gap["vetoes"])

    return {
        "explanation": explanations.get(
            BEST_MODEL, {"available": False, "error": f"{BEST_MODEL} model not found"}
        ),
        "explanations": explanations,
        "decision_explanation": decision_explanation,
        "shap_reference": {
            "description": (
                "SHAP values are in probability points for the phishing class, "
                "relative to a reference page whose features are all at their "
                "training medians."
            ),
            "typical_values": {k: round(v, 2) for k, v in reference.items()},
        },
        "available": True,
        "verdict": "INSUFFICIENT_EVIDENCE" if abstained else verdict,
        "abstained": abstained,
        "abstain_reason": gap["missing"] if abstained else None,
        "evidence_missing": gap["missing"] if gap else None,
        # False when the host has no registrable domain, so the domain rows in the
        # explanation are describing a lookup that does not apply to this page.
        "domain_evidence_applicable": domain_applicable,
        "phishing_votes": phishing_votes,
        "legitimate_votes": legitimate_votes,
        "total_models": len(per_model),
        "phishing_probability": round(avg_phishing_prob, 4),
        "models": per_model,
        "features_used": {
            k: (None if isinstance(v, float) and np.isnan(v) else v)
            for k, v in feature_vector.items()
        },
    }
