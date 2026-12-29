"""
Loads the 6 trained models (KNN, SVM, Logistic Regression, Random Forest,
Decision Tree, Stacking) exported from the Colab notebook and predicts
whether a website is phishing or legitimate.

Expected files in this folder (exported with joblib in Colab):
    trained_models.pkl, imputer.pkl, scaler.pkl

Label convention from training (PhiUSIIL): 0 = Phishing, 1 = Legitimate.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from backend.xai.shap_explainer import consensus, explain_all


MODEL_DIR = Path(__file__).resolve().parent

# Exact order used during training.
FEATURES = [
    # URL
    "url_length",
    "dot_count",
    "digit_count",
    "suspicious_keyword_count",
    # HTML
    "has_external_form_submit",
    "hidden_input_signal",
    "javascript_count",
    "iframe_count",
    # DOMAIN
    "domain_age_days",
    "resolved_ip_missing",
    "domain_age_missing",
    "registration_data_available",
    # SSL
    "https_enabled",
    "certificate_valid",
    "certificate_valid_missing",
    "certificate_expiry_date_missing",
]

# These models were trained on scaled features; the tree models on imputed only.
SCALED_MODELS = {"KNN", "SVM", "Logistic Regression", "Stacking"}

BEST_MODEL = "Random Forest"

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


def build_feature_vector(url_features, html_features, domain_features, ssl_features):
    """
    Map the raw extractor outputs onto the 16 training features.
    Unknown values are left as NaN so the training imputer fills them.
    """

    html = html_features or {}

    def num(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return np.nan

    domain_age = domain_features.get("domain_age_days")
    cert_status = ssl_features.get("certificate_check_status")

    # Training semantics: certificate_valid is missing (NaN) unless a TLS
    # handshake actually told us valid / invalid.
    if cert_status == "verified":
        certificate_valid = 1.0 if ssl_features.get("certificate_valid") else 0.0
    elif cert_status == "verification_failed":
        certificate_valid = 0.0
    else:
        certificate_valid = np.nan

    return {
        **{k: num(url_features.get(k)) for k in FEATURES[:4]},

        "has_external_form_submit": num(html.get("has_external_form_submit")),
        "hidden_input_signal": num(html.get("hidden_input_signal")),
        "javascript_count": num(html.get("javascript_count")),
        "iframe_count": num(html.get("iframe_count")),

        "domain_age_days": num(domain_age),
        "resolved_ip_missing": 0.0 if domain_features.get("resolved_ip") else 1.0,
        "domain_age_missing": 1.0 if domain_age is None else 0.0,
        "registration_data_available":
            1.0 if domain_features.get("registration_data_available") else 0.0,

        "https_enabled": 1.0 if ssl_features.get("https_enabled") else 0.0,
        "certificate_valid": certificate_valid,
        "certificate_valid_missing": 1.0 if np.isnan(certificate_valid) else 0.0,
        "certificate_expiry_date_missing":
            0.0 if ssl_features.get("certificate_expiry_date") else 1.0,
    }


def predict(feature_vector: dict, keywords=None) -> dict:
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
        # Tie: fall back to the best model from evaluation.
        best = next((r for r in per_model if r["model"] == BEST_MODEL), None)
        verdict = best["prediction"] if best else "UNCERTAIN"

    avg_phishing_prob = float(np.mean([r["phishing_probability"] for r in per_model]))

    # The explanation of the decision, not of one model: the mean SHAP
    # contribution across the models that voted with the verdict.
    decision_explanation = consensus(
        explanations, per_model, verdict, len(per_model)
    )

    return {
        # Kept for the old popup shape: the Random Forest's own explanation.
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
        "verdict": verdict,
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
