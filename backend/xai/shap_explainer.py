"""
SHAP explanations for the phishing verdict.

Uses TreeExplainer on the Random Forest (the best model in evaluation),
which gives exact SHAP values quickly. Each value says how much a feature
pushed the Random Forest's phishing probability up (towards phishing) or
down (towards legitimate) compared with its average prediction.
"""

import numpy as np

try:
    import shap
except ImportError:  # backend still works without SHAP
    shap = None


PHISHING_CLASS = 0  # training labels: 0 = Phishing, 1 = Legitimate

# Plain-language names shown to users.
FEATURE_LABELS = {
    "url_length": "URL length",
    "dot_count": "Dots in URL",
    "digit_count": "Digits in URL",
    "suspicious_keyword_count": "Suspicious keywords in URL",
    "has_external_form_submit": "Form submits to another site",
    "hidden_input_signal": "Hidden input fields",
    "javascript_count": "Number of scripts",
    "iframe_count": "Number of iframes",
    "domain_age_days": "Domain age (days)",
    "resolved_ip_missing": "Domain does not resolve to an IP",
    "domain_age_missing": "Domain age unknown",
    "registration_data_available": "Registration (RDAP) data available",
    "https_enabled": "Uses HTTPS",
    "certificate_valid": "SSL certificate valid",
    "certificate_valid_missing": "SSL certificate could not be checked",
    "certificate_expiry_date_missing": "SSL expiry date unknown",
}

BINARY_FEATURES = {
    "has_external_form_submit", "hidden_input_signal", "resolved_ip_missing",
    "domain_age_missing", "registration_data_available", "https_enabled",
    "certificate_valid", "certificate_valid_missing",
    "certificate_expiry_date_missing",
}

_explainers = {}


def _get_explainer(model):
    key = id(model)
    if key not in _explainers:
        _explainers[key] = shap.TreeExplainer(model)
    return _explainers[key]


def _phishing_shap_values(explainer, model, X_row):
    """Return (shap values for the phishing class, base value)."""

    values = explainer.shap_values(X_row)
    class_index = list(model.classes_).index(PHISHING_CLASS)

    if isinstance(values, list):            # older shap: list per class
        row = np.asarray(values[class_index])[0]
    else:
        values = np.asarray(values)
        row = values[0, :, class_index] if values.ndim == 3 else values[0]

    base = np.atleast_1d(explainer.expected_value)
    base = float(base[class_index] if base.size > 1 else base[0])

    return row, base


def _display_value(feature, value, was_missing):
    if was_missing:
        return "unknown"
    if feature in BINARY_FEATURES:
        return "yes" if value >= 0.5 else "no"
    return str(int(round(value)))


def explain(model, model_name, features, X_imputed_row, raw_values, top_n=6):
    """
    model          – fitted tree model (Random Forest)
    features       – ordered feature names
    X_imputed_row  – 1×n array the model actually saw
    raw_values     – dict of the values before imputation (NaN = unknown)
    """

    if shap is None:
        return {"available": False, "error": "shap is not installed"}

    try:
        explainer = _get_explainer(model)
        shap_row, base = _phishing_shap_values(explainer, model, X_imputed_row)
    except Exception as error:
        return {"available": False, "error": f"SHAP failed: {error}"}

    contributions = []

    for i, feature in enumerate(features):
        raw = raw_values.get(feature)
        was_missing = raw is None or (isinstance(raw, float) and np.isnan(raw))
        impact = float(shap_row[i])

        contributions.append({
            "feature": feature,
            "label": FEATURE_LABELS.get(feature, feature),
            "value": _display_value(feature, float(X_imputed_row[0][i]), was_missing),
            "shap_value": round(impact, 4),
            "direction": "phishing" if impact > 0 else "legitimate",
        })

    contributions.sort(key=lambda c: abs(c["shap_value"]), reverse=True)

    return {
        "available": True,
        "model": model_name,
        "base_phishing_probability": round(base, 4),
        "predicted_phishing_probability": round(base + float(shap_row.sum()), 4),
        "top_features": [c for c in contributions[:top_n] if c["shap_value"] != 0],
        "all_features": contributions,
    }
