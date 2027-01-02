"""
SHAP explanations for the phishing verdict.

Two things changed here compared with the first version:

1. Every model is explained, not just the Random Forest. The verdict shown in
   the extension is a majority vote over six classifiers, so explaining only
   one of them can describe a prediction that was not actually made. Tree
   models use TreeSHAP (exact). The other four are explained with KernelSHAP
   against a reference page whose features are all at their training medians,
   which is an approximation and is labelled as one.

2. Contributions are turned into plain-language statements, so the panel can
   say "the URL is 87 characters long, which pushed this model 31 points
   towards phishing" instead of showing a feature code next to a bar.

Sign convention: SHAP values are for class 0 (phishing, the training label),
so a positive value pushed the model towards phishing. Values are in
probability points relative to the reference page, and for every model

    base_phishing_probability + sum(shap values) = predicted phishing probability

which is checked and reported per model as `additivity_error`.
"""

import numpy as np

# shap pulls in numba, which takes tens of seconds to import on a cold start,
# so it is imported on first use instead of at module import time.
_shap_module = None
_shap_import_error = None


def _shap():
    global _shap_module, _shap_import_error
    if _shap_module is None and _shap_import_error is None:
        try:
            import shap as shap_module
            _shap_module = shap_module
        except ImportError as error:  # backend still works without SHAP
            _shap_import_error = str(error)
    return _shap_module


PHISHING_CLASS = 0  # training labels: 0 = Phishing, 1 = Legitimate

# Models explained exactly with TreeSHAP. Everything else goes through
# KernelSHAP, which is an approximation and says so in its `method` field.
TREE_MODELS = {"Random Forest", "Decision Tree"}

KERNEL_NSAMPLES = 512
KERNEL_SEED = 0

# Contributions smaller than this are not worth putting in front of a person:
# one percentage point of phishing probability.
MIN_POINTS = 1.0

# Plain-language names shown to users.
FEATURE_LABELS = {
    "url_length": "URL length",
    "dot_count": "Dots in URL",
    "digit_count": "Digits in URL",
    "suspicious_keyword_count": "Suspicious words in URL",
    "has_external_form_submit": "Form submits to another site",
    "hidden_input_signal": "Hidden input fields",
    "javascript_count": "Number of scripts",
    "iframe_count": "Number of iframes",
    "domain_age_days": "Domain age",
    "resolved_ip_missing": "Domain does not resolve",
    "domain_age_missing": "Domain age unknown",
    "registration_data_available": "Registration data available",
    "https_enabled": "Uses HTTPS",
    "certificate_valid": "SSL certificate valid",
    "certificate_valid_missing": "SSL certificate could not be checked",
    "certificate_expiry_date_missing": "SSL expiry date unknown",
    # registrable-domain feature set
    "days_to_expiry": "Days until the domain expires",
    "rdap_available": "Registration data found",
    "dns_a_count": "Addresses the domain resolves to",
    "dns_has_mx": "Domain can receive mail",
    "dns_status_ok": "DNS resolves normally",
    "dns_status_nodata": "Domain has no address",
    "dns_status_nxdomain": "Domain does not exist in DNS",
    "dns_status_servfail": "DNS zone is broken",
    "dns_status_error": "DNS lookup failed",
    "reg_len": "Registrable domain length",
    "reg_label_len": "Domain label length",
    "reg_digit_count": "Digits in the domain label",
    "reg_hyphen_count": "Hyphens in the domain label",
    "reg_tld_cheap": "Low-cost top-level domain",
    "reg_punycode": "Non-ASCII (punycode) domain",
}

FEATURE_GROUPS = {
    "url_length": "URL",
    "dot_count": "URL",
    "digit_count": "URL",
    "suspicious_keyword_count": "URL",
    "has_external_form_submit": "Page",
    "hidden_input_signal": "Page",
    "javascript_count": "Page",
    "iframe_count": "Page",
    "domain_age_days": "Domain",
    "resolved_ip_missing": "Domain",
    "domain_age_missing": "Domain",
    "registration_data_available": "Domain",
    "https_enabled": "Certificate",
    "certificate_valid": "Certificate",
    "certificate_valid_missing": "Certificate",
    "certificate_expiry_date_missing": "Certificate",
    "days_to_expiry": "Domain",
    "rdap_available": "Domain",
    "dns_a_count": "Domain",
    "dns_has_mx": "Domain",
    "dns_status_ok": "Domain",
    "dns_status_nodata": "Domain",
    "dns_status_nxdomain": "Domain",
    "dns_status_servfail": "Domain",
    "dns_status_error": "Domain",
    "reg_len": "Domain spelling",
    "reg_label_len": "Domain spelling",
    "reg_digit_count": "Domain spelling",
    "reg_hyphen_count": "Domain spelling",
    "reg_tld_cheap": "Domain spelling",
    "reg_punycode": "Domain spelling",
}

BINARY_FEATURES = {
    "has_external_form_submit", "hidden_input_signal", "resolved_ip_missing",
    "domain_age_missing", "registration_data_available", "https_enabled",
    "certificate_valid", "certificate_valid_missing",
    "certificate_expiry_date_missing",
    "rdap_available", "dns_status_ok", "dns_status_nodata", "dns_status_nxdomain",
    "dns_status_servfail", "dns_status_error", "reg_tld_cheap", "reg_punycode",
}

_explainers = {}


def _get_tree_explainer(model):
    key = id(model)
    if key not in _explainers:
        _explainers[key] = _shap().TreeExplainer(model)
    return _explainers[key]


def _get_kernel_explainer(model, background_row):
    key = (id(model), float(np.asarray(background_row).ravel()[0]))
    if key not in _explainers:
        class_index = list(model.classes_).index(PHISHING_CLASS)

        def phishing_probability(rows):
            rows = np.asarray(rows, dtype=float)
            if rows.ndim == 1:
                rows = rows.reshape(1, -1)
            return model.predict_proba(rows)[:, class_index]

        _explainers[key] = _shap().KernelExplainer(
            phishing_probability, background_row, seed=KERNEL_SEED
        )
    return _explainers[key]


def _tree_shap(explainer, model, X_row):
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


# ---------------------------------------------------------------- language


def _number(value):
    value = float(value)
    if value.is_integer():
        return f"{int(value):,}"
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def _typical(reference, feature):
    value = reference.get(feature)
    if value is None:
        return None
    return _number(value)


def _value_fact(feature, value, missing, reference, keywords, short=False):
    """A plain-language statement of what this page looks like."""

    typical = None if short else _typical(reference, feature)

    if feature == "url_length":
        tail = f" (a typical URL in the training data is {typical} characters)" if typical else ""
        return f"The URL is {_number(value)} characters long{tail}"

    if feature == "dot_count":
        tail = f" (typical: {typical})" if typical else ""
        return f"The URL contains {_number(value)} dot{'s' if value != 1 else ''}{tail}"

    if feature == "digit_count":
        tail = f" (typical: {typical})" if typical else ""
        return f"The URL contains {_number(value)} digit{'s' if value != 1 else ''}{tail}"

    if feature == "suspicious_keyword_count":
        if keywords:
            listed = ", ".join(keywords[:4])
            tail = f" ({listed})"
        else:
            tail = ""
        return f"The URL contains {_number(value)} suspicious word{'s' if value != 1 else ''}{tail}"

    if feature == "javascript_count":
        tail = f" (typical: {typical})" if typical else ""
        return f"The page loads {_number(value)} scripts{tail}"

    if feature == "iframe_count":
        return f"The page contains {_number(value)} iframe{'s' if value != 1 else ''}"

    if feature == "has_external_form_submit":
        if value >= 0.5:
            return "A form on the page submits data to a different site"
        return "No form on the page submits data to another site"

    if feature == "hidden_input_signal":
        if value >= 0.5:
            return "The page has hidden input fields"
        return "The page has no hidden input fields"

    if feature == "domain_age_days":
        if missing:
            tail = f" of {typical} days" if typical else ""
            return ("The domain's registration date could not be looked up, "
                    f"so the model used the training median{tail} instead")
        days = float(value)
        years = days / 365.25
        if days < 365:
            return f"The domain was registered {_number(days)} days ago"
        return f"The domain was registered {_number(days)} days ago (about {years:.1f} years)"

    if feature == "resolved_ip_missing":
        if value >= 0.5:
            return "The domain name does not resolve to an IP address"
        return "The domain name resolves to an IP address"

    if feature == "domain_age_missing":
        if value >= 0.5:
            return "The domain's age is unknown because the RDAP lookup failed"
        return "The domain's registration age was found"

    if feature == "registration_data_available":
        if value >= 0.5:
            return "RDAP returned registration data for the domain"
        return "RDAP returned no registration data for the domain"

    if feature == "https_enabled":
        if value >= 0.5:
            return "The page is served over HTTPS"
        return "The page is not served over HTTPS"

    if feature == "certificate_valid":
        if value >= 0.5:
            return "The site's TLS certificate is valid"
        return "The site's TLS certificate failed verification"

    if feature == "certificate_valid_missing":
        if value >= 0.5:
            return "The TLS certificate could not be checked"
        return "The TLS certificate was checked"

    if feature == "certificate_expiry_date_missing":
        if value >= 0.5:
            return "The certificate's expiry date was not available"
        return "The certificate's expiry date was available"

    if feature == "days_to_expiry":
        if missing:
            return "The domain's expiry date could not be looked up"
        return f"The domain registration expires in {_number(value)} days"

    if feature == "rdap_available":
        if value >= 0.5:
            return "RDAP returned registration data for the registrable domain"
        return "RDAP returned no registration data for the registrable domain"

    if feature == "dns_a_count":
        if missing:
            return "The DNS address lookup did not return a usable answer"
        return f"The domain resolves to {_number(value)} address{'es' if value != 1 else ''}"

    if feature == "dns_has_mx":
        if missing:
            return "The mail-record lookup did not return a usable answer"
        if value >= 0.5:
            return "The domain publishes mail exchange records"
        return "The domain publishes no mail exchange records"

    if feature == "dns_status_ok":
        # Phrased as a statement about the lookup, never about the domain: with a
        # transport failure the lookup tells us nothing about whether the name
        # resolves, and saying it does not is a claim the evidence cannot carry.
        return ("The domain's address lookup succeeded" if value >= 0.5
                else "The domain's address lookup did not succeed")

    if feature == "dns_status_nodata":
        # All four status flags are phrased as statements about the DNS answer, for
        # the same reason as dns_status_ok: a failed lookup establishes nothing
        # about the domain, and only about the answer that came back.
        if value >= 0.5:
            return "The DNS answer was 'no address record'"
        return "The DNS answer was not 'no address record'"

    if feature == "dns_status_nxdomain":
        if value >= 0.5:
            return "The DNS answer was 'no such domain'"
        return "The DNS answer was not 'no such domain'"

    if feature == "dns_status_servfail":
        if value >= 0.5:
            return "The DNS answer was a server failure"
        return "The DNS answer was not a server failure"

    if feature == "dns_status_error":
        if value >= 0.5:
            return "The DNS lookup could not be completed"
        return "The DNS lookup completed"

    if feature == "reg_len":
        return f"The registrable domain is {_number(value)} characters long"

    if feature == "reg_label_len":
        return f"The domain label is {_number(value)} characters long"

    if feature == "reg_digit_count":
        return f"The domain label contains {_number(value)} digit{'s' if value != 1 else ''}"

    if feature == "reg_hyphen_count":
        return f"The domain label contains {_number(value)} hyphen{'s' if value != 1 else ''}"

    if feature == "reg_tld_cheap":
        if value >= 0.5:
            return "The domain sits on a low-cost top-level domain"
        return "The domain sits on a standard top-level domain"

    if feature == "reg_punycode":
        if value >= 0.5:
            return "The domain is written in non-ASCII characters"
        return "The domain is written in ASCII characters"

    return f"{FEATURE_LABELS.get(feature, feature)} is {_number(value)}"


def _strength(points):
    magnitude = abs(points)
    if magnitude >= 15:
        return "strongly"
    if magnitude >= 5:
        return "moderately"
    if magnitude >= 1:
        return "slightly"
    return "barely"


def _effect_fact(points, model_name=None):
    """A plain-language statement of what the feature did to the prediction."""
    direction = "towards phishing" if points > 0 else "towards legitimate"
    subject = f"{model_name} " if model_name else ""
    sign = "+" if points > 0 else "\u2212"
    points_text = f"{sign}{abs(points):.1f} points"
    return (f"pushed {subject}{_strength(points)} {direction} ({points_text})")


def _join_facts(facts):
    """Join "The URL ..." statements into one readable list."""
    if not facts:
        return ""
    lowered = [facts[0]] + [fact[0].lower() + fact[1:] for fact in facts[1:]]
    return "; ".join(lowered)


def _display_value(feature, value, missing):
    if missing:
        return "unknown"
    if feature in BINARY_FEATURES:
        return "yes" if value >= 0.5 else "no"
    return _number(value)


# ---------------------------------------------------------------- explainers


def explain_model(name, model, features, X_row, X_display, raw_values,
                  background_row, reference, keywords, top_n=6):
    """
    SHAP contributions for one model, in probability points for the phishing
    class, plus plain-language statements.

    X_row          – the 1×n row the model is actually served (imputed, or
                     imputed then scaled for the scaled models)
    X_display      – the same row in original units, for the values shown to
                     people (scaled values are not meaningful as "dots")
    background_row – the reference page in the same space as X_row
    raw_values     – the feature values before imputation (NaN = unknown)
    reference      – training medians in original units, for "typical" values
    """

    if _shap() is None:
        return {"available": False,
                "error": f"shap is not installed: {_shap_import_error}"}

    try:
        if name in TREE_MODELS:
            explainer = _get_tree_explainer(model)
            shap_row, base = _tree_shap(explainer, model, X_row)
            method = "TreeSHAP (exact)"
        else:
            explainer = _get_kernel_explainer(model, background_row)
            shap_row = np.asarray(
                explainer.shap_values(X_row, nsamples=KERNEL_NSAMPLES, silent=True)
            ).reshape(-1)
            base = float(np.asarray(explainer.expected_value).reshape(-1)[0])
            method = (f"KernelSHAP (approximate, {KERNEL_NSAMPLES} coalitions, "
                      f"seed {KERNEL_SEED})")
    except Exception as error:
        return {"available": False, "error": f"SHAP failed: {error}"}

    predicted = base + float(np.sum(shap_row))

    contributions = []

    for i, feature in enumerate(features):
        raw = raw_values.get(feature)
        missing = bool(raw is None or (isinstance(raw, float) and np.isnan(raw)))
        display_value = float(X_display[0][i])
        points = round(float(shap_row[i]) * 100, 1)

        fact = _value_fact(feature, display_value, missing, reference, keywords)
        effect = _effect_fact(points, name)

        contributions.append({
            "feature": feature,
            "label": FEATURE_LABELS.get(feature, feature),
            "group": FEATURE_GROUPS.get(feature, "Other"),
            "value": _display_value(feature, display_value, missing),
            "missing": missing,
            "shap_value": round(float(shap_row[i]), 4),
            "points": points,
            "direction": "phishing" if points > 0 else "legitimate",
            "fact": fact,
            "effect": effect,
            "sentence": f"{fact}, which {effect}.",
        })

    contributions.sort(key=lambda c: abs(c["points"]), reverse=True)

    towards = [c for c in contributions
               if c["points"] >= MIN_POINTS][:top_n]
    away = [c for c in contributions
            if c["points"] <= -MIN_POINTS][:top_n]

    return {
        "available": True,
        "model": name,
        "method": method,
        "baseline": "a reference page whose features are all at their training medians",
        "base_phishing_probability": round(base, 4),
        "predicted_phishing_probability": round(predicted, 4),
        "additivity_error": round(abs(predicted - float(
            model.predict_proba(X_row)[0][list(model.classes_).index(PHISHING_CLASS)]
        )), 6),
        "top_features": [c for c in contributions[:top_n]
                         if abs(c["points"]) >= MIN_POINTS],
        "towards_phishing": towards,
        "towards_legitimate": away,
        "all_features": contributions,
    }


def explain_all(models, features, X_imputed, X_scaled, raw_values, median_row,
                scaler, keywords, scaled_models):
    """
    Explain every model. X_imputed and X_scaled are the rows the models are
    served; median_row is the reference page in imputed space.
    """

    reference = {feature: float(value)
                 for feature, value in zip(features, median_row[0])}

    background_imputed = median_row
    background_scaled = scaler.transform(median_row)

    explanations = {}

    for name, model in models.items():
        X_row = X_scaled if name in scaled_models else X_imputed
        background_row = background_scaled if X_row is X_scaled else background_imputed

        explanations[name] = explain_model(
            name, model, features, X_row, X_imputed, raw_values, background_row,
            reference, keywords,
        )

    return explanations, reference


def consensus(explanations, per_model, verdict, total_models, top_n=4, exclude_features=()):
    """
    The explanation of the decision that was actually made: the mean SHAP
    contribution across the models that voted with the final verdict, with
    the number of models agreeing on each feature's direction.
    """

    verdict_word = "phishing" if verdict == "PHISHING" else "legitimate"

    voting_with = [row["model"] for row in per_model
                   if row["prediction"] == verdict]
    explained = [name for name in voting_with
                 if explanations.get(name, {}).get("available")]

    if not explained:
        return {
            "available": False,
            "error": "No model that voted with the verdict could be explained",
            "verdict_direction": verdict_word,
            "based_on_models": [],
        }

    rows = {name: {c["feature"]: c for c in explanations[name]["all_features"]}
            for name in explained}

    features = [c["feature"] for c in explanations[explained[0]]["all_features"]]

    merged = []

    for feature in features:
        entries = [rows[name][feature] for name in explained]
        points = float(np.mean([e["points"] for e in entries]))
        same_direction = sum(
            1 for e in entries
            if (e["points"] > 0) == (points > 0) and e["points"] != 0
        )
        base_entry = entries[0]

        merged.append({
            "feature": feature,
            "label": base_entry["label"],
            "group": base_entry["group"],
            "value": base_entry["value"],
            "missing": base_entry["missing"],
            "points": round(points, 1),
            "direction": "phishing" if points > 0 else "legitimate",
            "models_agreeing": same_direction,
            "models_explained": len(explained),
            "fact": base_entry["fact"],
            "sentence": f"{base_entry['fact']}, which "
                        f"{_effect_fact(round(points, 1))} on average.",
        })

    merged.sort(key=lambda c: abs(c["points"]), reverse=True)

    # Sign convention: positive points push towards phishing. For a
    # LEGITIMATE verdict, the evidence *for* the verdict is the negative side.
    sign = 1 if verdict == "PHISHING" else -1

    # Missing-value indicators are excluded from the human-facing lists: "the registration
    # age was found" is the absence of a flag, and nobody can reason about it as evidence.
    # rdap_available is suppressed as well: its local contribution is positive for only
    # 2.7% of rows, and "registration data was found" pushing towards phishing is a
    # sentence no reader can act on.
    # Features whose value describes evidence that does not apply to this page are
    # left out of the human-facing lists as well, so the summary cannot cite a
    # lookup the page never had.
    excluded = set(exclude_features)
    readable = [c for c in merged
                if not str(c["feature"]).endswith("_missing") and c["feature"] != "rdap_available"
                and c["feature"] not in excluded]

    towards = [c for c in readable
               if c["points"] * sign >= MIN_POINTS and c["models_agreeing"] > 0]
    away = [c for c in readable
            if c["points"] * sign <= -MIN_POINTS and c["models_agreeing"] > 0]
    negligible = [c for c in merged if abs(c["points"]) < MIN_POINTS]

    pushes_phishing = [c for c in merged
                       if c["points"] >= MIN_POINTS and c["models_agreeing"] > 0]
    pushes_legitimate = [c for c in merged
                         if c["points"] <= -MIN_POINTS and c["models_agreeing"] > 0]

    summary_parts = [
        f"{len(voting_with)} of {total_models} models call this page {verdict_word}."
    ]

    if towards:
        summary_parts.append(
            "The strongest evidence for that: "
            f"{_join_facts([c['fact'] for c in towards[:3]])}."
        )
    else:
        summary_parts.append(
            f"No single feature pushed strongly towards {verdict_word}."
        )

    if away:
        summary_parts.append(
            f"Argued the other way: {_join_facts([away[0]['fact']])}."
        )

    return {
        "available": True,
        "verdict_direction": verdict_word,
        "based_on_models": explained,
        "models_voting_with_verdict": voting_with,
        "mean_base_phishing_probability": round(float(np.mean(
            [explanations[name]["base_phishing_probability"] for name in explained]
        )), 4),
        "mean_phishing_probability": round(float(np.mean(
            [explanations[name]["predicted_phishing_probability"] for name in explained]
        )), 4),
        "top": towards[:top_n] + away[:top_n],
        # Evidence for and against the verdict that was actually returned.
        "towards_verdict": towards[:top_n],
        "against_verdict": away[:top_n],
        # The same contributions grouped by the direction they push in.
        "pushes_towards_phishing": pushes_phishing[:top_n],
        "pushes_towards_legitimate": pushes_legitimate[:top_n],
        "unused_features": [c["feature"] for c in merged if c["points"] == 0],
        "negligible_features": [c["feature"] for c in negligible
                                if c["points"] != 0],
        "summary": " ".join(summary_parts),
        "all_features": merged,
    }
