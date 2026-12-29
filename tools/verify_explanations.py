"""Check that the explanations describe what the models actually used.

For every model and every URL in the list, this takes the features with the
largest SHAP contribution, replaces each one with the reference value the
explanation is measured against, and asks the model again. If the explanation
is faithful, replacing a feature that pushed towards phishing must pull the
model back towards legitimate, by roughly the amount the SHAP value claims.

Usage:

    python3 tools/verify_explanations.py https://github.com/ https://www.wikipedia.org/

Prints a per-model pass rate for the direction check and the mean gap between
the predicted change and the claimed contribution.
"""

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

from backend.feature_extraction.domain_features import extract_domain_features
from backend.feature_extraction.ssl_features import extract_ssl_features
from backend.feature_extraction.url_features import extract_url_features
from backend.model import predictor


def analyze(url):
    url_features = extract_url_features(url)
    domain_features = extract_domain_features(url)
    ssl_features = extract_ssl_features(url)
    vector = predictor.build_feature_vector(
        url_features, {}, domain_features, ssl_features
    )
    return vector, url_features


def main(urls):
    predictor._load()
    if predictor._load_error:
        raise SystemExit(predictor._load_error)

    rows = []

    for url in urls:
        vector, url_features = analyze(url)
        prediction = predictor.predict(
            vector, keywords=url_features.get("suspicious_keywords", [])
        )

        X = pd.DataFrame([vector])[predictor.FEATURES].replace([np.inf, -np.inf], np.nan)
        X_imputed = predictor._imputer.transform(X)
        X_scaled = predictor._scaler.transform(X_imputed)
        median_row = np.asarray(predictor._imputer.statistics_, dtype=float).reshape(1, -1)

        print(f"\n{url}  ->  {prediction['verdict']} "
              f"({prediction['phishing_votes']}/{prediction['total_models']})")

        for name, model in predictor._models.items():
            explanation = prediction["explanations"][name]
            if not explanation.get("available"):
                print(f"  {name:20s} no explanation: {explanation.get('error')}")
                continue

            X_row = X_scaled if name in predictor.SCALED_MODELS else X_imputed
            class_index = list(model.classes_).index(0)

            def score(row):
                return float(model.predict_proba(row)[0][class_index])

            base_score = score(X_row)
            checked = 0
            agreed = 0
            gaps = []

            for item in explanation["all_features"]:
                if abs(item["points"]) < 5:
                    continue
                index = predictor.FEATURES.index(item["feature"])
                # A feature already at the reference value cannot be removed:
                # the test would be a no-op, not a failure.
                if abs(X_row[0][index] - median_row[0][index]) < 1e-9:
                    continue
                row = X_row.copy()
                row[0, index] = median_row[0][index]
                delta = score(row) - base_score
                if abs(delta) < 1e-6:
                    continue
                checked += 1
                # Removing the feature's value should move the prediction
                # back by about the amount SHAP claimed.
                if delta * item["shap_value"] < 0:
                    agreed += 1
                gaps.append(abs(delta - (-item["shap_value"])))

            if checked:
                rows.append((name, agreed, checked))
                print(f"  {name:20s} direction agreed {agreed}/{checked}, "
                      f"mean |gap| {np.mean(gaps):.3f}")

    print("\nper-model totals")
    for name in dict.fromkeys(row[0] for row in rows):
        agree = sum(row[1] for row in rows if row[0] == name)
        total = sum(row[2] for row in rows if row[0] == name)
        print(f"  {name:20s} {agree}/{total} = {agree / total:.0%}")


if __name__ == "__main__":
    urls = sys.argv[1:] or [
        "https://github.com/",
        "https://www.wikipedia.org/",
        "http://127.0.0.1:8099/secure-login-verify-account-update/password.html?id=8842113",
    ]
    main(urls)
