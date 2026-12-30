# Phishing Detection Browser Extension with Multimodal Features and Explainable AI

A Chromium (Manifest V3) extension backed by a FastAPI service that classifies the page you are
on as phishing or legitimate, and shows *why* with SHAP values from the Random Forest.

B.Tech project, Department of Computer Science and Engineering, Amrita School of Computing,
Amritapuri Campus. Guide: **Dr. Remya S**.

---

## What it does

- A content script reads the current page's URL and a few DOM facts and hands them to the
  extension's service worker.
- The service worker posts them to a local FastAPI backend, which recomputes the URL features
  exactly as in training, looks up DNS / RDAP / TLS for the host, and runs six classifiers.
- The six models vote. The toolbar badge turns red (`!`) for phishing, green (`OK`) for
  legitimate, `?` when the vote ties.
- The popup shows the verdict, the vote count, the extracted features, and a "Why this verdict?"
  panel. The panel states, in plain language, which features pushed the decision towards phishing
  and which pulled it back, how many of the models agree on each, and then each model's own
  reasons with its SHAP values.

The verdict is a model output, not a guarantee that a site is safe.

---

## How it works

```
content.js  --PAGE_DATA-->  background.js (service worker)  --POST /analyze-->  FastAPI
                                                                                  |
                                                    feature_extraction/ (url, domain, ssl)
                                                    model/predictor.py  (6 models, vote)
                                                    xai/shap_explainer.py (SHAP, all 6 models)
                                                                                  |
popup.js  <--chrome.storage.session, keyed by tab--  background.js  <---- JSON ----+
```

Results are stored per tab in `chrome.storage.session`, so they survive the MV3 service worker
being suspended, and the popup always shows the result for the tab you are looking at.

---

## The 16 features

Every model is trained and served on the same 16 features, in this order.

| Group | Feature | Meaning |
| --- | --- | --- |
| URL | `url_length` | Characters in the URL |
| URL | `dot_count` | Number of `.` in the URL |
| URL | `digit_count` | Number of digits in the URL |
| URL | `suspicious_keyword_count` | Whole-word matches of 19 keywords (login, signin, verify, account, password, bank, wallet, ...) |
| Page | `has_external_form_submit` | 1 if any form submits to a different host |
| Page | `hidden_input_signal` | 1 if the page has hidden input fields |
| Page | `javascript_count` | Number of `<script>` elements |
| Page | `iframe_count` | Number of `<iframe>` elements |
| Domain | `domain_age_days` | Days since the RDAP registration event |
| Domain | `resolved_ip_missing` | 1 if DNS resolution failed |
| Domain | `domain_age_missing` | 1 if domain age is unavailable |
| Domain | `registration_data_available` | 1 if RDAP returned data |
| SSL/TLS | `https_enabled` | 1 if the URL scheme is HTTPS |
| SSL/TLS | `certificate_valid` | 1 verified, 0 failed verification, missing if unknown |
| SSL/TLS | `certificate_valid_missing` | 1 if certificate validity is unknown |
| SSL/TLS | `certificate_expiry_date_missing` | 1 if no expiry date was obtained |

The URL and page features come from the page. Domain and certificate features are collected by
the backend at request time. Unknown values are left as `NaN` and filled by the imputer that was
fitted on the training split.

---

## Models and results

Six classifiers are trained on a balanced 5,000-URL subset of PhiUSIIL, enriched with RDAP, DNS
and TLS data, split 4,000 train / 1,000 test. Offline test performance:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Random Forest | 0.9910 | 0.9881 | 0.9940 | 0.9910 | 0.9980 |
| Stacking | 0.9900 | 0.9880 | 0.9920 | 0.9900 | 0.9986 |
| Decision Tree | 0.9880 | 0.9900 | 0.9860 | 0.9880 | 0.9889 |
| KNN | 0.9880 | 0.9841 | 0.9920 | 0.9880 | 0.9937 |
| Logistic Regression | 0.9820 | 0.9801 | 0.9840 | 0.9820 | 0.9977 |
| SVM | 0.9780 | 0.9686 | 0.9880 | 0.9782 | 0.9976 |

Precision, recall and F1 are for the legitimate class. Random Forest has the best accuracy;
Stacking has the best ROC-AUC. The top four differ by at most 0.3 percentage points on a single
split, which is three URLs out of 1,000.

KNN, SVM, Logistic Regression and Stacking are served the scaled feature vector; Random Forest
and Decision Tree are served the imputed one. On a tied vote the verdict falls back to the
Random Forest.

---

## Training

The full pipeline that produced those numbers and the three `.pkl` artefacts is in `training/`,
as five Colab notebooks meant to be run in order:

| Stage | What it does |
| --- | --- |
| `01_build_enriched_dataset.ipynb` | Enriched checkpoint to a model-ready table: booleans to 0/1, domain age imputed with the training median, `*_missing` indicators added |
| `02_build_backend_features.ipynb` | Reduces it to the 16 backend-aligned features plus the label, in the order the backend uses |
| `03_train_models.ipynb` | Stratified 80/20 split (`random_state=42`), imputer and scaler fitted on train only, six models trained and compared, artefacts dumped |
| `04_live_test.ipynb` | 10 legitimate and 10 phishing URLs through the six models |
| `05_live_url_detector.ipynb` | Interactive single-URL detector with live DNS, RDAP and TLS lookups |

They run in Colab and pass files between stages with `files.upload()` / `files.download()`.
`training/README.md` has the input and output of each stage. The notebooks keep the outputs
they produced, so the tables above can be checked against what actually ran.

---

## Running it

**Backend** (Python 3.10):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
```

Run it from the repository root: the backend imports `backend.*` as a package.
Interactive API docs are at `http://127.0.0.1:8000/docs`.

**Extension:**

1. Open `chrome://extensions`.
2. Turn on Developer mode.
3. *Load unpacked*, and select the `extension/` folder.
4. Browse any site. The toolbar badge fills in after the page loads; click it for the popup.

`scikit-learn` is pinned to 1.6.1 because `backend/model/*.pkl` were serialised with that
version. A different scikit-learn will refuse to load them. The pin also sets a
Python ceiling: the backend needs Python 3.13 or older, because `scikit-learn` 1.6.1 has no
wheel for 3.14 and `pip` falls back to a source build, which an Application Control policy will
block. The evaluation in `evaluation/` is not affected: it reads JSON and never unpickles these
models, so `code/show.py` runs on 3.14 with a current scikit-learn. The three artefacts
(`trained_models.pkl`, `imputer.pkl`, `scaler.pkl`) are committed so the demo runs without
retraining, and they are exactly what `training/03_train_models.ipynb` writes.

---

## API

`POST /analyze`

```json
{
  "url": "https://example.com/login",
  "title": "Sign in",
  "url_features": {"url_length": 30, "dot_count": 1, "digit_count": 0, "suspicious_keyword_count": 1},
  "html_features": {"has_external_form_submit": 0, "hidden_input_signal": 1, "javascript_count": 12, "iframe_count": 0}
}
```

The model's URL features are recomputed server-side from `url`, so the values the extension sends
in `url_features` are for display only.

The response carries the extracted `domain_features` and `ssl_features`, `model_url_features`
(the URL features the models were actually served, including which suspicious words matched),
plus a `prediction` object: `verdict`, `phishing_votes`, `legitimate_votes`, `total_models`,
`phishing_probability` (mean across models), `models`, `features_used` (the exact 16 values given
to the models), `explanations`, and `decision_explanation`. If the model files cannot be loaded,
`prediction.available` is `false` and `prediction.error` says why.

Each entry in `models` carries its own `explanation`:

| Field | Meaning |
| --- | --- |
| `available` | `false` with an `error` when SHAP could not be computed for this model |
| `method` | `TreeSHAP (exact)` for the Random Forest and Decision Tree, `KernelSHAP (approximate, 512 coalitions, seed 0)` for the other four |
| `base_phishing_probability` | the model's phishing probability at the reference page |
| `predicted_phishing_probability` | the model's phishing probability for this page |
| `additivity_error` | `base + sum(contributions) - prediction`; zero means the explanation adds up |
| `all_features` | every feature with `points` (percentage points of phishing probability), `direction`, `fact` and `sentence` |
| `top_features`, `towards_phishing`, `towards_legitimate` | the same list filtered to contributions of at least one point |

SHAP values are in probability points for the phishing class (label 0), measured against a
reference page whose 16 features are all at their training medians. That reference is why the
per-model baselines differ: each model scores the same reference page differently.

`decision_explanation` explains the verdict rather than one model, because the verdict is a vote:
`based_on_models` lists the models that voted with it, and each feature carries the mean of their
contributions (`points`), the number that agree on its direction (`models_agreeing`), and a
plain-language `fact`. `summary` is a sentence built from the strongest of them;
`pushes_towards_phishing` and `pushes_towards_legitimate` split them by direction;
`negligible_features` and `unused_features` list what moved the prediction by less than a point
and what did not move it at all.

Example contribution:

```json
{
  "feature": "url_length",
  "label": "URL length",
  "value": "81",
  "missing": false,
  "shap_value": 0.198,
  "points": 19.8,
  "direction": "phishing",
  "fact": "The URL is 81 characters long (a typical URL in the training data is 28 characters)",
  "sentence": "The URL is 81 characters long (a typical URL in the training data is 28 characters), which pushed Random Forest strongly towards phishing (+19.8 points)."
}
```

---

## Known limitations

These come out of the data audit in the report (Chapter 6), and they are the interesting part of
the project rather than a footnote:

- **The `www.` prefix decides the verdict.** `https://github.com/` is flagged phishing (5/6
  votes) while `https://www.github.com/` is legitimate (0/6), and the same holds for Wikipedia
  and Stack Overflow. The models learned that legitimate URLs in the training subset are longer
  and have more dots. In a live test of six URLs, four were classified correctly.
- **Domain age is almost always imputed.** Registration data existed for about 4% of training
  URLs, and the training median (3,108 days) is what a brand new phishing domain gets filled
  with when RDAP fails.
- **RDAP is queried with the full hostname**, so lookups fail for subdomains
  (`www.google.com` instead of `google.com`).
- **Five of the sixteen features are constant** in the training data and contribute nothing, so
  the models effectively use eleven.
- **Only the two tree models are explained exactly.** KernelSHAP approximates the other four
  against a single reference page. The RBF SVM's probabilities are saturated, so its
  contributions are near zero however the page changes; the panel shows that rather than
  inventing reasons.

---

## Repository layout

```
backend/
  main.py                     FastAPI app, POST /analyze
  feature_extraction/         url_features.py, domain_features.py (DNS/RDAP), ssl_features.py
  model/                      predictor.py + trained_models.pkl, imputer.pkl, scaler.pkl
  xai/shap_explainer.py       SHAP for all six models plus the plain-language wording
extension/                    manifest.json, background.js, content.js, popup.html/js
training/                     the five Colab notebooks that build the dataset, train the
                              models and run the live tests
training/README.md            what each stage takes in and writes out
report/                       LaTeX source of the project report and its figures
test_pages/                   a local page for trying the extension out, plus a local
                              imitation phishing page (collects nothing)
tools/                        serve_test_pages.py, e2e_extension.py, verify_explanations.py
```

### Checking the explanations

```bash
python3 tools/serve_test_pages.py 8099          # serves test_pages/, phishing sample at a
                                                # phishing-looking URL
python3 tools/e2e_extension.py                  # loads the extension in Chromium, opens a
                                                # real page and the sample, screenshots the popup
python3 tools/verify_explanations.py URL ...    # deletion test: does removing a top feature
                                                # move the prediction the way SHAP claims?
```

`verify_explanations.py` also reports the additivity error, which is zero for every model.

---

## About this copy

Four-person B.Tech project, Semester 7, 2026-27, Department of Computer Science and Engineering,
Amrita School of Computing, Amritapuri Campus, under the guidance of Dr. Remya S.

This public repository was pushed as a fresh history from the project's files. Teammate names and
roll numbers have been removed, so the report's title and certificate pages list the authors
generically. The code, notebooks and results are unchanged.
