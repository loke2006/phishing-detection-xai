# Phishing Detection Browser Extension with Multimodal Features and Explainable AI

A Chromium (Manifest V3) extension backed by a FastAPI service that classifies the page you are
on as phishing or legitimate, and shows *why* with SHAP values from the Random Forest.

B.Tech project, Department of Computer Science and Engineering, Amrita School of Computing,
Amritapuri Campus. Guide: **Dr. Remya S**.

---

## What it does

- A content script reads the current page's URL and a few DOM facts and hands them to the
  extension's service worker.
- The service worker posts them to a local FastAPI backend, which computes the features exactly as
  in training - registrable domain, RDAP registration data, DNS over HTTPS, TLS - and runs six
  classifiers.
- The six models vote. The toolbar badge turns red (`!`) for phishing, green (`OK`) for
  legitimate, `?` when the vote ties, and `~` when the domain lookups both failed and the model
  declines to guess.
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
                                                    feature_extraction/ (registrable, domain, ssl)
                                                    model/predictor.py  (6 models, vote)
                                                    xai/shap_explainer.py (SHAP, all 6 models)
                                                                                  |
popup.js  <--chrome.storage.session, keyed by tab--  background.js  <---- JSON ----+
```

Results are stored per tab in `chrome.storage.session`, so they survive the MV3 service worker
being suspended, and the popup always shows the result for the tab you are looking at.

---

## The 18 features

Every model is trained and served on the same 18 features, in this order. Every domain feature is
computed on the **registrable domain** (eTLD+1), not the hostname, so `example.com` and
`www.example.com` are served identical features and get identical verdicts.

| Group | Feature | Meaning |
| --- | --- | --- |
| URL | `https_enabled` | 1 if the URL scheme is HTTPS |
| Page | `has_external_form_submit` | 1 if any form submits to a different site |
| Page | `iframe_count` | Number of `<iframe>` elements |
| Domain, RDAP | `domain_age_days` | Days since the registrable domain's registration event |
| Domain, RDAP | `days_to_expiry` | Days until the registration expires |
| Domain, RDAP | `rdap_available` | 1 if the registry returned a record at all |
| Domain, DNS | `dns_a_count` | Number of A records at the registrable domain |
| Domain, DNS | `dns_has_mx` | 1 if the domain publishes mail exchanger records |
| Domain, DNS | `dns_status_ok` | 1 if the A query returned answers |
| Domain, DNS | `dns_status_nodata` | 1 if the name exists with no address record |
| Domain, DNS | `dns_status_nxdomain` | 1 if the name does not exist in DNS |
| Domain, DNS | `dns_status_servfail` | 1 if the zone returned a server failure |
| Domain, DNS | `dns_status_error` | 1 if the lookup timed out, was refused or was blocked |
| Domain, spelling | `reg_digit_count` | Digits in the registrable domain label |
| Domain, spelling | `reg_hyphen_count` | Hyphens in the registrable domain label |
| Domain, spelling | `reg_tld_cheap` | 1 if the public suffix is on a fixed low-cost list (.xyz, .top, .shop, ...) |
| Domain, spelling | `reg_punycode` | 1 if the registrable domain contains `xn--` |
| Missing | `domain_age_missing` | 1 if the registration lookup failed |

The five DNS outcomes are separate indicators on purpose: "the domain does not exist" is evidence,
"we could not ask" is not, and the model is told which is which. Missing lookup values are filled
with `-1` rather than a plausible median, so a tree can separate "we never found out" from a real
age or count.

The certificate is collected and shown in the popup but is **not** a model input: validity and
expiry were measured on this ground and added nothing (see the report, section 5).

---

## Models and results

Six classifiers are trained on a stratified 20,000-row draw from PhiUSIIL (UCI 967, seed 42),
enriched with live RDAP and DNS evidence. Two corrections to the training data matter more than
the model choice:

- **Label noise.** PhiUSIIL labels URLs, not domains. Aggregating to eTLD+1 turns phishing hosted
  on a free platform into a phishing-labelled popular domain: 44% of the phishing rows in the draw
  had a registrable domain inside the Tranco top-1M, `google.com` among them. Those rows are
  dropped, because a model trained on them learns that popular domains are malicious.
- **Gap-aware imputation.** Lookup values that never arrived are filled with `-1`, not with the
  training median, so a failed lookup is distinguishable from a real observation.

The RBF SVM and the KNN are fitted on a 6,000-row stratified subsample, because a full RBF kernel
matrix does not fit in this machine's memory. Every other model sees all 16,000 training rows.
Those two rows are marked in the tables below.

### On the held-out 20% of the training draw (n = 3,243)

| Model | Accuracy | Phishing recall | FPR | ROC-AUC |
| --- | --- | --- | --- | --- |
| Logistic Regression | 0.9713 | 0.9204 | 0.0074 | 0.9869 |
| Random Forest | 0.9682 | 0.9277 | 0.0149 | 0.9835 |
| Decision Tree | 0.9648 | 0.9309 | 0.0210 | 0.9689 |
| Stacking | 0.9621 | 0.9393 | 0.0284 | 0.9861 |
| KNN *(6,000-row subsample)* | 0.9615 | 0.9340 | 0.0271 | 0.9780 |
| SVM *(6,000-row subsample)* | 0.9593 | 0.9246 | 0.0262 | 0.9850 |

### On the live 1,300-URL test set

400 PhishTank URLs submitted after training, the OpenPhish feed, and 300 Tranco top-10,000 domains
in bare and `www.` form. This is the number that matters, because the held-out split above shares
the training period.

| Metric | Random Forest | Six-model vote |
| --- | --- | --- |
| Phishing recall, 700 collected URLs | 56.0% | 55.1% |
| Phishing recall, 388 still reachable | 41.5% | 41.8% |
| False positives, 300 Tranco bare | 5.7% (17) | 5.0% (15) |
| False positives, 300 Tranco www | 6.0% (18) | 5.3% (16) |
| Accuracy where page, DNS, RDAP and TLS all succeeded (n = 253) | 86.2% | 86.6% |
| Pooled accuracy, 700 phishing + 300 bare | 67.5% | 67.1% |
| Bare/`www` verdict flips, of 300 | 1 | 1 |

Two independent popularity lists, scored with the same pickles, give the false-positive rate a
range rather than a single figure: **6.3%** on a 300-domain Majestic Million sample and **11.3%** on
a 300-domain Cisco Umbrella sample. The Tranco figure above is the optimistic end, because the
label-noise filter used Tranco.

### Where the recall goes

Of the 700 collected phishing URLs, 318 (45.4%) are hosted on a registrable domain that appears in
a popularity list - `pages.dev` 62, `vercel.app` 38, `blogspot.com` 26, `bolt.host` 25,
`weebly.com` 14, `netlify.app` 13. The vote recalls **80.1%** of the 382 URLs that have their own
domain and **25.2%** of the 318 that do not. A phishing page on `pages.dev` has the registrable
domain `pages.dev`; no domain-level feature can tell it from a developer's landing page. That gap is
what the page and URL evidence is for.

KNN, SVM, Logistic Regression and Stacking are served the scaled feature vector; Random Forest and
Decision Tree are served the imputed one. On a tied vote the verdict falls back to the Random Forest.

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

**Backend** (Python 3.11 or newer; the demo machine's Python 3.14 is fine):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows cmd: .venv\Scripts\activate
python -m pip install -r backend/requirements.txt
python -m uvicorn backend.main:app --reload --port 8000
```

Run it from the repository root: the backend imports `backend.*` as a package. Interactive API
docs are at `http://127.0.0.1:8000/docs`.

Two Windows notes, both learned the hard way on the demo machine:

- use `python`, not `python3`, in cmd;
- use `python -m uvicorn`, not `uvicorn.exe`. Application Control (Device Guard) policies block
  the generated `uvicorn.exe` with error 4551, while `python.exe` is allowed. Running the module
  through the interpreter avoids the block without changing any policy.

A successful start prints `Uvicorn running on http://127.0.0.1:8000` and `Application startup
complete.` A `ModuleNotFoundError` means the requirements install did not finish; a
`Device Guard` or `blocked by your organization` message means the `uvicorn.exe` shortcut was used
instead of `python -m uvicorn`.

`backend/requirements.txt` is pinned to versions that all publish a Windows `cp314` wheel, so
`pip install` never falls back to a source build on the demo machine. `shap` is pinned back to
0.51.0 for that reason: 0.54.x publishes only a free-threaded `cp314` wheel. The three artefacts
(`trained_models.pkl`, `imputer.pkl`, `scaler.pkl`) are committed, were built with scikit-learn
1.8.0, and load without a version warning; the pin in `requirements.txt` matches them.

**Extension:**

1. Open `chrome://extensions`.
2. Turn on Developer mode.
3. *Load unpacked*, and select the `extension/` folder.
4. Browse any site. The toolbar badge fills in after the page loads; click it for the popup.

A successful check: load `https://github.com/` and `https://www.github.com/` and the popup should
say LEGITIMATE for both, with the same features listed, because the features are computed on the
registrable domain. Load a page on `pages.dev` and it will usually say LEGITIMATE too - that is the
known limitation, not a bug.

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
reference page whose 18 features are all at their training medians. That reference is why the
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

These come out of the evaluation in `evaluation/` and they are the interesting part of the project
rather than a footnote. The model shipped here is the corrected one; the limitations below are the
ones that survive the correction.

- **Recall is capped by where phishing is hosted, not by the model.** 45.4% of the collected
  phishing URLs sit on free platforms whose registrable domain is legitimate. The model recalls
  80.1% of own-domain phishing and 25.2% of platform-hosted phishing. Closing that needs page and
  URL evidence, not more domain features.
- **The false-positive rate depends on which popularity list you ask.** 5.0% on the Tranco arm,
  6.3% on Majestic Million, 11.3% on Cisco Umbrella. The Tranco arm is the one the training filter
  was cleaned against, so it is the optimistic one; quote the range.
- **The training data is a 2023-24 crawl.** PhiUSIIL is the source and every added row shares that
  provenance, so this work cannot speak to drift between then and now.
- **The label-noise filter is a judgement call.** It drops labelled-phishing rows whose registrable
  domain is in the Tranco top-1M, assuming a top-million domain is not malicious as a domain. A
  genuinely compromised popular domain would be discarded with them. Keeping the rows instead
  produces a model that flags `google.com`, which is worse, but the assumption should be stated.
- **Calibration does not transfer.** ECE 0.014 on the validation split, 0.206 on live URLs. A
  product that shows a probability rather than a verdict would mislead; no threshold repairs it.
- **Two of the four page facts do not earn their place.** `hidden_input_signal` and
  `javascript_count` cost recall and added false positives on the cleaned data. The two that remain
  still carry training-serving drift.
- **The certificate is collected and shown but not used.** Validity and expiry were measured and
  added nothing; certificate age was never measured.
- **Only the two tree models are explained exactly.** KernelSHAP approximates the other four against
  a single reference page. The RBF SVM's probabilities are saturated, so its contributions are near
  zero however the page changes; the panel shows that rather than inventing reasons.
- **One collection pass, one date.** RDAP and DNS were collected on 29-31 December 2026; RDAP
  coverage is 92% of requested lookups and the rest is recorded as a gap rather than imputed.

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
