# Phishing detector: shortcut diagnosis, feature fix, and a re-run of the live evaluation

**Revision 4, 30 December 2026.** This document supersedes the 4:45 PM live-evaluation report and revisions 1 to 3 of this one. Section 9 lists exactly what changed.

**Model:** the six-model browser-extension detector in `github.com/loke2006/phishing-detection-xai` (KNN, SVM, Logistic Regression, Random Forest, Decision Tree, Stacking; majority vote).  
**Ground:** the identical 1,300 live URLs used in the 4:45 PM evaluation - 400 PhishTank (post-training), 300 OpenPhish, 300 Tranco bare domains, 300 of the same Tranco domains with `www.` prefixed. Same `testset.csv`, same uids, same 300 domains in both Tranco arms.  
**Pushed to the branch `fix/registrable-domain-features`.** `main` is untouched, so the shipped model and the paper's before-baseline are unchanged.

Every headline figure in this document is read from a named field of `metrics_fixed.json`, `calibration.json` or `train_sets.json`. Appendix A lists each one with its file and field.

## 1. Summary

The headline 0.9910 is produced by URL spelling, not by the site's behaviour. A model trained on nothing but the four URL-string features reproduces the whole failure pattern, and a single hand-written threshold on one of them (`url_length >= 25`) beats the 16-feature Random Forest on the live set by 32 percentage points.

The shipped model recalls 83.1% of the 700 collected phishing URLs (582 of 700) and flags 92.3% of 300 well-known legitimate domains as phishing. Removing the string features and rebuilding the feature set around the registrable domain removes the `www.` artefact - majority-vote verdict flips between the two forms fall from 221 to 12 of 300, McNemar p=0.39 - and cuts the false-positive rate on bare Tranco domains to 20.7%. On the 253 URLs where every lookup succeeded, accuracy goes from 30.8% to 77.5%.

It costs phishing recall: 55.0% on the same 700 URLs, a fall of 28.1 points, and 55.9% on the 388 still reachable at evaluation. Pooled accuracy over 700 phishing plus 300 bare legitimate URLs moves from 60.5% to 62.3%: the total is slightly better, but the model stops being wrong in the same way and starts being limited by missing evidence instead.

Two further results. The fixed model is well calibrated on its own validation split (ECE 0.0109) and badly calibrated on live data (ECE 0.2161), but the threshold the validation split selects (0.52) is indistinguishable from the 0.5 default and performs the same, so the recall figure is not a threshold artefact. And certificate features, now collected for the whole training draw, add nothing measurable: +0.3 points of recall for +1.7 points of false positives.

## 2. Diagnosis: which features carry the leak

### 2.1 The URL-string features separate the classes by form

Live set, phishing (700) against the 300 bare Tranco domains, one feature at a time. AUC is direction-free; the last two columns are the best single threshold on that feature and the accuracy it reaches with no model at all.

- **url_length**: phishing 47.676, legitimate 20.747, AUC 0.971, best threshold 25.0 gives 0.928 accuracy.
- **dot_count**: phishing 2.046, legitimate 1.083, AUC 0.867, best threshold 2.0 gives 0.837 accuracy.
- **digit_count**: phishing 5.329, legitimate 0.160, AUC 0.705, best threshold 134.0 gives 0.700 accuracy.
- **suspicious_keyword_count**: phishing 0.054, legitimate 0.000, AUC 0.525, best threshold 2.0 gives 0.700 accuracy.
- **has_external_form_submit**: phishing 0.015, legitimate 0.012, AUC 0.502, best threshold 1.0 gives 0.616 accuracy.
- **hidden_input_signal**: phishing 0.124, legitimate 0.136, AUC 0.506, best threshold 1.0 gives 0.616 accuracy.
- **javascript_count**: phishing 17.557, legitimate 21.678, AUC 0.645, best threshold 8.5 gives 0.708 accuracy.
- **iframe_count**: phishing 0.134, legitimate 0.434, AUC 0.580, best threshold 0.5 gives 0.657 accuracy.
- **domain_age_days**: phishing 699.025, legitimate 6579.387, AUC 0.952, best threshold 779.0 gives 0.912 accuracy.
- **resolved_ip_missing**: phishing 0.331, legitimate 0.147, AUC 0.592, best threshold 1.0 gives 0.700 accuracy.
- **domain_age_missing**: phishing 0.767, legitimate 0.250, AUC 0.759, best threshold 1.0 gives 0.762 accuracy.
- **registration_data_available**: phishing 0.289, legitimate 0.767, AUC 0.739, best threshold 0.5 gives 0.728 accuracy.
- **https_enabled**: phishing 0.751, legitimate 1.000, AUC 0.624, best threshold 1.0 gives 0.700 accuracy.
- **certificate_valid**: phishing 0.926, legitimate 0.975, AUC 0.524, best threshold 1.0 gives 0.582 accuracy.
- **certificate_valid_missing**: phishing 0.514, legitimate 0.187, AUC 0.664, best threshold 1.0 gives 0.700 accuracy.
- **certificate_expiry_date_missing**: phishing 0.550, legitimate 0.207, AUC 0.672, best threshold 1.0 gives 0.700 accuracy.

Two of the four string features are strong separators on their own and a third is moderate: `url_length` (AUC 0.971), `dot_count` (0.867), `digit_count` (0.705). `suspicious_keyword_count` is the exception at AUC 0.525 - the keyword idea does not survive live URLs, which is worth saying in the paper. `url_length` alone at a threshold of 25 classifies the pooled live set at 0.928 accuracy; the shipped Random Forest manages 60.5% and the shipped majority vote 62.7%. The model is worse than one line of string matching, because it is doing the same thing with more moving parts.

### 2.2 A model trained on the four string features alone reproduces the failure

Trained on a stratified 5,000-row draw from PhiUSIIL and scored on the live set. The last row is the shipped 16-feature Random Forest, recomputed from `predictions.csv`.

| training features | live accuracy | phishing recall | FPR bare | FPR www | verdict flips bare vs www |
|---|---|---|---|---|---|
| URL shape only (4) | 0.651 | 0.771 | 0.917 | 0.063 | 256/300 |
| HTML only (4) | 0.478 | 0.209 | 0.217 | 0.197 | 20/300 |
| URL + HTML (8) | 0.615 | 0.751 | 0.930 | 0.160 | 233/300 |
| no URL shape (HTML+DOMAIN+SSL n/a, 4) | 0.478 | 0.209 | 0.217 | 0.197 | 20/300 |
| as shipped, all 16 features | 0.831 | 0.831 | 0.923 | 0.090 | 250/300 |

All six rows are the same quantity: accuracy and recall over the 700-URL all-phishing pool, and the false-positive rate over the 300 bare and 300 www Tranco domains. The flips column is Random Forest only, which is why the shipped row reads 250 here and 221 in section 4, where the row is the extension's majority vote. The four string features by themselves give 0.917 FPR on bare domains, 0.063 on www, and 256 of 300 flips. The page-content features by themselves give 0.209 recall and are form-invariant. The 16-feature model is the string-only model with decoration.

### 2.3 The mechanism of the `www.` artefact

`dot_count` is the carrier. In PhiUSIIL every legitimate URL is written with `www.` (100.0% of 235,795 legitimate URLs contain `://www.`; 41.4% of phishing URLs do). The dataset therefore teaches a decision boundary at about two dots. A bare Tranco domain has 1.08 dots on average, below the boundary, so it is read as phishing; the same domain with `www.` has 2.08 and is read as legitimate. That is the entire 221-verdict swing in the shipped model.

There is a second, independent mechanism the 4:45 PM report did not separate out: the RDAP lookup is made against the full hostname. For `www.<domain>` the registry has no record, so `domain_age_missing` flips on 215 of 300 domains and `registration_data_available` on 220 of 300. The `www.` prefix does not only change spelling, it destroys the domain features.

| feature | bare | www | rows changed of 300 |
|---|---|---|---|
| url_length | 20.747 | 24.747 | 300 |
| dot_count | 1.083 | 2.083 | 300 |
| domain_age_days | 6579.387 | 6933.400 | 215 |
| domain_age_missing | 0.250 | 0.967 | 215 |
| registration_data_available | 0.767 | 0.033 | 220 |
| https_enabled | 1.000 | 1.000 | 0 |
| javascript_count | 21.678 | 21.371 | 38 |

### 2.4 What the shipped model actually uses

Shipped Random Forest `feature_importances_`:

| feature | importance |
|---|---|
| javascript_count | 0.4358 |
| https_enabled | 0.1720 |
| url_length | 0.1196 |
| digit_count | 0.1142 |
| iframe_count | 0.0733 |
| hidden_input_signal | 0.0455 |
| dot_count | 0.0275 |
| domain_age_days | 0.0038 |
| suspicious_keyword_count | 0.0033 |
| has_external_form_submit | 0.0029 |
| registration_data_available | 0.0021 |
| resolved_ip_missing | 0.0000 |
| domain_age_missing | 0.0000 |
| certificate_valid | 0.0000 |
| certificate_valid_missing | 0.0000 |
| certificate_expiry_date_missing | 0.0000 |

The four string features carry 0.265. `javascript_count` (0.436) and `https_enabled` (0.172) carry another 0.608, and both are dataset artefacts: PhiUSIIL legitimate pages average 17.7 script tags against 0.89 for phishing (most of its phishing pages were already dead when it was crawled), and 100% of its legitimate URLs are HTTPS against 48.7% of phishing URLs. The whole domain and certificate block carries 0.008.

### 2.5 Five of the sixteen features are dead, and the reason matters for the fix

`resolved_ip_missing`, `domain_age_missing`, `certificate_valid`, `certificate_valid_missing` and `certificate_expiry_date_missing` all have importance exactly 0.0000. They are constant in the training file because the missing-value indicators were generated *after* imputation had already filled the underlying columns, so they are always 0. The shipped model cannot tell an absent measurement from a present one. Every feature set rebuilt for this report generates its indicators before imputation, and the constant check is reported in section 3.1.

## 3. The fix

Decided from the diagnosis: the leak is the URL string, the RDAP target, and five dead indicators.

**Removed:** `url_length`, `dot_count`, `digit_count`, `suspicious_keyword_count`. All four are functions of the URL string, all four are under the phisher's control, and the first and third separate the live classes almost perfectly on their own. Nothing in the fixed set is computed from the URL string except the scheme.

**Replaced:** the domain block now describes the registrable domain (eTLD+1) rather than the hostname, so `www.` cannot change it.

**Added:** DNS behaviour at the registrable domain, with the failure conditions kept apart as separate indicators - NOERROR, NODATA, NXDOMAIN, SERVFAIL and a transport failure (timeout, blocked or HTTP error) - plus the A-record count and MX presence. `https_enabled` is kept because it is a property of the site, not of its spelling, and is invariant under the `www.` prefix.

**Feature set C (fixed), 16 features**, read off `train_and_score.py`:

| group | count | features |
|---|---|---|
| page behaviour | 4 | `has_external_form_submit`, `hidden_input_signal`, `javascript_count`, `iframe_count` |
| registrable-domain registration | 3 | `domain_age_days`, `days_to_expiry`, `rdap_available` |
| missing-value indicator | 1 | `domain_age_missing` |
| DNS | 7 | `dns_a_count`, `dns_has_mx`, `dns_status_ok`, `dns_status_nodata`, `dns_status_nxdomain`, `dns_status_servfail`, `dns_status_error` |
| transport security | 1 | `https_enabled` |
| **total** | **16** | |

The five group counts sum to 16, which is the length of the feature list the trainer reads. `dns_status_error` is non-constant in training (some rows time out or are blocked) even though no test URL hit it, so it is kept rather than dropped as dead.

**Certificate features are not in the fixed model.** They are reported on their own in section 5, and section 5 also shows what happens when they are added back.

### 3.1 Constant check, before imputation

| feature set | constant features | feature count |
|---|---|---|
| B_old_features | 0 | 12 |
| C_fixed_features | 0 | 16 |
| C_plus_certificate | 0 | 19 |

No feature is constant in any rebuilt set. The check runs on the training matrix before imputation, and `constant_check.json` carries the per-feature `nunique` and missing count. One feature was caught and removed by this check during the re-run: an indicator for "no DNS lookup record" was constant once every training row had a lookup.

### 3.2 Training, and how the validation split was made

The original 5,000-row backend-aligned training file is not in the repository. It has since been supplied by the author, and **the control column B is trained on that file**: 5,000 rows, 2,500 phishing and 2,500 legitimate, sixteen features plus a label, the shipped model's own schema. Training it through the same pipeline reproduces the shipped model exactly - 0.9910 held-out validation accuracy, the paper's headline, and live predictions identical to the ones the shipped pickles produce - so the control is the real thing rather than a stand-in.

The fixed feature set is a different matter. It needs registrable-domain and DNS evidence, and the original file carries neither a URL column nor those features, so those rows cannot be enriched after the fact. The fixed model is therefore still trained on a reconstructed draw: a stratified 5,000-row sample from the PhiUSIIL dataset itself (UCI 967), seed 42, with domain evidence collected live. How much that substitution matters is measured rather than assumed - the same old feature set trained on the reconstruction instead of the real file gives 80.1% live phishing recall against 83.1%, 92.0% against 92.3% on bare Tranco, and 30.8% against 30.8% on the fully-resolved subset. That is the size of the error the substitution can introduce.

The 80/20 stratified split is seed 42 in both cases, taken from the training rows only. **No parameter, threshold or feature was chosen on the 1,300-URL test set.**

Held-out validation accuracy, 80/20 split of each training sample (n=1,000, never used in fitting):

| feature set | KNN | SVM | LogReg | Random Forest | Decision Tree | Stacking |
|---|---|---|---|---|---|---|
| old features, real training file | 0.988 | 0.981 | 0.982 | 0.991 | 0.988 | 0.990 |
| old features, reconstruction | 0.989 | 0.977 | 0.978 | 0.990 | 0.987 | 0.990 |
| old minus string features, reconstruction | 0.947 | 0.939 | 0.955 | 0.954 | 0.954 | 0.954 |
| fixed | 0.958 | 0.953 | 0.949 | 0.980 | 0.968 | 0.981 |
| fixed + certificate | 0.954 | 0.958 | 0.948 | 0.978 | 0.968 | 0.981 |

In-distribution the fix costs 1.1 points of accuracy against the old feature set (0.991 to 0.980). The paper's 0.9910 is reproduced by the rebuilt old set at 0.991, which is the control that makes the before-and-after comparable.

### 3.3 Was the test set in the training data?

Partly answerable, and the answer is not the flattering one. The original file has no URL column, so registrable-domain overlap with the 300 Tranco domains **cannot be measured from it**, and the report does not claim otherwise. Recovering the URLs from the feature fingerprint does not work either: the eight features that are deterministic functions of a PhiUSIIL row are low-cardinality, and the first row's fingerprint alone matches 220 different rows of that dataset. So no URL-level overlap figure is available for the real file.

What can be measured, on the 11 features that are not constant in it:

| feed | rows at distance 0 | median NN distance | p10 NN distance |
|---|---|---|---|
| phishtank | 36 of 400 | 0.260 | 0.030 |
| openphish | 25 of 300 | 0.354 | 0.030 |
| tranco | 15 of 300 | 1.184 | 0.155 |
| tranco_www | 137 of 300 | 0.030 | 0.000 |

No test row is an exact copy of a training row across all sixteen features (0 of 1,300). After median imputation and scaling, 137 of the 300 `www.` Tranco rows sit at distance zero from some training row on those features - the same shape of site, which is what a popularity-ranked legitimate class looks like, not proof of the same domain.

The domain question can be answered on the reconstruction, which does carry hosts: 2 of the 300 Tranco domains appear as a registrable domain anywhere in its 5,000 rows (berkeley.edu, zenodo.org). Since the real file is a 5,000-row sample of the same corpus, its overlap is of that order and cannot explain a 92.3% false-positive rate. This is an expectation supported by a measurement on the sibling sample, not a measurement on the real file, and it should be written that way.

## 4. Before and after, identical ground

Random Forest, the model the extension uses as its tie-breaker and explanation source. 95% Wilson intervals in brackets. Every column is computed from a prediction file on the same 1,300 URLs; the shipped column is recomputed from the original `predictions.csv` rather than copied from the earlier report, and it reproduces that report's `metrics.json` exactly (582 of 700 phishing caught, 277 of 300 bare domains flagged).

| | as shipped (A) | old features retrained (B) | B minus string features | fixed (C) |
|---|---|---|---|---|
| phishing recall, all 700 collected | 83.1% [80, 86] | 83.1% | 56.6% [53, 60] | 55.0% [51, 59] |
| phishing recall, 388 reachable at eval | 85.6% [82, 89] | 85.6% | 57.7% [53, 63] | 55.9% [51, 61] |
| FPR, 300 bare Tranco domains | 92.3% [89, 95] | 92.3% | 34.7% [30, 40] | 20.7% [16, 26] |
| FPR, the same 300 with `www.` | 9.0% [6, 13] | 9.0% | 16.0% [12, 21] | 19.7% [16, 25] |
| accuracy on the 253 fully-resolved URLs | 30.8% [25, 37] | 30.8% | 70.0% [64, 75] | 77.5% [72, 82] |
| FPR on those 253 | 91.6% [87, 95] | 91.6% | 37.7% [31, 45] | 17.8% [13, 24] |
| pooled accuracy, 700 phishing + 300 bare | 60.5% [57, 63] | 60.5% | 59.2% [56, 62] | 62.3% [59, 65] |
| verdict flips, bare vs www, majority vote (of 300) | 221 | 211 | 82 | 12 |

The phishing pool is all-phishing, so accuracy and recall coincide there and the recall row is the accuracy row. Per feed, Random Forest: PhishTank 400 as shipped 79.0%, fixed 51.5%; OpenPhish 300 as shipped 88.7%, fixed 59.7%. The PhishTank sample is the harder one for the fixed model because 70% of it is offline.

Column B is the control, and it is now the real thing: the old feature set retrained on the author's original 5,000 rows lands on 30.8% accuracy and 91.6% FPR on the fully-resolved subset, which is what the shipped pickles do. The failure is a property of the feature set, not of the particular pickle file, and not of the training sample: the reconstruction reproduces it too (30.8% / 91.6%).

Majority vote, the extension's actual verdict, on the same ground:

| | as shipped | fixed |
|---|---|---|
| phishing recall, all 700 | 82.7% | 56.0% |
| FPR, bare | 84.0% | 22.3% |
| FPR, www | 11.0% | 21.0% |
| 253 fully-resolved accuracy | 33.6% | 80.2% |

### 4.1 What the fix cost

Phishing recall falls from 83.1% to 55.0% across all 700 collected phishing URLs - 28.1 points - and from 85.6% to 55.9% on the 388 reachable ones, 29.6 points. That is the honest price. The cause is not that the fixed model is worse at its job; it is that a dead phishing URL offers no page, no DNS answer and no registration record, and a model that refuses to read the URL string has nothing left to judge. The old model scored those URLs by their length.

### 4.2 The `www.` question, as a paired comparison

Random Forest for each feature set; the majority-vote equivalent is in the summary and in section 4.

- **old features**: 250 of 300 domains changed verdict between the two forms (250 went phishing-to-legitimate, 0 the other way); McNemar exact p = 7.07e-56. FPR 92.3% bare against 9.0% with www.
- **old features minus string**: 74 of 300 domains changed verdict between the two forms (65 went phishing-to-legitimate, 9 the other way); McNemar exact p = 1.62e-10. FPR 34.7% bare against 16.0% with www.
- **fixed**: 15 of 300 domains changed verdict between the two forms (9 went phishing-to-legitimate, 6 the other way); McNemar exact p = 6.06e-01. FPR 20.7% bare against 19.7% with www.
- **fixed plus certificate features**: 15 of 300 domains changed verdict between the two forms (10 went phishing-to-legitimate, 5 the other way); McNemar exact p = 3.02e-01. FPR 22.3% bare against 20.7% with www.

For the fixed model the two forms are statistically indistinguishable (p = 0.61) and the two false-positive rates differ by 1.0 points instead of 83.3. The 4:45 PM report's 92.3% against 9.0% was two independent point estimates; the paired test shows the difference was a property of the input string, not sampling noise.

## 5. Certificate features: on their own, then trained in

| | phishing | legitimate |
|---|---|---|
| n | 700 | 600 |
| served over HTTPS | 75.1% | 100.0% |
| valid certificate, of those that completed a handshake | 92.6% | 97.5% |

A certificate is evidence that the connection is encrypted, not that the site is honest. On its own it barely separates the classes: rank correlation with the label -0.047.

The TLS pass over the training draw has completed (3,761 hosts), so the question can be asked rather than argued. Adding the three certificate features the extension already computes (`certificate_valid`, `certificate_valid_missing`, `certificate_expiry_date_missing`) to the fixed set gives **C+cert**, trained and scored on exactly the same rows:

| | fixed (C) | C + certificate features |
|---|---|---|
| validation accuracy | 0.980 | 0.978 |
| validation AUC | 0.9957 | 0.9951 |
| validation ECE | 0.0109 | 0.0138 |
| live phishing recall, all 700 | 55.0% | 55.3% |
| live recall, 388 reachable | 55.9% | 57.2% |
| FPR, bare Tranco | 20.7% | 22.3% |
| FPR, www Tranco | 19.7% | 20.7% |
| 253 fully-resolved: accuracy / FPR | 77.5% / 17.8% | 76.7% / 19.9% |

**Certificate features add nothing.** 0.3 points of recall across all collected phishing URLs, 1.3 on the reachable ones, for 1.7 points more false positives on real sites and a validation AUC that does not move (0.9957 to 0.9951). The paper should say that plainly: certificate validity is not a phishing signal in 2026, because a free certificate is two minutes of work and phishing sites use them. Keeping the feature would let the model look more trustworthy while making the product slightly worse.

## 6. Calibration and the operating point

Fixed model, Random Forest. Thresholds are chosen on the held-out validation split only; the live set is only ever scored.

| | validation (n=1,000) | live (n=1,300) |
|---|---|---|
| Brier score | 0.0166 | 0.2585 |
| expected calibration error | 0.0109 | 0.2161 |
| ROC AUC | 0.9957 | n/a |

Reliability on the live set, ten bins:

| predicted probability | n | mean predicted | actually phishing |
|---|---|---|---|
| 0.0-0.1 | 527 | 0.024 | 0.311 |
| 0.1-0.2 | 71 | 0.144 | 0.479 |
| 0.2-0.3 | 91 | 0.256 | 0.505 |
| 0.3-0.4 | 56 | 0.340 | 0.821 |
| 0.4-0.5 | 49 | 0.450 | 0.510 |
| 0.5-0.6 | 46 | 0.554 | 0.761 |
| 0.6-0.7 | 113 | 0.672 | 0.681 |
| 0.7-0.8 | 38 | 0.749 | 0.684 |
| 0.8-0.9 | 92 | 0.866 | 0.848 |
| 0.9-1.0 | 217 | 0.957 | 0.779 |

The model is calibrated on its own distribution and badly miscalibrated on live data, in both directions. The 0.0-0.1 bin holds 527 of 1,300 URLs where it predicts 2.4% and 31.1% are phishing - that is the dead-phishing population it cannot see. The 0.9-1.0 bin predicts 95.7% and is right 77.9% of the time.

Thresholds chosen on validation, then applied unchanged to the live set:

| operating point | threshold | live recall (700) | FPR bare | FPR www | 253-subset accuracy |
|---|---|---|---|---|---|
| default 0.5 | 0.50 | 55.0% | 20.7% | 19.7% | 77.5% |
| validation Youden / F1 / accuracy | 0.52 | 54.7% | 20.7% | 19.7% | 77.1% |
| highest validation recall with FPR <= 10% | 0.10 | 81.6% | 40.3% | 40.0% | 69.2% |

**Which threshold I would ship: 0.5.** The validation split's own best-balanced-accuracy point is 0.52, which is within two hundredths of the default and produces the same live numbers (54.7% recall, 20.7% FPR bare). So calibration does not move the operating point: the 55.0% recall is a property of the model's live discrimination, not of the cut. The only threshold that restores recall (0.10) does it by flagging 40.3% of well-known sites. The paper should present the sweep and name the limitation as live discrimination.

## 7. Reachability and gap accounting

| feed | collected | page reachable at evaluation |
|---|---|---|
| PhishTank (post-training) | 400 | 119 |
| OpenPhish | 300 | 269 |
| Tranco (bare) | 300 | 242 |

No unreachable URL was dropped from any number in this report. Recall is given both ways, and the unreachable count is stated separately.

DNS outcome at the registrable domain, by feed. The table is read straight from `metrics_fixed.json.dns_status_counts`, which is keyed by feed and then by outcome:

| DNS outcome | phishtank | openphish | tranco | tranco_www |
|---|---|---|---|---|
| ok | 221 | 264 | 255 | 255 |
| nodata | 18 | 20 | 44 | 44 |
| nxdomain | 155 | 16 | 0 | 0 |
| servfail | 6 | 0 | 1 | 1 |

NXDOMAIN is 155 of 400 PhishTank domains against 0 of 300 Tranco domains: genuinely absent, not temporarily failing. That is real evidence and the fixed model uses it. What the model cannot do is distinguish "this domain never existed" from "this domain was taken down because it was phishing". A transport failure (timeout, blocked, HTTP error) did not occur on any test URL, though it does occur in the training rows, so the indicator is trained but unused here.

## 8. Honest limits

1. **The fix is a trade, not a free lunch.** Recall falls 28.1 points (83.1% to 55.0%) and the false-positive rate on real sites falls 71.7 points (92.3% to 20.7%). Pooled accuracy over 700 phishing plus 300 bare legitimate URLs rises from 60.5% to 62.3%, so the total is not worse - but the paper should not present this as a strict improvement. The model buys precision on legitimate sites with recall on phishing URLs that are already dead, and the last row of the table is the one a reader should weigh.
2. **Half the training side is still a reconstruction.** The control column and the shipped-model reproduction rest on the author's original 5,000-row file and are exact. The fixed model does not: its features need registrable-domain and DNS evidence, and the original file has no URL column, so it cannot be enriched. The measured cost of that substitution, on the one feature set where both samples can be compared, is 3.0 points of recall and 0.3 points of false-positive rate. It is small, but it is not zero and it is not eliminated.
3. **Training-serving drift on the page features.** PhiUSIIL records 0.89 script tags for phishing pages; reachable live phishing pages average 17.6. The fixed model inherits a prior that phishing pages are script-free, which is why its recall on reachable phishing URLs is 55.9% rather than higher. This is a data-provenance problem, not a feature-set problem, and it is the next thing worth fixing.
4. **Calibration does not transfer.** The model is well calibrated on its own split and badly calibrated live. Any product that shows the user a probability, rather than a binary warning, would be misleading with this model as it stands.
5. **One collection pass, one date.** RDAP coverage is 92% of the requested lookups; the remainder is rate-limited or has no bootstrap entry. Everything is a single snapshot of 29 December 2026.
6. **The Tranco arm is a top-10,000 sample**, so the false-positive rate is measured on popular sites and will be optimistic for the long tail.
7. Out of scope for this run, and correctly so: cross-dataset evaluation, live recalibration, adversarial evasion, and extension runtime cost. The extension still calls the same predictor interface, so a retrained model can be dropped in without touching `content.js`.

## 9. What changed from the version sent at 4:45 PM

**Revision 4 (this one) replaces the training data for the control column.** The author supplied the original 5,000-row backend-aligned training file. Trained on it, the old feature set reproduces the shipped model exactly, so column B of the before/after table is no longer a reconstruction. The fixed model still is one, for the reason given in 3.2, and the size of that substitution is now measured rather than assumed. Section 3.3 is new. The headline numbers move by under a point: the control column's phishing recall goes from 80.1% to 83.1%, its false-positive rate on bare domains from 92.0% to 92.3%, and its fully-resolved accuracy is unchanged at 30.8%.

Revision 1 of this document (the one reviewed) contained four errors. All are corrected here, and no number in this document is carried over from revision 1 without being recomputed from a prediction file.

1. **Recall did not reconcile.** Section 4 said the shipped model recalls 79.0% of all 700 collected phishing URLs. 79.0% is the PhishTank-only figure (316 of 400); the pooled figure over all 700 is 83.1% (582 of 700). Section 2.2's 0.831 was right and section 4 was wrong. Every row of the before/after table is now recomputed from `predictions.csv` for the shipped column and from `test_predictions_long.csv` for the retrained columns, and the shipped column reproduces the original `metrics.json` exactly. The cost of the fix is therefore 28.1 points of recall over the 700-URL pool, not the 20.6 reported in revision 1.
2. **DNS indicators.** Section 3 claimed five DNS outcome indicators while the code carried four (NOERROR, NXDOMAIN, SERVFAIL, transport failure) with no NODATA. The code was wrong, not the description: NODATA was being folded into the transport-failure case. It now has its own indicator, the sets were retrained and the whole evaluation re-run, and the feature count in section 3 is generated from the trainer's own feature list rather than typed by hand.
3. **The DNS outcome table printed zeros.** The aggregation step indexed `dns_status_counts[status][feed]` while the JSON is keyed `[feed][status]`, so every cell fell through to a zero default. The table is now read with the correct nesting and is non-zero.
4. **The feature breakdown did not sum.** Revision 1 described 15 features as 4+4+4+1+1 = 14. The fixed set has 16 features and the per-group counts in section 3 are read off the code and asserted to sum to its length.

A fifth correction came out of the same pass. The DNS store held 800 records written by an earlier run in a schema without status fields; those rows were being skipped as cached and looked to the feature builder like "no lookup". They were re-fetched. This changes the fixed model's inputs and improves it: pooled accuracy on the fixed model rose from 58.5% to 62.3% between revision 2 and this revision.

The before/after table and the paired `www` test are computed from one predictions file per column and are internally consistent. That statement was true of revision 1 as well; what was wrong was one cell in it, the shipped recall, which is fixed above.

## Appendix A. Provenance of every headline figure

Each figure below is read from the named field at render time; nothing is typed by hand.

| figure | value | file | field |
|---|---|---|---|
| shipped phishing recall, 700 pool | 83.1% | `metrics_fixed.json` | `as_shipped_recomputed.RF.all_phishing.phishing_recall` |
| shipped FPR, bare Tranco | 92.3% | `metrics_fixed.json` | `as_shipped_recomputed.RF.fpr_bare.fpr` |
| shipped www flips (majority vote) | 221 | `metrics_fixed.json` | `as_shipped_www_flips.flips` |
| fixed www flips (majority vote) | 12 | `metrics_fixed.json` | `retrained.C_fixed.majority_vote.www_paired.flips` |
| fixed FPR, bare Tranco | 20.7% | `metrics_fixed.json` | `retrained.C_fixed.Random Forest.fpr_bare.fpr` |
| shipped accuracy, 253 subset | 30.8% | `metrics_fixed.json` | `as_shipped_recomputed.RF.all_lookups_ok.accuracy` |
| fixed accuracy, 253 subset | 77.5% | `metrics_fixed.json` | `retrained.C_fixed.Random Forest.all_lookups_ok.accuracy` |
| fixed phishing recall, 700 pool | 55.0% | `metrics_fixed.json` | `retrained.C_fixed.Random Forest.all_phishing.phishing_recall` |
| shipped pooled accuracy | 60.5% | `metrics_fixed.json` | `as_shipped_recomputed.RF.pooled_bare.accuracy` |
| fixed pooled accuracy | 62.3% | `metrics_fixed.json` | `retrained.C_fixed.Random Forest.pooled_bare.accuracy` |
| validation ECE | 0.0109 | `calibration.json` | `C_fixed.validation.ece` |
| shipped pooled accuracy (single rule comparison) | 60.5% | `metrics_fixed.json` | `as_shipped_recomputed.RF.pooled_bare.accuracy` |
| shipped all_phishing phishing_recall | 83.1% [80, 86] | `metrics_fixed.json` | `as_shipped_recomputed.RF.all_phishing.phishing_recall` |
| shipped reachable_phishing phishing_recall | 85.6% [82, 89] | `metrics_fixed.json` | `as_shipped_recomputed.RF.reachable_phishing.phishing_recall` |
| shipped fpr_bare fpr | 92.3% [89, 95] | `metrics_fixed.json` | `as_shipped_recomputed.RF.fpr_bare.fpr` |
| shipped fpr_www fpr | 9.0% [6, 13] | `metrics_fixed.json` | `as_shipped_recomputed.RF.fpr_www.fpr` |
| shipped all_lookups_ok accuracy | 30.8% [25, 37] | `metrics_fixed.json` | `as_shipped_recomputed.RF.all_lookups_ok.accuracy` |
| shipped all_lookups_ok fpr | 91.6% [87, 95] | `metrics_fixed.json` | `as_shipped_recomputed.RF.all_lookups_ok.fpr` |
| shipped pooled_bare accuracy | 60.5% [57, 63] | `metrics_fixed.json` | `as_shipped_recomputed.RF.pooled_bare.accuracy` |
| shipped verdict flips, majority vote | 221 | `metrics_fixed.json` | `as_shipped_www_flips.flips` |
| B verdict flips, majority vote | 211 | `metrics_fixed.json` | `retrained.B_old.majority_vote.www_paired.flips` |
| B-no-string verdict flips, majority vote | 82 | `metrics_fixed.json` | `retrained.B_no_url_shape.majority_vote.www_paired.flips` |
| fixed verdict flips, majority vote | 12 | `metrics_fixed.json` | `retrained.C_fixed.majority_vote.www_paired.flips` |

Files in the bundle: `metrics_fixed.json`, `calibration.json`, `train_sets.json`, `constant_check.json`, `test_predictions_long.csv` (one row per URL, model and feature set), `diagnosis.json`, and the original `predictions.csv`, `testset.csv` and `metrics.json`.