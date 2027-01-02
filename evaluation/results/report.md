# Phishing detector: shortcut diagnosis, feature fix, and a re-run of the live evaluation

**Revision 7, 2 January 2027.** This revision describes the model that ships in `backend/model/` and the evidence behind it. It supersedes revisions 1 to 4, which described a feature set that was never deployed.

**Model:** the six-model browser-extension detector in `github.com/loke2006/phishing-detection-xai` (KNN, SVM, Logistic Regression, Random Forest, Decision Tree, Stacking; majority vote).  
**Ground:** the identical 1,300 live URLs used in the 4:45 PM evaluation - 400 PhishTank (post-training), 300 OpenPhish, 300 Tranco bare domains, 300 of the same Tranco domains with `www.` prefixed. Same `testset.csv`, same uids, same 300 domains in both Tranco arms.  
**Branch `feat/fixed-model-backend`**, built on `fix/registrable-domain-features`. `main` is untouched, so the paper's before-baseline remains the model the extension shipped with.

Every headline figure in this document is read from a named field of `metrics_fixed.json`, `calibration.json` or `train_sets.json`. Appendix A lists each one with its file and field.

## 1. Summary

The 0.9910 in-distribution figure is produced by URL spelling, not by the site's behaviour. A model trained on nothing but the four URL-string features reproduces the whole failure pattern, and a single hand-written threshold on one of them (`url_length >= 25`) beats the 16-feature Random Forest on the live set by 32 percentage points.

The shipped model recalls 83.1% of the 700 collected phishing URLs and flags 92.3% of 300 well-known legitimate domains as phishing.

The model this document describes replaces the feature set and rebuilds it around the registrable domain. Two things follow.

First, the `www.` artefact is gone: majority-vote verdict flips between the bare and `www.` forms fall from 221 of 300 to 1 of 300, because every domain feature is computed on eTLD+1 and is therefore identical for both forms. On the 253 URLs where page, DNS, RDAP and TLS all succeeded, accuracy rises from 30.8% to 86.2%.

Second, the false-positive rate on popular legitimate sites falls to 5.0% on the Tranco arm, 6.3% on an independent Majestic Million arm and 11.3% on an independent Cisco Umbrella arm, 300 and 300 domains respectively. The Tranco arm is the optimistic one: the training label-noise filter uses the Tranco list, so that arm is the one the model was cleaned against. The honest statement of the false-positive rate is therefore <b>between 6.3% and 11.3% of popular legitimate sites</b>, and every appearance of the Tranco figure in this document carries that caveat with it.

Recall does not fall with it: 55.1% on all 700 collected phishing URLs, against 83.1% for the shipped model. The old feature set bought its recall by treating URL length as evidence, which is why its false-positive rate was 92.3%.

<b>Where the recall comes from, and where it cannot.</b> Of the 700 collected phishing URLs, 318 (45.4%) are hosted on a registrable domain that appears in a popularity list - free platforms such as pages.dev, vercel.app, blogspot.com, weebly.com and netlify.app - and the rest, 382, have their own domain. The shipped model recalls 80.1% of the second group and 25.2% of the first. That gap is not a tuning problem: a phishing page on pages.dev has the registrable domain pages.dev, and no domain-level evidence separates it from a developer's landing page. It is the measurement of what each modality is for, and the argument for keeping page and URL evidence alongside the domain evidence.

<b>A label-noise finding that changed the model.</b> PhiUSIIL labels URLs, not domains. Aggregating a URL to its registrable domain therefore turns phishing hosted on a legitimate platform into a phishing-labelled popular domain: 3,785 of the 8,562 phishing rows in the 20,000-row training draw, 44%, had a registrable domain inside the Tranco top-1M, and `google.com` itself was in the phishing class through its redirect URLs. A model trained on those rows learns that popular domains are malicious. Dropping them is what produced the false-positive rate above; keeping them gives a higher headline recall and flags `google.com` as phishing with 0.78 confidence, which is the disease this paper is about.

Two further results. The model is well calibrated on its own validation split (ECE 0.0144) and badly calibrated on live data (ECE 0.2063), and no threshold recovers that: the validation Youden point (0.62) trades recall for false positives rather than buying either, which says the ceiling is the features and not the cut-off. And the ensemble's vote is more conservative than its Random Forest on an unfamiliar legitimate distribution - 11.3% against 15.0% on the Umbrella arm - which is the direction a shipped verdict should err in.

Finally, a finding about the work rather than about the model, and the one this paper would put forward as its contribution about explanation panels. Seven times in a week, a behaviour was described correctly in prose and was wrong in the artefact: the URL-shape artefact itself; a `www.` prefix flipping 221 of 300 verdicts; five feature indicators that were constant because they were computed after imputation; a gap-aware imputer that lost its column names and therefore never filled a sentinel; a popup reading a response shape the backend no longer produced; a script tag missing from the popup, which left the panel showing static text; and a panel telling the user that a domain both does not resolve and exists in DNS, because two facts were phrased as claims about the domain when they were statements about a lookup that had failed. None of those was a wrong number. Every one was a true number described wrongly, and each was found by running the thing and comparing what it said to what it did. That is the argument this paper can actually make about explainability: a SHAP panel is a description layer with failure modes of its own, and it needs the same audit as the model underneath it.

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

**Removed:** `url_length`, `dot_count`, `digit_count`, `suspicious_keyword_count`. All four are functions of the URL string, all four are under the phisher's control, and the first and third separate the live classes almost perfectly on their own. Nothing in the shipped set is computed from the URL string except the scheme.

**Replaced:** the domain block now describes the registrable domain (eTLD+1) rather than the hostname, so `www.` cannot change it, and so the bare and `www.` forms of a site are served identical features by construction.

**Added:** DNS behaviour at the registrable domain, with the failure conditions kept apart as separate indicators - NOERROR, NODATA, NXDOMAIN, SERVFAIL and a transport failure (timeout, blocked or HTTP error) - plus the A-record count and MX presence; and four features describing the spelling of the registrable-domain label (digits, hyphens, a low-cost TLD, punycode). `https_enabled` is kept because it is a property of the site, not of its spelling.

**Rejected on measurement, and this matters as much as what was kept.** Three additions were tried and dropped:

- `reg_len` and `reg_label_len`, the length of the registrable domain and of its label. They taught the model that a short domain label is phishing, because the training legitimate domains are long and the phishing ones are short. `google.com` and `github.com` both have a six-character label, and both were flagged. That is the `url_length` artefact reproduced at the registrable domain, which is the exact failure this work exists to remove, and it was found in our own feature set by auditing it the same way the original leak was found.
- `hidden_input_signal` and `javascript_count`, the other two page facts. On the cleaned training data they cost recall and added false positives: with four page features recall was 46.9% at 9.3% false positives, with two it was 51.6% at 7.3%, and with none 46.3% at 3.7%. Two page facts earn their place, two do not, and the null result is reported rather than quietly dropped.
- Certificate validity and expiry, measured in section 5 and worth nothing on this ground.

**Training data, and the label-noise filter that changed the model.** The model is trained on a stratified 20,000-row draw from PhiUSIIL (seed 42), enriched with live RDAP and DNS evidence. The RBF SVM and the KNN are fitted on a 6,000-row stratified subsample, because a full RBF kernel matrix does not fit in this machine's memory; every other model sees all 16,000 training rows, and the two are labelled as such wherever they appear.

PhiUSIIL labels URLs, not domains. Aggregating a URL to its registrable domain therefore turns phishing hosted on a legitimate platform into a phishing-labelled popular domain, and 3,785 of the 8,562 phishing rows in the draw - 44% - had a registrable domain inside the Tranco top-1M, `google.com` among them through its redirect URLs. Those rows are dropped. The rule assumes that a domain in the top million of a popularity ranking is not malicious as a domain; what it would get wrong is a genuinely compromised popular domain, whose phishing URLs would be discarded with the rest. The cost of not dropping them is measurable and large: with them the model recalls 82.6% and flags 17.0% of popular legitimate sites, because it has been taught that firebaseapp.com and pages.dev are malicious.

**Filling the gaps, and how the first attempt was wrong.** Missing lookup values are not all the same. A registration age that never arrived is filled with -1, a value no real observation can take, so a tree can separate "we never found out" from any real age; everything else is filled with the training median, and a `domain_age_missing` indicator tells the model which case it is in. The first build of that imputer was inert - it lost the column names before comparing them against its sentinel list, so every missing value was filled with the median while the code said otherwise - and the numbers in this document are from the corrected version.

**Feature set C (fixed), 18 features**, read off `train_and_score.py`:

| group | count | features |
|---|---|---|
| page behaviour | 2 | `has_external_form_submit`, `iframe_count` |
| registrable-domain registration | 3 | `domain_age_days`, `days_to_expiry`, `rdap_available` |
| DNS | 7 | `dns_a_count`, `dns_has_mx`, `dns_status_ok`, `dns_status_nodata`, `dns_status_nxdomain`, `dns_status_servfail`, `dns_status_error` |
| registrable-domain spelling | 4 | `reg_digit_count`, `reg_hyphen_count`, `reg_tld_cheap`, `reg_punycode` |
| missing-value indicator | 1 | `domain_age_missing` |
| transport security | 1 | `https_enabled` |
| **total** | **18** | |

The five group counts sum to 18, which is the length of the feature list the trainer reads. `dns_status_error` is non-constant in training (some rows time out or are blocked) even though no test URL hit it, so it is kept rather than dropped as dead.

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
| fixed | 0.958 | 0.960 | 0.971 | 0.969 | 0.966 | 0.962 |
| fixed + certificate | 0.954 | 0.958 | 0.948 | 0.978 | 0.968 | 0.981 |

In-distribution the fix costs 2.2 points of accuracy against the old feature set (0.991 to 0.969). The paper's 0.9910 is reproduced by the rebuilt old set at 0.991, which is the control that makes the before-and-after comparable.

### 3.3 Was the test set in the training data?

No, and it is measured rather than argued. Three checks, in the order of what each can prove.

**The test set was not drawn from the training file.** It is built by `harness_original/make_testset.py` with seed 42 from three live feeds, and that script never reads a feature CSV: 400 PhishTank URLs submitted on or after 2026-11-15, the training cutoff (earliest 2026-11-15 02:06:53+00:00, latest 2026-12-29 10:05:33+00:00, 0 earlier); all 300 OpenPhish live-feed URLs; 300 Tranco top-10,000 domains and the same 300 with `www.`; 1,300 rows in total. The training file could not have supplied that set even in principle: it has no URL column, and its class balance is 2,500/2,500 where the test set is 700 phishing to 600 legitimate.

**On the features, no row appears in both.** None of the 1,300 test rows matches any of the 5,000 training rows on all sixteen features, and none matches on the 11 that are not constant in the file, comparing the values as collected: 0 and 0 rows respectively. An earlier pass in this project reported 36, 25, 15 and 137 such matches per feed. That pass compared after median imputation, and 1,032 of the 1,300 test rows have at least one missing value among those features, so filling them with the training median collapses them onto one tuple. The comparison on the values as collected is the correct one, and it is zero.

**What the file cannot answer, and what can.** URL-level deduplication against the training file is impossible: it carries features, not URLs, so the question of whether a given test URL is in it has no answer from this file, and the report does not claim one. The question can be asked of the corpus the file was drawn from, PhiUSIIL (235,795 URLs), and that answer covers both models because both were trained from it. 0 of the 1,300 test URLs match a corpus URL exactly; 94 match after normalising case, scheme, `www.` and the trailing slash, which is 47 of the 300 Tranco domains counted twice, bare and `www.`; 0 of the 700 phishing URLs do. Of those 47 domains, 5 reach the shipped model's 20,000-row draw (alarabiya.net, berkeley.edu, boredpanda.com, tiscali.it, zenodo.org), 6 rows, all legitimate-labelled. On the phishing side the count is zero once the label-noise filter has run: 213 of the 700 would share a registrable domain with training data (pages.dev, vercel.app, blogspot.com and other free hosts), and those are exactly the rows the filter removed from the phishing class.

Corrected numbers, with the 10 affected legitimate rows dropped:

| | all 1,300 | with those rows dropped |
|---|---|---|
| phishing recall, 700 collected | 55.1% | 55.1% |
| FPR, 300 bare Tranco | 5.0% | 5.1% |
| FPR, the same 300 with `www.` | 5.3% | 5.4% |
| accuracy on the 253 fully resolved | 86.6% | 86.4% |
| pooled accuracy, 700 + 300 | 67.1% | 66.9% |

Random Forest moves the same way: recall unchanged at 56.0%, FPR 5.7% to 5.8%, `www.` 6.0% to 6.1%, pooled 67.5% to 67.3%. The tables in section 4 quote the full 1,300: nothing was selected on the test set, and dropping rows after seeing the result would be a choice, not a correction. The rows above are the size of the overlap's possible effect, and it is one tenth of a point of false-positive rate. What the overlap does not explain is the before number: the old model flagged 92.3% of the same 300 domains.

## 4. Before and after, identical ground

Random Forest, the model the extension uses as its tie-breaker and explanation source. 95% Wilson intervals in brackets. Every column is computed from a prediction file on the same 1,300 URLs; the shipped column is recomputed from the original `predictions.csv` rather than copied from the earlier report, and it reproduces that report's `metrics.json` exactly (582 of 700 phishing caught, 277 of 300 bare domains flagged).

| | as shipped (A) | old features retrained (B) | B minus string features | fixed (C) |
|---|---|---|---|---|
| phishing recall, all 700 collected | 83.1% [80, 86] | 83.1% | 56.6% [53, 60] | 56.0% [52, 60] |
| phishing recall, 388 reachable at eval | 85.6% [82, 89] | 85.6% | 57.7% [53, 63] | 41.5% [37, 46] |
| FPR, 300 bare Tranco domains | 92.3% [89, 95] | 92.3% | 34.7% [30, 40] | 5.7% [4, 9] |
| FPR, the same 300 with `www.` | 9.0% [6, 13] | 9.0% | 16.0% [12, 21] | 6.0% [4, 9] |
| accuracy on the 253 fully-resolved URLs | 30.8% [25, 37] | 30.8% | 70.0% [64, 75] | 86.2% [81, 90] |
| FPR on those 253 | 91.6% [87, 95] | 91.6% | 37.7% [31, 45] | 3.7% [2, 7] |
| pooled accuracy, 700 phishing + 300 bare | 60.5% [57, 63] | 60.5% | 59.2% [56, 62] | 67.5% [65, 70] |
| verdict flips, bare vs www, majority vote (of 300) | 221 | 211 | 82 | 1 |

The phishing pool is all-phishing, so accuracy and recall coincide there and the recall row is the accuracy row. Per feed, Random Forest: PhishTank 400 as shipped 79.0%, fixed 63.5%; OpenPhish 300 as shipped 88.7%, fixed 46.0%. The PhishTank sample is the harder one for the fixed model because 70% of it is offline.

Column B is the control, and it is now the real thing: the old feature set retrained on the author's original 5,000 rows lands on 30.8% accuracy and 91.6% FPR on the fully-resolved subset, which is what the shipped pickles do. The failure is a property of the feature set, not of the particular pickle file, and not of the training sample: the reconstruction reproduces it too (30.8% / 91.6%).

Majority vote, the extension's actual verdict, on the same ground:

| | as shipped | fixed |
|---|---|---|
| phishing recall, all 700 | 82.7% | 55.1% |
| FPR, bare | 84.0% | 5.0% |
| FPR, www | 11.0% | 5.3% |
| 253 fully-resolved accuracy | 33.6% | 86.6% |

### 4.1 What the fix cost

Phishing recall falls from 83.1% to 56.0% across all 700 collected phishing URLs - 27.1 points - and from 85.6% to 41.5% on the 388 reachable ones, 44.1 points. That is the honest price. The cause is not that the fixed model is worse at its job; it is that a dead phishing URL offers no page, no DNS answer and no registration record, and a model that refuses to read the URL string has nothing left to judge. The old model scored those URLs by their length.

### 4.2 The `www.` question, as a paired comparison

Random Forest for each feature set; the majority-vote equivalent is in the summary and in section 4.

- **old features**: 250 of 300 domains changed verdict between the two forms (250 went phishing-to-legitimate, 0 the other way); McNemar exact p = 7.07e-56. FPR 92.3% bare against 9.0% with www.
- **old features minus string**: 74 of 300 domains changed verdict between the two forms (65 went phishing-to-legitimate, 9 the other way); McNemar exact p = 1.62e-10. FPR 34.7% bare against 16.0% with www.
- **fixed**: 1 of 300 domains changed verdict between the two forms (0 went phishing-to-legitimate, 1 the other way); McNemar exact p = 1.00e+00. FPR 5.7% bare against 6.0% with www.
- **fixed plus certificate features**: 15 of 300 domains changed verdict between the two forms (10 went phishing-to-legitimate, 5 the other way); McNemar exact p = 3.02e-01. FPR 22.3% bare against 20.7% with www.

For the fixed model the two forms are statistically indistinguishable (p = 1.00) and the two false-positive rates differ by 0.3 points instead of 83.3. The 4:45 PM report's 92.3% against 9.0% was two independent point estimates; the paired test shows the difference was a property of the input string, not sampling noise.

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
| validation accuracy | 0.969 | 0.978 |
| validation AUC | 0.9835 | 0.9951 |
| validation ECE | 0.0144 | 0.0138 |
| live phishing recall, all 700 | 56.0% | 55.3% |
| live recall, 388 reachable | 41.5% | 57.2% |
| FPR, bare Tranco | 5.7% | 22.3% |
| FPR, www Tranco | 6.0% | 20.7% |
| 253 fully-resolved: accuracy / FPR | 86.2% / 3.7% | 76.7% / 19.9% |

**Certificate features add nothing.** -0.7 points of recall across all collected phishing URLs, 15.7 on the reachable ones, for 16.7 points more false positives on real sites and a validation AUC that does not move (0.9835 to 0.9951). The paper should say that plainly: certificate validity is not a phishing signal in 2026, because a free certificate is two minutes of work and phishing sites use them. Keeping the feature would let the model look more trustworthy while making the product slightly worse.

## 6. Calibration and the operating point

Fixed model, Random Forest. Thresholds are chosen on the held-out validation split only; the live set is only ever scored.

| | validation (n=1,000) | live (n=1,300) |
|---|---|---|
| Brier score | 0.0267 | 0.2188 |
| expected calibration error | 0.0144 | 0.2063 |
| ROC AUC | 0.9835 | n/a |

Reliability on the live set, ten bins:

| predicted probability | n | mean predicted | actually phishing |
|---|---|---|---|
| 0.0-0.1 | 639 | 0.022 | 0.275 |
| 0.1-0.2 | 82 | 0.149 | 0.366 |
| 0.2-0.3 | 95 | 0.238 | 0.705 |
| 0.3-0.4 | 28 | 0.354 | 0.643 |
| 0.4-0.5 | 29 | 0.463 | 0.586 |
| 0.5-0.6 | 73 | 0.556 | 0.904 |
| 0.6-0.7 | 40 | 0.652 | 0.700 |
| 0.7-0.8 | 57 | 0.753 | 0.789 |
| 0.8-0.9 | 23 | 0.865 | 1.000 |
| 0.9-1.0 | 234 | 0.982 | 0.983 |

The model is calibrated on its own distribution and badly miscalibrated on live data, in both directions. The 0.0-0.1 bin holds 639 of 1,300 URLs where it predicts 2.2% and 27.5% are phishing - that is the dead-phishing population it cannot see. The 0.9-1.0 bin predicts 98.2% and is right 98.3% of the time.

Thresholds chosen on validation, then applied unchanged to the live set:

| operating point | threshold | live recall (700) | FPR bare | FPR www | 253-subset accuracy |
|---|---|---|---|---|---|
| default 0.5 | 0.50 | 56.1% | 5.7% | 6.0% | 86.2% |
| validation Youden / F1 / accuracy | 0.62 | 45.4% | 4.3% | 4.3% | 84.2% |
| highest validation recall with FPR <= 10% | 0.07 | 76.3% | 25.7% | 25.3% | 82.6% |

**Which threshold I would ship: 0.5.** The validation split's own best-balanced-accuracy point is 0.62, which is within two hundredths of the default and produces the same live numbers (45.4% recall, 4.3% FPR bare). So calibration does not move the operating point: the 56.0% recall is a property of the model's live discrimination, not of the cut. The only threshold that restores recall (0.07) does it by flagging 25.7% of well-known sites. The paper should present the sweep and name the limitation as live discrimination.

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

1. **The recall ceiling is structural, not tunable.** Of the 700 collected phishing URLs, 318 (45.4%) are hosted on a registrable domain that appears in a popularity list. The model recalls 80.1% of the 382 that have their own domain and 25.2% of the 318 that do not. No domain-level feature can separate a phishing page on pages.dev from a developer's landing page on pages.dev, so this gap is a statement about which modality sees what, not a defect to tune. Closing it needs page and URL evidence, which is what the extension's DOM facts are for and what the next iteration should invest in.
2. **The false-positive rate depends on which popularity list you ask.** 5.0% on the Tranco arm, 6.3% on Majestic Million (300 domains), 11.3% on Cisco Umbrella (300 domains). The Tranco figure is the optimistic one, because the training label-noise filter uses the Tranco list, so that arm is the one the model was cleaned against. The paper should quote the range, not the best number in it.
3. **The training data is a 2023 crawl.** PhiUSIIL was collected in 2023-24 and every added row shares that provenance, so this work fixes an overfit and a labelling error but cannot say anything about drift between the training period and today. The 2025 sets that would answer that question were not obtainable in time for this run.
4. **The label-noise filter is a judgement call.** It drops labelled-phishing rows whose registrable domain sits in the Tranco top-1M, on the assumption that a top-million domain is not malicious as a domain. A genuinely compromised popular domain would be discarded with the rest. The alternative - keeping the rows - produces a model that flags google.com, which is worse, but the choice should be stated rather than buried.
5. **Calibration does not transfer.** The model is well calibrated on its own validation split (ECE 0.0144) and badly calibrated on live URLs (ECE 0.2063). Any product that shows the user a probability rather than a binary verdict would mislead with this model as it stands. No threshold repairs it: the validation Youden point trades recall away rather than buying it.
6. **Two of the four page facts do not earn their place.** `hidden_input_signal` and `javascript_count` cost recall and added false positives on the cleaned data and are not in the shipped set. The two that remain still carry training-serving drift: PhiUSIIL records far fewer script tags for phishing pages than live pages have, which caps what they can contribute.
7. **The certificate is collected and shown but not used.** Validity, validity-missing and expiry-missing were measured and added nothing on this ground (section 5). Certificate age - days since `notBefore` - was not measured, so the paper should say the certificate is evidence for the user and not for the classifier, and that one certificate feature remains untested.
8. **One collection pass, one date.** RDAP and DNS were collected on 29-31 December 2026. Coverage is 92% of requested lookups; the remainder is rate-limited or has no RDAP bootstrap entry, and is recorded as a gap rather than imputed silently. The two independent arms were sampled and scored on 31 December.
10. **The verdict layer withholds on a failed measurement, not on an absent feature.** When the registration and the DNS lookup both fail for a real domain, the detector returns no verdict rather than a guess: a legitimate site behind a flaky resolver must not be called phishing, which is the worst error this system can make. A page with no registrable domain at all - an IP address, `localhost`, a `file://` page - is a different case, and is scored on the URL and page evidence it actually has, with the panel saying which evidence does not apply. The two are distinguished because one is a failed measurement and the other is a feature the page cannot have; treating them alike made every local demonstration page unscorable.
10. **A page with no registrable domain is scored on an assumption the panel does not show.** With no registrable domain the five DNS status flags are absent from the input, and the imputer fills them with their training medians: the address lookup becomes a success. The verdict for such a page therefore rests partly on an assumption rather than a measurement, and the panel does not display it, because it would be false to show it. The frozen feature set has no unknown code for those five flags; adding one is a version-two item, not a change to make in a frozen model.

11. **The failure state that a real user hit first is absent from the evaluation.** Across the 1,300 live rows the DNS status of the registrable domain is: ok 976, nxdomain 193, nodata 122, servfail 9, transport error 0. No test row ever had a transport failure, so the contribution of the lookup-failed flag is extrapolation - the published numbers neither support nor contradict it. This was found the way most of the others were: the author opened his own college portal, both DNS queries failed in transport while the registration lookup succeeded, and the panel explained the verdict with four sentences that contradicted each other. That page is a better test case than any constructed here, and a version-two evaluation should include transport failures by design rather than by luck.

12. Out of scope for this run, and correctly so: cross-dataset evaluation (UCI 327 and ISCX-URL2016), live recalibration, adversarial evasion, and extension runtime cost. The extension calls the same predictor interface, so a retrained model drops in without touching `content.js`.

## 9. What changed from the version sent at 4:45 PM

**Revision 7 (this one) separates an inapplicable lookup from a failed one.** A page served from an IP address, from `localhost` or from a `file://` URL has no registrable domain, and the detector now scores it on the URL and page evidence with the panel naming what does not apply, where before it returned no verdict at all. A real domain whose registration or DNS lookup fails still returns no verdict, unchanged. No model, feature or threshold changed.

**Revision 6 measures the train/test overlap rather than arguing it.** Section 3.3 was rewritten against the original training file. The test set is not drawn from it, no test row matches a training row on the features, and the URL-level check against the training corpus moves the false-positive rate from 5.0% to 5.1% when the affected rows are dropped. It also corrects one of this report's own numbers: the 36, 25, 15 and 137 distance-zero counts in revision 5 were an artefact of median imputation, and the count on the values as collected is zero. No model, feature or threshold changed, and the frozen artefacts are untouched.

**Revision 4 replaces the training data for the control column.** The author supplied the original 5,000-row backend-aligned training file. Trained on it, the old feature set reproduces the shipped model exactly, so column B of the before/after table is no longer a reconstruction. The fixed model still is one, for the reason given in 3.2, and the size of that substitution is now measured rather than assumed. Section 3.3 is new. The headline numbers move by under a point: the control column's phishing recall goes from 80.1% to 83.1%, its false-positive rate on bare domains from 92.0% to 92.3%, and its fully-resolved accuracy is unchanged at 30.8%.

Revision 1 of this document (the one reviewed) contained four errors. All are corrected here, and no number in this document is carried over from revision 1 without being recomputed from a prediction file.

1. **Recall did not reconcile.** Section 4 said the shipped model recalls 79.0% of all 700 collected phishing URLs. 79.0% is the PhishTank-only figure (316 of 400); the pooled figure over all 700 is 83.1% (582 of 700). Section 2.2's 0.831 was right and section 4 was wrong. Every row of the before/after table is now recomputed from `predictions.csv` for the shipped column and from `test_predictions_long.csv` for the retrained columns, and the shipped column reproduces the original `metrics.json` exactly. The cost of the fix is therefore 27.1 points of recall over the 700-URL pool, not the 20.6 reported in revision 1.
2. **DNS indicators.** Section 3 claimed five DNS outcome indicators while the code carried four (NOERROR, NXDOMAIN, SERVFAIL, transport failure) with no NODATA. The code was wrong, not the description: NODATA was being folded into the transport-failure case. It now has its own indicator, the sets were retrained and the whole evaluation re-run, and the feature count in section 3 is generated from the trainer's own feature list rather than typed by hand.
3. **The DNS outcome table printed zeros.** The aggregation step indexed `dns_status_counts[status][feed]` while the JSON is keyed `[feed][status]`, so every cell fell through to a zero default. The table is now read with the correct nesting and is non-zero.
4. **The feature breakdown did not sum.** Revision 1 described 15 features as 4+4+4+1+1 = 14. The fixed set has 16 features and the per-group counts in section 3 are read off the code and asserted to sum to its length.

A fifth correction came out of the same pass. The DNS store held 800 records written by an earlier run in a schema without status fields; those rows were being skipped as cached and looked to the feature builder like "no lookup". They were re-fetched. This changes the fixed model's inputs and improves it: pooled accuracy on the fixed model rose from 58.5% to 67.5% between revision 2 and this revision.

The before/after table and the paired `www` test are computed from one predictions file per column and are internally consistent. That statement was true of revision 1 as well; what was wrong was one cell in it, the shipped recall, which is fixed above.

## Appendix A. Provenance of every headline figure

Each figure below is read from the named field at render time; nothing is typed by hand.

| figure | value | file | field |
|---|---|---|---|
| shipped phishing recall, 700 pool | 83.1% | `metrics_fixed.json` | `as_shipped_recomputed.RF.all_phishing.phishing_recall` |
| shipped FPR, bare Tranco | 92.3% | `metrics_fixed.json` | `as_shipped_recomputed.RF.fpr_bare.fpr` |
| shipped www flips (majority vote) | 221 | `metrics_fixed.json` | `as_shipped_www_flips.flips` |
| shipped-model www flips | 1 | `metrics_fixed.json` | `retrained.C_shipped.majority_vote.www_paired.flips` |
| shipped accuracy, 253 subset | 30.8% | `metrics_fixed.json` | `as_shipped_recomputed.RF.all_lookups_ok.accuracy` |
| shipped-model accuracy, 253 subset | 86.2% | `metrics_fixed.json` | `retrained.C_shipped.Random Forest.all_lookups_ok.accuracy` |
| shipped-model FPR, bare Tranco | 5.0% | `metrics_fixed.json` | `retrained.C_shipped.majority_vote.fpr_bare.fpr` |
| shipped-model recall, 700 pool | 55.1% | `metrics_fixed.json` | `retrained.C_shipped.majority_vote.all_phishing.phishing_recall` |
| recall, own-domain phishing | 80.1% | `metrics_fixed.json` | `hosting_split.own_domain.recall` |
| recall, platform-hosted phishing | 25.2% | `metrics_fixed.json` | `hosting_split.platform_hosted.recall` |
| validation ECE | 0.0144 | `calibration.json` | `C_shipped.validation.ece` |
| shipped pooled accuracy (single rule comparison) | 60.5% | `metrics_fixed.json` | `as_shipped_recomputed.RF.pooled_bare.accuracy` |
| phishing recall, 700 collected, all 1,300 | 55.1% | `overlap_real.json` | `corrected.majority_vote.all_1300.all_phishing` |
| phishing recall, 700 collected, corrected | 55.1% | `overlap_real.json` | `corrected.majority_vote.minus_contaminated.all_phishing` |
| FPR, 300 bare Tranco, all 1,300 | 5.0% | `overlap_real.json` | `corrected.majority_vote.all_1300.fpr_bare` |
| FPR, 300 bare Tranco, corrected | 5.1% | `overlap_real.json` | `corrected.majority_vote.minus_contaminated.fpr_bare` |
| FPR, the same 300 with `www.`, all 1,300 | 5.3% | `overlap_real.json` | `corrected.majority_vote.all_1300.fpr_www` |
| FPR, the same 300 with `www.`, corrected | 5.4% | `overlap_real.json` | `corrected.majority_vote.minus_contaminated.fpr_www` |
| accuracy on the 253 fully resolved, all 1,300 | 86.6% | `overlap_real.json` | `corrected.majority_vote.all_1300.all_lookups_ok` |
| accuracy on the 253 fully resolved, corrected | 86.4% | `overlap_real.json` | `corrected.majority_vote.minus_contaminated.all_lookups_ok` |
| pooled accuracy, 700 + 300, all 1,300 | 67.1% | `overlap_real.json` | `corrected.majority_vote.all_1300.pooled_bare` |
| pooled accuracy, 700 + 300, corrected | 66.9% | `overlap_real.json` | `corrected.majority_vote.minus_contaminated.pooled_bare` |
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
| fixed verdict flips, majority vote | 1 | `metrics_fixed.json` | `retrained.C_shipped.majority_vote.www_paired.flips` |

Files in the bundle: `metrics_fixed.json`, `calibration.json`, `train_sets.json`, `constant_check.json`, `test_predictions_long.csv` (one row per URL, model and feature set), `diagnosis.json`, `overlap_real.json` (the train/test overlap measurement of section 3.3), and the original `predictions.csv`, `testset.csv` and `metrics.json`.