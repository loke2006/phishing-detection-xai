"""Generate the results document (markdown) from out/metrics.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "out" / "metrics.json").read_text())
MODELS = ["KNN", "SVM", "Logistic Regression", "Random Forest", "Decision Tree", "Stacking"]


def pct(x):
    if x is None or (isinstance(x, float) and x != x):
        return "n/a"
    return f"{100*x:.1f}%"


def f3(x):
    if x is None or (isinstance(x, float) and x != x):
        return "n/a"
    return f"{x:.3f}"


def model_table(block, caption):
    rows = []
    for k in MODELS + ["majority_vote"]:
        d = block[k]
        name = "Majority vote (system)" if k == "majority_vote" else k
        rows.append(f"| {name} | {pct(d['accuracy'])} | {f3(d['phishing_precision'])} | "
                    f"{f3(d['phishing_recall'])} | {f3(d['legit_precision'])} | "
                    f"{f3(d['legit_recall'])} | {pct(d['fpr_legit'])} | "
                    f"{d['tp']} | {d['fp']} | {d['tn']} | {d['fn']} |")
    head = ("| Model | Accuracy | Phishing prec. | Phishing recall | Legit prec. | Legit recall | "
            "FPR on legit | TP | FP | TN | FN |\n"
            "|---|---|---|---|---|---|---|---|---|---|---|")
    return caption + "\n\n" + head + "\n" + "\n".join(rows) + "\n"


src = m["sources"]
g = m["gaps"]
ws = m["www_sensitivity"]
asv = m["as_served"]
uff = m["url_form_features"]

md = f"""---
title: "Live post-training evaluation of the phishing detector"
subtitle: "Objective 2 and objective 4 evidence: current phishing feeds and Tranco legitimate sites"
date: "29 December 2026"
---

# 1. What this document reports

The proposal commits to evaluating the detector on *current* phishing URLs and
recognised legitimate sites, reporting class-wise precision and recall and the false
positive rate on legitimate sites, and to measuring the information gaps that the
live lookups leave behind. This document is that evaluation, run against the
repository `loke2006/phishing-detection-xai` at its public HEAD.

The short version: the 0.9910 accuracy reported in the README comes from a random
split of one dataset. On URLs collected today, phishing recall is **79-89%** rather
than 99%, and the false positive rate on legitimate sites ranges from **9% to 92%**
depending only on whether the address has a `www.` prefix. The failure is not a
mystery and it is not noise: it is the URL-shape shortcut that the report's own
Chapter 6 audit identified, now measured at scale.

# 2. Test set

All data was pulled on 29 December 2026 (IST). Nothing is synthetic and no URL was
chosen by hand.

| Source | Role | URLs used | How the sample was drawn |
|---|---|---|---|
| PhishTank online-valid feed | Phishing, temporally clean | {src['phishtank']['n']} | All {400} sampled with seed 42 from the 3,060 unique URLs whose `submission_time` is on or after 2026-11-15, the date the models were trained and serialised. Verified and online at feed time. |
| OpenPhish live feed | Phishing, second source | {src['openphish']['n']} | Every URL in the feed at pull time (roughly the last 24 hours of reports). |
| Tranco top-1m (list dated 28 Dec 2026) | Legitimate | {src['tranco']['n']} | Random sample of 300 domains with seed 42 from ranks 1-10,000, each as `https://<domain>/`. |
| Tranco, `www.` form | Legitimate, secondary | {src['tranco_www']['n']} | The same 300 domains as `https://www.<domain>/`, to isolate the `www.` effect on a real legitimate set. |

Why this counts as post-training. The training data is a 5,000-row subset of
PhiUSIIL; UCI records the dataset as donated on 3 March 2024, so every training URL
predates that date. The models were trained and pickled on 15 November 2026 (report,
Chapter 6, reproducibility note). The PhishTank sample is restricted to submissions
after 15 November 2026 and the OpenPhish feed is current. No phishing URL in the
test set could have appeared in training.

Two limits on that claim, stated plainly. First, the 5,000-row training CSV is not in
the repository, so the overlap between Tranco domains and the training legitimate
URLs cannot be measured directly; popular domains are likely to appear in PhiUSIIL,
which makes the legitimate-side numbers optimistic rather than pessimistic. Second,
the feeds contain only URLs that were live when the feed was built; some had already
died by the time we fetched them (section 5).

# 3. Method: the same code on both sides

The point of objective 1 is that features must mean the same thing in training and at
inference. The harness therefore does not reimplement the model's inputs:

* `url_length`, `dot_count`, `digit_count`, `suspicious_keyword_count` come from
  `backend/feature_extraction/url_features.py`, called directly.
* `domain_age_days`, `resolved_ip_missing`, `registration_data_available` come from
  the RDAP and DNS logic in `backend/feature_extraction/domain_features.py`, with the
  same `rdap.org` URL and the same event parsing (`parse_rdap_events`,
  `calculate_domain_age`).
* `https_enabled`, `certificate_valid` and the two certificate-missing flags come from
  `backend/feature_extraction/ssl_features.py`, called directly.
* The four page features (`has_external_form_submit`, `hidden_input_signal`,
  `javascript_count`, `iframe_count`) are computed from the fetched HTML using the
  definitions in `extension/content.js`, which is the only place the served system
  gets them. The browser itself is not in the loop, which matters and is discussed in
  section 6.
* The feature vector and the predictions come from `backend/model/predictor.py`
  (`build_feature_vector`, `predict`) with the committed `trained_models.pkl`,
  `imputer.pkl` and `scaler.pkl`, scikit-learn 1.6.1.

Missing values are left as NaN and are filled by the committed training imputer,
exactly as the backend does. Every missing lookup is also recorded per URL, so the
gap counts in section 5 are measured, not assumed.

One deliberate deviation, recorded because it changes what a "missing" value means:
`rdap.org` rate-limits batch use and answers HTTP 429 after a handful of parallel
requests (during development, `google.com` returned 429 repeatedly). A 429 is not
evidence that a domain has no registration record, so the batch resolved each domain
through the registry RDAP endpoint that `rdap.org` redirects to, taken from IANA's
RDAP bootstrap file, with the same JSON and the same parsing. Lookups were paced and
retried. Without that change the RDAP gap count would have measured our own
throttling.

# 4. Results

## 4.1 Headline

Positive class is phishing. FPR is the share of legitimate sites flagged as phishing.

| Test set | Random Forest accuracy | Random Forest phishing recall | Majority-vote accuracy | Majority-vote phishing recall | FPR, Random Forest | FPR, majority vote |
|---|---|---|---|---|---|---|
| PhishTank, post-training ({src['phishtank']['n']}) | {pct(src['phishtank']['Random Forest']['accuracy'])} | {pct(src['phishtank']['Random Forest']['phishing_recall'])} | {pct(src['phishtank']['majority_vote']['accuracy'])} | {pct(src['phishtank']['majority_vote']['phishing_recall'])} | n/a | n/a |
| OpenPhish live ({src['openphish']['n']}) | {pct(src['openphish']['Random Forest']['accuracy'])} | {pct(src['openphish']['Random Forest']['phishing_recall'])} | {pct(src['openphish']['majority_vote']['accuracy'])} | {pct(src['openphish']['majority_vote']['phishing_recall'])} | n/a | n/a |
| Tranco, `https://<domain>/` ({src['tranco']['n']}) | {pct(src['tranco']['Random Forest']['accuracy'])} | n/a | {pct(src['tranco']['majority_vote']['accuracy'])} | n/a | **{pct(src['tranco']['Random Forest']['fpr_legit'])}** | **{pct(src['tranco']['majority_vote']['fpr_legit'])}** |
| Tranco, `https://www.<domain>/` ({src['tranco_www']['n']}) | {pct(src['tranco_www']['Random Forest']['accuracy'])} | n/a | {pct(src['tranco_www']['majority_vote']['accuracy'])} | n/a | **{pct(src['tranco_www']['Random Forest']['fpr_legit'])}** | **{pct(src['tranco_www']['majority_vote']['fpr_legit'])}** |

Baseline to compare against: Random Forest 0.9910 accuracy, 0.9940 phishing recall,
0.9881 legitimate precision, on a random 1,000-URL split of the 5,000-URL subset.

Precision on the phishing feeds is 1.000 by construction: those sets contain no
legitimate URLs, so every prediction of phishing there is a true positive. Precision
on phishing is therefore not measurable from this design; what is measurable is
recall on phishing and the false positive rate on legitimate sites, and both are in
the table above.

## 4.2 Per-model, per-set

{model_table(src['phishtank'], '### PhishTank, submitted on or after 2026-11-15, n = 400 (all phishing)')}
{model_table(src['openphish'], '### OpenPhish live feed, n = 300 (all phishing)')}
{model_table(src['tranco'], '### Tranco top 10,000 sample as `https://<domain>/`, n = 300 (all legitimate)')}
{model_table(src['tranco_www'], '### Tranco, same domains as `https://www.<domain>/`, n = 300 (all legitimate)')}
## 4.3 The `www.` prefix, measured on 300 real legitimate domains

Same domains, same day, same code; only the host form changes.

| Measure | Value |
|---|---|
| Domains compared | {ws['domains']} |
| Verdicts that changed between the two forms | {ws['verdict_changed']} ({pct(ws['verdict_changed']/ws['domains'])}) |
| Flagged phishing as `https://<domain>/` | {ws['flagged_phishing_bare']} ({pct(ws['flagged_phishing_bare']/ws['domains'])}) |
| Flagged phishing as `https://www.<domain>/` | {ws['flagged_phishing_www']} ({pct(ws['flagged_phishing_www']/ws['domains'])}) |

The feature values show why. Mean values by set:

| Set | URL length | Dot count | Digit count |
|---|---|---|---|
| Tranco, bare domain | {uff['tranco_bare']['url_length']:.1f} | {uff['tranco_bare']['dot_count']:.2f} | {uff['tranco_bare']['digit_count']:.2f} |
| Tranco, `www.` form | {uff['tranco_www']['url_length']:.1f} | {uff['tranco_www']['dot_count']:.2f} | {uff['tranco_www']['digit_count']:.2f} |
| PhishTank | {uff['phishtank']['url_length']:.1f} | {uff['phishtank']['dot_count']:.2f} | {uff['phishtank']['digit_count']:.2f} |
| OpenPhish | {uff['openphish']['url_length']:.1f} | {uff['openphish']['dot_count']:.2f} | {uff['openphish']['digit_count']:.2f} |

Adding `www.` adds four characters and one dot. That is the whole difference between a
9% and a 92% false positive rate.

## 4.4 As the browser would actually see it

The extension analyses the URL of the page that is open, i.e. after redirects. Of the
300 bare-domain legitimate URLs, {asv['redirected_to_www']} redirected to a `www.` host
and {asv['no_www_redirect']} served on the bare domain. For the sites that redirect, the
deployed system sees the `www.` form and behaves like the 9% row. For the sites that do
not redirect, the bare form is what the user really has open:

| Subset | n | Random Forest FPR | Majority-vote FPR |
|---|---|---|---|
| Bare-domain URLs that do **not** redirect to `www.` | {asv['fpr_random_forest_no_redirect']['n']} | **{pct(asv['fpr_random_forest_no_redirect']['fpr_legit'])}** ({asv['fpr_random_forest_no_redirect']['fp']}/{asv['fpr_random_forest_no_redirect']['n']}) | **{pct(asv['fpr_vote_no_redirect']['fpr_legit'])}** ({asv['fpr_vote_no_redirect']['fp']}/{asv['fpr_vote_no_redirect']['n']}) |
| Bare-domain URLs that redirect to `www.` (input form only) | {asv['fpr_random_forest_redirected']['n']} | {pct(asv['fpr_random_forest_redirected']['fpr_legit'])} | n/a |

So a majority-vote system flags {asv['fpr_vote_no_redirect']['fp']} of
{asv['fpr_vote_no_redirect']['n']} well-known sites that serve on the bare domain.

## 4.5 When every lookup succeeded

Restricting to URLs where the page was fetched and DNS, RDAP and TLS all answered
({m['subsets']['all_lookups_ok']['n']} URLs: {m['subsets']['all_lookups_ok']['n_phishing']} phishing,
{m['subsets']['all_lookups_ok']['n_legit']} legitimate), so no feature is imputed:

| Subset | n | RF accuracy | RF phishing recall | RF FPR | Vote accuracy | Vote FPR |
|---|---|---|---|---|---|---|
| Page fetched | {m['subsets']['page_fetched']['n']} | {pct(m['subsets']['page_fetched']['random_forest']['accuracy'])} | {pct(m['subsets']['page_fetched']['random_forest']['phishing_recall'])} | {pct(m['subsets']['page_fetched']['random_forest']['fpr_legit'])} | {pct(m['subsets']['page_fetched']['majority_vote']['accuracy'])} | {pct(m['subsets']['page_fetched']['majority_vote']['fpr_legit'])} |
| Page fetched and RDAP ok | {m['subsets']['page_fetched_and_rdap']['n']} | {pct(m['subsets']['page_fetched_and_rdap']['random_forest']['accuracy'])} | {pct(m['subsets']['page_fetched_and_rdap']['random_forest']['phishing_recall'])} | {pct(m['subsets']['page_fetched_and_rdap']['random_forest']['fpr_legit'])} | {pct(m['subsets']['page_fetched_and_rdap']['majority_vote']['accuracy'])} | {pct(m['subsets']['page_fetched_and_rdap']['majority_vote']['fpr_legit'])} |
| All lookups ok | {m['subsets']['all_lookups_ok']['n']} | {pct(m['subsets']['all_lookups_ok']['random_forest']['accuracy'])} | {pct(m['subsets']['all_lookups_ok']['random_forest']['phishing_recall'])} | {pct(m['subsets']['all_lookups_ok']['random_forest']['fpr_legit'])} | {pct(m['subsets']['all_lookups_ok']['majority_vote']['accuracy'])} | {pct(m['subsets']['all_lookups_ok']['majority_vote']['fpr_legit'])} |

Filling the gaps does not rescue the numbers. Where every feature was real, the false
positive rate on legitimate sites is higher, not lower: the phishing that remains
detectable is detected for the wrong reasons.

# 5. Information gaps

Counts are per URL, measured during extraction. "Page" means the HTML was fetched;
"DNS" means the host resolved; "RDAP" means the registry returned registration data;
"TLS" means a verified handshake completed.

| Set | n | Page missing | DNS missing | RDAP missing | TLS verified | TLS failed | TLS unavailable | Not HTTPS |
|---|---|---|---|---|---|---|---|---|
| PhishTank | {g['phishtank']['n']} | {g['phishtank']['page_missing']} ({pct(g['phishtank']['page_missing']/g['phishtank']['n'])}) | {g['phishtank']['dns_missing']} | {g['phishtank']['rdap_missing']} ({pct(g['phishtank']['rdap_missing']/g['phishtank']['n'])}) | {g['phishtank']['tls_verified']} | {g['phishtank']['tls_failed']} | {g['phishtank']['tls_unavailable']} | {g['phishtank']['not_https']} |
| OpenPhish | {g['openphish']['n']} | {g['openphish']['page_missing']} | {g['openphish']['dns_missing']} | {g['openphish']['rdap_missing']} ({pct(g['openphish']['rdap_missing']/g['openphish']['n'])}) | {g['openphish']['tls_verified']} | {g['openphish']['tls_failed']} | {g['openphish']['tls_unavailable']} | {g['openphish']['not_https']} |
| Tranco bare | {g['tranco']['n']} | {g['tranco']['page_missing']} | {g['tranco']['dns_missing']} | {g['tranco']['rdap_missing']} | {g['tranco']['tls_verified']} | {g['tranco']['tls_failed']} | {g['tranco']['tls_unavailable']} | {g['tranco']['not_https']} |
| Tranco `www.` | {g['tranco_www']['n']} | {g['tranco_www']['page_missing']} | {g['tranco_www']['dns_missing']} | {g['tranco_www']['rdap_missing']} ({pct(g['tranco_www']['rdap_missing']/g['tranco_www']['n'])}) | {g['tranco_www']['tls_verified']} | {g['tranco_www']['tls_failed']} | {g['tranco_www']['tls_unavailable']} | {g['tranco_www']['not_https']} |

Which features those gaps affect:

* **Page missing** removes all four page features
  (`has_external_form_submit`, `hidden_input_signal`, `javascript_count`,
  `iframe_count`). This is the largest gap: {g['phishtank']['page_missing']} of
  {g['phishtank']['n']} PhishTank URLs (70%) produced no page.
* **RDAP missing** removes `domain_age_days` and forces `registration_data_available`
  to 0; the imputer then fills domain age with the training median of 3,108 days, so a
  brand-new phishing domain is presented to the model as an eight-year-old one. On the
  `www.` set, {g['tranco_www']['rdap_missing']} of {g['tranco_www']['n']} lookups failed
  (97%) because the backend queries RDAP with the full hostname, so `www.<domain>` is
  asked for as if it were a registrable domain. That is the known bug, quantified.
* **TLS unavailable or failed** removes `certificate_valid` and its two companion
  flags; {g['phishtank']['tls_unavailable']} PhishTank URLs accepted no connection at
  all, and {g['phishtank']['not_https']} were plain HTTP, for which the feature is
  undefined by design.
* **DNS missing** ({g['phishtank']['dns_missing']} PhishTank, {g['openphish']['dns_missing']}
  OpenPhish) means the host no longer exists: the URL was live when the feed was built
  and dead when tested.

Page-fetch outcomes for the phishing sets, which show that "no page" is not one thing:

| Set | HTTP 200 | 403 | 404/410 | No response / DNS failure |
|---|---|---|---|---|
| PhishTank | 81 | 22 | 15 | 281 |
| OpenPhish | 175 | 68 | 26 | 31 |

The 403s are pages that exist but refuse a non-browser client. A real browser would
get them, so those gaps are partly an artefact of testing without a browser.

# 6. What the numbers mean, and what they do not

**The collapse is real.** On 700 phishing URLs from two independent feeds collected
today, the majority vote catches 80-86% and the Random Forest 79-89%, against 99.4%
recall on the random split. On legitimate sites the false positive rate is 9% when the
address has `www.` and 88-93% when it does not.

**Why.** The models lean on `dot_count` and `url_length`. In the training subset
legitimate URLs are longer and have more dots, which correlates with the `www.`
prefix and with deep paths. On today's web a bare domain is one dot and 20 characters,
which is what a large share of phishing URLs also look like. The classifier separates
"URL shape", not "phishing".

**What this design cannot say.** These are the honest limits:

1. **No browser.** Page features came from a static HTML fetch, not a rendered page,
   and 403s and JavaScript-built DOMs are lost. In the deployed system the extension
   runs inside the page, so it has real DOM features where we have imputed ones. This
   cuts both ways: the phishing recall here is likely an underestimate for the
   deployed system, and the legitimate-side numbers are unaffected in direction
   (their gap rate is lower).
2. **Legitimate URLs are domain roots.** `https://<domain>/` is the harsh case: it is
   what a typed address looks like before redirects, not always what a browser shows.
   Section 4.4 splits this, and the redirecting sites do far better. The 9% figure is
   the fair one for sites that canonicalise to `www.`; the 88-93% figure is the fair
   one for sites that serve on the bare domain.
3. **Phishing recall is measured on feed URLs, not on pages a user reached.** Feed
   URLs include deep links and dead hosts; {g['phishtank']['dns_missing']} of the
   PhishTank sample no longer resolved. Those are counted as misses, which is the
   conservative choice, but a live browser session would never have loaded them.
4. **No pooled single accuracy figure is quoted** as a headline because it depends on
   the class mix of the set. Per-set figures are in section 4.2 and can be recombined.
5. **Training overlap could not be measured** because the 5,000-row training CSV is
   not in the repository. If anything this flatters the legitimate-side numbers.

# 7. Reproducing this

Everything needed to regenerate the numbers is in the accompanying archive:

```
eval/make_testset.py     builds data/testset.csv from the three public feeds
eval/extract_net.py      page fetch, DNS, TLS, URL features  -> out/net.jsonl
eval/extract_rdap.py     paced RDAP lookups                  -> out/rdap.json
eval/score.py            feature vector + six models         -> out/predictions.csv, out/metrics.json
eval/common.py           fetch, page-feature and RDAP helpers
eval/gen_report.py       this document
out/predictions.csv      one row per URL: 16 features, per-model prediction and probability,
                         verdict, and the gap flags
data/testset.csv         the 1,300 URLs with source, label and selection metadata
```

Environment: Python 3.10, scikit-learn 1.6.1 (the version the pickles were saved
with), pandas, numpy, joblib, beautifulsoup4. Commands, in order:

```
python3 make_testset.py
python3 extract_net.py          # resumable; rerun until it reports nothing left
python3 extract_rdap.py         # resumable; paced to respect RDAP rate limits
python3 score.py
python3 gen_report.py
```

The RDAP step used IANA's RDAP bootstrap and the registry endpoints directly for the
reason given in section 3. The phishing feed snapshots are included, so the test set
is fixed even as the live feeds move on.
"""

out = ROOT / "out" / "live_evaluation_report.md"
out.write_text(md)
print(f"wrote {out} ({len(md)} chars)")
