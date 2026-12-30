# Live evaluation and feature fix

This directory holds the out-of-sample evaluation of the shipped detector, the diagnosis of why
its in-distribution accuracy does not survive live URLs, the corrected feature set, and the
before/after comparison on identical ground.

Nothing here changes the shipped model. `backend/model/` on `main` is untouched: it is the
paper's "before" baseline.

## To reproduce the tables without re-collecting

```
pip install -r requirements.txt
python3 code/show.py
```

One command, a few seconds, no network. It needs nothing but the JSON already committed in
`results/`: no dataset download, no RDAP/DNS/TLS collection, no retraining. It prints the
before/after table, the per-feed numbers, the paired `www.` test, the calibration table and the
certificate comparison, then regenerates `reports/fixed_feature_report.pdf` from `results/`.
Every number it prints is read from a named field of `results/metrics_fixed.json`,
`calibration.json`, `train_sets.json`, `constant_check.json`, `diagnosis.json` or
`metrics_live_baseline.json`, and each block says which. Nothing is recomputed from raw URLs
and nothing is typed in by hand. `--no-pdf` skips the PDF step.

It also prints the train/test overlap analysis and the sensitivity of the control column to the
reconstructed training draw.

Two things it cannot rebuild from `results/` alone, and does not pretend to:

- `reports/live_evaluation_report.pdf` is a frozen artefact of the original run. Its generator
  needs `out/predictions.csv`, the per-URL feature dump for the 1,300 URLs, which is not
  committed because it is a bulk evidence dump. Its numbers are not lost: table 2 of `show.py`
  reproduces them from `metrics_live_baseline.json`.
- Anything needing the raw RDAP, DNS or TLS stores, or a retrain. Those need the collection pass
  in the section below.

The PDF is built with `xhtml2pdf` directly, so pandoc is not required.

## What was found

| | shipped | fixed |
|---|---|---|
| phishing recall, 700 collected phishing URLs | 83.1% | 55.0% |
| phishing recall, 388 still reachable at evaluation | 85.6% | 55.9% |
| false-positive rate, 300 bare Tranco domains | 92.3% | 20.7% |
| false-positive rate, the same 300 with `www.` | 9.0% | 19.7% |
| majority-vote verdict flips between the two forms (of 300) | 221 | 12 |
| accuracy, 253 URLs where page, DNS, RDAP and TLS all succeeded | 30.8% | 77.5% |
| pooled accuracy, 700 phishing + 300 bare legitimate | 60.5% | 62.3% |

The control column of that table is trained on the author's original 5,000-row training file, so
it reproduces the shipped model exactly rather than standing in for it. The fixed model is still
trained on a reconstructed draw from PhiUSIIL, because its features need registrable-domain and DNS
evidence and the original file carries no URLs; section 3.2 of the report measures what that
substitution costs, and section 3.3 says plainly what can and cannot be said about train/test
overlap.

The 0.9910 reported in-distribution is produced by URL spelling. Four of the sixteen features
(`url_length`, `dot_count`, `digit_count`, `suspicious_keyword_count`) are functions of the URL
string; a model trained on those four alone reproduces the entire failure, and a single threshold
on `url_length` beats the full model on the live set. `dot_count` carries the `www.` artefact
because every legitimate URL in PhiUSIIL is written with `www.`, which fixes the learned boundary
at about two dots.

The fixed set removes all four string features, moves the domain block to the registrable domain
(eTLD+1) so `www.` cannot change it, splits the DNS failure conditions into separate indicators,
and generates missing-value indicators before imputation rather than after.

Both reports are in `reports/`. The second one carries an appendix mapping every headline number
to the result file and field it is read from.

## Layout

```
code/                the work, in run order
  diagnose.py        which features carry the leak, per feature
  build_train.py     stratified 5,000-row training draw from PhiUSIIL
  collect.py         RDAP / DNS-over-HTTPS / TLS collection, resumable
  dnsfix.py          re-fetch DNS records written in an older schema
  tlsfast.py         TLS via DoH resolution + SNI handshake
  train_and_score.py trains the old, no-string and fixed feature sets on identical rows
  metrics.py         live tables, Wilson intervals, paired McNemar, shipped-model recomputation
  calib.py           reliability, Brier, ECE, threshold sweep on the validation split
  show.py            fast path: every table from results/ alone, then the PDF
  report.py          builds the report from the result files
  topdf.py           renders it
harness_original/    the original live-evaluation harness, unchanged
results/             metrics_fixed.json, calibration.json, constant_check.json, train_sets.json,
                     diagnosis.json, overlap.json, metrics_live_baseline.json, testset.csv,
                     report.md
reports/             fixed_feature_report.pdf, live_evaluation_report.pdf
```

## Reproducing

Run from this directory. Python 3.10 with `requirements.txt` installed, plus `pandoc` and
`xhtml2pdf` for the report.

The long way, which needs the dataset and the collection pass:

```
mkdir -p data work out
# PhiUSIIL Phishing URL Dataset (UCI 967) -> data/PhiUSIIL_Phishing_URL_Dataset.csv
python3 code/build_train.py
python3 code/collect.py jobs
python3 code/collect.py rdap ; python3 code/collect.py dns   # both resumable, rerun until done
python3 code/dnsfix.py
cd work && python3 ../code/tlsfast.py && cd ..
python3 code/train_and_score.py
python3 code/metrics.py
python3 code/calib.py
python3 code/report.py
python3 code/topdf.py reports/fixed_feature_report.pdf
```

### Retraining on your own training file

`code/train_real_file.py` trains the same six models on an external backend-aligned training
file and scores them on the fixed 1,300-URL test set. This is the "old, real file" column of the
table above. It reads `data/predictions.csv` (committed) and needs nothing else:

```
python code/train_real_file.py --train-csv path/to/backend_aligned_final_5000.csv
```

On the author's original 5,000-row file it reproduces the shipped model: validation accuracy
0.9910 (KNN 0.9880, SVM 0.9810, Logistic Regression 0.9820, Random Forest 0.9910, Decision
Tree 0.9880, Stacking 0.9900), live phishing recall 83.1%, false-positive rate 92.3% on bare
Tranco and 9.0% with `www.`, and 30.8% on the 253 fully-resolved URLs. It takes about five
seconds and needs no network.

The test set is fixed in `results/testset.csv`: 400 PhishTank URLs submitted on or after
2026-11-15, the OpenPhish feed as pulled on 2026-12-29, and a random sample of 300 Tranco top-10,000
domains in both bare and `www.` form (`random.Random(42)`). Scoring the same rows with the same
scripts reproduces the tables.

## What is not in the repository

Deliberately excluded, because it is either large or third-party:

- the PhiUSIIL dataset (UCI 967, ~57 MB) and the PhishTank snapshot (~7.7 MB)
- the raw per-domain evidence dumps: `rdap_store.json` (~2.7 MB), `dns_store.json` (~0.9 MB),
  `tls_store.json` (~0.9 MB). They are regenerable with `code/collect.py` and `code/tlsfast.py`;
  the numbers they produce are in `results/metrics_fixed.json`.
- the trained pickles (~19 MB each). `code/train_and_score.py` regenerates them in about 15 seconds
  from the training draw and the collected evidence.
- `predictions.csv` and `test_predictions_long.csv`, the per-URL prediction dumps behind the
  tables. `code/metrics.py` regenerates both.

If any of these is needed to reproduce a specific number, ask and it can be added to the branch.

## Limits

Recorded in full in section 8 of `reports/fixed_feature_report.pdf`. The short version: the
training file is a reconstruction (the original is not in the repository), the fixed model inherits
a training-serving drift on the page features that caps its recall, calibration does not transfer
from the training distribution to live URLs, and everything is one collection pass on one date.
