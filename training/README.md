# Training pipeline

The five notebooks here are the full pipeline that produced `backend/model/*.pkl`. They are
split from the single Colab notebook the project was built in, in the order the cells were run.
Every cell is preserved as it ran, outputs included, so the numbers below are what the notebook
actually printed.

They run in Google Colab. Each stage takes its input through `files.upload()` and writes to
`/content/`, so run them in order and upload the previous stage's output when asked.

| Stage | Input | Output |
| --- | --- | --- |
| `01_build_enriched_dataset.ipynb` | `phiusiil_enriched_5000_checkpoint.csv` (the enriched 5,000-URL subset, uploaded if `/content` does not already have it) | `/content/phiusiil_enriched_5000_ML_READY.csv`, 5,000 rows × 74 columns |
| `02_build_backend_features.ipynb` | the ML_READY CSV from stage 1 | `/content/backend_aligned_final_5000.csv`, 5,000 rows × 17 columns (16 features + `label`), downloaded |
| `03_train_models.ipynb` | the backend-aligned CSV from stage 2 | `/content/final_6_model_results.csv`, `final_confusion_matrices.png`, `final_roc_curves.png`, and the three artefacts `trained_models.pkl`, `imputer.pkl`, `scaler.pkl` |
| `04_live_test.ipynb` | the three artefacts | `/content/website_test_results.csv`, per-model verdicts on 10 legitimate and 10 phishing URLs |
| `05_live_url_detector.ipynb` | the three artefacts | interactive: type a URL, get the 16 features, per-model probabilities and the final verdict, with live DNS, RDAP and TLS lookups |

## What each stage does

**01** turns the enriched checkpoint into a model-ready table. It converts the boolean columns
to 0/1, keeps the real `domain_age_days` values, imputes the missing ones with the training
median (3,108 days), and adds the `*_missing` indicator columns. It does not do any lookups:
the RDAP, DNS and TLS data is already in the checkpoint.

**02** reduces that table to the 16 backend-aligned features plus the label, in the order the
backend uses them, and writes the CSV that both the training and the backend are built around.

**03** is the one that produces the report's results. A stratified 80/20 split with
`random_state=42` gives 4,000 training and 1,000 test URLs. The imputer (median) and the scaler
are fitted on the training partition only. Five models are trained (KNN, SVM, Logistic
Regression, Random Forest, Decision Tree) plus a Stacking ensemble over KNN, SVM and Random
Forest. KNN, SVM, Logistic Regression and Stacking see the scaled features; Random Forest and
Decision Tree see the imputed ones. The cell prints the comparison table:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Random Forest | 0.9910 | 0.9881 | 0.9940 | 0.9910 | 0.9980 |
| Stacking | 0.9900 | 0.9880 | 0.9920 | 0.9900 | 0.9986 |
| Decision Tree | 0.9880 | 0.9900 | 0.9860 | 0.9880 | 0.9889 |
| KNN | 0.9880 | 0.9841 | 0.9920 | 0.9880 | 0.9937 |
| Logistic Regression | 0.9820 | 0.9801 | 0.9840 | 0.9820 | 0.9977 |
| SVM | 0.9780 | 0.9686 | 0.9880 | 0.9782 | 0.9976 |

The three artefacts are dumped in the same notebook and downloaded from it. They were saved
with scikit-learn 1.6.1, which is why `backend/requirements.txt` pins that version.

**04** is the live test the report calls the Colab live test: ten real sites and ten phishing
URLs from public reports. URL and page features are read from the live page; domain and
certificate features are set to missing and imputed, since the notebook does not do lookups here.

**05** is the standalone detector used while developing: it does query DNS, RDAP and TLS for the
URL you type, builds the same 16 features, and prints every model's probability. It is a
convenience tool, not the served path: the extension talks to the FastAPI backend in
`backend/`.

## Not in the pipeline

The dataset itself is not in this repository. Stage 1 needs the enriched checkpoint CSV, which
is several hundred MB and lives outside git; the 16-feature CSV from stage 2 is the small file
worth keeping if you want to re-run training.
