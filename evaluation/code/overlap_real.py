"""Was the 1,300-URL live test set in the training data? Measure it, don't assert it.

Inputs
  the original training file, backend_aligned_final_5000.csv (16 features + label,
  no URL column) - path from --real or the REAL_CSV environment variable
  data/testset.csv          the 1,300 live rows and how they were drawn
  data/PhiUSIIL_*.csv       the corpus both training sets are drawn from
  work/train20k.csv         the shipped model's 20,000-row draw, before the
                            label-noise filter, which this script reapplies
  data/predictions.csv      the test features as collected, and the old model's votes
  out/ship_test_predictions_20k.csv   the shipped model's votes

Writes results/overlap_real.json. Nothing here trains anything.
"""
import argparse
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

EV = Path(__file__).resolve().parents[1]
D, OUT, RES = EV / "work", EV / "out", EV / "results"

F16 = ["url_length", "dot_count", "digit_count", "suspicious_keyword_count",
       "has_external_form_submit", "hidden_input_signal", "javascript_count",
       "iframe_count", "domain_age_days", "resolved_ip_missing", "domain_age_missing",
       "registration_data_available", "https_enabled", "certificate_valid",
       "certificate_valid_missing", "certificate_expiry_date_missing"]
NONCONST = ["url_length", "dot_count", "digit_count", "suspicious_keyword_count",
            "has_external_form_submit", "hidden_input_signal", "javascript_count",
            "iframe_count", "domain_age_days", "registration_data_available", "https_enabled"]


def norm(u):
    s = str(u).strip().lower()
    s = re.sub(r"^[a-z][a-z0-9+.-]*://", "", s)
    s = s.split("#")[0].rstrip("/")
    return s[4:] if s.startswith("www.") else s


def host(u):
    try:
        return (urlsplit(str(u)).hostname or "").lower()
    except Exception:
        return ""


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default=os.environ.get("REAL_CSV", ""))
    a = ap.parse_args()
    if not a.real or not Path(a.real).exists():
        raise SystemExit("point --real at backend_aligned_final_5000.csv")
    res = {}

    # ------------------------------------------------------------ the real file
    real = pd.read_csv(a.real)
    res["real_file"] = {
        "name": Path(a.real).name,
        "rows": int(len(real)),
        "has_url_column": any(c.lower() in ("url", "link", "final_url", "host", "domain")
                              for c in real.columns),
        "label_counts": {str(k): int(v) for k, v in real.label.value_counts().sort_index().items()},
        "duplicate_rows_16_features": int(real[F16].duplicated().sum()),
        "constant_features": [c for c in F16 if real[c].nunique(dropna=False) == 1],
        "features": F16,
    }

    # ------------------------------------------------------------ the test set
    test = pd.read_csv(EV / "data/testset.csv")
    pt = test[test.source == "phishtank"]
    sub = pd.to_datetime(pt.meta.str.extract(r'"submission_time": "([^"]+)"')[0],
                         utc=True, errors="coerce")
    res["test_set"] = {
        "rows": int(len(test)),
        "source_counts": {k: int(v) for k, v in test.source.value_counts().items()},
        "phishtank_submission_min": str(sub.min()),
        "phishtank_submission_max": str(sub.max()),
        "phishtank_rows_before_cutoff": int((sub < pd.Timestamp("2026-11-15", tz="UTC")).sum()),
        "build_script": "harness_original/make_testset.py",
        "build_seed": 42,
    }

    # ------------------------------------------- URL overlap with the corpus
    phi = pd.read_csv(EV / "data/PhiUSIIL_Phishing_URL_Dataset.csv", low_memory=False)
    phi.columns = [c.lstrip("\ufeff") for c in phi.columns]
    phi["n"] = phi.URL.astype(str).map(norm)
    test["n"] = test.url.astype(str).map(norm)
    corpus_n = set(phi.n)
    exact = test.url.astype(str).str.strip().isin(set(phi.URL.astype(str).str.strip()))
    nrm = test.n.isin(corpus_n)
    hit = test[nrm]
    res["corpus"] = {"rows": int(len(phi)),
                     "label_counts": {str(k): int(v) for k, v in phi.label.value_counts().sort_index().items()}}
    res["url_overlap_with_corpus"] = {
        "exact_matches": int(exact.sum()),
        "normalised_matches": int(nrm.sum()),
        "distinct_domains": int(hit.n.nunique()),
        "by_source_normalised": {s: int((nrm & (test.source == s)).sum()) for s in test.source.unique()},
        "corpus_labels_for_those_urls": {str(k): int(v) for k, v in
                                         phi[phi.n.isin(set(hit.n))].label.value_counts().items()},
        "examples": [{"test": test[test.n == n].url.iloc[0], "corpus": phi[phi.n == n].URL.iloc[0]}
                     for n in list(dict.fromkeys(hit.n))[:3]],
    }

    # --------------------------------------- feature-row overlap, on raw values
    pred = pd.read_csv(EV / "data/predictions.csv").merge(
        pd.read_csv(D / "test_base.csv")[["uid", "reg"]], on="uid", how="left")
    ship = pd.read_csv(OUT / "ship_test_predictions_20k.csv")
    ship = ship.rename(columns={c: f"ship_{c}" for c in ship.columns if c != "uid"})
    pred = pred.merge(ship, on="uid", how="left")
    tf = pred[["source"] + [f"feat_{f}" for f in F16]].copy()
    tf.columns = ["source"] + F16

    def keys(df, cols):
        return [tuple("NA" if pd.isna(v) else round(float(v), 6) for v in row)
                for row in df[cols].values.tolist()]

    rk16, rk11 = set(keys(real, F16)), set(keys(real, NONCONST))
    k16, k11 = keys(tf, F16), keys(tf, NONCONST)
    src = tf.source.values
    m16 = np.array([k in rk16 for k in k16])
    m11 = np.array([k in rk11 for k in k11])
    res["feature_overlap_raw"] = {
        "identical_all_16": {"total": int(m16.sum()),
                             "by_source": {s: int(m16[src == s].sum()) for s in test.source.unique()}},
        "identical_on_11": {"total": int(m11.sum()),
                            "by_source": {s: int(m11[src == s].sum()) for s in test.source.unique()}},
    }

    # the earlier pass compared after median imputation, which manufactures matches
    med = real[NONCONST].median()
    rk_imp = set(map(tuple, real[NONCONST].fillna(med).round(6).values.tolist()))
    tk_imp = list(map(tuple, tf[NONCONST].fillna(med).round(6).values.tolist()))
    m_imp = np.array([k in rk_imp for k in tk_imp])
    res["imputation_artefact"] = {
        "by_source": {s: int(m_imp[src == s].sum()) for s in test.source.unique()},
        "rows_with_a_missing_value": int(tf[NONCONST].isna().any(axis=1).sum()),
        "rows": int(len(tf)),
    }

    # ------------------------------------------- the shipped model's draw
    tr = pd.read_csv(D / "train20k.csv")
    tr["regl"] = tr.reg.astype(str).str.lower()
    tr["hostl"] = tr.url.map(host)
    pop = set(pd.read_csv("/tmp/lists/tranco-1m.csv", header=None,
                          names=["rank", "domain"]).domain.str.lower())
    dropped = (tr.label == 0) & tr.regl.isin(pop)
    trf = tr[~dropped].reset_index(drop=True)
    overlap_domains = sorted(set(hit.n))
    in_draw = sorted(d for d in overlap_domains
                     if d in set(trf.regl) or d in set(trf.hostl))
    sub_rows = trf[trf.regl.isin(in_draw) | trf.hostl.isin(in_draw)]
    res["training_draw"] = {
        "rows_before_filter": int(len(tr)),
        "rows_after_filter": int(len(trf)),
        "dropped_by_label_noise_filter": int(dropped.sum()),
        "overlapping_domains": overlap_domains,
        "overlapping_domains_in_draw": in_draw,
        "training_rows_for_those_domains": int(len(sub_rows)),
        "their_labels": {str(k): int(v) for k, v in sub_rows.label.value_counts().items()},
    }

    ph = pred[pred.label == 0].copy()
    ph_regs = ph.reg.astype(str).str.lower()
    raw_hit = ph_regs.isin(set(tr.regl))
    filt_hit = ph_regs.isin(set(trf.regl))
    res["phishing_domain_overlap"] = {
        "rows": int(len(ph)),
        "would_match_before_filter": int(raw_hit.sum()),
        "after_filter": int(filt_hit.sum()),
        "domains_before_filter": ph_regs[raw_hit].value_counts().head(10).to_dict(),
    }

    # ------------------------------------------------------ corrected numbers
    y = (pred.label == 0).astype(int).values
    contam = pred.reg.astype(str).str.lower().isin(in_draw).values
    masks = {"all_phishing": pred.label.values == 0,
             "reachable_phishing": (pred.label.values == 0) & pred.page_ok.values,
             "fpr_bare": pred.source.values == "tranco",
             "fpr_www": pred.source.values == "tranco_www",
             "all_lookups_ok": (pred.page_ok & pred.rdap_ok & pred.dns_ok
                                & (pred.tls_status == "verified")).values,
             "pooled_bare": (pred.label.values == 0) | (pred.source.values == "tranco")}

    def block(yh, m):
        yy, hh = y[m], yh[m]
        tp = int(((yy == 1) & (hh == 1)).sum()); fp = int(((yy == 0) & (hh == 1)).sum())
        tn = int(((yy == 0) & (hh == 0)).sum()); fn = int(((yy == 1) & (hh == 0)).sum())
        n = tp + fp + tn + fn
        return {"n": n, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                "accuracy": (tp + tn) / n if n else None,
                "phishing_recall": tp / (tp + fn) if (tp + fn) else None,
                "fpr": fp / (fp + tn) if (fp + tn) else None,
                "accuracy_ci": list(wilson(tp + tn, n)) if n else None,
                "recall_ci": list(wilson(tp, tp + fn)) if (tp + fn) else None,
                "fpr_ci": list(wilson(fp, fp + tn)) if (fp + tn) else None}

    corrected = {"contaminated_rows": int(contam.sum()),
                 "contaminated_sources": {s: int((contam & (pred.source.values == s)).sum())
                                          for s in test.source.unique()}}
    for name, col in (("majority_vote", "ship_pred_vote"), ("Random Forest", "ship_pred_Random Forest")):
        yh = pred[col].values.astype(int)
        corrected[name] = {"all_1300": {k: block(yh, m) for k, m in masks.items()},
                           "minus_contaminated": {k: block(yh, m & ~contam) for k, m in masks.items()}}
    res["corrected"] = corrected

    RES.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    body = json.dumps(res, indent=1, default=str)
    (RES / "overlap_real.json").write_text(body)
    (OUT / "overlap_real.json").write_text(body)
    print(json.dumps({k: res[k] for k in ("url_overlap_with_corpus", "feature_overlap_raw",
                                          "imputation_artefact", "training_draw",
                                          "phishing_domain_overlap")}, indent=1, default=str)[:4000])
    mv = corrected["majority_vote"]
    for k in masks:
        a_, b_ = mv["all_1300"][k], mv["minus_contaminated"][k]
        print(f"{k:18s} n {a_['n']:4d}->{b_['n']:4d}  recall {a_['phishing_recall']}->{b_['phishing_recall']}  "
              f"fpr {a_['fpr']}->{b_['fpr']}  acc {a_['accuracy']}->{b_['accuracy']}")


if __name__ == "__main__":
    main()
