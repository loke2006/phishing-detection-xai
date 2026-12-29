"""Build the training base: stratified 5000-row draw from PhiUSIIL, with the
feature columns the repo's notebooks derive from it (notebook 02 mapping).

No network here. Writes train_base.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tldextract

OUT = Path("work")
OUT.mkdir(parents=True, exist_ok=True)
EX = tldextract.TLDExtract(suffix_list_urls=())

KW = ["login", "signin", "verify", "verification", "account", "update", "secure",
      "security", "password", "bank", "confirm", "credential", "wallet", "payment",
      "recover", "unlock", "suspend", "suspended", "alert"]


def registrable(host: str) -> str:
    e = EX(str(host or ""))
    if e.domain and e.suffix:
        return f"{e.domain}.{e.suffix}".lower()
    return str(host or "").lower()


def main():
    full = pd.read_csv("data/PhiUSIIL_Phishing_URL_Dataset.csv", low_memory=False)
    u = full.URL.fillna("").astype(str)
    ul = u.str.lower()
    base = pd.DataFrame({
        "url": u,
        "host": full.Domain.fillna("").astype(str).str.lower(),
        "label": pd.to_numeric(full.label, errors="coerce").astype(int),
        "url_length": pd.to_numeric(full.URLLength, errors="coerce"),
        "dot_count": u.str.count(r"\.").astype(float),
        "digit_count": u.str.count(r"\d").astype(float),
        "suspicious_keyword_count": sum(ul.str.count(r"\b" + k + r"\b") for k in KW).astype(float),
        "has_external_form_submit": pd.to_numeric(full.HasExternalFormSubmit, errors="coerce"),
        "hidden_input_signal": pd.to_numeric(full.HasHiddenFields, errors="coerce"),
        "javascript_count": pd.to_numeric(full.NoOfJS, errors="coerce"),
        "iframe_count": pd.to_numeric(full.NoOfiFrame, errors="coerce"),
        "https_enabled": u.str.lower().str.startswith("https").astype(float),
        "is_https_col": pd.to_numeric(full.IsHTTPS, errors="coerce"),
    })
    # stratified 5000-row draw, seed 42: same size as the original training set
    rng = np.random.RandomState(42)
    idx = []
    for lab, g in base.groupby("label"):
        idx += list(rng.choice(g.index.values, size=int(round(5000 * len(g) / len(base))), replace=False))
    tr = base.loc[sorted(idx)].reset_index(drop=True)
    tr["uid"] = [f"tr-{i:04d}" for i in range(len(tr))]
    tr["reg"] = tr.host.map(registrable)
    tr["host_is_reg"] = (tr.host == tr.reg).astype(int)
    tr.to_csv(OUT / "train_base.csv", index=False)
    print(f"training base: {len(tr)} rows, phishing {int((tr.label==0).sum())}, "
          f"legit {int((tr.label==1).sum())}")
    print(f"unique hosts {tr.host.nunique()}, unique registrable {tr.reg.nunique()}")
    print(f"rows where host == registrable: {int(tr.host_is_reg.sum())} "
          f"({tr.host_is_reg.mean():.2%})")
    print(tr.groupby('label').host_is_reg.agg(['mean', 'size']))
    print("https in URL by label:", tr.groupby('label').https_enabled.mean().to_dict())
    (OUT / "train_base_meta.json").write_text(json.dumps({
        "n": len(tr), "phishing": int((tr.label == 0).sum()), "legit": int((tr.label == 1).sum()),
        "unique_hosts": int(tr.host.nunique()), "unique_registrable": int(tr.reg.nunique()),
        "seed": 42, "source": "PhiUSIIL Phishing URL Dataset (UCI 967), stratified draw",
    }, indent=1))


if __name__ == "__main__":
    main()
