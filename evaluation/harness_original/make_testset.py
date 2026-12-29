"""
Build the live evaluation test set.

Sources
  phishtank  PhishTank online-valid feed, filtered to URLs submitted after the
             models were trained (2026-11-15), so the sample is post-training.
  openphish  OpenPhish live feed (last ~24h of reported phishing URLs).
  tranco     Tranco top-1m list, random sample of the top 10,000 (legitimate).
  tranco_www same Tranco domains with a www. prefix (secondary www experiment).

Writes data/testset.csv with columns:
  uid, source, url, label, domain, meta

label: 0 = phishing, 1 = legitimate (same convention as training).
"""
import csv
import datetime as dt
import json
import random
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "testset.csv"

TRAIN_CUTOFF = dt.datetime(2026, 11, 15, tzinfo=dt.timezone.utc)  # models trained
N_PHISHTANK = 400
N_TRANCO = 300
SEED = 42


def phishtank_rows():
    rows = list(csv.DictReader(open(DATA / "phishtank_online_valid.csv", newline="", encoding="utf-8", errors="replace")))
    seen, keep = set(), []
    for r in rows:
        url = (r.get("url") or "").strip()
        if not url or url in seen:
            continue
        try:
            sub = dt.datetime.fromisoformat(r["submission_time"])
        except Exception:
            continue
        if sub < TRAIN_CUTOFF:
            continue
        seen.add(url)
        keep.append({"url": url, "submission_time": r["submission_time"],
                     "phish_id": r["phish_id"], "target": r.get("target", "")})
    return keep


def openphish_rows():
    out, seen = [], set()
    for line in open(DATA / "openphish_feed.txt", encoding="utf-8", errors="replace"):
        url = line.strip()
        if url and url not in seen:
            seen.add(url)
            out.append({"url": url})
    return out


def tranco_rows():
    with zipfile.ZipFile(DATA / "tranco.zip") as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        rows = []
        for line in z.open(name).read().decode("utf-8", "replace").splitlines():
            rank, _, dom = line.partition(",")
            if int(rank) <= 10000:
                rows.append((int(rank), dom.strip()))
            else:
                break
    return rows


def main():
    rng = random.Random(SEED)

    pt = phishtank_rows()
    print(f"PhishTank: {len(pt)} unique URLs submitted on/after {TRAIN_CUTOFF.date()}")
    pt_sample = rng.sample(pt, min(N_PHISHTANK, len(pt)))
    pt_sample.sort(key=lambda r: r["submission_time"])

    op = openphish_rows()
    print(f"OpenPhish: {len(op)} URLs in feed")

    tr = tranco_rows()
    print(f"Tranco: {len(tr)} domains in top 10,000")
    tr_sample = rng.sample(tr, min(N_TRANCO, len(tr)))

    pt_urls = {r["url"] for r in pt_sample}
    overlap = sum(1 for r in op if r["url"] in pt_urls)
    print(f"OpenPhish URLs also in the PhishTank sample: {overlap}")

    rows = []
    for i, r in enumerate(pt_sample):
        rows.append({"uid": f"pt-{i:04d}", "source": "phishtank", "url": r["url"], "label": 0,
                     "domain": "", "meta": json.dumps({k: r[k] for k in ("phish_id", "submission_time", "target")})})
    for i, r in enumerate(op):
        rows.append({"uid": f"op-{i:04d}", "source": "openphish", "url": r["url"], "label": 0,
                     "domain": "", "meta": json.dumps({"feed": "openphish live"})})
    for i, (rank, dom) in enumerate(tr_sample):
        rows.append({"uid": f"tr-{i:04d}", "source": "tranco", "url": f"https://{dom}/", "label": 1,
                     "domain": dom, "meta": json.dumps({"tranco_rank": rank})})
    for i, (rank, dom) in enumerate(tr_sample):
        rows.append({"uid": f"tw-{i:04d}", "source": "tranco_www", "url": f"https://www.{dom}/", "label": 1,
                     "domain": dom, "meta": json.dumps({"tranco_rank": rank})})

    with open(OUT, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["uid", "source", "url", "label", "domain", "meta"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT} with {len(rows)} rows")
    from collections import Counter
    print(Counter(r["source"] for r in rows))


if __name__ == "__main__":
    main()
