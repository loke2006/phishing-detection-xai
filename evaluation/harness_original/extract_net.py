"""Stage A: page fetch, DNS, TLS and URL features for every URL in the test set.

No RDAP here (it is rate limited and needs pacing, so it runs in stage B).
Resumable: appends to out/net.jsonl and skips uids already present.
"""
import csv
import json
import os
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import (ROOT, REPO, fetch_page, html_features, jsonl_read,  # noqa: F401
                    nan_to_none)

from backend.feature_extraction.url_features import extract_url_features  # noqa: E402
from backend.feature_extraction.domain_features import extract_domain  # noqa: E402
from backend.feature_extraction.ssl_features import extract_ssl_features  # noqa: E402

OUT = ROOT / "out"
OUT.mkdir(exist_ok=True)
NET = OUT / "net.jsonl"
WORKERS = int(os.environ.get("WORKERS", "10"))
socket.setdefaulttimeout(5)


def resolve_ip(domain):
    try:
        return socket.gethostbyname(domain)
    except Exception:
        return None


def process(row):
    url = row["url"]
    t0 = time.time()
    rec = {k: row[k] for k in ("uid", "source", "url", "label", "domain", "meta")}
    rec["label"] = int(rec["label"])

    html, status, final_url, page_err = fetch_page(url)
    rec.update({
        "page_ok": html is not None,
        "http_status": status,
        "final_url": final_url,
        "page_error": page_err,
        "html_bytes": len(html) if html else 0,
        "html_features": html_features(html, final_url or url),
    })

    host = extract_domain(url)
    rec["host"] = host
    rec["resolved_ip"] = resolve_ip(host) if host else None

    try:
        ssl_feats = extract_ssl_features(url)
    except Exception as e:
        ssl_feats = {"https_enabled": url.lower().startswith("https"),
                     "certificate_valid": False, "certificate_expiry_date": None,
                     "certificate_issuer": None,
                     "certificate_check_status": "unavailable"}
        rec["ssl_error"] = f"{type(e).__name__}: {e}"[:160]
    rec["ssl_features"] = ssl_feats
    rec["url_features"] = extract_url_features(url)
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def main():
    rows = list(csv.DictReader(open(ROOT / "data" / "testset.csv", newline="")))
    done = {r["uid"] for r in jsonl_read(NET)}
    todo = [r for r in rows if r["uid"] not in done]
    print(f"total {len(rows)}, done {len(done)}, todo {len(todo)}", flush=True)
    if not todo:
        return
    budget = float(os.environ.get("BUDGET", "100"))
    start, n = time.time(), 0
    CHUNK = WORKERS * 2
    with open(NET, "a", encoding="utf-8") as f, ThreadPoolExecutor(WORKERS) as ex:
        for i in range(0, len(todo), CHUNK):
            for rec in ex.map(process, todo[i:i + CHUNK]):
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n += 1
            print(f"  {n}/{len(todo)} elapsed {time.time()-start:.0f}s", flush=True)
            if time.time() - start > budget:
                print("budget reached; rerun to continue", flush=True)
                break
    print(f"finished {n} this run", flush=True)


if __name__ == "__main__":
    main()
