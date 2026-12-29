"""Stage B: RDAP registration lookup for every unique host, paced and retried.

Uses the same rdap.org URL and the same event parsing as
backend/feature_extraction/domain_features.py (parse_rdap_events,
calculate_domain_age), because rdap.org returns 429 to bursts and a 429 would
otherwise be recorded as "no registration data", which is a different fact.

Writes out/rdap.json: host -> {ok, status, attempts, error, registration_date,
expiration_date, domain_age_days}
Resumable: skips hosts already in rdap.json.
"""
import json
import os
import time
from pathlib import Path

from common import ROOT, jsonl_read, rdap_fetch, rdap_fetch_direct

from backend.feature_extraction.domain_features import (parse_rdap_events,  # noqa: E402
                                                       calculate_domain_age)

OUT = ROOT / "out"
RDAP = OUT / "rdap.json"
PACE = float(os.environ.get("PACE", "0.25"))


def load():
    if RDAP.exists():
        try:
            return json.loads(RDAP.read_text())
        except Exception:
            return {}
    return {}


def main():
    net = jsonl_read(OUT / "net.jsonl")
    hosts = []
    seen = set()
    for r in net:
        h = r.get("host")
        if h and h not in seen:
            seen.add(h)
            hosts.append(h)
    store = load()
    # Tranco hosts first: the legitimate half of the set is where a missing domain age
    # would matter most for the false-positive rate.
    src_of = {}
    for r in net:
        src_of.setdefault(r.get("host"), r.get("source"))
    todo = [h for h in hosts if h not in store]
    todo.sort(key=lambda h: 0 if str(src_of.get(h, "")).startswith("tranco") else 1)
    print(f"hosts {len(hosts)}, cached {len(store)}, todo {len(todo)}", flush=True)
    if not todo:
        return
    budget = float(os.environ.get("BUDGET", "40"))
    workers = int(os.environ.get("RDAP_WORKERS", "2"))
    start = time.time()
    n = 0

    def one(h):
        res = rdap_fetch_direct(h)
        reg, exp = parse_rdap_events(res.get("data"))
        return h, {
            "ok": res["ok"],
            "status": res.get("status"),
            "attempts": res.get("attempts"),
            "error": res.get("error"),
            "registration_date": reg,
            "expiration_date": exp,
            "domain_age_days": calculate_domain_age(reg),
            "endpoint": res.get("endpoint"),
        }

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as ex:
        it = iter(todo)
        pending = []
        for h in it:
            pending.append(ex.submit(one, h))
            if len(pending) >= workers:
                break
            time.sleep(PACE)
        while pending:
            fut = pending.pop(0)
            h, val = fut.result()
            store[h] = val
            n += 1
            nxt = next(it, None)
            if nxt:
                pending.append(ex.submit(one, nxt))
                time.sleep(PACE)
            if n % 50 == 0:
                RDAP.write_text(json.dumps(store))
                oks = sum(1 for v in store.values() if v["ok"])
                thr = sum(1 for v in store.values() if v.get("status") == 429)
                print(f"  {n}/{len(todo)} elapsed {time.time()-start:.0f}s ok {oks/len(store):.2f} 429s {thr}", flush=True)
            if time.time() - start > budget:
                for f in pending:
                    f.cancel()
                RDAP.write_text(json.dumps(store))
                print("budget reached; rerun to continue", flush=True)
                return
    RDAP.write_text(json.dumps(store))
    print(f"done {n} this run, {len(store)} hosts cached", flush=True)


if __name__ == "__main__":
    main()
