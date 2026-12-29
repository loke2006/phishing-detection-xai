"""Re-run the DoH lookups whose stored record predates the status fields.

The first DNS pass was killed mid-run and stored records in the old schema
(ok / a_count / mx_count, no a_status). Those rows were then skipped as
"cached", which made them look like "no lookup" to the feature builder.
"""
import json
from pathlib import Path
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect import dns_one  # noqa: E402

P = "work/dns_store.json"
store = json.load(open(P))
stale = [k for k, v in store.items() if "a_status" not in v]
print(f"records {len(store)}, stale {len(stale)}", flush=True)
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 80
t0, n = time.time(), 0
with ThreadPoolExecutor(24) as ex:
    for k, rec in zip(stale, ex.map(dns_one, stale)):
        store[k] = rec
        n += 1
        if n % 200 == 0:
            json.dump(store, open(P, "w"))
            print(f"  {n}/{len(stale)} {time.time()-t0:.0f}s", flush=True)
        if time.time() - t0 > budget:
            break
json.dump(store, open(P, "w"))
left = [k for k, v in store.items() if "a_status" not in v]
print(f"done {n}, stale remaining {len(left)}", flush=True)
