"""TLS via DoH: resolve the host over HTTPS DNS, then handshake to the IP with SNI.
Avoids getaddrinfo, which serialises in this container."""
import json, socket, ssl, time
from concurrent.futures import ThreadPoolExecutor
import urllib.request

UA = {"User-Agent": "AI-Phishing-Detection/1.0", "Accept": "application/dns-json"}


def doh_a(name):
    try:
        u = f"https://cloudflare-dns.com/dns-query?name={name}&type=1"
        j = json.loads(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=6).read())
        if int(j.get("Status", -1)) != 0:
            return None, f"dns_rcode_{j.get('Status')}"
        ips = [a["data"] for a in (j.get("Answer") or []) if a.get("type") == 1]
        return (ips or None), (None if ips else "dns_nodata")
    except Exception as e:
        return None, f"dns_{type(e).__name__}"


def tls_one(host, timeout=4):
    rec = {"https_enabled": None, "certificate_valid": None, "certificate_expiry_date": None,
           "certificate_issuer": None, "certificate_check_status": "unavailable",
           "certificate_days_to_expiry": None, "error": None}
    ips, err = doh_a(host)
    if not ips:
        rec["error"] = err
        return rec
    ctx = ssl.create_default_context()
    for ip in ips[:2]:
        try:
            with socket.create_connection((ip, 443), timeout=timeout) as sock:
                with ctx.wrap_socket(sock, server_hostname=host) as ss:
                    cert = ss.getpeercert()
                    rec.update({"https_enabled": 1, "certificate_valid": 1,
                                "certificate_check_status": "verified",
                                "certificate_expiry_date": cert.get("notAfter")})
                    issuer = dict(x[0] for x in cert.get("issuer", ()) if x)
                    rec["certificate_issuer"] = issuer.get("organizationName") or issuer.get("commonName")
                    try:
                        from datetime import datetime, timezone
                        exp = datetime.strptime(cert["notAfter"], "%b %d %H:%M:%S %Y %Z").replace(tzinfo=timezone.utc)
                        rec["certificate_days_to_expiry"] = (exp - datetime.now(timezone.utc)).days
                    except Exception:
                        pass
                    return rec
        except ssl.SSLCertVerificationError as e:
            rec.update({"https_enabled": 1, "certificate_valid": 0,
                        "certificate_check_status": "verification_failed", "error": str(e)[:120]})
            return rec
        except Exception as e:
            rec["error"] = type(e).__name__
    return rec


if __name__ == "__main__":
    import sys
    import pandas as pd
    tr = pd.read_csv("train_base.csv")
    dns = json.load(open("dns_store.json"))
    tr["dns_status"] = tr.reg.map(lambda r: (dns.get(r) or {}).get("a_status"))
    try:
        store = json.load(open("tls_store.json"))
    except Exception:
        store = {}
    hosts = list(dict.fromkeys(tr[tr.dns_status.isin(["ok", "nodata"])].host.tolist()))
    todo = [h for h in hosts if h not in store]
    print(f"hosts {len(hosts)} cached {len(store)} todo {len(todo)}", flush=True)
    if len(sys.argv) > 1 and sys.argv[1] == "probe":
        t0 = time.time()
        with ThreadPoolExecutor(30) as ex:
            res = list(ex.map(tls_one, todo[:60]))
        dt = time.time() - t0
        print(f"{len(res)} in {dt:.1f}s = {len(res)/dt:.1f}/s verified "
              f"{sum(1 for r in res if r['certificate_check_status']=='verified')}")
    else:
        budget = float(sys.argv[1]) if len(sys.argv) > 1 else 80
        t0, n = time.time(), 0
        with ThreadPoolExecutor(24) as ex:
            for h, r in zip(todo, ex.map(tls_one, todo)):
                store[h] = r
                n += 1
                if n % 200 == 0:
                    json.dump(store, open("tls_store.json", "w"))
                    print(f"  {n}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
                if time.time() - t0 > budget:
                    break
        json.dump(store, open("tls_store.json", "w"))
        print(f"tls done {n}, store {len(store)}", flush=True)
