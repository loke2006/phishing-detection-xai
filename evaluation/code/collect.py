"""Collect domain-level evidence for the training rows and the live test URLs.

Stages (resumable, each stored in its own JSON):
  rdap   registrable-domain and (for training rows) full-host RDAP registration data
  dns    DoH lookups at the registrable domain: A / MX / NS records
  tls    TLS handshake per host: certificate validity and expiry

Nothing here touches URL strings; every field is a property of the domain or
the certificate.
"""
import json
import os
import socket
import ssl
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import tldextract

OUT = Path("work")
UA = {"User-Agent": "AI-Phishing-Detection/1.0"}
UA_RDAP = {**UA, "Accept": "application/rdap+json"}
UA_DNS = {**UA, "Accept": "application/dns-json"}
EX = tldextract.TLDExtract(suffix_list_urls=())


def load(p, default):
    if Path(p).exists():
        try:
            return json.loads(Path(p).read_text())
        except Exception:
            return default
    return default


def save(p, obj):
    Path(p).write_text(json.dumps(obj))


def registrable(host):
    e = EX(str(host or ""))
    return f"{e.domain}.{e.suffix}".lower() if e.domain and e.suffix else str(host or "").lower()


# ---------------------------------------------------------------- rdap
_BOOT = None


def bootstrap():
    global _BOOT
    if _BOOT is not None:
        return _BOOT
    p = OUT / "rdap_bootstrap.json"
    if p.exists():
        _BOOT = json.loads(p.read_text())
        return _BOOT
    data = json.loads(urllib.request.urlopen(
        urllib.request.Request("https://data.iana.org/rdap/dns.json", headers=UA), timeout=20).read())
    m = {}
    for svc in data.get("services", []):
        base = next((u for u in svc[1] if u.startswith("https")), svc[1][0] if svc[1] else None)
        if not base:
            continue
        for t in svc[0]:
            m[t.lower()] = base.rstrip("/")
    p.write_text(json.dumps(m))
    _BOOT = m
    return m


def parse_events(data):
    reg = exp = None
    for ev in (data or {}).get("events", []) or []:
        act, date = ev.get("eventAction"), ev.get("eventDate")
        if not date:
            continue
        if act == "registration":
            reg = date
        elif act == "expiration":
            exp = date
    return reg, exp


def days_since(iso):
    if not iso:
        return None
    try:
        d = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        return (datetime.now(timezone.utc) - d).days
    except Exception:
        return None


def days_until(iso):
    if not iso:
        return None
    try:
        d = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        return (d - datetime.now(timezone.utc)).days
    except Exception:
        return None


def rdap_one(domain, retries=3):
    tld = domain.rsplit(".", 1)[-1] if "." in domain else ""
    base = bootstrap().get(tld)
    rec = {"ok": False, "status": None, "error": "no-rdap-bootstrap", "registration_date": None,
           "expiration_date": None, "age_days": None, "days_to_expiry": None,
           "rdap_statuses": None, "registrar": None, "nameserver_count": None, "endpoint": base}
    if not base:
        return rec
    for attempt in range(retries):
        try:
            r = urllib.request.urlopen(urllib.request.Request(f"{base}/domain/{domain}", headers=UA_RDAP),
                                       timeout=8)
            data = json.loads(r.read())
            reg, exp = parse_events(data)
            registrar = None
            for ent in data.get("entities", []) or []:
                if "registrar" in (ent.get("roles") or []):
                    for v in ent.get("vcardArray", [None, []])[1] if ent.get("vcardArray") else []:
                        if v and v[0] == "fn":
                            registrar = v[3]
                            break
                if registrar:
                    break
            rec.update({"ok": True, "status": 200, "error": None, "registration_date": reg,
                        "expiration_date": exp, "age_days": days_since(reg),
                        "days_to_expiry": days_until(exp),
                        "rdap_statuses": data.get("status") or [],
                        "registrar": registrar,
                        "nameserver_count": len(data.get("nameservers") or [])})
            return rec
        except urllib.error.HTTPError as e:
            rec["status"] = e.code
            rec["error"] = f"HTTP {e.code}"
            if e.code in (429, 503) or e.code >= 500:
                time.sleep(1.5 * (attempt + 1))
                continue
            return rec
        except Exception as e:
            rec["error"] = type(e).__name__
            if attempt < retries - 1:
                time.sleep(0.5)
                continue
            return rec
    return rec


# ---------------------------------------------------------------- dns (DoH)
STATUS_NAME = {0: "noerror", 1: "formerr", 2: "servfail", 3: "nxdomain", 4: "notimp",
               5: "refused"}


def doh(name, rtype):
    """One DoH query. Returns (answers, status_name, rcode, detail).

    A DNS failure is not one condition: NOERROR-with-no-answer, NXDOMAIN,
    SERVFAIL, REFUSED, a timeout and a blocked/failed request are recorded
    separately so the model can tell them apart.
    """
    url = f"https://cloudflare-dns.com/dns-query?name={name}&type={rtype}"
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers=UA_DNS), timeout=8)
        j = json.loads(r.read())
        rcode = int(j.get("Status", -1))
        ans = [a for a in (j.get("Answer") or []) if a.get("type") == rtype]
        if rcode != 0:
            return None, STATUS_NAME.get(rcode, f"rcode{rcode}"), rcode, None
        if not ans:
            return [], "nodata", rcode, None
        return ans, "ok", rcode, None
    except urllib.error.HTTPError as e:
        return None, "http_error", None, f"HTTP {e.code}"
    except urllib.error.URLError as e:
        reason = type(getattr(e, "reason", None)).__name__
        if "timed out" in str(e.reason) or reason == "timeout":
            return None, "timeout", None, "URLError timeout"
        return None, "blocked", None, f"URLError {reason}"
    except (socket.timeout, TimeoutError):
        return None, "timeout", None, "socket timeout"
    except Exception as e:
        return None, "blocked", None, type(e).__name__


def dns_one(domain):
    with ThreadPoolExecutor(3) as ex:
        fa = ex.submit(doh, domain, 1)
        fm = ex.submit(doh, domain, 15)
        fn = ex.submit(doh, domain, 2)
        a, a_status, a_rcode, a_detail = fa.result()
        mx, mx_status, _, _ = fm.result()
        ns, ns_status, _, _ = fn.result()
    return {"a_status": a_status, "a_rcode": a_rcode, "a_detail": a_detail,
            "a_count": None if a is None else len(a),
            "mx_status": mx_status, "mx_count": None if mx is None else len(mx),
            "ns_status": ns_status, "ns_count": None if ns is None else len(ns),
            "has_mx": None if mx is None else (1 if len(mx) else 0),
            "has_ns": None if ns is None else (1 if len(ns) else 0),
            "resolved": a_status == "ok"}


# ---------------------------------------------------------------- tls
def tls_one(host, timeout=3):
    rec = {"https_enabled": None, "certificate_valid": None, "certificate_expiry_date": None,
           "certificate_issuer": None, "certificate_check_status": "unavailable", "error": None}
    try:
        ctx = ssl.create_default_context()
        with socket.create_connection((host, 443), timeout=timeout) as sock:
            with ctx.wrap_socket(sock, server_hostname=host) as ss:
                cert = ss.getpeercert()
                rec["https_enabled"] = 1
                rec["certificate_valid"] = 1
                rec["certificate_check_status"] = "verified"
                rec["certificate_expiry_date"] = cert.get("notAfter")
                issuer = dict(x[0] for x in cert.get("issuer", ()) if x)
                rec["certificate_issuer"] = issuer.get("organizationName") or issuer.get("commonName")
                return rec
    except ssl.SSLCertVerificationError as e:
        rec["https_enabled"] = 1
        rec["certificate_valid"] = 0
        rec["certificate_check_status"] = "verification_failed"
        rec["error"] = str(e)[:120]
        return rec
    except Exception as e:
        rec["error"] = type(e).__name__
        return rec


def run_stage(kind, budget=90, workers=8):
    if kind == "rdap":
        store_p = OUT / "rdap_store.json"
        store = load(store_p, {})
        jobs = load(OUT / "rdap_jobs.json", [])
        todo = [j for j in jobs if j not in store]
        print(f"rdap: {len(jobs)} jobs, {len(store)} cached, {len(todo)} todo", flush=True)
        if not todo:
            return
        t0, n = time.time(), 0
        with ThreadPoolExecutor(workers) as ex:
            for j, rec in zip(todo, ex.map(lambda d: rdap_one(d), todo)):
                store[j] = rec
                n += 1
                if n % 100 == 0:
                    save(store_p, store)
                    print(f"  {n}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
                if time.time() - t0 > budget:
                    break
        save(store_p, store)
        print(f"rdap done {n}, store {len(store)}", flush=True)
    elif kind == "dns":
        store_p = OUT / "dns_store.json"
        store = load(store_p, {})
        jobs = load(OUT / "dns_jobs.json", [])
        todo = [j for j in jobs if j not in store]
        print(f"dns: {len(jobs)} jobs, {len(store)} cached, {len(todo)} todo", flush=True)
        if not todo:
            return
        t0, n = time.time(), 0
        with ThreadPoolExecutor(workers) as ex:
            for j, rec in zip(todo, ex.map(dns_one, todo)):
                store[j] = rec
                n += 1
                if n % 100 == 0:
                    save(store_p, store)
                    print(f"  {n}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
                if time.time() - t0 > budget:
                    break
        save(store_p, store)
        print(f"dns done {n}, store {len(store)}", flush=True)
    elif kind == "tls":
        store_p = OUT / "tls_store.json"
        store = load(store_p, {})
        jobs = load(OUT / "tls_jobs.json", [])
        todo = [j for j in jobs if j not in store]
        print(f"tls: {len(jobs)} jobs, {len(store)} cached, {len(todo)} todo", flush=True)
        if not todo:
            return
        t0, n = time.time(), 0
        with ThreadPoolExecutor(workers) as ex:
            for j, rec in zip(todo, ex.map(tls_one, todo)):
                store[j] = rec
                n += 1
                if n % 100 == 0:
                    save(store_p, store)
                    print(f"  {n}/{len(todo)} {time.time()-t0:.0f}s", flush=True)
                if time.time() - t0 > budget:
                    break
        save(store_p, store)
        print(f"tls done {n}, store {len(store)}", flush=True)


def build_jobs():
    tr = pd.read_csv(OUT / "train_base.csv")
    te = pd.read_csv("data/testset.csv")
    te["host"] = te.url.map(lambda u: (__import__("urllib.parse", fromlist=["urlparse"]).urlparse(u).hostname or "").lower())
    te["reg"] = te.host.map(registrable)

    rdap_jobs = sorted(set(tr.reg.tolist()) | set(te.reg.tolist())
                       | set(h for h, r in zip(tr.host, tr.reg) if h != r))
    # training rows only need host-level lookups; the test side already has them
    save(OUT / "rdap_jobs.json", rdap_jobs)
    save(OUT / "dns_jobs.json", sorted(set(tr.reg.tolist()) | set(te.reg.tolist())))
    save(OUT / "tls_jobs.json", sorted(set(tr.host.tolist())))
    print(f"jobs: rdap {len(rdap_jobs)}, dns {len(set(tr.reg.tolist())|set(te.reg.tolist()))}, "
          f"tls {len(set(tr.host.tolist()))}")
    te.to_csv(OUT / "test_base.csv", index=False)


if __name__ == "__main__":
    if sys.argv[1] == "jobs":
        build_jobs()
    else:
        run_stage(sys.argv[1], budget=float(os.environ.get("BUDGET", "90")),
                  workers=int(os.environ.get("WORKERS", "8")))
