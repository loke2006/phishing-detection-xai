"""Domain evidence for the model, collected live at request time.

Everything here is computed on the registrable domain (eTLD+1):

  * RDAP registration data: age in days, days to expiry, whether a record
    exists at all.
  * DNS over HTTPS (Cloudflare, JSON API): how many addresses, whether the
    domain can receive mail, and which of the five failure conditions the A
    lookup hit. The five are kept separate on purpose: a lookup that fails is
    not evidence that the domain is bad.

Results are cached per registrable domain for six hours, because a domain's
registration date and name servers do not change minute to minute and the
lookups are the expensive part of a request.
"""

import json
import socket
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from urllib.parse import urlparse

from backend.feature_extraction.registrable import registrable_domain, split_host

UA_RDAP = {"User-Agent": "AI-Phishing-Detection/1.0", "Accept": "application/rdap+json"}
UA_DNS = {"User-Agent": "AI-Phishing-Detection/1.0", "Accept": "application/dns-json"}

RDAP_TIMEOUT = 4
DNS_TIMEOUT = 4
CACHE_TTL_SECONDS = 6 * 60 * 60

STATUS_NAME = {0: "ok", 1: "formerr", 2: "servfail", 3: "nxdomain", 4: "notimp", 5: "refused"}

_cache = {}
_cache_lock = threading.Lock()
_bootstrap = None
_bootstrap_lock = threading.Lock()


# ------------------------------------------------------------------ RDAP

def _bootstrap_map():
    """IANA RDAP bootstrap: which server answers for which TLD."""
    global _bootstrap
    if _bootstrap is not None:
        return _bootstrap
    with _bootstrap_lock:
        if _bootstrap is not None:
            return _bootstrap
        mapping = {}
        try:
            with urllib.request.urlopen(
                urllib.request.Request("https://data.iana.org/rdap/dns.json", headers=UA_RDAP),
                timeout=RDAP_TIMEOUT,
            ) as response:
                data = json.loads(response.read())
            for service in data.get("services", []):
                urls = service[1] if len(service) > 1 else []
                base = next((u for u in urls if str(u).startswith("https")),
                            urls[0] if urls else None)
                if not base:
                    continue
                for tld in service[0]:
                    mapping[str(tld).lower()] = str(base).rstrip("/")
        except Exception:
            mapping = {}
        _bootstrap = mapping
        return mapping


def _parse_events(data):
    registration = expiration = None
    for event in (data or {}).get("events", []) or []:
        action, date = event.get("eventAction"), event.get("eventDate")
        if not date:
            continue
        if action == "registration":
            registration = date
        elif action == "expiration":
            expiration = date
    return registration, expiration


def _days_since(iso):
    if not iso:
        return None
    try:
        moment = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        return max((datetime.now(timezone.utc) - moment).days, 0)
    except Exception:
        return None


def _days_until(iso):
    if not iso:
        return None
    try:
        moment = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        return (moment - datetime.now(timezone.utc)).days
    except Exception:
        return None


def rdap_lookup(registrable: str) -> dict:
    tld = registrable.rsplit(".", 1)[-1] if "." in registrable else ""
    base = _bootstrap_map().get(tld)
    record = {"ok": False, "status": None, "error": "no-rdap-bootstrap",
              "registration_date": None, "expiration_date": None,
              "age_days": None, "days_to_expiry": None, "registrar": None}
    if not base:
        return record

    for attempt in range(2):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(f"{base}/domain/{registrable}", headers=UA_RDAP),
                timeout=RDAP_TIMEOUT,
            ) as response:
                data = json.loads(response.read())
            registration, expiration = _parse_events(data)
            registrar = None
            for entity in data.get("entities", []) or []:
                if "registrar" in (entity.get("roles") or []):
                    for value in (entity.get("vcardArray") or [None, []])[1]:
                        if value and value[0] == "fn":
                            registrar = value[3]
                            break
                if registrar:
                    break
            record.update({"ok": True, "status": 200, "error": None,
                           "registration_date": registration,
                           "expiration_date": expiration,
                           "age_days": _days_since(registration),
                           "days_to_expiry": _days_until(expiration),
                           "registrar": registrar})
            return record
        except urllib.error.HTTPError as error:
            record["status"] = error.code
            record["error"] = f"HTTP {error.code}"
            if error.code in (429, 503) or error.code >= 500:
                time.sleep(0.6 * (attempt + 1))
                continue
            return record
        except Exception as error:
            record["error"] = type(error).__name__
            if attempt == 0:
                time.sleep(0.3)
    return record


# ------------------------------------------------------------------- DNS

def doh(name: str, record_type: int):
    """One DNS-over-HTTPS query. Returns (answer_count, status)."""
    url = f"https://cloudflare-dns.com/dns-query?name={name}&type={record_type}"
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers=UA_DNS), timeout=DNS_TIMEOUT
        ) as response:
            data = json.loads(response.read())
        rcode = int(data.get("Status", -1))
        answers = [a for a in (data.get("Answer") or []) if a.get("type") == record_type]
        if rcode != 0:
            return None, STATUS_NAME.get(rcode, f"rcode{rcode}")
        if not answers:
            return 0, "nodata"
        return len(answers), "ok"
    except urllib.error.HTTPError:
        return None, "http_error"
    except urllib.error.URLError as error:
        reason = type(getattr(error, "reason", None)).__name__
        if "timed out" in str(error.reason) or reason == "timeout":
            return None, "timeout"
        return None, "blocked"
    except (socket.timeout, TimeoutError):
        return None, "timeout"
    except Exception:
        return None, "blocked"


def dns_lookup(registrable: str) -> dict:
    results = {}

    def worker(key, record_type):
        results[key] = doh(registrable, record_type)

    threads = [threading.Thread(target=worker, args=("a", 1)),
               threading.Thread(target=worker, args=("mx", 15))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    a_count, a_status = results.get("a", (None, "blocked"))
    mx_count, mx_status = results.get("mx", (None, "blocked"))
    return {"a_count": a_count, "a_status": a_status, "mx_count": mx_count,
            "mx_status": mx_status,
            "has_mx": None if mx_count is None else (1 if mx_count else 0)}


# ------------------------------------------------------------------ cache

def _cached(registrable: str) -> dict:
    now = time.time()
    with _cache_lock:
        hit = _cache.get(registrable)
        if hit and now - hit["at"] < CACHE_TTL_SECONDS:
            return hit["value"]
    value = {"rdap": rdap_lookup(registrable), "dns": dns_lookup(registrable)}
    with _cache_lock:
        _cache[registrable] = {"at": now, "value": value}
    return value


# ------------------------------------------------------------------- API

def extract_domain(url: str) -> str:
    """Hostname of the URL, kept for the response payload."""
    try:
        hostname = urlparse(url).hostname
        if hostname:
            return hostname.lower()
    except Exception:
        pass
    return split_host(url)[0]


def extract_domain_features(url: str) -> dict:
    host, registrable = split_host(url)

    if not registrable:
        return {"domain_name": None, "registrable_domain": None,
                "domain_age_days": None, "days_to_expiry": None,
                "rdap_available": 0.0, "dns_a_count": None, "dns_has_mx": None,
                "dns_status": None, "registration_date": None,
                "expiration_date": None, "registration_data_available": False,
                "dns_statuses": {}, "cached": False}

    evidence = _cached(registrable)
    rdap, dns = evidence["rdap"], evidence["dns"]
    status = dns.get("a_status")

    return {
        "domain_name": host,
        "registrable_domain": registrable,

        "domain_age_days": rdap.get("age_days"),
        "days_to_expiry": rdap.get("days_to_expiry"),
        "rdap_available": 1.0 if rdap.get("ok") else 0.0,
        "registration_date": rdap.get("registration_date"),
        "expiration_date": rdap.get("expiration_date"),
        "registrar": rdap.get("registrar"),
        "registration_data_available": bool(rdap.get("ok")),
        "rdap_error": rdap.get("error"),

        "dns_a_count": dns.get("a_count"),
        "dns_has_mx": dns.get("has_mx"),
        "dns_status": status,
        "dns_statuses": {
            "ok": 1.0 if status == "ok" else 0.0,
            "nodata": 1.0 if status == "nodata" else 0.0,
            "nxdomain": 1.0 if status == "nxdomain" else 0.0,
            "servfail": 1.0 if status == "servfail" else 0.0,
            "error": 1.0 if status in ("timeout", "blocked", "http_error", "refused") else 0.0,
        },
    }
