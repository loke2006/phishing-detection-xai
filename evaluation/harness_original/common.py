"""Shared helpers for the live evaluation harness."""
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "phishing-detection-xai"
sys.path.insert(0, str(REPO))

# predictor.py imports a SHAP explainer at module level. SHAP is not needed for a
# classification-only evaluation, so stub the module rather than install shap and
# build a TreeExplainer for every URL. Nothing else about the predictor changes.
import types  # noqa: E402
if "backend.xai.shap_explainer" not in sys.modules:
    _stub = types.ModuleType("backend.xai.shap_explainer")
    _stub.explain = lambda *a, **k: {"available": False, "stub": "shap not used"}
    sys.modules["backend.xai.shap_explainer"] = _stub

UA_BROWSER = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/131.0.0.0 Safari/537.36")
UA_BACKEND = "AI-Phishing-Detection/1.0"
PAGE_TIMEOUT = 12
MAX_BYTES = 2_000_000


def fetch_page(url, deadline=12.0, max_hops=4):
    """GET the page with a hard wall-clock deadline.

    Returns (html, status, final_url, error). urllib's timeout applies per
    socket operation, so a slow-drip server or a redirect chain can run far past
    it; here the whole fetch is bounded by `deadline`.
    """
    import http.client
    import ssl
    import time as _t

    t0 = _t.time()
    ctx = ssl.create_default_context()
    # A browser lets a user through a bad certificate; TLS validity is measured
    # separately, with verification on, by ssl_features.py.
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    headers = {
        "User-Agent": UA_BROWSER,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "identity",
        "Connection": "close",
    }

    current = url
    for _hop in range(max_hops):
        remaining = deadline - (_t.time() - t0)
        if remaining <= 1:
            return None, None, current, "deadline"
        p = urllib.parse.urlparse(current)
        if p.scheme not in ("http", "https") or not p.hostname:
            return None, None, current, f"bad scheme: {p.scheme!r}"
        conn_cls = http.client.HTTPSConnection if p.scheme == "https" else http.client.HTTPConnection
        path = urllib.parse.urlunparse(("", "", p.path or "/", p.params, p.query, ""))
        conn = conn_cls(p.hostname, p.port, timeout=min(8.0, remaining),
                        context=ctx) if p.scheme == "https" else conn_cls(p.hostname, p.port, timeout=min(8.0, remaining))
        try:
            conn.request("GET", path, headers=headers)
            resp = conn.getresponse()
            status = resp.status
            if status in (301, 302, 303, 307, 308):
                loc = resp.getheader("Location")
                if loc:
                    current = urllib.parse.urljoin(current, loc)
                    conn.close()
                    continue
            chunks, total = [], 0
            while total < MAX_BYTES:
                if _t.time() - t0 > deadline:
                    break
                chunk = resp.read(65536)
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
            charset = "utf-8"
            ctype = resp.getheader("Content-Type") or ""
            m = re.search(r"charset=([\w\-]+)", ctype, re.I)
            if m:
                charset = m.group(1)
            raw = b"".join(chunks)
            return raw.decode(charset, "replace"), status, current, None
        except Exception as e:
            return None, None, current, f"{type(e).__name__}: {e}"[:160]
        finally:
            try:
                conn.close()
            except Exception:
                pass
    return None, None, current, "too many redirects"


def html_features(html, page_url):
    """The four page features, defined exactly as in extension/content.js."""
    if html is None:
        return None
    try:
        soup = BeautifulSoup(html, "html.parser")
    except Exception:
        return None
    page_host = (urllib.parse.urlparse(page_url).hostname or "").lower()

    has_external_form_submit = 0
    for form in soup.find_all("form"):
        action = form.get("action")
        if not action or not str(action).strip():
            continue
        try:
            p = urllib.parse.urlparse(urllib.parse.urljoin(page_url, str(action).strip()))
            if p.scheme in ("http", "https") and (p.hostname or "").lower() != page_host:
                has_external_form_submit = 1
        except Exception:
            pass

    hidden = sum(1 for i in soup.find_all("input")
                 if str(i.get("type", "")).lower() == "hidden")
    return {
        "has_external_form_submit": has_external_form_submit,
        "hidden_input_signal": 1 if hidden > 0 else 0,
        "javascript_count": len(soup.find_all("script")),
        "iframe_count": len(soup.find_all("iframe")),
        # extra, not model features, kept for the report
        "hidden_input_count": hidden,
        "form_count": len(soup.find_all("form")),
    }


def rdap_fetch(domain, timeout=5, max_retries=4):
    """rdap.org lookup: same URL and same JSON as backend/feature_extraction/domain_features.py,
    but paced and retried. rdap.org answers 429 to bursts and some TLD registries time out;
    a 429 is not evidence that a domain has no registration data, so it is retried. A timeout
    is retried once, because a registry that hangs twice will not answer.
    """
    import time
    url = f"https://rdap.org/domain/{domain}"
    last = None
    timed_out = 0
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA_BACKEND})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if r.status != 200:
                    return {"ok": False, "status": r.status, "attempts": attempt + 1,
                            "error": "non-200", "data": None}
                return {"ok": True, "status": 200, "attempts": attempt + 1,
                        "data": json.loads(r.read().decode("utf-8"))}
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code == 429 or e.code >= 500:
                time.sleep(2 * (attempt + 1))
                continue
            return {"ok": False, "status": e.code, "attempts": attempt + 1,
                    "error": last, "data": None}
        except Exception as e:
            last = f"{type(e).__name__}"
            timed_out += 1
            if timed_out > 1:
                break
            continue
    return {"ok": False, "status": None, "attempts": timed_out + 1, "error": last, "data": None}


_BOOT = None


def rdap_bootstrap():
    """IANA RDAP bootstrap: TLD -> registry RDAP base URL. This is the table rdap.org
    itself redirects through; querying it directly avoids rdap.org's batch rate limit."""
    global _BOOT
    if _BOOT is not None:
        return _BOOT
    cache = ROOT / "out" / "dns_bootstrap.json"
    if cache.exists():
        _BOOT = json.loads(cache.read_text())
        return _BOOT
    import urllib.request as _u
    req = _u.Request("https://data.iana.org/rdap/dns.json",
                     headers={"User-Agent": UA_BACKEND})
    with _u.urlopen(req, timeout=20) as r:
        data = json.loads(r.read().decode("utf-8"))
    m = {}
    for services in data.get("services", []):
        tlds, urls = services[0], services[1]
        base = next((u for u in urls if u.startswith("https")), urls[0] if urls else None)
        for t in tlds:
            m[t.lower()] = base.rstrip("/")
    cache.write_text(json.dumps(m))
    _BOOT = m
    return m


def rdap_fetch_direct(domain, timeout=6, max_retries=3):
    """Query the registry RDAP endpoint for the domain's TLD, same JSON, same parse."""
    import time
    tld = domain.rsplit(".", 1)[-1].lower() if "." in domain else ""
    base = rdap_bootstrap().get(tld)
    if not base:
        return {"ok": False, "status": None, "attempts": 0, "error": "no-rdap-bootstrap",
                "data": None, "endpoint": None}
    url = f"{base}/domain/{domain}"
    last, timed_out = None, 0
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA_BACKEND,
                                                       "Accept": "application/rdap+json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                if r.status != 200:
                    return {"ok": False, "status": r.status, "attempts": attempt + 1,
                            "error": "non-200", "data": None, "endpoint": base}
                return {"ok": True, "status": 200, "attempts": attempt + 1,
                        "data": json.loads(r.read().decode("utf-8")), "endpoint": base}
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code in (429, 503) or e.code >= 500:
                time.sleep(3 * (attempt + 1))
                continue
            return {"ok": False, "status": e.code, "attempts": attempt + 1,
                    "error": last, "data": None, "endpoint": base}
        except Exception as e:
            last = type(e).__name__
            timed_out += 1
            if timed_out > 1:
                break
            continue
    return {"ok": False, "status": None, "attempts": timed_out + 1, "error": last,
            "data": None, "endpoint": base}


def jsonl_read(path):
    rows = []
    if Path(path).exists():
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def nan_to_none(d):
    return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in d.items()}
