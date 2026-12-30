"""Registrable-domain (eTLD+1) handling.

Every domain-level feature is computed here, once, from the registrable
domain rather than the host, so that ``www.example.com`` and ``example.com``
produce identical features. That property is the point: the shipped model
failed on it, and the live evaluation measured the difference.
"""

from urllib.parse import urlparse

import tldextract

# Bundled public-suffix snapshot: no network call on first use, and the same
# rules the training pipeline used.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=())

# Low-cost public suffixes. Fixed list, decided before the live test was seen,
# and kept in one place so training and serving cannot drift apart.
CHEAP_TLDS = frozenset({
    "xyz", "top", "shop", "site", "online", "club", "live", "info", "biz", "icu",
    "cam", "rest", "fun", "store", "vip", "work", "link", "click", "buzz",
    "monster", "sbs", "cf", "gq", "tk", "ml", "ga", "support", "fit", "cyou",
})


def split_host(url: str):
    """Return (host, registrable_domain) for a URL or a bare host."""
    url = str(url or "").strip()
    host = ""
    if "://" in url:
        try:
            host = (urlparse(url).hostname or "").lower()
        except Exception:
            host = ""
    if not host:
        host = url.split("/")[0].split("?")[0].split("#")[0].lower()
    host = host.strip(".")

    parts = _EXTRACT(host)
    if parts.domain and parts.suffix:
        registrable = f"{parts.domain}.{parts.suffix}".lower()
    else:
        registrable = host
    return host, registrable


def registrable_domain(url: str) -> str:
    return split_host(url)[1]


def lexical_features(registrable: str) -> dict:
    """Spelling of the registrable domain label only.

    Identical for the bare and ``www.`` forms of a host, and unaffected by the
    path or query, so none of these can reintroduce the URL-shape artefact.
    """
    registrable = str(registrable or "").lower()
    if not registrable:
        return {"reg_len": None, "reg_label_len": None, "reg_digit_count": None,
                "reg_hyphen_count": None, "reg_tld_cheap": None, "reg_punycode": None}

    label = registrable.split(".")[0]
    tld = registrable.rsplit(".", 1)[-1] if "." in registrable else ""
    return {
        "reg_len": len(registrable),
        "reg_label_len": len(label),
        "reg_digit_count": sum(c.isdigit() for c in label),
        "reg_hyphen_count": label.count("-"),
        "reg_tld_cheap": 1.0 if tld in CHEAP_TLDS else 0.0,
        "reg_punycode": 1.0 if "xn--" in registrable else 0.0,
    }
