import re


# Must match the keyword list used to build the training dataset.
SUSPICIOUS_KEYWORDS = [
    "login", "signin", "verify", "verification", "account",
    "update", "secure", "security", "password", "bank",
    "confirm", "credential", "wallet", "payment", "recover",
    "unlock", "suspend", "suspended", "alert",
]

_KEYWORD_PATTERNS = [
    re.compile(r"\b" + keyword + r"\b") for keyword in SUSPICIOUS_KEYWORDS
]


def extract_url_features(url: str) -> dict:
    """
    URL features computed exactly as in the training notebook:
    dots / digits are counted over the whole URL and keywords are
    counted as whole-word occurrences in the lower-cased URL.
    """

    url = str(url or "")
    lower_url = url.lower()

    return {
        "url_length": len(url),
        "dot_count": url.count("."),
        "digit_count": sum(c.isdigit() for c in url),
        "suspicious_keyword_count": sum(
            len(p.findall(lower_url)) for p in _KEYWORD_PATTERNS
        ),
    }
