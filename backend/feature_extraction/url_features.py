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

    matches = [
        (keyword, len(pattern.findall(lower_url)))
        for keyword, pattern in zip(SUSPICIOUS_KEYWORDS, _KEYWORD_PATTERNS)
    ]

    return {
        "url_length": len(url),
        "dot_count": url.count("."),
        "digit_count": sum(c.isdigit() for c in url),
        "suspicious_keyword_count": sum(count for _, count in matches),
        # Which words matched, so the explanation can name them instead of
        # just reporting a count. Not a model feature.
        "suspicious_keywords": [keyword for keyword, count in matches if count],
    }
