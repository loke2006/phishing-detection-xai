import socket
import urllib.request
import json
from datetime import datetime, timezone
from urllib.parse import urlparse


def extract_domain(url: str) -> str:
    """
    Extract the hostname from a URL.
    """

    try:
        hostname = urlparse(url).hostname

        if hostname:
            return hostname.lower()

    except Exception:
        pass

    return ""


def resolve_ip(domain: str):
    """
    Resolve the domain to an IP address.
    """

    try:
        return socket.gethostbyname(domain)

    except Exception:
        return None


def get_rdap_data(domain: str):
    """
    Query RDAP information using rdap.org.

    Returns the RDAP JSON response or None if unavailable.
    """

    try:

        url = f"https://rdap.org/domain/{domain}"

        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "AI-Phishing-Detection/1.0"
            }
        )

        with urllib.request.urlopen(
            request,
            timeout=5
        ) as response:

            if response.status != 200:
                return None

            return json.loads(
                response.read().decode("utf-8")
            )

    except Exception:

        return None


def parse_rdap_events(rdap_data):
    """
    Extract registration and expiration dates
    from RDAP events.
    """

    registration_date = None
    expiration_date = None

    if not rdap_data:
        return registration_date, expiration_date

    events = rdap_data.get("events", [])

    for event in events:

        action = event.get("eventAction")
        date = event.get("eventDate")

        if not date:
            continue

        if action == "registration":
            registration_date = date

        elif action == "expiration":
            expiration_date = date

    return registration_date, expiration_date


def calculate_domain_age(registration_date):
    """
    Calculate domain age in days.
    """

    if not registration_date:
        return None

    try:

        registration_datetime = datetime.fromisoformat(
            registration_date.replace("Z", "+00:00")
        )

        now = datetime.now(timezone.utc)

        age = now - registration_datetime

        return max(age.days, 0)

    except Exception:

        return None


def extract_domain_features(url: str):

    domain = extract_domain(url)

    if not domain:

        return {
            "domain_name": None,
            "resolved_ip": None,
            "domain_age_days": None,
            "registration_date": None,
            "expiration_date": None,
            "registration_data_available": False
        }


    # Resolve IP
    ip_address = resolve_ip(domain)


    # Query RDAP
    rdap_data = get_rdap_data(domain)


    # Extract dates
    registration_date, expiration_date = \
        parse_rdap_events(rdap_data)


    # Calculate domain age
    domain_age_days = \
        calculate_domain_age(registration_date)


    return {

        "domain_name": domain,

        "resolved_ip": ip_address,

        "domain_age_days": domain_age_days,

        "registration_date": registration_date,

        "expiration_date": expiration_date,

        "registration_data_available":
            rdap_data is not None
    }