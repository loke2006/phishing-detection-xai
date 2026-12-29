import socket
import ssl
from datetime import datetime, timezone
from urllib.parse import urlparse


def extract_ssl_features(url: str):
    """
    Extract SSL/TLS related features from a URL.
    """

    parsed_url = urlparse(url)

    hostname = parsed_url.hostname

    # Check whether HTTPS is being used
    https_enabled = parsed_url.scheme.lower() == "https"

    # If the website is not HTTPS, SSL certificate
    # information cannot be retrieved.
    if not https_enabled or not hostname:

        return {
            "https_enabled": False,
            "certificate_valid": False,
            "certificate_expiry_date": None,
            "certificate_issuer": None,
            "certificate_check_status": "not_https"
        }

    try:

        # Create a secure SSL context
        context = ssl.create_default_context()

        # Connect to the HTTPS server
        with socket.create_connection(
            (hostname, 443),
            timeout=5
        ) as sock:

            with context.wrap_socket(
                sock,
                server_hostname=hostname
            ) as secure_socket:

                # Retrieve certificate
                certificate = secure_socket.getpeercert()


        # Certificate expiration date
        expiry_date = certificate.get(
            "notAfter"
        )

        certificate_expiry_date = None

        if expiry_date:

            expiry_datetime = datetime.strptime(
                expiry_date,
                "%b %d %H:%M:%S %Y %Z"
            )

            expiry_datetime = expiry_datetime.replace(
                tzinfo=timezone.utc
            )

            certificate_expiry_date = \
                expiry_datetime.isoformat()


        # Certificate issuer
        issuer = certificate.get(
            "issuer",
            []
        )

        certificate_issuer = None

        if issuer:

            issuer_parts = []

            for item in issuer:

                for key, value in item:

                    issuer_parts.append(
                        f"{key}={value}"
                    )

            certificate_issuer = ", ".join(
                issuer_parts
            )


        # Check whether certificate is currently valid
        certificate_valid = True

        if certificate_expiry_date:

            expiry_datetime = datetime.fromisoformat(
                certificate_expiry_date
            )

            now = datetime.now(timezone.utc)

            if expiry_datetime <= now:

                certificate_valid = False


        return {

            "https_enabled": True,

            "certificate_valid":
                certificate_valid,

            "certificate_expiry_date":
                certificate_expiry_date,

            "certificate_issuer":
                certificate_issuer,

            "certificate_check_status": "verified"
        }


    except ssl.SSLCertVerificationError as error:

        print(
            f"SSL certificate verification failed for "
            f"{hostname}: {error}"
        )

        return {
            "https_enabled": True,
            "certificate_valid": False,
            "certificate_expiry_date": None,
            "certificate_issuer": None,
            "certificate_check_status": "verification_failed"
        }


    except Exception as error:

        print(
            f"SSL certificate check failed for "
            f"{hostname}: {error}"
        )

        return {

            "https_enabled": True,

            "certificate_valid": False,

            "certificate_expiry_date": None,

            "certificate_issuer": None,

            "certificate_check_status": "unavailable"
        }