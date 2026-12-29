"""Serve test_pages/ for the extension demo.

    python3 tools/serve_test_pages.py 8080

Any path under /secure-login-verify-account-update/ serves the phishing
sample, so the page can be opened at a URL that looks like the ones the
detector is meant to catch. Everything else is served from test_pages/.
"""

import http.server
import os
import socketserver
import sys

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "test_pages")

PHISHING_PREFIX = "/secure-login-verify-account-update"


class Handler(http.server.SimpleHTTPRequestHandler):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def translate_path(self, path):
        if path.split("?")[0].startswith(PHISHING_PREFIX):
            return os.path.join(ROOT, "phishing_sample.html")
        return super().translate_path(path)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("127.0.0.1", port), Handler) as httpd:
        print(f"serving {ROOT} on http://127.0.0.1:{port}")
        httpd.serve_forever()
