"""End-to-end check of the extension against the backend.

Loads the unpacked extension in a real Chrome, opens a page, then renders the
popup for that page's tab and saves a screenshot. The tab id comes from
chrome.tabs inside the extension's own popup page, because Chrome's MV3
service worker is not always exposed to automation.
"""

import asyncio
import hashlib
import json
import os
import shutil
import tempfile

from playwright.async_api import async_playwright

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = os.environ.get("EXT_DIR", os.path.join(REPO, "extension"))
OUT = os.environ.get("OUT_DIR", os.path.join(tempfile.gettempdir(), "e2e-shots"))
PAGES = [
    ("legit_wikipedia", "https://www.wikipedia.org/"),
    ("phish_local",
     "http://127.0.0.1:8099/secure-login-verify-account-update/password.html?id=8842113"),
]


def extension_id(path):
    """Chrome derives an unpacked extension's id from its absolute path."""
    digest = hashlib.sha256(os.path.abspath(path).encode()).hexdigest()[:32]
    return "".join(chr(ord("a") + int(char, 16)) for char in digest)


async def main():
    os.makedirs(OUT, exist_ok=True)
    user_data = os.path.join(tempfile.gettempdir(), "chrome-profile-e2e")
    shutil.rmtree(user_data, ignore_errors=True)

    ext_id = extension_id(EXT)
    print("extension id:", ext_id, flush=True)

    async with async_playwright() as pw:
        ctx = await pw.chromium.launch_persistent_context(
            user_data,
            headless=False,
            viewport={"width": 420, "height": 1400},
            # Playwright's own Chromium build still honours --load-extension;
            # current Chrome stable ignores it.
            ignore_default_args=["--disable-extensions"],
            args=[
                f"--disable-extensions-except={EXT}",
                f"--load-extension={EXT}",
                "--no-first-run",
                "--no-default-browser-check",
            ],
        )

        page = ctx.pages[0] if ctx.pages else await ctx.new_page()
        results = {}

        for name, url in PAGES:
            print("===", name, url, flush=True)
            await page.goto(url, wait_until="load")
            await page.wait_for_timeout(1000)

            popup = await ctx.new_page()
            await popup.goto(f"chrome-extension://{ext_id}/popup.html")
            await popup.wait_for_timeout(500)

            tabs = await popup.evaluate(
                "async () => (await chrome.tabs.query({})).map(t => ({id: t.id, url: t.url}))"
            )
            match = [t for t in tabs if t["url"].split("?")[0] == url.split("?")[0]]
            if not match:
                print("no tab found for", url, tabs, flush=True)
                continue

            tab_id = match[0]["id"]
            await popup.goto(f"chrome-extension://{ext_id}/popup.html?tabId={tab_id}")

            try:
                await popup.wait_for_selector(".model-card", timeout=60000)
            except Exception as error:
                print("popup did not render model cards:", error, flush=True)

            await popup.wait_for_timeout(1200)

            verdict = await popup.eval_on_selector("#verdict", "el => el.textContent")
            detail = await popup.eval_on_selector("#verdict-detail", "el => el.textContent")
            summary = await popup.eval_on_selector(
                "#explanation-summary", "el => el.textContent")
            note = await popup.eval_on_selector("#explanation-note", "el => el.textContent")
            factors = await popup.eval_on_selector_all(
                ".factor-group .factor",
                "els => els.map(e => e.innerText.replace(/\\s+/g, ' ').trim())")
            models = await popup.eval_on_selector_all(
                ".model-card",
                "els => els.map(e => e.innerText.replace(/\\s+/g, ' ').trim())")

            shot = os.path.join(OUT, f"{name}.png")
            await popup.screenshot(path=shot, full_page=True)

            results[name] = {
                "url": url,
                "tab_id": tab_id,
                "verdict": verdict,
                "detail": detail,
                "summary": summary,
                "note": note,
                "factors": factors,
                "models": models,
                "screenshot": shot,
            }

            print("verdict:", verdict, "|", detail, flush=True)
            print("summary:", summary, flush=True)
            for factor in factors:
                print("   factor:", factor, flush=True)
            await popup.close()

        await ctx.close()

    with open(os.path.join(OUT, "results.json"), "w") as handle:
        json.dump(results, handle, indent=2)

    print("saved:", ", ".join(v["screenshot"] for v in results.values()), flush=True)


asyncio.run(main())
