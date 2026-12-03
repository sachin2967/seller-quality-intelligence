"""Load the hosted dashboard in headless Chromium and fail on render errors."""

import sys

from playwright.sync_api import sync_playwright


def main(url: str) -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        page.goto(url, wait_until="networkidle", timeout=120_000)
        page.get_by_text("sellers", exact=False).first.wait_for(timeout=120_000)
        page.wait_for_timeout(5_000)
        errors = page.locator('[data-testid="stException"]').count()
        page.screenshot(path="demo-smoke.png", full_page=True)
        browser.close()
    if errors:
        raise SystemExit(f"Dashboard rendered {errors} exception block(s).")
    print("Dashboard rendered without exceptions.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501")
