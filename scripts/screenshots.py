"""Render the README hero image and the repository's social-preview image from the page.

Needs Playwright with Chromium (``pip install playwright``); not a package dependency.
Usage: ``python scripts/screenshots.py`` (or ``make screenshots``) after ``make site``.
"""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "index.html"
OUT = ROOT / "reports" / "figures"


def main() -> None:
    url = PAGE.resolve().as_uri()
    with sync_playwright() as p:
        browser = p.chromium.launch()
        # Hero: the page's opening through the results strip and the synthetic-data callout.
        page = browser.new_page(viewport={"width": 1100, "height": 900}, device_scale_factor=2,
                                color_scheme="light")
        page.goto(url)
        page.add_style_tag(content="#theme-toggle { visibility: hidden; }")
        page.wait_for_selector("[data-rate-score]")
        # crop to the text column, starting below the full-width top bar so it isn't sliced
        top = page.locator(".wrap").bounding_box()
        bar = page.locator("header.bar").bounding_box()
        end = page.locator(".callout").first.bounding_box()
        y0 = bar["y"] + bar["height"]
        y1 = end["y"] + end["height"] + 24
        page.screenshot(path=OUT / "hero.png",
                        clip={"x": top["x"], "y": y0, "width": top["width"], "height": y1 - y0})
        # The rate-a-driver panel, starting from the Tier 4 preset; its long method note stays
        # on the page but out of the README image, which keeps to the controls and the result.
        page.click('[data-preset="3"]')
        page.add_style_tag(content='figure:has([data-chart="rate"]) .chart-note { display: none; }')
        page.locator('figure:has([data-chart="rate"])').screenshot(path=OUT / "rate_a_driver.png")
        page.close()
        # Social preview: 1280x640 at scale 1, as GitHub asks.
        page = browser.new_page(viewport={"width": 1280, "height": 640}, color_scheme="light")
        page.goto(url)
        page.add_style_tag(content="#theme-toggle { visibility: hidden; }")
        page.screenshot(path=OUT / "social-preview.png")
        browser.close()
    for name in ("hero.png", "rate_a_driver.png", "social-preview.png"):
        print("wrote", OUT / name)


if __name__ == "__main__":
    main()
