"""Real-browser checks of the case-study page (skipped where Playwright/Chromium is missing).

They build the page from the committed (or freshly generated) reports, so they need no data.
"""

import json

import pytest

from telematics_risk import config as C
from telematics_risk import glm_score, site

sync_api = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception as e:  # no browser installed
            pytest.skip(f"Chromium unavailable: {e}")
        yield b
        b.close()


@pytest.fixture(scope="module")
def url():
    return site.build().resolve().as_uri()


@pytest.fixture(scope="module")
def rate():
    with open(C.FIGURES / "data" / "rate_a_driver.json") as f:
        return json.load(f)


def _open(browser, url, width=1280, scheme="light"):
    page = browser.new_page(viewport={"width": width, "height": 900}, color_scheme=scheme)
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(url)
    page.wait_for_selector("[data-rate-score]")
    return page, errors


def _score(page) -> float:
    return float(page.get_attribute("[data-rate-score]", "data-value"))


def _set(page, key, value):
    page.eval_on_selector(f'input[data-key="{key}"]', """(el, v) => { el.value = v;
        el.dispatchEvent(new Event("input", { bubbles: true })); }""", str(value))


def test_panel_matches_pipeline_for_presets(browser, url, rate):
    page, _ = _open(browser, url)
    for i, p in enumerate(rate["presets"]):
        page.click(f'[data-preset="{i}"]')
        want = glm_score.interp_score(rate["features"], p["values"], rate["normalizer"])
        assert _score(page) == pytest.approx(want, rel=1e-9), p["name"]
    page.close()


def test_panel_extremes_are_finite(browser, url, rate):
    page, errors = _open(browser, url)
    for end in ("min", "max"):
        for f in rate["features"]:
            _set(page, f["key"], f[end])
        text = page.inner_text('[data-chart="rate"]')
        assert "NaN" not in text and "Infinity" not in text and "undefined" not in text
        assert _score(page) > 0
    assert errors == []
    page.close()


def test_no_horizontal_scroll_at_390(browser, url):
    page, _ = _open(browser, url, width=390)
    assert page.evaluate("document.documentElement.scrollWidth") <= 390
    page.close()


def test_resize_keeps_panel_state(browser, url, rate):
    page, _ = _open(browser, url)
    page.click('[data-preset="3"]')
    page.click('[data-rprog="discount_only"]')
    key = rate["features"][0]["key"]
    _set(page, key, rate["features"][0]["max"])
    before = (_score(page), page.inner_text('[data-chart="rate"]'))
    page.set_viewport_size({"width": 700, "height": 900})
    page.wait_for_timeout(500)
    assert page.get_attribute('[data-rprog="discount_only"]', "aria-pressed") == "true"
    assert (_score(page), page.inner_text('[data-chart="rate"]')) == before
    page.close()


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_no_console_errors(browser, url, scheme):
    page, errors = _open(browser, url, scheme=scheme)
    page.wait_for_timeout(300)
    assert errors == []
    page.close()
