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
def url(tmp_path_factory):
    out = tmp_path_factory.mktemp("site")
    return site.build(out=out / "index.html", reports=out).resolve().as_uri()


@pytest.fixture(scope="module")
def rate():
    with open(C.FIGURES / "data" / "rate_a_driver.json", encoding="utf-8") as f:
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


def _slide(page, key, end):
    """Drag a slider to its "min" or "max" end, or (end=None) touch it where it sits."""
    page.eval_on_selector(f'input[data-key="{key}"]', """(el, end) => {
        if (end) el.value = el[end];
        el.dispatchEvent(new Event("input", { bubbles: true })); }""", end)


def _state(page) -> dict:
    return json.loads(page.get_attribute('[data-chart="rate"]', "data-state"))


def test_panel_matches_pipeline_for_presets(browser, url, rate):
    page, _ = _open(browser, url)
    for i, p in enumerate(rate["presets"]):
        page.click(f'[data-preset="{i}"]')
        want = glm_score.interp_score(rate["features"], p["values"], rate["normalizer"])
        assert _score(page) == pytest.approx(want, rel=1e-9), p["name"]
        assert _score(page) == pytest.approx(p["score"], rel=0.005), p["name"]
        if p["tier"] is not None:
            assert page.inner_text(".rate-tier") == f"Tier {p['tier']}"
    page.close()


def test_slider_thumbs_sit_at_the_values_shown(browser, url, rate):
    """Touching a slider without moving it must keep (almost exactly) the preset's value."""
    page, _ = _open(browser, url)
    book = len(rate["presets"]) - 1
    for f in rate["features"]:
        page.click(f'[data-preset="{book}"]')
        _slide(page, f["key"], None)
        want = rate["presets"][book]["values"][f["key"]]
        got = _state(page)["vals"][f["key"]]
        assert got == pytest.approx(want, rel=0.01, abs=1e-4 * (f["max"] - f["min"])), f["key"]
    page.close()


def test_panel_extremes_are_finite(browser, url, rate):
    page, errors = _open(browser, url)
    for end in ("min", "max"):
        for f in rate["features"]:
            _slide(page, f["key"], end)
            assert _state(page)["vals"][f["key"]] == pytest.approx(f[end], rel=1e-12), f["key"]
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
    _slide(page, key, "max")
    before = (_score(page), page.inner_text('[data-chart="rate"]'))
    page.set_viewport_size({"width": 700, "height": 900})
    page.wait_for_timeout(500)
    assert page.get_attribute('[data-rprog="discount_only"]', "aria-pressed") == "true"
    assert (_score(page), page.inner_text('[data-chart="rate"]')) == before
    page.close()


def test_result_is_announced_in_a_polite_status_region(browser, url):
    page, _ = _open(browser, url)
    live = '[data-chart="rate"] [role="status"]'
    assert page.get_attribute(live, "aria-live") == "polite"
    page.click('[data-preset="3"]')
    first = page.inner_text(live)
    assert "Tier 4" in first and "$" in first
    page.click('[data-rprog="discount_only"]')
    assert page.inner_text(live) != first and "discount only" in page.inner_text(live)
    page.close()


def test_note_explains_the_book_median_score(browser, url):
    page, _ = _open(browser, url)
    assert "Book median" in page.inner_text('[data-chart="rate"] .chart-note')
    page.close()


@pytest.mark.parametrize("width", [375, 1280])
def test_group_chart_switches_model_version(browser, url, width):
    page, errors = _open(browser, url, width=width)
    c = '[data-chart="chart9"]'
    first = page.inner_html(f"{c} svg")
    assert page.locator(f"{c} svg circle").count() == 15  # one dot per group
    page.click(f'{c} [data-g="no_sex_no_credit"]')
    assert page.get_attribute(f'{c} [data-g="no_sex_no_credit"]', "aria-pressed") == "true"
    assert page.inner_html(f"{c} svg") != first and errors == []
    # axis labels must not run into each other
    xs = page.eval_on_selector_all(f"{c} svg text", """t => t.filter(e => /^[0-9.]+$/.test(
        e.textContent)).map(e => e.getBoundingClientRect()).map(r => [r.left, r.right])""")
    xs.sort()
    assert len(xs) >= 3 and all(a[1] < b[0] for a, b in zip(xs, xs[1:], strict=False))
    page.close()


def test_monitoring_table_shows_its_result_column(browser, url):
    page, _ = _open(browser, url)
    t = page.locator('[aria-label="Monitoring checks on the test set"]')
    assert t.evaluate("e => e.scrollWidth <= e.clientWidth")
    assert t.locator("tbody tr").count() == 9
    page.close()


@pytest.mark.parametrize("scheme", ["light", "dark"])
def test_no_console_errors(browser, url, scheme):
    page, errors = _open(browser, url, scheme=scheme)
    page.wait_for_timeout(300)
    assert errors == []
    page.close()


def test_sticky_result_clears_the_top_bar(browser, url):
    # wide: the bar sticks, so the result must stick below it; 721-860 px: the bar scrolls
    # away, so the result sticks near the top
    for width, expect in ((1280, "below_bar"), (800, 12)):
        page, _ = _open(browser, url, width=width)
        page.set_viewport_size({"width": width, "height": 700})
        page.evaluate("const r = document.querySelector('.rate-inputs').getBoundingClientRect();"
                      "window.scrollTo(0, r.top + scrollY + 200)")
        page.wait_for_timeout(150)
        bar = page.evaluate("document.querySelector('header.bar').getBoundingClientRect().bottom")
        top = page.evaluate("document.querySelector('.rate-result').getBoundingClientRect().top")
        if expect == "below_bar":
            assert top >= bar, (width, top, bar)
        else:
            assert abs(top - expect) < 1, (width, top)
        page.close()


def test_rating_exhibit_fits_wide_and_scrolls_with_a_hint_on_phones(browser, url):
    for width, overflows in ((1280, False), (375, True)):
        page, errors = _open(browser, url, width=width)
        box = "document.querySelector('.exhibit .table-scroll')"
        assert page.evaluate(f"{box}.scrollWidth > {box}.clientWidth + 1") is overflows, width
        assert page.locator(".exhibit .scroll-hint").is_visible() is overflows, width
        if overflows:  # the tier label stays in view while the figures scroll
            page.evaluate(f"{box}.scrollLeft = 200")
            left = page.evaluate("document.querySelector('.exhibit tbody td')"
                                 ".getBoundingClientRect().left")
            edge = page.evaluate(f"{box}.getBoundingClientRect().left")
            assert abs(left - edge) < 1
        assert not errors
        page.close()


def test_every_wide_table_scrolls_from_the_keyboard(browser, url):
    page, errors = _open(browser, url, width=375)
    boxes = page.evaluate("""[...document.querySelectorAll('.table-scroll')].map(e =>
        [e.tabIndex, e.getAttribute('role'), e.getAttribute('aria-label') || ''])""")
    assert len(boxes) >= 10  # the two page tables and the charts' table views
    for tab, role, label in boxes:
        assert tab == 0 and role == "region" and label, (tab, role, label)
    assert page.evaluate("[...document.querySelectorAll('details.table-view')]"
                         ".every(d => getComputedStyle(d).overflowX === 'visible')")
    assert not errors
    page.close()
