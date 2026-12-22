import json
import re

import pytest

from telematics_risk import config as C
from telematics_risk import site


def test_fill_replaces_placeholders_and_rejects_unfilled():
    assert site.fill("a [[x]] b [[x_lo]]", {"x": 1, "x_lo": 2}) == "a 1 b 2"
    with pytest.raises(KeyError, match="unfilled placeholder"):
        site.fill("a [[x]] [[missing]]", {"x": 1})


def test_effective_text_groups_equal_factors():
    eff = {"1": 0.86, "2": 0.86, "3": 0.86, "4": 0.86, "5": 1.53}
    assert site._effective_text(eff) == (
        "Tier 1–4 drivers pay ×0.86 of today's rate and Tier 5 ×1.53")
    assert site._effective_text({"1": 1.0}) == "Tier 1 drivers pay ×1.00 of today's rate"


NEW_KEYS = ["cred_k", "cred_z_lo", "cred_z_hi", "cred_moved", "glm_same_tier", "glm_within_one",
            "gini_tiered_gbm", "gini_tiered_glm", "glm_off_balance", "glm_share_disc",
            "lost_glm", "lost_glm_pct", "ae_fem_glm_nosex", "ae_male_glm_nosex",
            "glm_migration", "model_card_url"]


def test_context_has_new_keys():
    ctx = site.context()
    for k in NEW_KEYS:
        assert k in ctx, k
        assert "nan" not in str(ctx[k]).lower(), k


def test_moved_text_names_changed_tiers():
    assert site._moved_text({"1": 0.7, "4": 0.9}, {"1": 0.7, "4": 0.8}) == "Tier 4 (×0.80 → ×0.90)"
    assert site._moved_text({"1": 0.7}, {"1": 0.7}) == "no tier"


@pytest.fixture(scope="module")
def model_card(tmp_path_factory):
    out = tmp_path_factory.mktemp("reports")
    return site.build_model_card(site.context(), out_dir=out).read_text(encoding="utf-8")


def test_model_card_builds_without_placeholders(model_card):
    assert "[[" not in model_card


def test_model_card_makes_no_compliance_claim(model_card):
    text = model_card.lower()
    assert "is compliant" not in text and "complies with" not in text


def test_model_card_labels_both_models(model_card):
    assert "filed model" in model_card and "benchmark" in model_card
    assert "proposed" in model_card.lower()  # monitoring thresholds are proposals


def test_run_meta_records_date_and_versions():
    from telematics_risk import pipeline
    m = pipeline.run_meta(n_boot=7)
    assert m["n_boot"] == 7 and len(m["run_date"]) == 10
    assert set(m["versions"]) == {"python", "numpy", "pandas", "statsmodels", "lightgbm",
                                  "scikit-learn", "scipy", "shap"}


def test_model_card_states_run_date_and_versions(model_card):
    ctx = site.context()
    assert ctx["run_date"] in model_card and "lightgbm " in model_card


def test_tier_gini_is_also_reported_at_filed_factors():
    ctx = site.context()
    assert {"gini_filed_gbm", "gini_filed_glm"} <= set(ctx)
    page = site.fill((site.ASSETS / "page.html").read_text(), ctx)
    assert ctx["gini_filed_glm"] in page and "at the capped filed factors" in page


def test_page_makes_no_unsupported_complement_claim():
    page = (site.ASSETS / "page.html").read_text()
    assert "matters more than the formula" not in page


def test_glm_migration_is_called_structural(model_card):
    assert "structural" in model_card
    assert "structural" in (site.ASSETS / "page.html").read_text()


def test_page_is_published_from_docs_without_github_actions():
    """Pages serves main:/docs as-is (no Jekyll), so no GitHub Actions workflow is needed."""
    from telematics_risk import config as C
    assert site.OUT == C.ROOT / "docs" / "index.html"
    assert (site.OUT.parent / ".nojekyll").exists()
    assert not (C.ROOT / ".github" / "workflows").exists()


def _contrast(a: str, b: str) -> float:
    def lum(h):
        c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_up_down_text_meets_aa_contrast_in_both_themes():
    css = (site.ASSETS / "style.css").read_text(encoding="utf-8")
    blocks = re.findall(r"--page: (#\w{6}); --surface: (#\w{6}).*?--up-text: (#\w{6}); "
                        r"--down-text: (#\w{6});", css, re.S)
    assert len(blocks) == 3  # light, dark (media query), dark (data-theme)
    for page, surface, up, down in blocks:
        for fg in (up, down):
            assert min(_contrast(fg, page), _contrast(fg, surface)) >= 4.5, fg
    assert ".rate-rel.up, .rate-premium .up { color: var(--up-text); }" in css



def test_secondary_text_meets_aaa_contrast_on_page_and_charts():
    # captions, axis titles, ticks and subtitles use ink2; keep it near-black, not mid-grey
    from telematics_risk import plots

    css = (site.ASSETS / "style.css").read_text(encoding="utf-8")
    blocks = re.findall(r"--page: (#[0-9a-f]{6}); --surface: (#[0-9a-f]{6}); "
                        r"--ink: #[0-9a-f]{6}; --ink2: (#[0-9a-f]{6});", css)
    assert len(blocks) == 3  # light, dark by preference, dark by toggle
    for block in blocks:
        page, surface, ink2 = block
        assert min(_contrast(ink2, page), _contrast(ink2, surface)) >= 7, block
    for name, th in plots.THEMES.items():
        assert _contrast(th["ink2"], th["surface"]) >= 7, name
        assert _contrast(th["ink"], th["surface"]) >= 7, name


def test_link_colour_meets_aa_contrast_in_both_themes():
    css = (site.ASSETS / "style.css").read_text(encoding="utf-8")
    pages = re.findall(r"--page: (#\w{6}); --surface: (#\w{6});", css)
    links = re.findall(r"--link: (#\w{6});", css)
    assert len(pages) == len(links) == 3
    for (page, surface), link in zip(pages, links, strict=True):
        assert min(_contrast(link, page), _contrast(link, surface)) >= 4.5, link
    assert "a { color: var(--link);" in css


def test_tier_gini_is_labelled_as_claim_frequency():
    for name in ("page.html", "memo.md", "model_card.md"):
        text = (site.ASSETS / name).read_text(encoding="utf-8")
        assert "claim-frequency Gini" in text, name


def test_normalization_names_its_weights():
    page = (site.ASSETS / "page.html").read_text(encoding="utf-8")
    js = (site.ASSETS / "charts.js").read_text(encoding="utf-8")
    for text in (page, js):
        assert "weighted by traditional expected claims" in text


def test_model_card_templates_split_and_caps(model_card):
    tpl = (site.ASSETS / "model_card.md").read_text(encoding="utf-8")
    assert "70/15/15" not in tpl and "0.70 to 1.25" not in tpl
    assert "70/15/15 split" in model_card and "0.70 to 1.25" in model_card


def test_build_can_write_outside_the_checkout(tmp_path):
    before = site.OUT.read_bytes()
    out = site.build(out=tmp_path / "index.html", reports=tmp_path)
    assert out == tmp_path / "index.html" and (tmp_path / ".nojekyll").exists()
    assert (tmp_path / "memo.md").exists() and (tmp_path / "model_card.md").exists()
    assert site.OUT.read_bytes() == before


@pytest.fixture(scope="module")
def built_page(tmp_path_factory):
    d = tmp_path_factory.mktemp("page")
    return site.build(out=d / "index.html", reports=d).read_text(encoding="utf-8")


def test_saved_theme_is_applied_before_first_paint(built_page):
    # the early script must sit in <head>, ahead of the stylesheet and the ~1 MB chart data
    head = built_page.split("</head>", 1)[0]
    assert 'localStorage.getItem("theme")' in head
    assert head.index('localStorage.getItem("theme")') < head.index("<style>")


def test_every_section_link_has_a_target(built_page):

    nav = re.search(r'<nav class="toc".*?</nav>', built_page, re.S).group(0)
    targets = re.findall(r'href="#([\w-]+)"', nav)
    assert len(targets) == 10
    for t in targets:
        assert f'id="{t}"' in built_page, t


def test_page_has_social_card_and_makes_no_external_requests(built_page):

    for tag in ('property="og:image"', 'property="og:title"', 'name="twitter:card"',
                'rel="icon" href="data:'):
        assert tag in built_page, tag
    assert not re.search(r'<(script|img|link|iframe)[^>]+(src|href)="https?://', built_page)


def test_hero_numbers_are_templated():
    page = (site.ASSETS / "page.html").read_text(encoding="utf-8")
    hero = page.split('<div class="strip"', 1)[1].split("</div>\n<div class=\"callout\"", 1)[0]
    assert "15,000" not in hero and "[[n_test]]" in hero


def test_rating_exhibit_matches_the_filed_plan():

    from telematics_risk import config as C

    prog = json.loads((C.REPORTS / "results.json").read_text())["tiers"]["programs"][
        "surcharge_and_discount"]
    rows = site.context()["exhibit_rows"].splitlines()
    assert len(rows) == 5
    shares = [float(re.findall(r"<td>([0-9.]+)%</td>", r)[0]) for r in rows]
    assert abs(sum(shares) - 100) <= 0.2  # printed shares add up, so no tier looks lost
    for k, row in zip("12345", rows, strict=True):
        cells = re.findall(r"<td>(.*?)</td>", row)
        assert cells[0] == f"Tier {k}"
        assert cells[5] == f"<b>×{prog['factors'][k]:.2f}</b>"
        assert cells[6] == f"×{prog['effective_factors'][k]:.2f}"



def test_rating_exhibit_uses_the_off_balance_fallback(monkeypatch):
    # a run from before ``effective_factors`` was saved: context() must derive each tier's
    # factor as filed factor × off-balance, and the exhibit must show that value
    read = site._read_json

    def without_effective(path):
        d = read(path)
        if path.name == "results.json":
            d["tiers"]["programs"]["surcharge_and_discount"].pop("effective_factors")
        return d

    monkeypatch.setattr(site, "_read_json", without_effective)
    prog = read(site.C.REPORTS / "results.json")["tiers"]["programs"]["surcharge_and_discount"]
    rows = site.context()["exhibit_rows"].splitlines()
    for k, row in zip("12345", rows, strict=True):
        pays = re.findall(r"<td>(.*?)</td>", row)[6]
        assert pays == f"×{prog['factors'][k] * prog['off_balance']:.2f}", k


def test_page_text_does_not_address_a_reader_by_role():
    # the deliverables speak about the work, not to a particular kind of reader
    root = site.ASSETS.parents[2]
    files = [site.ASSETS / n for n in ("page.html", "memo.md", "model_card.md")]
    files += [root / n for n in ("README.md", "CHANGELOG.md")]
    for f in files:
        if f.exists():  # README and changelog are absent when the package is installed alone
            text = f.read_text(encoding="utf-8").lower()
            assert not re.search(r"recruit|interview|hiring", text), f.name


def test_page_payload_is_rounded_but_faithful(built_page):
    # the page embeds the chart data; rounding keeps it small without moving any drawn point
    data = json.loads(re.search(r"window.CASE_DATA = (.*?);</script>", built_page, re.S)
                      .group(1).replace("<\\/", "</"))
    shap, pdp = site._load("chart5_shap"), site._load("pdp_glm_vs_gbm")
    for page_f, src_f in zip(data["chart5"]["features"], shap["features"], strict=True):
        assert max(abs(a - b) for a, b in zip(page_f["shap"], src_f["shap"], strict=True)) <= 5e-4
    for k, v in pdp.items():
        for c_page, c_src in zip(data["pdp"][k].get("ice", []), v.get("ice", []), strict=True):
            assert all(abs(a - b) <= 1e-3 * abs(b) for a, b in zip(c_page, c_src, strict=True) if b)
    assert len(built_page.encode()) < 600_000


def test_text_about_groups_matches_the_run(built_page, model_card):
    """The page, memo and model card say in words what the committed run shows."""
    fair = json.loads((C.REPORTS / "results.json").read_text())["fairness"]["ae_by_group"]
    rows = fair["no_sex_no_credit"]["telematics_glm"]
    out = [r for r in rows if r["lo"] > 1 or r["hi"] < 1]
    assert out and {r["attribute"] for r in out} == {"Credit score"}
    ae = {r["group"]: r for r in rows}
    assert ae["Under 700"]["family_lo"] > 1 and ae["850+"]["hi"] < 1
    assert ae["Under 700"]["ae"] > next(r["ae"] for r in fair["no_sex_no_credit"]["gbm"]
                                        if r["group"] == "Under 700") > 1
    assert not [r for r in fair["all_factors"]["telematics_glm"] if r["lo"] > 1 or r["hi"] < 1]
    low, high = ("{ae:.2f} [{lo:.2f}, {hi:.2f}]".format(**ae[g]) for g in ("Under 700", "850+"))
    assert f"under 700: their claims run at {low} times" in built_page
    assert f"850 and up the figure is {high}" in built_page
    assert f"under 700 (A/E {low})" in model_card and f"850 and up ({high})" in model_card
    memo = (C.REPORTS / "memo.md").read_text(encoding="utf-8")
    assert f"under 700 run at {low} times" in memo


def test_section_references_point_at_their_section(built_page):
    refs = re.findall(r'href="#([\w-]+)"[^>]*>[^<]*\(section (\d+)\)</a>', built_page)
    assert refs
    for target, number in refs:
        assert re.search(rf'<h2 id="{target}"><span class="num">{number}</span>', built_page)
