"""Run explicitly with Playwright. No external requests or data subscriptions."""

from pathlib import Path
import os
import csv
import io
from urllib.parse import unquote
from playwright.sync_api import sync_playwright


def check(page):
    def get(name):
        return page.locator("#" + name)

    def visit(name):
        page.locator(f'nav a[href="#{name}"]').click()
        page.wait_for_selector(f"#{name}:visible")

    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto((Path(__file__).resolve().parents[1] / "docs/index.html").as_uri())
    assert get("focusAlpha").inner_text() == "+1.13%"
    page.select_option("#period", "2017-01")
    assert get("focusP").inner_text() == "0.1897"
    page.select_option("#focusWeight", "proxy_vw")
    assert get("focusP").inner_text() == "0.6988"
    get("compareRows button").first.click()
    assert get("focusP").inner_text() == "0.0134"
    visit("signals")
    get("search").fill("fixed assets")
    assert get("scores tr").count() == 3
    page.select_option("#sort", "p")
    get("search").fill("s08")
    with page.expect_download() as event:
        get("save").click()
    download = event.value
    assert download.suggested_filename == "r2000-ew-signals.csv"
    payload = unquote(download.url.split(",", 1)[1])
    rows = list(csv.DictReader(io.StringIO(payload)))
    assert len(rows) == 1 and rows[0]["signal"] == "s08"
    if os.environ.get("GITHUB_ACTIONS"):
        assert download.path().read_text() == payload.replace("\r\n", "\n")
    get("search").fill("")
    for u in ["r2000", "r1000", "micro", "all"]:
        for w in ["ew", "vw"]:
            page.select_option("#universe", u)
            page.select_option("#weight", w)
            assert get("scores tr").count() == 20
            if u == "micro":
                assert (
                    "102" in get("scores").inner_text()
                    and "42 months" in get("explain").inner_text()
                )
    visit("validation")
    for comp, n in [("core", 4), ("families", 3), ("methods", 4), ("blocks", 8)]:
        page.select_option("#comparison", comp)
        assert get("sensitivity tr").count() == n
    visit("case")
    assert get("loanRows tr").count() == 4
    assert "2.12" in get("detail").inner_text()
    get("heatRows button").nth(16).click()
    assert get("fee").input_value() == "2" and "1.83" in get("detail").inner_text()
    get("reset").click()
    page.select_option("#rebalance", "monthly")
    assert get("net").inner_text() == "+0.90%"
    get("fee").press("End")
    assert get("net").inner_text() == "-0.31%"
    get("reset").click()
    assert get("net").inner_text() == "+0.92%"
    visit("risk")
    for key in ["wealth", "drawdown_pct", "alpha", "vol", "sharpe"]:
        page.select_option("#measure", key)
        for n in [12, 36] if key in ["alpha", "vol", "sharpe"] else [1]:
            if n > 1:
                page.select_option("#span", str(n))
            get("scrub").press("Home")
            assert get("scrub").input_value() == str(n - 1)
            get("scrub").press("End")
            assert "2025-12" in get("readout").inner_text()
    for width in [375, 320, 768, 1200]:
        page.set_viewport_size({"width": width, "height": 830})
        for name in ["overview", "signals", "validation", "case", "risk"]:
            visit(name)
            assert page.evaluate("document.body.scrollWidth") <= width
    page.reload()
    page.wait_for_selector("#risk:visible")
    assert not errors, errors


if __name__ == "__main__":
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH"))
        check(browser.new_page(viewport={"width": 1200, "height": 940}, accept_downloads=True))
        browser.close()
        print("Explorer checks passed")
