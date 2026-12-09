import hashlib
import json
import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parent.parent / "docs"
PAGES = ("index.html", "privacy.html", "terms.html")
NOT_FOUND = "404.html"


def fingerprint(path: Path) -> str:
    """Hash the file as git stores and deploys it: text files with LF line ends."""
    data = path.read_bytes()
    if path.suffix in {".css", ".js", ".html", ".txt", ".xml", ".json", ".svg"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()[:10]


@pytest.mark.parametrize("page", PAGES + (NOT_FOUND,))
def test_pages_share_one_stylesheet_whose_version_matches_its_content(page):
    html = (DOCS / page).read_text(encoding="utf-8")
    assert "<style" not in html
    for name, version in re.findall(r"assets/(site\.(?:css|js))\?v=(\w+)", html):
        assert version == fingerprint(DOCS / "assets" / name), f"{page}: bump {name}?v= to its new fingerprint"
    assert "assets/site.css?v=" in html


@pytest.mark.parametrize("page", PAGES)
def test_every_local_asset_a_page_uses_exists(page):
    html = (DOCS / page).read_text(encoding="utf-8")
    used = set(re.findall(r'(?<![\w/:.])assets/[\w.-]+', html))
    assert used and all((DOCS / u).is_file() for u in used), sorted(u for u in used if not (DOCS / u).is_file())


def test_every_versioned_asset_names_its_own_content():
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    found = re.findall(r"assets/([\w.-]+)\?v=(\w+)", html)
    stale = sorted({name for name, version in found if version != fingerprint(DOCS / "assets" / name)})
    assert found and not stale, f"bump ?v= of {stale}"
    assert all(f"assets/{name}?v=" in html for name in ("demo-1080.mp4", "demo-poster.webp", "clip-frame.webp"))


def test_every_step_image_opens_large_on_a_click():
    html = (DOCS / "index.html").read_text(encoding="utf-8")
    shots = re.findall(r'<button type="button" class="shot" data-full="(assets/[\w.-]+)\?v=\w+" aria-label="Enlarge: [^"]+"><img ', html)
    assert len(shots) == html.count('class="shot"') == 4 and all((DOCS / shot).is_file() for shot in shots)
    assert "class Viewer" in (DOCS / "assets" / "site.js").read_text(encoding="utf-8")


def test_the_not_found_page_works_at_any_depth_and_leads_home():
    html = (DOCS / NOT_FOUND).read_text(encoding="utf-8")
    local = re.findall(r'(?:href|src)="(?!https://|#)([^"]*)"', html)
    assert local and all(u.startswith("/") for u in local), sorted(u for u in local if not u.startswith("/"))
    assets = {u.split("?")[0].lstrip("/") for u in local if u.startswith("/assets/")}
    assert assets and all((DOCS / a).is_file() for a in assets), sorted(a for a in assets if not (DOCS / a).is_file())
    assert 'class="btn primary" href="/"' in html
    assert '<meta name="robots" content="noindex">' in html
    assert re.findall(r"<script[^>]*>", html) == [f'<script src="/assets/theme.js?v={fingerprint(DOCS / "assets" / "theme.js")}">']


def test_the_cache_rules_are_valid_and_keep_pages_fresh():
    rules = json.loads((DOCS / "vercel.json").read_text(encoding="utf-8"))["headers"]
    values = {r["source"]: r["headers"][0]["value"] for r in rules}
    assert "immutable" in values["/assets/site.(css|js)"]
    assert "immutable" in values["/assets/theme.js"]
    assert values["/"].startswith("public, max-age=0")


def test_every_page_is_served_with_security_headers():
    rules = json.loads((DOCS / "vercel.json").read_text(encoding="utf-8"))["headers"]
    sent = {h["key"]: h["value"] for r in rules if r["source"] == "/(.*)" for h in r["headers"]}
    assert "default-src 'self'" in sent["Content-Security-Policy"] and "unsafe" not in sent["Content-Security-Policy"]
    assert sent["X-Content-Type-Options"] == "nosniff" and sent["X-Frame-Options"] == "DENY"
    assert {"Referrer-Policy", "Permissions-Policy"} <= set(sent)


APP = DOCS.parent / "clippy" / "web" / "static"
RETIRED_PAGES = ("Projects",)


def app_pages() -> tuple[set[str], set[str]]:
    """The labels of the app's sidebar links and the titles of its pages, as the app shows them."""
    index = (APP / "index.html").read_text(encoding="utf-8")
    catalog = dict(re.findall(r'^  "([\w.]+)": "([^"]*)",$', (APP / "js" / "i18n.js").read_text(encoding="utf-8"), re.M))
    views = (APP / "js" / "views.js").read_text(encoding="utf-8")
    titles = {catalog[key] for key in re.findall(r'\w+: "([\w.]+)"', re.search(r"TITLES = \{(.*?)\};", views, re.S).group(1))}
    nav = set(re.findall(r'<a class="nav-item"[^>]*>.*?<span data-i18n="[\w.]+">([^<]+)</span></a>', index))
    return nav, titles


def test_the_docs_name_the_pages_the_app_has_and_no_other():
    nav, titles = app_pages()
    brand = (DOCS / "BRAND.md").read_text(encoding="utf-8")
    listed = re.search(r"Every screen is a page in the main area \((.*?)\)", brand, re.S).group(1)
    assert {name.strip() for name in re.sub(r"\s+", " ", listed).split(",")} == titles
    workspace = next(line for line in (DOCS / "llms.txt").read_text(encoding="utf-8").splitlines() if line.startswith("- Workspace:"))
    assert all(label.lower() in workspace.lower() for label in nav), sorted(label for label in nav if label.lower() not in workspace.lower())
    for doc in (DOCS / "index.html", DOCS / "llms.txt", DOCS / "BRAND.md", DOCS.parent / "README.md"):
        text = doc.read_text(encoding="utf-8")
        assert not any(re.search(rf"\b{page}\b", text) for page in RETIRED_PAGES), doc.name


def test_the_demo_tour_only_visits_pages_that_exist():
    views = re.search(r"VIEWS = \[(.*?)\]", (APP / "js" / "views.js").read_text(encoding="utf-8")).group(1)
    tour = (DOCS.parent / "dev" / "demo" / "scene_tour.js").read_text(encoding="utf-8")
    assert set(re.findall(r"'#/(\w+)'", tour)) <= set(re.findall(r'"(\w+)"', views))
