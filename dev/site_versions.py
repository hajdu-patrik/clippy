"""Dev tool: python dev/site_versions.py . sets every assets/<file>?v=... on the project page to that file's fingerprint."""
import hashlib
import re
import sys
from pathlib import Path

DOCS = Path(sys.argv[1]).resolve() / "docs"


TEXT = {".css", ".js", ".html", ".txt", ".xml", ".json", ".svg"}


def fingerprint(path: Path) -> str:
    """Hash the file as git stores and deploys it: text files with LF line ends."""
    data = path.read_bytes()
    if path.suffix in TEXT:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()[:10]


def stamp(match: re.Match) -> str:
    name = match.group(1)
    return f"assets/{name}?v={fingerprint(DOCS / 'assets' / name)}"


for page in sorted(DOCS.glob("*.html")):
    old = page.read_text(encoding="utf-8")
    new = re.sub(r"assets/([\w.-]+)\?v=\w+", stamp, old)
    if new != old:
        page.write_text(new, encoding="utf-8", newline="\n")
        print("updated", page.name)
