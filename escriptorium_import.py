"""Upload page images and their PAGE-XML to the local eScriptorium (REST API).

    uv run escriptorium_import.py page.jpg page.ppocrv6.xml [--document "L150/1"]

Used by detect_lines_ppocr.py after each page. Per page:
  1. find the document (by name, in PROJECT); create it if missing
  2. POST the image to /api/documents/<pk>/parts/
  3. POST the PAGE-XML to /api/documents/<pk>/import/ (mode=xml); eScriptorium matches it
     to the image by imageFilename and imports it in the background (celery)

Pages already in the document (same file name) are skipped unless reimport=True: an import
replaces the page's lines, which would throw away corrections made in eScriptorium.

Auth: ESCRIPTORIUM_TOKEN if set, else the admin login from escriptorium/variables.env.
"""

import argparse
import os
import re
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
URL = os.environ.get("ESCRIPTORIUM_URL", "http://localhost:8080")
PROJECT = os.environ.get("ESCRIPTORIUM_PROJECT", "parish-registers")  # project slug
SCRIPT = "Latin"            # main_script of new documents
TRANSCRIPTION = "ppocrv6"   # transcription layer the text goes into


def document_name(page: Path) -> str:
    """L150-1_Scan181_L.jpg -> 'L150/1' (register signature); otherwise the file stem."""
    m = re.match(r"(.+?)_Scan\d+", page.stem)
    return m.group(1).replace("-", "/", 1) if m else page.stem


def _env_file(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    pairs = (l.split("=", 1) for l in path.read_text().splitlines() if "=" in l and not l.lstrip().startswith("#"))
    return {k.strip(): v.strip() for k, v in pairs}


class Escriptorium:
    def __init__(self, url: str = URL):
        self.url = url.rstrip("/")
        self.s = requests.Session()
        token = os.environ.get("ESCRIPTORIUM_TOKEN")
        if not token:
            env = _env_file(HERE / "escriptorium/variables.env")
            r = self.s.post(f"{self.url}/api/token-auth/", timeout=10,
                            data={"username": env.get("DJANGO_SU_NAME"), "password": env.get("DJANGO_SU_PASSWORD")})
            r.raise_for_status()
            token = r.json()["token"]
        self.s.headers["Authorization"] = f"Token {token}"
        self._docs: dict[str, int] = {}

    def _get_all(self, path: str) -> list[dict]:
        out, url = [], f"{self.url}{path}"
        while url:
            r = self.s.get(url, timeout=30)
            r.raise_for_status()
            d = r.json()
            out += d["results"]
            url = d.get("next")
        return out

    def document(self, name: str) -> int:
        """pk of the document with this name in PROJECT; created if missing."""
        if name not in self._docs:
            for d in self._get_all("/api/documents/"):
                if d["project"] == PROJECT:
                    self._docs.setdefault(d["name"], d["pk"])
        if name not in self._docs:
            r = self.s.post(f"{self.url}/api/documents/", timeout=30, json={
                "name": name, "project": PROJECT, "main_script": SCRIPT,
                "read_direction": "ltr", "line_offset": 0})
            if not r.ok:
                raise RuntimeError(f"creating document {name!r}: {r.status_code} {r.text}")
            self._docs[name] = r.json()["pk"]
            print(f"eScriptorium: created document {name!r}")
        return self._docs[name]

    def upload(self, image: Path, xml: Path, document: str | None = None, reimport: bool = False) -> None:
        name = document or document_name(image)
        pk = self.document(name)
        existing = {p["original_filename"] for p in self._get_all(f"/api/documents/{pk}/parts/")}
        if image.name in existing and not reimport:
            print(f"eScriptorium: {image.name} already in {name!r}, skipped (--reimport to replace its lines)")
            return
        if image.name not in existing:
            with image.open("rb") as f:
                r = self.s.post(f"{self.url}/api/documents/{pk}/parts/", files={"image": (image.name, f)}, timeout=300)
            if not r.ok:
                raise RuntimeError(f"uploading {image.name}: {r.status_code} {r.text}")
        with xml.open("rb") as f:
            r = self.s.post(f"{self.url}/api/documents/{pk}/import/", timeout=300,
                            data={"mode": "xml", "name": TRANSCRIPTION, "override": "true"},
                            files={"upload_file": (xml.name, f, "application/xml")})
        if not r.ok:
            raise RuntimeError(f"importing {xml.name}: {r.status_code} {r.text}")
        print(f"eScriptorium: {image.name} -> {name!r} (import queued) {self.url}/document/{pk}/images/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path)
    ap.add_argument("xml", type=Path)
    ap.add_argument("--document", help="document name (default: from the file name, e.g. L150/1)")
    ap.add_argument("--reimport", action="store_true", help="replace the lines of a page that is already there")
    a = ap.parse_args()
    Escriptorium().upload(a.image, a.xml, a.document, a.reimport)
