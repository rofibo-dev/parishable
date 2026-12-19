"""Alternative to detect_lines.py: Laypa finds the text lines, kraken recognises them
with Benjamin Kiessling's PP-OCRv6 (medium) model instead of Loghi HTR.

    uv sync                       # installs kraken (>= 7.1)
    docker compose up -d          # Laypa API
    uv run detect_lines_ppocr.py [scan.jpg ...]   # default: kurrent_left.jpg

Each scan is first cropped to the book and, if it is a double page, split at the gutter
(split_pages.py; the cut pages go to pages/). --pages single|double overrides the check.
Results per page go to results/: <page>_ppocrv6.txt and <page>_overlay_ppocrv6.png.
Each page and its PAGE-XML are then uploaded to the local eScriptorium (escriptorium_import.py),
into the document named after the scan (L150-1_Scan181.jpg -> "L150/1"). Pages already there
are skipped; --reimport replaces their lines, --no-escriptorium skips the upload.

Models under ./models:
    models/baseline/              Laypa baseline model (config.yaml + *.pth)
    models/ppocrv6/medium.safetensors
        PP-OCRv6 medium, multilingual historical HTR for kraken; German training data
        includes Kurrent (mkn-kurrent-gt, german_kurrent_handwritten_text_lines, ...).
        https://zenodo.org/records/21788410

The model outputs Unicode NFD; the text is converted to NFC here.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time
import unicodedata
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

import requests
import torch
from PIL import Image, ImageDraw

from escriptorium_import import Escriptorium
from split_pages import describe, split_image

BASELINE_MODEL = "baseline"       # folder name under ./models
HERE = Path(__file__).resolve().parent
REC_MODEL = HERE / "models/ppocrv6/medium.safetensors"
# GPU if there is one. torch comes from the CUDA 12.6 index (see pyproject.toml): the default
# CUDA 13 wheels no longer run on Maxwell cards such as the GTX 970. Override with KRAKEN_DEVICE.
DEVICE = os.environ.get("KRAKEN_DEVICE") or ("cuda:0" if torch.cuda.is_available() else "cpu")
LAYPA = "http://localhost:5000"
OUTPUT = HERE / "output"           # same folder that compose mounts at /output
MINIONS = "/src/loghi-tooling/minions/target/appassembler/bin"
KRAKEN = Path(sys.executable).with_name("kraken")  # CLI installed alongside this Python
PAGES = HERE / "pages"             # cropped/split pages
RESULTS = HERE / "results"         # text + overlay per page


def compose_run(*args: str) -> None:
    """Run a one-shot command in one of the compose services (tooling)."""
    subprocess.run(["docker", "compose", "run", "--rm", *args], cwd=HERE, check=True)


def run_laypa(image: Path, model: str) -> Path:
    """Send image to Laypa with the given model; return the job's output folder."""
    job = uuid.uuid4().hex
    with image.open("rb") as f:
        r = requests.post(f"{LAYPA}/predict", files={"image": f}, data={"identifier": job, "model": model})
    r.raise_for_status()
    while True:
        info = requests.get(f"{LAYPA}/status/{job}").json()
        if info["status"] == "finished":
            return OUTPUT / job
        if info["status"] == "error":
            raise RuntimeError(info)
        time.sleep(0.5)


def points(el) -> list[tuple[int, int]]:
    return [tuple(int(float(v)) for v in p.split(",")) for p in el.get("points").split()]


def child(el, name):
    return next((c for c in el if c.tag.endswith("}" + name)), None)


def wait_for_laypa() -> None:
    while True:
        try:
            if requests.get(f"{LAYPA}/health", timeout=2).ok:
                return
        except requests.ConnectionError:
            pass
        time.sleep(1)


def process_page(image: Path) -> Path:
    """Laypa lines + kraken text for one page image."""
    # Laypa: baseline mask -> output/<job>/page/<name>.png
    job_dir = run_laypa(image, BASELINE_MODEL)
    page_dir = job_dir / "page"
    d = f"/output/{job_dir.name}"                   # same folder inside the container
    shutil.copy(image, job_dir / image.name)        # the tools expect the image next to page/

    # Mask -> one baseline + polygon per line in PAGE-XML (whole page as one region)
    compose_run(
        "tooling", f"{MINIONS}/MinionExtractBaselines",
        "-input_path_image", d,
        "-input_path_png", f"{d}/page/",
        "-input_path_page", f"{d}/page/",
        "-output_path_page", f"{d}/page/",
        "-recalculate_textline_contours_from_baselines",
        "-as_single_region",
        "-use_2013_namespace",
    )

    # kraken + PP-OCRv6: recognise every baseline in the PAGE-XML, write a new PAGE-XML
    xml_in = page_dir / f"{image.stem}.xml"
    xml_out = page_dir / f"{image.stem}.ppocrv6.xml"
    shutil.copy(image, page_dir / image.name)       # kraken resolves imageFilename relative to the XML
    subprocess.run(
        [
            str(KRAKEN), "--raise-on-error", "--device", DEVICE, "--threads", str(os.cpu_count() or 1),
            # line-level text only: word elements make eScriptorium import "a   b   c"
            "--no-subline-segmentation",
            "--format-type", "page", "--input", xml_in.name, xml_out.name, "--pagexml",
            "ocr", "--model", str(REC_MODEL), "--batch-size", "16",
        ],
        check=True,
        cwd=page_dir,  # keeps imageFilename a bare file name, as eScriptorium's import expects
    )

    # Read lines (polygon + text) from kraken's PAGE-XML
    lines = []  # (polygon, text)
    for line in ET.parse(xml_out).iter():
        if not line.tag.endswith("}TextLine"):
            continue
        coords = child(line, "Coords")
        equiv = child(line, "TextEquiv")
        unicode_el = child(equiv, "Unicode") if equiv is not None else None
        text = (unicode_el.text or "") if unicode_el is not None else ""
        lines.append((points(coords) if coords is not None else [], unicodedata.normalize("NFC", text).strip()))

    RESULTS.mkdir(exist_ok=True)
    text_path = RESULTS / f"{image.stem}_ppocrv6.txt"
    text_path.write_text("\n".join(t for _, t in lines) + "\n", encoding="utf-8")
    print("\n".join(t for _, t in lines))

    # Overlay: translucent polygon per line
    page = Image.open(image).convert("RGBA")
    layer = Image.new("RGBA", page.size)
    draw = ImageDraw.Draw(layer)
    colours = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (240, 50, 230)]
    for i, (pts, _) in enumerate(lines):
        if len(pts) > 2:
            c = colours[i % len(colours)]
            draw.polygon(pts, fill=c + (70,), outline=c + (255,), width=2)
    overlay = RESULTS / f"{image.stem}_overlay_ppocrv6.png"
    Image.alpha_composite(page, layer).convert("RGB").save(overlay)
    print(f"\n{len(lines)} lines -> {text_path}, {overlay}  (PAGE-XML: {xml_out})")
    return xml_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Laypa lines + PP-OCRv6 text for scans (double pages are split).")
    ap.add_argument("images", nargs="*", type=Path, default=[HERE / "kurrent_left.jpg"])
    ap.add_argument("--pages", choices=["auto", "single", "double"], default="auto",
                    help="auto: split landscape scans at the gutter (default)")
    ap.add_argument("--no-escriptorium", action="store_true", help="don't upload to eScriptorium")
    ap.add_argument("--document", help="eScriptorium document name (default: from the scan name, e.g. L150/1)")
    ap.add_argument("--reimport", action="store_true", help="replace the lines of pages already in eScriptorium")
    a = ap.parse_args()

    esc = None
    if not a.no_escriptorium:
        try:
            esc = Escriptorium()
        except requests.RequestException as e:
            print(f"eScriptorium not reachable, no upload ({e})")

    wait_for_laypa()
    for scan in a.images:
        split, pages = split_image(scan, PAGES, a.pages)
        print(f"== {describe(scan, split)} -> {', '.join(p.name for p in pages)}")
        for page in pages:
            print(f"\n== {page.name}")
            xml = process_page(page)
            if esc:
                esc.upload(page, xml, a.document, a.reimport)
