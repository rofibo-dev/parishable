"""Crop a scan to the book and split double pages at the gutter.

    uv run split_pages.py scan.jpg [...]        # writes pages/<stem>_L.jpg, _R.jpg (or _P.jpg)
    uv run split_pages.py --preview sheet.jpg scans/*.jpg   # contact sheet to check the cuts

Works on a downscaled grey copy; the crops are applied to the original image.
  crop    paper is bright, the scanner background is dark: keep the span of rows/columns
          that are mostly bright (the gutter shadow may be dark, so gaps are bridged).
  double  the cropped book is landscape (width > DOUBLE_ASPECT * height).
  gutter  darkest column band (smoothed, so thin ruling lines don't win) in the middle
          GUTTER_WINDOW of the book, pulled slightly towards the centre.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

WORK = 1000               # longest side of the analysis copy
DOUBLE_ASPECT = 1.05      # wider than this after cropping -> two pages
GUTTER_WINDOW = (0.38, 0.62)
MARGIN = 0.01             # extra border kept around each crop (fraction of its size)


@dataclass
class Split:
    book: tuple[int, int, int, int]         # crop box of the whole book, original pixels
    pages: list[tuple[int, int, int, int]]  # one or two crop boxes, original pixels
    double: bool
    gutter_depth: float                     # how much darker the gutter is than its surroundings (0-255)
    note: str = ""


def _span(frac: np.ndarray, thr: float, min_run: float) -> tuple[int, int]:
    """First..last index of the runs where frac > thr that are at least min_run long."""
    on = frac > thr
    runs, start = [], None
    for i, v in enumerate(np.append(on, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append((start, i))
            start = None
    big = [r for r in runs if r[1] - r[0] >= min_run * len(frac)]
    if not big:
        return 0, len(frac)
    return big[0][0], big[-1][1]


def _crop_box(g: np.ndarray) -> tuple[int, int, int, int]:
    """Bounding box (x0, y0, x1, y1) of the paper in grey array g."""
    h, w = g.shape
    centre = g[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    thr = 0.55 * float(np.median(centre))  # well below paper, well above a black background
    bright = g > thr
    x0, x1 = _span(bright[h // 5: 4 * h // 5].mean(axis=0), 0.6, 0.08)
    y0, y1 = _span(bright[:, x0:x1].mean(axis=1), 0.6, 0.08)
    mx, my = int(MARGIN * (x1 - x0)), int(MARGIN * (y1 - y0))
    return max(0, x0 - mx), max(0, y0 - my), min(w, x1 + mx), min(h, y1 + my)


def _smooth(a: np.ndarray, k: int) -> np.ndarray:
    k = max(1, k)
    return np.convolve(np.pad(a, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="same")[k:-k]


def find_split(img: Image.Image, mode: str = "auto") -> Split:
    """mode: auto | single | double."""
    scale = WORK / max(img.size)
    small = ImageOps.grayscale(img).resize((round(img.width * scale), round(img.height * scale)))
    g = np.asarray(small, dtype=np.float32)

    bx0, by0, bx1, by1 = _crop_box(g)
    book = g[by0:by1, bx0:bx1]
    bh, bw = book.shape
    double = mode == "double" or (mode == "auto" and bw > DOUBLE_ASPECT * bh)

    boxes, depth, note = [], 0.0, ""
    if double:
        prof = _smooth(book[bh // 10: 9 * bh // 10].mean(axis=0), round(0.006 * bw))
        lo, hi = (round(f * bw) for f in GUTTER_WINDOW)
        dist = np.abs(np.arange(lo, hi) - bw / 2) / bw      # 0 at the centre
        cost = prof[lo:hi] + 60 * dist                       # prefer the middle a little
        gx = lo + int(np.argmin(cost))
        depth = float(np.median(prof[lo:hi]) - prof[gx])
        if depth < 8:
            note = "weak gutter, check the cut"
        # cut the book box at the gutter (re-cropping each half trimmed dense header rows)
        boxes = [(bx0, by0, bx0 + gx, by1), (bx0 + gx, by0, bx1, by1)]
    else:
        boxes.append((bx0, by0, bx1, by1))
        if mode == "auto" and bw > 0.9 * bh:
            note = "almost square, treated as one page"

    up = lambda b: tuple(min(round(v / scale), lim) for v, lim in zip(b, (img.width, img.height) * 2))
    return Split(up((bx0, by0, bx1, by1)), [up(b) for b in boxes], double, depth, note)


def split_image(path: Path, out_dir: Path, mode: str = "auto") -> tuple[Split, list[Path]]:
    """Crop/split one scan; write the pages to out_dir and return their paths."""
    img = Image.open(path)
    img.load()
    s = find_split(img, mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffixes = ["L", "R"] if s.double else ["P"]
    paths = []
    for suf, box in zip(suffixes, s.pages):
        p = out_dir / f"{path.stem}_{suf}.jpg"
        img.crop(box).save(p, quality=95)
        paths.append(p)
    return s, paths


def describe(path: Path, s: Split) -> str:
    kind = f"double, gutter depth {s.gutter_depth:.0f}" if s.double else "single"
    return f"{path.name}: {kind}" + (f"  [{s.note}]" if s.note else "")


def preview(paths: list[Path], out: Path, mode: str = "auto", cell: int = 480) -> None:
    """Contact sheet: book box in blue, page boxes in red."""
    cols = 5
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * cell * 3 // 4), "white")
    for i, p in enumerate(paths):
        img = Image.open(p)
        s = find_split(img, mode)
        t = img.convert("RGB")
        k = (cell - 8) / max(t.size)
        t = t.resize((round(t.width * k), round(t.height * k)))
        d = ImageDraw.Draw(t)
        d.rectangle([v * k for v in s.book], outline=(0, 120, 255), width=2)
        for b in s.pages:
            d.rectangle([v * k for v in b], outline=(255, 0, 0), width=3)
        d.rectangle([0, 0, t.width, 14], fill="white")
        d.text((3, 1), describe(p, s), fill=(200, 0, 0) if s.note else (0, 0, 0))
        sheet.paste(t, ((i % cols) * cell + 4, (i // cols) * cell * 3 // 4 + 4))
    sheet.save(out, quality=90)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--mode", choices=["auto", "single", "double"], default="auto")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "pages")
    ap.add_argument("--preview", type=Path, help="write a contact sheet of the cuts instead of the pages")
    a = ap.parse_args()
    if a.preview:
        preview(a.images, a.preview, a.mode)
        print(a.preview)
    else:
        for path in a.images:
            s, outs = split_image(path, a.out, a.mode)
            print(describe(path, s), "->", ", ".join(str(o) for o in outs))
