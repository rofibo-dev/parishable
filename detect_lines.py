"""Find the text lines on one page image with Laypa, recognise them with Loghi HTR,
and write the text (plus an overlay of the line polygons).
 
    pip install requests pillow
    docker compose up -d          # Laypa API
    python detect_lines.py
 
Models under ./models (download from Loghi's SURFdrive share):
    models/baseline/   Laypa baseline model  (config.yaml + *.pth)
    models/htr/        Loghi HTR model, e.g. generic_new_17_2023_05_25_4channel
                       (model.keras, config.json, charlist.txt, ...)
"""
 
import shutil
import subprocess
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path
 
import requests
from PIL import Image, ImageDraw
 
IMAGE = Path("kurrent_left.jpg")  # one page (split spreads first)
BASELINE_MODEL = "baseline"       # folder name under ./models
HTR_MODEL = "/models/htr"         # path inside the htr container
LAYPA = "http://localhost:5000"
OUTPUT = Path("output")           # same folder that compose mounts at /output
HERE = Path(__file__).resolve().parent
MINIONS = "/src/loghi-tooling/minions/target/appassembler/bin"
 
 
def compose_run(*args: str) -> None:
    """Run a one-shot command in one of the compose services (tooling / htr)."""
    subprocess.run(["docker", "compose", "run", "--rm", *args], cwd=HERE, check=True)
 
 
def run_laypa(model: str) -> Path:
    """Send IMAGE to Laypa with the given model; return the job's output folder."""
    job = uuid.uuid4().hex
    with IMAGE.open("rb") as f:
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
 
 
# 1. Wait until the Laypa API is up
while True:
    try:
        if requests.get(f"{LAYPA}/health", timeout=2).ok:
            break
    except requests.ConnectionError:
        pass
    time.sleep(1)
 
# 2. Laypa: baseline mask -> output/<job>/page/<name>.png
job_dir = run_laypa(BASELINE_MODEL)
page_dir = job_dir / "page"
d = f"/output/{job_dir.name}"                   # same folder inside the containers
shutil.copy(IMAGE, job_dir / IMAGE.name)        # the tools expect the image next to page/
 
# 3. Mask -> one baseline + polygon per line in PAGE-XML (whole page as one region)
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
 
# 4. Cut each line polygon out of the page as its own image (4 channels: RGB + polygon mask)
compose_run(
    "tooling", f"{MINIONS}/MinionCutFromImageBasedOnPageXMLNew",
    "-input_path", d,
    "-outputbase", f"{d}/lines/",
    "-tmpdir", f"{d}/tmp",
    "-output_type", "png",
    "-channels", "4",
    "-threads", "4",
    "-use_2013_namespace",
)
line_images = sorted((job_dir / "lines").rglob("*.png"))
(job_dir / "lines.txt").write_text("".join(f"{d}/{p.relative_to(job_dir)}\n" for p in line_images))
 
# 5. Recognise the text of every line image with Loghi HTR
compose_run(
    "htr", "bash", "-c",
    f"CUDA_VISIBLE_DEVICES=-1 "
    f"LD_PRELOAD=/usr/lib/$(arch)-linux-gnu/libtcmalloc_minimal.so.4 python3 /src/loghi-htr/src/main.py "
    f"--model {HTR_MODEL} --batch_size 64 --gpu -1 --beam_width 1 "
    f"--inference_list {d}/lines.txt --results_file {d}/results.txt --output {d}/htr/",
)
 
# 6. Write the recognised text back into the PAGE-XML
compose_run(
    "tooling", f"{MINIONS}/MinionLoghiHTRMergePageXML",
    "-input_path", f"{d}/page",
    "-results_file", f"{d}/results.txt",
    "-config_file", f"{HTR_MODEL}/config.json",
    "-htr_code_config_file", f"{d}/htr/config.json",
    "-use_2013_namespace",
)

 
# 7. Read lines (polygon + text) from the PAGE-XML
xml_path = page_dir / f"{IMAGE.stem}.xml"
lines = []  # (polygon, text)
for line in ET.parse(xml_path).iter():
    if not line.tag.endswith("}TextLine"):
        continue
    coords = child(line, "Coords")
    equiv = child(line, "TextEquiv")
    unicode_el = child(equiv, "Unicode") if equiv is not None else None
    text = (unicode_el.text or "") if unicode_el is not None else ""
    lines.append((points(coords) if coords is not None else [], text))
 
text_path = Path(f"{IMAGE.stem}.txt")
text_path.write_text("\n".join(t for _, t in lines) + "\n", encoding="utf-8")
print("\n".join(t for _, t in lines))
 
# 8. Overlay: translucent polygon per line
page = Image.open(IMAGE).convert("RGBA")
layer = Image.new("RGBA", page.size)
draw = ImageDraw.Draw(layer)
colours = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (240, 50, 230)]
for i, (pts, _) in enumerate(lines):
    if len(pts) > 2:
        c = colours[i % len(colours)]
        draw.polygon(pts, fill=c + (70,), outline=c + (255,), width=2)
Image.alpha_composite(page, layer).convert("RGB").save("lines_overlay.png")
print(f"\n{len(lines)} lines -> {text_path}, lines_overlay.png  (PAGE-XML: {xml_path})")
 
