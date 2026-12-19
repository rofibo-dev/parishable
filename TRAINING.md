# Training on our own registers

Two models can be adapted to our material, independently of each other:

| Stage | Model | Tool | Ground truth it needs |
|---|---|---|---|
| Line segmentation | Laypa baseline model (`models/baseline/`) | `train.py` in the Laypa container | correct **baselines** |
| Text recognition | PP-OCRv6 medium (`models/ppocrv6/`) | `ketos train` (kraken, in this venv) | correct **baselines + polygons + text** |

Both learn from the same PAGE-XML files, so one round of correction in the editor
produces ground truth for both.

Fix segmentation first if it is bad: the recognizer can only read what the line
polygons contain, and a recognizer trained on broken lines learns to cope with
breakage that will not be there later.

## 0. Editor: eScriptorium

Use **eScriptorium** (https://gitlab.com/scripta/escriptorium). A local instance is
set up in `escriptorium/`:

```sh
cd escriptorium && docker compose up -d     # first start takes ~1-2 min (migrations)
# http://localhost:8080 — user "admin", password: DJANGO_SU_PASSWORD in escriptorium/variables.env
docker compose ps                           # web and nginx should be "healthy"
docker compose down                         # stop (data stays in the docker volumes)
```

- Shows the image with baselines, polygons and text together: drag baseline points,
  split/merge/delete lines, draw missing ones, and type the transcription next to
  the line image.
- Recomputes line polygons from the baselines automatically, so baselines are
  usually all you correct.
- Imports and exports PAGE-XML (export as a zip with images).
- Use it for editing; train with the commands below. Its built-in kraken (7.2) can
  run and train PP-OCR models too, but only on CPU here: the image's torch does not
  support the GTX 970.

Fallbacks: Transkribus (good editor, but hosted, credit-based and proprietary) and
PRImA PAGE Viewer/Editor (desktop, free, awkward for editing many lines).

## 1. Make ground truth by correcting the model's output

1. Run `uv run detect_lines_ppocr.py scan.jpg [...]`. Double pages are cropped and
   split at the gutter (`pages/<scan>_L.jpg`, `_R.jpg`; check the cuts of a batch with
   `uv run split_pages.py --preview sheet.jpg scans/*.jpg`). Per page it leaves
   `output/<job>/page/<page>.ppocrv6.xml` (baselines, polygons and the model's reading).
2. The script uploads each page and its XML to eScriptorium (project "Parish
   registers", document named after the scan: `L150-1_Scan181.jpg` -> "L150/1",
   created if missing). Pages already there are skipped, so corrections are never
   overwritten; `--reimport` replaces them, `--no-escriptorium` skips the upload.
   Manual way: upload the images, then *Import → Transcription (XML)* with the
   `*.ppocrv6.xml` files (matched by `imageFilename`). Correct baselines first, then
   the text, in the "ppocrv6" transcription.
3. *Export → PAGE*, choose that transcription, tick "include images". Unzip into
   `gt/<register>/`, moving the XMLs into `page/` (image + `page/<image-stem>.xml`
   is the layout Laypa reads; kraken takes the XMLs wherever they are; `METS.xml`
   can be deleted). Keep 1–2 pages per register in `gt/test/` and never train on them.

Rules:

- **Consistent transcription conventions.** Decide once: diplomatic or normalized,
  abbreviations as written ("Ehel.") or expanded, long s, u/v, i/j, punctuation.
  The model learns exactly what is typed.
- **No editorial markers** like `[?]` or `[...]` in the text (as `reference.txt`
  uses): the model would learn to output them. Best guess instead, or delete the line.
- **No uncorrected lines.** Fragments such as Laypa's spurious first line on
  `kurrent_left.jpg` must be deleted or given correct text, never left as the
  model's guess.
- **Baselines**: one per written line, along the bottom of the x-height letters
  (not under descenders), from the first to the last letter. Margin entry numbers
  and place names are their own lines.

Rough amounts: a few hundred lines (10–20 pages like `kurrent_left.jpg`) for a
clear text-recognition gain on one hand; 1000+ lines and several hands/registers
for something robust. Segmentation fine-tuning: 20–50 pages, with variety.

## 2. Fine-tune text recognition (PP-OCRv6)

```sh
uv run ketos -d cuda:0 --workers 4 train \
    -f page \
    -i models/ppocrv6/medium.safetensors \
    --resize union \
    -u NFD -n \
    -B 4 --lrate 1e-4 --warmup 200 \
    -q early --lag 10 --min-epochs 5 \
    -o models/ppocrv6-parish \
    gt/*/page/*.xml        # not gt/test
```

- `-i … --resize union`: start from Kiessling's weights and add characters
  our transcriptions use that the model does not know yet.
- `-u NFD`: same Unicode normalization the base model was trained with.
- `--lrate 1e-4`: lower than for training from scratch, so the model adapts
  without forgetting. Architecture (medium, 128 px lines) comes from the weights.
- GTX 970 (4 GB): if it runs out of memory, use `-B 2 --accumulate-grad-batches 2`.
  Keep the default 32-bit precision (no fast fp16 on Maxwell).
- 10 % of lines are held out for validation; training stops when they stop
  improving. Best checkpoint ends up in `models/ppocrv6-parish/`.

Compare against the base model on the held-out pages:

```sh
uv run ketos -d cuda:0 test -f page -u NFD -n -m models/ppocrv6/medium.safetensors          gt/test/page/*.xml
uv run ketos -d cuda:0 test -f page -u NFD -n -m models/ppocrv6-parish/<best>.safetensors   gt/test/page/*.xml
```

Then point `REC_MODEL` in `detect_lines_ppocr.py` at the new file.

## 3. Fine-tune line segmentation (Laypa)

Laypa reads training data as folders of images with PAGE-XML in a `page/`
subfolder — the same layout as `gt/<register>/`. Only the baselines are used;
`detect_lines*.py` recomputes polygons from them
(`-recalculate_textline_contours_from_baselines`).

```sh
docker compose run --rm \
    -v "$PWD/gt:/gt:ro" \
    --entrypoint bash laypa -c '
cd /src/laypa && python train.py \
    -c /models/baseline/config.yaml \
    -t /gt/register_a /gt/register_b \
    -v /gt/test \
    --opts MODEL.WEIGHTS /models/baseline/model_best_mIoU.pth \
           SOLVER.BASE_LR 0.0002 SOLVER.MAX_ITER 5000 SOLVER.IMS_PER_BATCH 2 \
           OUTPUT_DIR /output/laypa-train'
```

- Fine-tunes the current baseline model (`MODEL.WEIGHTS`) with a 10× lower
  learning rate and far fewer iterations than its config (which is set up for
  training from scratch: 250k iterations, batch 12).
- `IMS_PER_BATCH 2` is a guess for 4 GB; lower to 1 if it runs out of memory.
- The run writes `config.yaml` and `model_best_mIoU.pth` into
  `output/laypa-train/...`. Copy both into a new folder, e.g. `models/baseline-parish/`,
  and set `BASELINE_MODEL = "baseline-parish"` in the scripts.
- Stop the API container first (`docker compose stop laypa`) so the two do not
  share the GPU.

Judge it by eye on the test pages with `lines_overlay_ppocrv6.png`: missing,
merged or split lines and baselines that cut through letters.

Alternative: kraken's own segmenter (`kraken segment -bl`, trained with
`ketos segtrain -i <base model>`). It would make the pipeline kraken-only (no Laypa,
no Loghi Java tools), but means starting over with a segmentation model that has
not been tried on these pages yet.

## 4. Repeat

Run the improved models on new pages, correct (faster each round), add them to
`gt/`, and retrain from the **base** models on all ground truth so far.

## Environment notes

- torch comes from the CUDA 12.6 index (`pyproject.toml`): the default CUDA 13
  wheels do not run on the GTX 970 (sm_52).
- kraken without `--raise-on-error` hides errors and writes empty lines.
