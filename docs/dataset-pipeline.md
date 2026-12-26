# Captioned ASCII dataset pipeline

The main ASCII-GPT model is not trained here. This pipeline produces the training data it will consume: ASCII artwork, a natural-language caption for every piece, and enough provenance to reproduce or delete any row later.

The guiding rule is **quality over quantity**. A converter that is good at one kind of picture is not automatically good at another, so each category gets its own converter, its own settings and its own quality gate.

## 1. Pipeline at a glance

```
source images / existing ASCII artwork
        │
        ├── manifest.jsonl            licence, attribution, category, caption state
        │
        ├── captions                  curated sidecar → local VLM → heuristic fallback
        │
        ├── converter per category    asciinet_face_finetuned │ asciinet_general
        │                             grainrad │ lineart_human
        │
        ├── staging/candidates.jsonl  one record per generated artwork + metrics
        │
        ├── validation                accepted.jsonl │ rejected.jsonl │ review.jsonl
        │
        └── export                    dataset.jsonl + train/val/test + README + licences
```

Each stage writes its own file and can be re-run on its own. Generation and validation are resumable through `data/state/generation_state.jsonl`.

## 2. Categories and converters

| Category | `id` prefix | Converter | Why |
|---|---|---|---|
| Faces and portraits | `portrait` | `asciinet_face_finetuned` | Shaded glyphs, but the release drops facial detail; a portrait fine-tune recovers it |
| General objects | `object` | `asciinet_general` | The released AsciiNet checkpoint, unchanged, for non-face subjects |
| Detailed shading | `shading` | `grainrad` | Dense tone rendering; character mapping fitted to real Grainrad exports |
| Line art | `lineart` | `lineart_human` | Human drawings are already the target; convert nothing |

Converters are configured independently in `configs/pipeline.yaml` under `converters:`. A category picks one by name and adds its own crop, caption provider and column count.

```yaml
categories:
  face:
    converter: asciinet_face_finetuned
    crop: face_aware
    target_aspect: 0.8
    cols: 128
  general_object:
    converter: asciinet_general
    crop: center
    target_aspect: 1.0
    cols: 128
```

AsciiNet output is right-trimmed upstream, so a portrait on a white background reports a
width well below the requested grid. The converter pads every row back to `cols` and drops
trailing empty rows, which gives each category a fixed grid (`128x64` for square crops,
`128x80` for 0.8 portraits). Line art is the exception: it is stored exactly as drawn.

| Converter | Type | Main options |
|---|---|---|
| `asciinet_general` | `asciinet` | `checkpoint`, `repo`, `charset`, `invert`, `local_contrast`, `edge_sensitivity`, `fill` |
| `asciinet_face_finetuned` | `asciinet` | Same, plus `checkpoint` pointing at the fine-tuned file |
| `grainrad` | `grainrad` | `charset` (STANDARD, BLOCKS, BLOCKS_SHADE, DETAIL, MINIMAL, BAYER4/8, BAYER), `cell_aspect`, `compensate_cell_aspect`, `invert`, `dither`, `contrast`, `local_contrast` |
| `lineart_human` | `lineart` | `strict_charset`, `allowed_extra_chars` |

**Grainrad is a renderer, not a model.** The converter re-implements its published character mapping (fitted to 92.8% cell agreement on printable ASCII and 96.6% with Unicode blocks). If the real Grainrad binary or its exports become available, point `--samples` at them and run `python -m asciigpt verify-grainrad`; the comparison is kept as an experiment, not assumed.

**AsciiNet checkpoints are never overwritten.** `data/checkpoints/asciinet_general.pt` is the release; the fine-tune writes `data/checkpoints/asciinet_face_finetuned.pt`.

## 3. Captions

Every artwork needs a caption that describes *what is actually in the source image*: main subject, objects and arrangement, perspective and composition, lighting and shading, background, and notable details. The pipeline never asks a model to invent a subject it cannot see.

Providers, tried in order:

1. **`human_curated`** — `captions.jsonl` next to the images (`{"id": ..., "caption": ...}`) or `<image>.caption.txt`. This is the only provider whose captions are treated as ground truth.
2. **`vlm`** — local BLIP (`Salesforce/blip-image-captioning-base`) on CPU. Short, generic, and blind to fine detail; every caption is flagged `needs_review` and kept in the review queue.
3. **`heuristic`** — composition-only description (portrait/landscape framing, lighting direction, contrast, background activity). Never names the subject, and is flagged for review. It exists so a run does not silently produce caption-less rows.

Rules enforced by validation: 6–90 words, a person/portrait word for face captions, at
least three content words for object and shading captions (generic phrasing such as "a
photograph of an object in a scene" is rejected), no unresolved placeholders, no
repetition loops.

Caption sidecars are keyed by source id, and source ids are truncated to 48 characters.
A caption file whose ids do not match the manifest is silently ignored and the row falls
through to the VLM, so `python -m asciigpt caption --no-vlm` is the way to confirm that
curated captions were picked up.

Curating captions by hand is the slowest part of the pipeline and the part that most affects quality. `python -m asciigpt caption --category face` prints the resolved caption for each source so a batch can be checked quickly.

## 4. Example schema

One JSON object per line in `data/dataset/dataset.jsonl`:

```json
{
  "id": "portrait_000001",
  "category": "face",
  "caption": "A detailed front-facing portrait of an elderly man wearing glasses, with a beard and short hair.",
  "ascii_output": " ... ",
  "source": "asciinet_face_finetuned",
  "rendering_mode": "classic_ascii",
  "width": 120,
  "height": 45,
  "quality_score": 0.71,
  "source_image": "data/sources/portraits/images/elderly_man.jpg",
  "converter": "asciinet_face_finetuned",
  "converter_config_hash": "3f1c...",
  "caption_provider": "human_curated",
  "license": "public_domain",
  "license_url": "https://creativecommons.org/publicdomain/mark/1.0/",
  "attribution": "Wikimedia Commons",
  "charset": " .:-=+*#%@",
  "cell_aspect": 2.0,
  "metrics": {"composite_score": 0.71, "tone_spearman": 0.62, "ssim": 0.41},
  "created_at": "2026-12-25T22:10:00Z",
  "provenance": {"checkpoint": "data/checkpoints/asciinet_face_finetuned.pt", "rendering": {"invert": "auto"}}
}
```

`source` is the generation method (`asciinet_face_finetuned`, `asciinet_general`, `grainrad`, `lineart_human`); `converter_config_hash` ties the row to the exact settings that produced it.

Rendering modes: `classic_ascii` (printable ASCII, dark glyphs on light or the inverse), `unicode_blocks`, `unicode_art`, and `line_art` (imported artwork, kept verbatim). `width` and `height` are the grid size of `ascii_output`; a validator recomputes them rather than trusting the record.

## 5. Quality control

`python -m asciigpt validate` scores every candidate and splits it three ways. Nothing is deleted.

| Check | Code | Blocking |
|---|---|---|
| Empty or whitespace-only output | `empty_output` | yes |
| Characters with no density mapping | `invalid_characters` | yes |
| Non-ASCII characters in a classic example | `invalid_characters` | yes |
| Recorded width/height disagree with the text | `dimension_mismatch` | yes |
| Width differs from the requested grid | `dimension_mismatch` | yes |
| Fewer than 4 rows | `too_short` | yes |
| Ink below 2% of cells (blank artwork) | `too_little_ink` | yes |
| Ink above 95% (dark-on-light only) | `too_much_ink` | yes |
| More than half the rows blank | `mostly_blank` | yes |
| Missing caption | `caption_missing` | yes |
| Caption outside 6–90 words | `caption_too_short` / `caption_too_long` | yes |
| Face caption without a person word | `caption_subject_mismatch` | yes |
| Unknown or disallowed licence | `licence_missing` / `licence_not_allowed` | yes |
| Face category with no detectable source face | `no_source_face` | yes |
| Exact duplicate artwork | `duplicate` | yes |
| Near duplicate (ink-layout hash, ≤6 bits, same aspect ±15%) | `near_duplicate` | yes |
| Tone correlation below the category threshold | `tone_mismatch` | yes |
| Most rows identical | `degenerate_repetition` | no (warning) |
| Composite score below the category threshold | `low_quality` | yes |

Near-duplicate detection hashes the quantised ink layout (8×8 cells, four density levels,
128 bits) and only compares artworks whose cell aspect ratios are within 15%. The earlier
character n-gram simhash collapsed distinct space-heavy line drawings to the same value, so
three unrelated human artworks were flagged as duplicates of each other.

Metrics per candidate: tone Spearman correlation between source luminance and glyph ink, SSIM, edge F1, contrast ratio, ink ratio, face IoU between the source face and the brightest ASCII region, plus the composite score. Weights live in `quality.composite_weights`.

**The thresholds are calibrated, not learned, and they are per category.** A single
global cut-off is wrong because the composite score is not comparable across renderers:
AsciiNet draws structure with sparse glyphs and lands around 0.3 on portraits, Grainrad
shades and lands around 0.8. One threshold either passes broken shading or rejects every
stylistic face. `quality.category_thresholds` therefore holds the calibrated values and
`Validator.threshold()` reads them, falling back to the global value for categories that
do not override:

| category | min composite | min tone correlation | calibration |
|---|---:|---:|---|
| `face` | 0.18 | -0.10 | 21 released-model portraits, mean 0.33, min 0.20 |
| `general_object` | 0.18 | -0.10 | AsciiNet objects, mean 0.35 |
| `detailed_shading` | 0.55 | 0.60 | Grainrad shading, mean 0.84, tone 0.96 |

The gate sits below the observed mean on purpose: its job is to catch empty, corrupted or
mismatched output, not to enforce a house style. `quality_score` is still stored on every
row, so a stricter cut can be applied when building a training mix. Treat it as a ranking
signal for review, not as a truth label — it correlates only loosely with legibility
(Lincoln scores 0.71 and reads well, a Tubman portrait at 0.21 reads acceptably, a
Goyathlay portrait at 0.20 is noise).

Manual inspection is a first-class step:

```sh
python -m asciigpt review                 # builds data/reports/review.html
python -m asciigpt review --merge decisions.json   # merge human verdicts
```

The page shows the source image, the caption, the ASCII artwork, the metrics and the findings side by side, so automated scores can be overruled. Decisions are written to
`data/state/review_decisions.json` and re-applied by every later `validate` run, because
`validate` rebuilds both output files from the candidate list — a verdict that only lived
in the review page would be lost on the next pass. A manual `reject` becomes a row in
`rejected.jsonl` with a `manual_review:` reason; a manual `accept` promotes a row and drops
its blocking findings.

## 6. Generation workflow

```sh
# 1-2. import sources, assign categories (manifest holds category + licence)
python scripts/fetch_sources.py configs/sources/portraits.json
python scripts/import_lineart.py data/human_lineart
python scripts/import_sve.py --limit 20 --caption-vlm      # optional, non-commercial

# 3. captions
python -m asciigpt caption --category face

# 4-7. convert, validate, score (resumable; --force to redo, --limit to batch)
python -m asciigpt generate --category face
python -m asciigpt validate

# 8-9. accept and export
python -m asciigpt export --min-score 0.55
```

`generate` skips any `(source, converter, config hash, columns)` combination already marked done in `data/state/generation_state.jsonl`, so an interrupted run resumes where it stopped. `status` prints the state and row counts.

The export layout:

```
data/dataset/
  dataset.jsonl     accepted rows, all splits
  train.jsonl val.jsonl test.jsonl
  rejected.jsonl    kept for inspection, never trained on
  review.jsonl      accepted but flagged for human review
  licenses.jsonl    one line per licence actually used
  README.md         dataset card: counts, licences, converters, limitations
```

Splits are assigned per source image, so two renderings of the same image never straddle train and test. Hash bucketing can leave `val` or `test` empty on a small dataset, which would silently remove the only evaluation data, so `split_records` moves the nearest train group into an empty requested split and the split stays deterministic for a given seed.

## 7. Portrait fine-tune

Faces are rendered by the released AsciiNet in a portrait profile (`asciinet_face`,
face-aware crops, 128 columns). A fine-tuned checkpoint exists but is **not adopted**: on
held-out portraits it raised tone and face-detector mass while losing edge structure, and
never cleared the pre-registered acceptance rule. `asciinet_face_finetuned` stays
registered so the comparison can be re-run without retraining; switching the category to it
is one config line. Details, numbers and the decision are in
[portrait-finetune.md](portrait-finetune.md).

The fine-tuning pipeline itself: start from the released checkpoint, distil from a
face-aware teacher (the released model's own output, background faded so the network learns
to keep the subject and drop clutter), keep the original weights untouched, and benchmark
the new checkpoint against the release on held-out portraits at identical dimensions.

```sh
python -m asciigpt finetune --cols 128 --steps 200 --freeze context
python -m asciigpt benchmark --cols 128
```

`benchmark` renders held-out portraits with both checkpoints at identical dimensions and writes `data/reports/portrait_benchmark.{md,html}` with the source image, both artworks, the caption and the metric comparison. Bulk face generation should wait for a real win. Results and the decision rule are in [portrait-finetune.md](portrait-finetune.md).

## 8. Assumptions and limitations

- **Character fidelity is the bottleneck, not resolution.** At 128 columns a portrait is roughly 128×80 glyphs; recognisability is bounded by how much detail a glyph grid can carry.
- **The internal Grainrad reproduction is fitted, not exact.** It agrees with saved exports on 92.8% of cells (96.6% with blocks). It is used for shading only and should be replaced by real Grainrad output when available.
- **BLIP captions are weak.** They describe the dominant subject in a short phrase, not composition or lighting. Rows captioned by BLIP are flagged for review and are not treated as curated data.
- **Composite scores are heuristic.** Face IoU uses the brightest ASCII region as a proxy for the face, which fails on dark portraits and on subjects with bright clothing. Use them to sort the review queue.
- **Licences are recorded, not enforced.** `research_only` rows must not be redistributed: SVE is CC BY-NC 4.0, and Pickapic ASCII declares no licence on its Hugging Face card. `export` keeps the licence on every row and lists them in the dataset card.
- **The fine-tuning set is small and the held-out set smaller.** The portrait pool now has 110 sources with curated captions; the recorded split in `data/state/held_out.json` (seed 1337) holds out 50 portraits and leaves 60 for training. The v9/v10/v11 runs used the earlier 61-portrait pool (49 train / 12 held out) and are kept for history; no new loss tricks are being tried because v9/v10 showed the teacher ceiling.
- **The teacher is the released model.** The portrait fine-tune learns to imitate a background-faded AsciiNet render, so it cannot exceed what that teacher can express; it only learns to spend glyphs on the face instead of the background.
- **Released AsciiNet is weak at tone.** On the four object sources its tone correlation with the photo ranged from -0.16 to 0.40 and two of four failed the quality gate. That is why shading goes to Grainrad and objects are the smallest category.
- **Validation must not share a cache with training.** An earlier fine-tune run reused one teacher cache for both splits, so the reported validation accuracy was measured on training images. Caches are now per split and the run refuses to start if the two id sets overlap.
- **CPU only.** Everything runs on CPU; the fine-tune takes about 12 minutes for 200 steps at 128 columns.

## 9. Generating more training data

Work in this order. Each step is resumable, so a batch can be stopped and picked up later.

```sh
# 1. Grow the source pool for one category (licence is checked during fetch)
python scripts/fetch_sources.py configs/sources/portraits.json
python scripts/fetch_sources.py configs/sources/objects.json
python scripts/import_lineart.py data/human_lineart

# 2. Caption anything new (BLIP is local; hand-curated captions are better)
python -m asciigpt caption --category general_object

# 3. Render, a batch at a time, then validate
python -m asciigpt generate --category general_object --limit 50
python -m asciigpt validate

# 4. Look at the review page before trusting the numbers
python -m asciigpt review
python -m asciigpt review --merge decisions.json

# 5. Export when the batch looks right
python -m asciigpt export
```

Practical notes:

- **One category at a time.** Categories have different converters, crops and thresholds;
  mixing them makes a bad batch harder to spot.
- **Batch size ~50, not 500.** Every batch gets inspected. A batch that needs more than a
  handful of manual rejects means the converter, crop or threshold is wrong — fix that
  before generating more.
- **Faces stay gated.** The portrait fine-tune has not cleared its acceptance rule, so do
  not bulk-generate faces with the fine-tuned checkpoint. Faces from the released model are
  fine at small scale; the category is a config line away from switching.
- **Watch the rejection reasons, not just the count.** A jump in `tone_mismatch` usually
  means a crop change; a jump in `duplicate` means the source pool is too narrow.
- **Keep the held-out portraits out.** The recorded `data/state/held_out.json` split (50 of 110 portraits) is used first by both `finetune` and `benchmark`, and `finetune` refuses if its validation ids overlap training. Dataset rows should not come from them; the fine-tune report's `val_items` is only a fallback for older runs.

## 10. Extending the pipeline

- **New category**: add a category block in `configs/pipeline.yaml`, an `id_prefixes` entry, and register sources with that category in the manifest. If it needs a new converter, implement it in `asciigpt/converters/` and register the type in `registry.py`.
- **Real Grainrad**: save a few of its exports next to their source images and run `python -m asciigpt verify-grainrad --samples <dir>`; if agreement is high, switch the `grainrad` converter's `backend` to the external command.
- **Different checkpoint**: point a converter's `checkpoint` at a new file. Checkpoints are read-only inputs; nothing in the pipeline writes to `data/checkpoints/` except `finetune --out` and `train_asciigpt.py --out`.

## 11. Human ASCII art imports (research only)

### Pickapic ASCII

- Dataset: `wendlerc/pickapic-ascii-art-small`, pinned revision `91f84f172bf3b8ed05fd70fe95c910a6fcd2d9bc`, 10,000 rows
  (parquet SHA-256 `ed3dd5c6e53175d8190be44c976bbf8b0ccdead86ecee8427556fc43ed05ffea`), 29 MB.
- Licence: **not stated on the Hugging Face card** (card metadata has no licence field; the underlying
  Pick-a-Pic dataset also states none, and PickScore code being MIT does not set a data licence).
  Imported as `research_only` / non-redistributable, with licence note in every row's provenance.
  The referenced adapter `wendlerc/asciiart-mistral-7b-v2-qlora-64-16-padtok` (revision
  `e3272797fc142c8e4763ff5874be10c5ab061f67`) also has card licence `More Information Needed`; its base
  `unsloth/mistral-7b-v0.2-bnb-4bit` (revision `27d5a4f8d90ae28609b31b72770ce15caf537084`) is Apache-2.0.
- Importer: `scripts/import_pickapic.py` downloads/verifies the pinned parquet, writes ASCII text under
  `data/sources/pickapic/ascii/` (gitignored, with `data/raw/`), and upserts manifest rows with
  provenance: dataset id/revision/SHA, original row index, image UID and source image URL (images are
  not downloaded), caption source, and `license: research_only`.
- Quality/safety checks: caption 6-90 words (matches validator), no placeholder phrases, keyword
  filter for explicit/unsupported captions; printable ASCII only; 4-120 rows; max 200 columns; at
  least 2% ink; exact duplicate ASCII rejected (first kept).
- Counts (local run): 10,000 rows scanned, **6,858 imported and 6,858 accepted by validation**.
  Import rejections: 2,479 captions shorter than 6 words, 61 longer than 90, 32 unsafe captions,
  590 duplicate artworks, 5 placeholder captions (3,142 rows rejected in total).

### SVE originals

- Dataset: `p-hoep/ascii-art-sve-10k`, pinned revision `6a4f4b75df9cf6457de8c8314a328ba040e8999c`,
  CC BY-NC 4.0, `research_only`.
- Importer: `scripts/import_sve.py --all --min-quality 0 --canvas 64x32` imports all **12,122** original
  printable-ASCII drawings that fit 64×32. SVE has no captions in the usual sense, so its
  `description` column is used as the source caption (`caption_source: sve_description`); the 67
  hand-curated captions in `data/sources/lineart/captions.jsonl` still win where present.
  The older 80×40 import left 15 rows in the manifest that do not fit 64×32; with those, validation
  saw 12,137 SVE rows.
- Counts (local run): **10,969 SVE rows accepted**. Rejections: 825 near-duplicates, 339 too short
  (fewer than 4 rows after trailing whitespace cleanup), 4 placeholder captions, 1 too little ink.
  Artwork files stay in `data/sve_lineart/` (gitignored); imported manifest rows are local and not
  committed because the licence is non-redistributable.

## 12. ASCII-GPT baseline training

A small CPU baseline proves the image+caption -> ASCII loop before committing to the proposed
500M model. Code: `asciigpt/asciigpt_model.py`, `asciigpt/train_gpt.py`,
`scripts/train_asciigpt.py`. It uses a CNN image encoder, mean-pooled caption encoder and a
2-layer causal transformer over a fixed 48x24 printable-ASCII grid, with plain cross-entropy
(no loss weighting) and KV-cache generation.

```sh
python scripts/train_asciigpt.py --dataset data/dataset/accepted.jsonl \
  --out data/checkpoints/asciigpt_tiny_001.pt \
  --report-dir data/reports/asciigpt/001-tiny-baseline \
  --preset tiny --epochs 10 --batch-size 8 --lr 0.003 --weight-decay 0.01 --seed 1337

python scripts/train_asciigpt.py --smoke   # tiny synthetic smoke run
```

It reads accepted rows that have a local source image (143 rows: 34 face, 35 general_object,
74 detailed_shading); the research-only line_art rows imported from SVE/Pickapic have no local
source image and are excluded from this image-conditioned baseline. Checkpoints and reports
stay under gitignored `data/` paths and a new checkpoint never overwrites an existing file.
Run 001: 431,439 parameters, 10 epochs, train loss 2.2947 -> 1.1973, val loss 1.1857 -> 1.0371;
samples under `data/reports/asciigpt/001-tiny-baseline/`. Full details and the visible sample
outputs are in [experiments/asciigpt-baseline.md](../experiments/asciigpt-baseline.md).
Greedy decoding collapsed on this tiny baseline; top-k samples and greedy files are both
recorded, and the model is not usable for generation yet.

## 13. Multiple captions per source image

Captions often describe only one aspect of an image (subject vs lighting vs style). The
caption sidecar now accepts a `captions` list on one record, caption objects with
`text`/`caption` plus optional `caption_provider`/`attributes`/`needs_review`/`notes`, or
several JSONL records for the same id; all distinct captions are kept in order.

```json
{"id": "object_gradient", "captions": ["First caption.", {"text": "Second caption.", "caption_provider": "alternate"}]}
```

`generate` makes one example per caption, reuses the same converter output per source,
and keeps the first caption on the legacy example id with extra variants `_c2`, `_c3`, ...
(`caption_index` and `caption_count` in provenance, plus `caption_index` on the staging
candidate). State keys include the caption index and text hash for multi-caption
sources, so adding a caption generates only the new variant while legacy single-caption
state resumes unchanged. `validate` allows the same source item to have multiple
captions with the same artwork, while still flagging duplicates across different
sources. No loss weighting is changed.

See [teachers.md](teachers.md) for where each converter teacher is weak and what a better
teacher should look like.
