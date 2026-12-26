# Teacher converters: where they are weak and what a better teacher looks like

The converters in this repository prepare image+caption -> ASCII training rows. They are
teachers: their output is the target the model imitates. The portrait fine-tune work
(v1-v11) established a **teacher cap** as a finding, not a problem to keep solving with
new loss weighting. No new loss-weighting tricks are being added. This note records what
each current teacher can and cannot express, and what a future teacher should improve.

## 1. `asciinet_face` - released AsciiNet, portrait profile

**What it is.** The released `SamuelReeder/asciinet@55c4588a` checkpoint with the
face-aware crop and 128-column portrait profile. The fine-tuned student checkpoints
(v9/v10 and the stopped v11) are not adopted; the released model stays the face converter.

**Where it is weak.**

- **Tone up, structure down.** Fine-tuning v9 gained composite +0.0402 (10/12 wins) but
  edge F1 fell 0.0172 (0.6303 vs released 0.6475) and the 95% CI crossed zero. v10 was
  worse (composite 0.3598, edge 0.619). Visual checks showed denser, noisier background
  ink and less legible faces despite the composite rise.
- **The teacher ceiling.** A sweep of teacher options on the 12 held-out portraits gave
  edge F1 0.6270 (no-fade) to 0.6312 (best edge variant), below the released model's
  0.6475. A student that imitates this teacher cannot beat the release on edge structure.
- **Background clutter.** The teacher keeps much of the photo background in glyphs; the
  no-fade teacher helps tone but does not fix edge structure. Dark or busy backgrounds
  are especially weak.
- **Metric proxy.** Face IoU uses the brightest ASCII region as a face proxy and fails on
  dark portraits or bright clothing; it ranks some poor portraits above readable ones.
- **Resolution limits.** 64-128 columns lose facial detail even for the released model.
- **Small accepted pool.** Only 34 of 61 earlier face sources passed validation (110
  sources are now curated, with 50 held out in `data/state/held_out.json`).

**What a better teacher looks like.**

- An explicit **structural / glyph-edge objective** or a different rendering family
  (optimisation-based glyph placement, vector/line-aware rasterisation, or a hybrid
  line+shading renderer) whose own edge F1 is above the release before any student is
  trained.
- Multi-scale or human-rated evaluation on the 50-portrait held-out split, not only the
  composite proxy; a pairwise human panel is better than tuning thresholds.
- Conditioning the trained model on the source image as well as the caption (the tiny
  ASCII-GPT baseline now does this), rather than distilling only the teacher's faded
  output.

## 2. `asciinet_general` - original AsciiNet

**What it is.** The released AsciiNet model used for general objects without the face
crop/profile.

**Where it is weak.**

- **Poor tone on objects.** On the four audited object sources, tone correlation with
  the photo ranged from -0.16 to 0.40 and two of four failed the quality gate. This is
  why detailed shading moved to Grainrad and objects are the smallest category.
- **Only 35 of 53 object sources pass validation**; smooth gradients, fine edges and
  cluttered scenes are unreliable.
- **Fixed width and whole-image framing.** It spends glyphs on background and cannot
  allocate detail to the named subject.
- **Caption dependence.** Quality is heavily influenced by caption wording because
  captions are written after seeing the render; weak teacher output can still pass when
  the caption is generous.

**What a better teacher looks like.**

- A shading-aware or hybrid renderer for objects (for example a calibrated Grainrad
  backend or a glyph optimiser) with a silhouette/edge term so outlines survive.
- Simple foreground/segmentation masks or saliency-guided crops so the subject gets the
  character budget.
- A content router: portraits -> face teacher, shaded scenes -> shading teacher,
  line-like subjects -> structural/edge teacher, with validation per route.

## 3. `grainrad` - internal reproduction

**What it is.** A reproduction of Grainrad used for detailed shading. The real external
tool can be plugged in via the `verify-grainrad` command and backend config.

**Where it is weak.**

- **Fitted, not exact.** It agrees with saved Grainrad exports on 92.8% of cells (96.6%
  with unicode blocks). Agreement was measured on a small sample and may not hold across
  image types.
- **Tone over line.** It reproduces smooth luminance ramps well (all 74 shading rows
  pass), but dense glyph texture can make edges noisy and sparse line structure less
  clear.
- **Palette/character limits.** It uses a density ramp rather than the full printable
  ASCII range; unicode block modes are separate and not the classic ASCII target.
- **Cell aspect calibration.** Cell proportions must be correct before training or the
  same glyph grid represents a stretched image.

**What a better teacher looks like.**

- Run the real Grainrad backend where available and keep the reproduction only as a
  fallback; re-check the sample agreement with `verify-grainrad`.
- Combine tone calibration with an edge/contour objective for outlines and a human
  panel for recognisability.
- Add calibrated cell aspect and multi-resolution variants so the model sees both
  shading and structure.

## 4. `lineart_human` - imported human ASCII artwork

**What it is.** A pass-through importer for existing human drawings: 3 project drawings,
67 curated-caption SVE rows, and the new research-only bulk imports (12,122 SVE
originals fit 64x32, 10,969 accepted; 6,858 Pickapic ASCII rows accepted). It is not a
teacher model: there is no image->ASCII generation step.

**Where it is weak as a teacher / data source.**

- **No source images for SVE/Pickapic.** The 17,830 imported line_art accepted rows have
  no local source photo; they cannot train the image-conditioned baseline directly and
  their provenance images are URLs only for Pickapic.
- **SVE padding and sparsity.** 64x32 fit leaves 92.6% of cells blank on average; many
  drawings are tiny. SVE descriptions are terse (9-36 words) and often procedural; 339
  rows failed as too short, 825 were near-duplicates, 4 were placeholders, 1 had too
  little ink. Rating is mostly 3/5, quality varies.
- **Pickapic licence and style.** The Hugging Face card declares no licence, so all rows
  are `research_only`/non-redistributable. Its prompts are source prompts, not dense
  visual descriptions (we filtered captions under 6 or over 90 words, unsafe captions,
  placeholders and duplicates). The art is dense shaded ASCII at 92-138 columns, not
  sparse line art, and source image URLs were not downloaded.
- **Distribution mismatch.** Converter rows have 128x80 grids and image+caption pairs;
  human line art has different widths/heights, charsets and no automatic tone/edge
  metrics. Validation for line_art only checks structure/caption/duplicates.
- **Metrics do not judge style.** Composite/face metrics do not apply to human ASCII
  art; review is needed.

**What a better teacher looks like.**

- Pair human line art with its source image where a licence-safe image exists; otherwise
  treat it as a text-only/style dataset for the generator, separate from image+caption
  supervision.
- Add multi-caption descriptions for SVE and human line art (visual style, subject,
  composition) alongside source descriptions; allow multiple captions per source in the
  pipeline (now supported).
- Build or import a line-extraction/structural teacher (edge detection -> glyph
  optimisation) that can render outlines from photos at the same grid as the other
  categories, and use human art as a style reference/quality bar.
- Keep research-only imports out of git and clearly labelled; do not add loss weighting
  to compensate for weak teachers.

## 5. Multi-caption use

Several captions per source are supported (sidecar `captions` list or multiple JSONL
records; first caption keeps the legacy example id, extra captions get `_c2`, `_c3`, ...
ids and `caption_index`/`caption_count` provenance). Extra captions give a richer
text-to-ASCII signal without changing the loss. The validator allows the same source to
have multiple captions for the same artwork, while still rejecting duplicates across
different sources.

## 6. What the ASCII-GPT runs showed about the data and teachers (Dec 2026)

- **Text/style mode makes the line-art corpus usable.** `--mode text_style` conditions
  only on caption text plus a style tag (`line_art`, `portrait`, `object`, `shading`), so
  the 17,830 accepted line_art rows without source images can train in the same model
  class. The recorded split `data/state/held_out_lineart.json` holds out 2,000 rows
  (757 Pickapic, 1,243 SVE; seed 1337) and leaves 15,830 train; overlap is refused.
- **One epoch is a baseline, not a readable generator.** The 1,016,034-parameter
  40x20 model (d_model 64, 1 layer, attentive caption encoder, PAD class) got train
  loss 1.3324, val loss 1.1806, val char accuracy 0.6733 and non-space accuracy 0.4577
  in one 510s CPU epoch. Samples are sparse glyph fragments and noise; argmax is mostly
  blank. The caption vocabulary is 13,249 tokens because SVE/Pickapic descriptions are
  very varied.
- **Six epochs improved validation loss but still did not produce readable line art.**
  Run 005 trained the same model for 6 epochs on the recorded 15,830/2,000 split with a
  cosine schedule and best-val selection: train loss 1.3269 -> 1.0163, val loss 1.1751
  -> 1.0283, val char accuracy 0.6888, non-space accuracy 0.4705, pad accuracy 0.9877
  (selected epoch 6). Confidence-hybrid samples (threshold 0.6) are all blank; low
  temperature with stricter confidence thresholds stays blank; top-k 0.9/20 gives
  sparse fragments on 5 of 6 samples but no recognizable castle, ghost, angel, pelican,
  bison or skier. The model learned the blank background and caption-conditioned glyph
  texture, not the drawing.
- **Padding and decoding fixes helped, but did not fix readability.** A PAD target class
  for cells outside the artwork bounding box, a per-cell argmax option, confidence-based
  hybrid decoding, and top-k/temperature defaults removed the `=` collapse; image
  validation pad accuracy reached 0.9412 (run 004) and line-art pad accuracy 0.9877
  (run 005). Per-cell argmax and confidence hybrid still collapse to a blank grid, and
  top-k sampling gives noisy glyph blocks. Neither mode makes a readable picture.
- **The clean no-leak image run confirms the bottleneck is spatial conditioning.**
  Run 004 dropped the 15 held-out face rows that leaked into image training and trained
  128 clean rows (115/13) for 60 cosine-scheduled epochs; best val loss was epoch 11
  (1.2760), then worsened to 1.3642 by epoch 60 while train loss fell to 1.0434. On the
  clean 50-portrait held-out split it scored char 0.4945, non-space 0.0480, ink F1
  0.2623, blank 0.7751 (unseen 35: 0.4729 / 0.0494 / 0.2796 / 0.7298): high char/blank
  accuracy comes from drawing mostly blank, not from readable portraits. The image
  encoder pools the image to one global vector (2x3 adaptive average pool -> 128-d),
  so the causal decoder has no per-cell spatial map; with 115 training rows it learns
  the blank prior and copying behavior. Autoregressive decoding then locks onto its own
  PAD/`*` prefix. Next: patch-image cross-attention or a masked per-cell decoder, more
  clean image+caption data, and scheduled-sampling/noisy-prefix training.
- **The improved image model is mixed on held-out portraits.** On the 50-portrait
  recorded split it raised non-space accuracy 0.0593 -> 0.1997 and ink F1 0.3530 ->
  0.4963, but lowered overall char accuracy 0.4651 -> 0.3727 and blank accuracy 0.7205
  -> 0.4692 (it draws too much ink). 15 of the 50 portraits were already in the accepted
  image rows used to train both models before the held-out file existed; the unseen-35
  subset shows the same mixed pattern. Neither model is readable. Details:
  `experiments/asciigpt-heldout-eval.md`.
- **Human line art is style/text supervision, not an image teacher.** It has no tone
  targets and no source images, so it cannot replace the image converters. Use it as
  text/style pretraining or style coverage; the image teachers still need structural
  headroom (see sections 1-4). No loss weighting was added.

## 7. Practical order for future work

1. Do not add more loss weighting against the current portrait teacher.
2. Evaluate any new teacher on the recorded 50-portrait held-out split
   (`data/state/held_out.json`) before training a student, and train without the 15
   accepted rows that overlap it when a clean score is needed.
3. Prefer teachers with higher structural headroom and inspect samples by eye; use the
   tiny ASCII-GPT baselines (image+caption and text/style) as the cheap loops.
4. Continue text/style line-art training for more epochs / a larger model, using the
   recorded `data/state/held_out_lineart.json` split; report train/val loss, char
   accuracy and non-space accuracy, and judge samples by eye.
5. Add multiple captions where they describe different useful aspects of a source, not
   near-duplicate rephrasings.

## 8. Growth data sources (Dec 2026)

All rows below stay under `data/` (gitignored). Importers are pinned and record the
revision, licence and source URL in each accepted row's provenance.

| Source | Pin | Licence | Added rows | Notes |
|---|---|---|---|---|
| `wendlerc/pickapic-ascii-art-small` | HF revision `91f84f172bf3b8ed05fd70fe95c910a6fcd2d9bc`; parquet SHA-256 `ed3dd5c6e53175d8190be44c976bbf8b0ccdead86ecee8427556fc43ed05ffea` | Not stated by uploader -> `research_only`, non-redistributable | Existing 6,858 line-art rows kept; no new rows | Whole imported Pickapic ASCII pool; 757 of its rows are in the untouched 2,000-row held-out line-art split. |
| `pickapic-anonymous/pickapic_v1` | HF revision `8e69b58d729339cb7771133c70ee18b527fd4ae3` | Not stated by uploader -> `research_only`, non-redistributable | 3,760 image-backed rows (2,515 portrait/object: 1,669 `face` + 846 `general_object`; 1,245 `detailed_shading`) | Source JPEGs paired by image UID with imported Pickapic ASCII rows; original S3 image URLs return 403. 506 held-out-lineart ids excluded; 3,760 unique images saved under `data/sources/pickapic/images/`. |
| `apehex/ascii-art` (`asciiart` config, human art from asciiart.eu) | HF revision `0669726cf305d48dd0e02426d136c9e92a2f476e` | AGPL-3.0 | 2,033 new human ASCII rows (after removing duplicates of existing line-art rows and caption filters) | Captions built from category labels + artist notes; styles: portrait/object/line_art. |
| `Csplk/The.ASCII.Art.Emporium.labelled` (`pieces/train-00000.parquet`) | HF revision `e1c6a6be514b7803b8afe651865eef42a9595cfe` | CC BY-NC-SA 4.0 | 2,500 new human ASCII rows (curated from 301,828 pieces) | Non-ANSI, non-NSFW printable pieces from people/object categories; captions from title/caption/artist/labels. |
| `amwhoi/ascii-bin` (`asciiart_db.txt`) | GitHub commit `dcf36ba643ee607916e899e3a756fa679e52153a` | CC0 1.0 (`LICENSE-DATA`; compilation dedication, individual pieces collected as found) | 138 new human ASCII rows | Printable pieces; captions from description/tags when present, otherwise collection caption. |

Resulting counts: 26,404 accepted rows total; 3,903 image-backed rows (after the
15 held-out portrait rows are dropped in image training: 3,888 clean rows, including
2,569 portrait/object rows: 1,688 face + 881 general_object); 22,501 line-art rows
(19,136 `line_art`, 2,803 `object`, 562 `portrait` styles; the untouched
`data/state/held_out_lineart.json` still holds out its original 2,000 ids). The
human-art sources are text/style supervision only; they have no source images and do
not replace the image converters. AGPL/CC BY-NC-SA rows are kept out of git and marked
with their exact licence; no AGPL or NC-SA code is copied into the project.
