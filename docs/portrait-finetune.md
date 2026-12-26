# Portrait fine-tune: experiment record

The face category is meant to be rendered by a fine-tuned AsciiNet. This document
records what was tried, what the measurements actually say, and why bulk face
generation is gated on a win that has not been demonstrated yet.

Decision rule, fixed before any training: a fine-tune is accepted only if, on
portraits it never trained on, it beats the released checkpoint by at least
`benchmark.min_delta` mean composite score, wins on at least
`benchmark.min_win_rate` of images, and the bootstrap 95% interval of the
per-image delta excludes zero. Visual inspection of `report.html` can veto an
accept but cannot create one.

## 1. Data

| | count | notes |
|---|---:|---|
| Curated portraits | 29 | Wikimedia Commons, public domain or CC0; studio portraits, paintings, photographs, one glamour portrait, one coffee advertisement illustration |
| Training split | 23 | deterministic shuffle, seed 1337 |
| Held-out split | 6 | listed in `data/reports/training/asciinet_face_finetuned.json` |

The held-out six are the only images any comparison in this document uses:
`portrait_Ada_Lovelace_portrait_jpg`, `portrait_Donald_Trump_official_portrait_jpg`,
`portrait_Richard_Nixon_presidential_portrait_jpg`,
`object_Actress_in_studio_reclining_in_heavy_...`,
`object_StateLibQld_1_148767_Studio_portrait_...`,
`shading_Kristi_A_Glamour_Model_10_jpg`.

## 2. Teacher

The fine-tune is a distillation, not new labels. Targets come from a
deterministic portrait render:

1. face-aware crop to aspect 0.8 (`crop_with_mode(mode="face_aware")`), resized to
   the exact teacher grid (`cols × rows`, cell 8×16 px);
2. the upstream pipeline renderer at `background=light`, `focus=off`,
   `local_contrast=0.6`, `edge_sensitivity=0.88`;
3. background faded outside the head-and-shoulders mask, so the network spends
   glyphs on the face instead of on studio walls.

Two teacher variants were trained against:

| id | teacher | intent |
|---|---|---|
| `pipeline` | the render above at the target 128 columns | baseline distillation |
| `hi_res_pool` | the same render at 256 columns, density-pooled 2×2 to 128×80 | supervise with detail the model can produce at high resolution but loses at 128 |

## 3. Training

CPU only, 4 cores. `AdamW`, lr 2e-4 with cosine decay, batch 1, gradient clip 1.0,
`freeze=context` (the grid decoder is trained, the image context tower is frozen).
Checkpoints are written in the upstream format and never overwrite the release.

| run | teacher | steps | snapshots | notes |
|---|---|---:|---|---|
| v1 | `pipeline` | 200 | – | validation cache was shared with training (see §5) |
| v2 | `pipeline` | 250 | – | per-split cache, 29 portraits |
| v3a | `hi_res_pool` | 300 | every 25 | high-resolution supervision |

## 4. Results

### 4.1 Teacher imitation (held-out six)

Both checkpoints scored against the same cached teacher targets:

| checkpoint | glyph accuracy | teacher loss |
|---|---:|---:|
| released | 0.6671 | 0.9785 |
| v2 fine-tune | 0.7968 | 0.5855 |

The fine-tune clearly learns the teacher. That is the expected result of
distillation and it is *not* evidence that portraits got better.

### 4.2 Artwork quality (held-out six, 128 columns)

`asciigpt benchmark --cols 128`, identical crops, options and captions:

| metric | released | v2 fine-tune | delta |
|---|---:|---:|---:|
| composite score | 0.2139 | 0.2095 | -0.0044 |
| tone correlation | -0.0163 | -0.0639 | -0.0476 |
| SSIM | 0.2765 | 0.2484 | -0.0281 |
| edge F1 | 0.6156 | 0.6189 | +0.0033 |
| face IoU | 0.2592 | 0.0222 | -0.2370 |
| face detected in artwork | 83.3% | 83.3% | 0 |

Mean per-image delta **-0.0045**, 95% bootstrap CI -0.0516 to +0.0494, fine-tune
wins on 2/6. Under the pre-registered rule this is a **fail**.

The face IoU collapse is the interesting part: on the two presidential portraits
the released model put a detector-recognisable face in the artwork (IoU 0.67 and
0.88); the fine-tune did not (0.00 and 0.13). It is not a scoring artefact — face
IoU is measured against faces detected in the rendered artwork, not against ink
brightness.

### 4.3 Rendering variants compared (`experiments/portrait-teacher/comparison.json`)

| variant | composite | tone | SSIM | edge F1 | face IoU |
|---|---:|---:|---:|---:|---:|
| released AsciiNet @128 | 0.2139 | -0.0163 | 0.2765 | 0.6156 | 0.2592 |
| released AsciiNet @256, pooled to 128 | 0.2219 | +0.0086 | 0.2805 | 0.5903 | 0.2094 |
| v2 fine-tune @128 | 0.2095 | -0.0639 | 0.2484 | 0.6189 | 0.0222 |
| Grainrad reproduction @128 | **0.4278** | **0.3735** | **0.4535** | **0.6519** | 0.2496 |

Two conclusions:

1. **High-resolution pooling barely helps** (+0.008 composite). Whatever detail
   the model has at 256 columns does not survive a 2×2 density pool.
2. **Grainrad is the strongest portrait renderer by these metrics**, roughly
   double the composite score of any AsciiNet variant, with a face detected in
   every artwork. AsciiNet optimises for plausible ASCII structure, not
   photometric tone, and the composite score weights tone and SSIM heavily.

### 4.4 v4: more portraits, high-resolution teacher

14 more public-domain portraits were added (43 total, 34 train / 9 held out), and the
same high-resolution pooled teacher was used for 400 steps with snapshots every 25.
Snapshots were scored on the held-out portraits and the best one (step 225) was
benchmarked:

| metric | released | v4 step 225 | delta |
|---|---:|---:|---:|
| composite score | 0.2744 | 0.2704 | -0.0040 |
| tone correlation | -0.0209 | +0.0842 | +0.1051 |
| SSIM | 0.2625 | 0.2725 | +0.0100 |
| edge F1 | 0.6121 | 0.5338 | -0.0783 |
| face IoU | 0.2071 | 0.2905 | +0.0834 |

Mean delta -0.0040, CI -0.0554 to +0.0378, wins 6/9. Still a fail: the fine-tune buys
tone and detector-recognisable face mass by giving up edge structure.

### 4.5 The visual check changes the story

Rendering the source, the released output and the v4 output side by side
(`experiments/portrait-teacher/`) shows what the numbers miss:

- **George W. Bush.** The released model draws a legible line drawing: hair line, eyes,
  collar, tie pattern, flag stripes. The fine-tune produces a soft tonal mass of `0` and
  `-` characters where the face is a vague blob and the tie pattern is gone. Its face IoU
  went *up* (0.04 → 0.89) precisely because a smooth blob looks more like a photograph to
  a face detector.
- **Susan B. Anthony.** The released model resolves hair, eyes, nose and mouth. The
  fine-tune smears the head into a dense oval with a hollow mask-like centre.

**Face IoU is therefore not a recognisability measure for ASCII art.** It rewards smooth
tonal faces, which is the opposite of what a glyph grid does well. The composite score
agrees with the eye (no gain), and the eye says the fine-tune is a regression. Until a
structural metric exists — glyph-level edge agreement inside the face box, or a human
rating panel — face IoU should be reported but not trusted.

### 4.6 v5: direct 128-column teacher (best fit so far, still a fail)

v5 removed the pooling step: the teacher renders directly at 128 columns, which is the
resolution the model is asked to produce. That closed most of the imitation gap — held-out
glyph accuracy reached 0.756 against 0.618 for the released model, teacher loss 0.655
against 1.299 — and the best snapshot (step 100 by visual score) was benchmarked:

| metric | released | v5 step 100 | delta |
|---|---:|---:|---:|
| composite score | 0.2744 | 0.2949 | +0.0205 |
| tone correlation | -0.0209 | +0.0456 | +0.0665 |
| SSIM | 0.2625 | 0.2678 | +0.0053 |
| edge F1 | 0.6121 | 0.5668 | -0.0453 |
| face IoU | 0.2071 | 0.2825 | +0.0754 |
| face detection rate | 1.0000 | 0.8889 | -0.1111 |
| glyph accuracy vs teacher | 0.6179 | 0.7556 | +0.1378 |

Mean delta +0.0205, 95% CI -0.0077 to +0.0475, wins 6/9. This is the first run that
clears the composite margin (+0.0205 ≥ +0.02) and the win rate (6/9 ≥ 0.6), but the
confidence interval still crosses zero, so the gain is not established at this sample
size. Training itself overfits after step 225: validation accuracy peaks at 0.806 and
decays to ~0.76 by step 350.

The eye settles it. On the same three portraits the v5 output is lighter and softer than
the released model: the face mass is closer to the photograph, while the suit, tie and
background edges that made the released output read as a drawing are gone. That is the
same trade as v4, only smaller — tone up, structure down. It is not the "measurable
improvement" the rule asks for.

### 4.7 v9: 61 portraits, no-fade teacher, inverse_sqrt loss

The portrait pool grew to 61 sources (49 train / 12 held out). The teacher fade was
switched off (`--teacher-no-fade`) so background edges stay in the targets, and training
used the `inverse_sqrt` glyph weighting with batch 1 (batch 2 runs out of memory on this
2-core, 4 GB container). 200 steps took 1141 s; validation loss peaked at step 100
(0.55215, glyph accuracy 0.86484). Snapshots were scored on the 12 held-out portraits;
step 75 had the best visual composite (0.3634, edge F1 0.630, tone +0.340, SSIM 0.401)
and was benchmarked:

| metric | released | v9 step 75 | delta |
|---|---:|---:|---:|
| composite score | 0.3231 | 0.3634 | +0.0402 |
| tone correlation | 0.1770 | 0.3398 | +0.1628 |
| SSIM | 0.3620 | 0.4014 | +0.0394 |
| edge F1 | 0.6475 | 0.6303 | -0.0172 |
| face IoU | 0.1678 | 0.2519 | +0.0841 |
| face detection rate | 0.7500 | 0.7500 | 0.0000 |
| glyph accuracy vs teacher | 0.6826 | 0.6613 | -0.0213 |

Mean delta +0.0402, 95% CI -0.0015 to +0.0900, wins 10/12 (0.8333). That clears the
composite margin and the win rate, but the confidence interval crosses zero and edge F1
falls, so v9 is still a fail. The no-fade teacher itself scores composite 0.3657, edge F1
0.6270, tone 0.3474, SSIM 0.4020 on the same 12 held out; the student sits almost exactly
on the teacher ceiling. A teacher sweep over `edge_sensitivity`, `edge_sigma`,
`min_edge_px`, `min_stroke_match` and `tone_weight` moved the teacher's edge F1 only from
0.6270 to 0.6312, still below the released 0.6475. v10 therefore adds an edge-cell loss
weighting (`inverse_sqrt_edge`) that up-weights contour cells of the teacher grid.

### 4.8 v10: edge-cell loss weighting (still a fail)

v10 kept the v9 split and no-fade teacher, and switched the loss to
`inverse_sqrt_edge` (2x weight on teacher contour cells, mean weight 1.0).
125 steps took 634 s; validation accuracy peaked at step 100 (0.8657). Snapshot
scores on the 12 held-out portraits were best at step 100: composite 0.3598, edge
F1 0.619, tone +0.330, SSIM 0.395. That is below v9's step 75 on composite
(0.3634) and edge F1 (0.630), so the extra contour-cell weighting did not help;
no benchmark was needed to reject it.

### 4.9 v11 stopped: teacher cap is the finding

A v11 run with a differentiable brightness-gradient loss term
(`--loss-weighting inverse_sqrt --edge-loss-weight 0.5 --teacher-no-fade --steps 125`)
was started and stopped at step 50 when the plan changed (partial snapshots at
steps 25 and 50, val_acc 0.834 and 0.844; no final checkpoint or report). No new
v-numbered loss trick is being tried: the v9/v10 experiments established the
**teacher cap** as a finding, not a problem to keep solving. On the 12 held-out
portraits the released model has edge F1 0.6475 while the no-fade teacher
ceiling is 0.6270 (best teacher edge variant 0.6312), so a student imitating
this teacher cannot beat the released model on structure even when its
composite improves. The recorded 50-portrait held-out split in
`data/state/held_out.json` is ready if a future, better teacher is evaluated.

## 5. What went wrong first

- **Validation leakage.** v1 built its train and validation caches from one file,
  so `val_acc` was measured on training images and reported a flattering
  0.747 → 0.854 curve. Caches are now per split
  (`portrait_cache_{split}_{cols}c.npz`) and the run raises if the two id sets
  overlap.
- **Right-trimmed output looked like a dimension bug.** Upstream trims trailing
  spaces, so a portrait on a white background reported 92 columns for a
  128-column request. The converter now pads rows back to the requested width.
- **Duplicate detection was character-based.** A 3-gram simhash collapsed
  different space-heavy line drawings to the same value. Duplicates now use a
  quantised ink-layout hash gated on cell aspect ratio.
- **Model selection by teacher loss.** `best` was chosen by validation teacher
  loss, which is maximally correlated with imitating the teacher, not with
  artwork quality. v3 snapshots every 25 steps and
  `scripts/score_snapshots.py` scores each one on the held-out portraits so the
  choice can be made on the visual metrics instead.

## 6. Decision

Three fine-tuning strategies (v3a pooled teacher, v4 curated data, v5 direct-resolution
teacher) all moved the same two numbers in opposite directions: tone and face-detector
mass up, edge structure down. None cleared the acceptance rule
(composite +0.02, win rate 0.6, CI excluding zero, no structural loss, and a visual
panel that is not worse). **The portrait fine-tune is not adopted.**

- The released checkpoint stays the face converter (`asciinet_face` in
  `configs/pipeline.yaml`).
- `asciinet_face_finetuned` remains registered with its checkpoint so the comparison can
  be re-run without retraining; the base weights are untouched.
- Bulk face generation stays gated. The 21 face rows in the dataset come from the
  released model and exist to prove the pipeline, not to fill a training set.
- Every face row is gated by human review as well as the score, because the automatic
  metrics rank the portraits poorly: the Lincoln portrait scores 0.71 and reads well,
  while a faint Tubman portrait at 0.21 reads acceptably and a Goyathlay portrait at 0.20
  is noise. Three rows were rejected by eye after passing the automatic gate.

What would change the verdict:

1. **A better structural teacher.** The teacher currently optimises tone and its own
   edge ceiling (0.6270-0.6312) is below the released model (0.6475). A teacher with
   stronger glyph-level edge structure or a different rendering family would be needed;
   more loss tricks against the same teacher are closed as a line of work.
2. **A larger held-out set.** The recorded split now holds out 50 curated portraits out
   of 110 (`data/state/held_out.json`), leaving 60 for training. Use it with any future
   teacher/architecture; the older v9/v10 numbers remain on the 12-portrait split.
3. **Perceptual or human scoring at scale.** The composite score correlates only loosely
   with legibility, so a small human-rated panel (even 30 pairwise comparisons) would be
   a better acceptance test than a threshold on a proxy.

## 7. Reproducing

```sh
python scripts/fetch_sources.py configs/sources/portraits.json
python -m asciigpt finetune --cols 128 --steps 300 --snapshot-every 25 \
    --teacher-mode hi_res_pool --teacher-source-cols 256
python scripts/score_snapshots.py data/checkpoints/snapshots/asciinet_face_finetuned
python -m asciigpt benchmark --cols 128          # uses the held-out split
```

`data/reports/portrait_benchmark/report.html` is the visual comparison report:
source image, both artworks, caption and per-image metrics side by side.
