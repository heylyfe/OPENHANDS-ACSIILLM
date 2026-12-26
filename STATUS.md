# Status

Updated after each push to main. Numbers are from local runs; datasets, images and
weights stay out of git.

## Done

- Captioned dataset pipeline with four independently configured categories (face,
  general_object, detailed_shading, line_art), per-category quality gates, durable
  manual review and a resumable generate -> validate -> review -> export flow.
- Dataset grown to 213 accepted rows, all with hand-written captions: 34 face, 35
  general_object, 74 detailed_shading, 70 line_art.
- Line art: 67 captioned drawings from the pinned SVE dataset revision (CC BY-NC
  4.0, research_only) plus 3 project drawings; all 70 pass.
- General objects: 53 Commons sources fetched with licence and revision, all
  captioned by eye, 35 pass validation.
- Detailed shading: 74 Commons sources fetched, all captioned by eye, Grainrad
  renders all 74 and all pass.
- Faces: 61 portrait sources with images and captions; released AsciiNet renders
  all 61, 34 pass validation with curated captions.
- Portrait fine-tune v1-v10 recorded in `docs/portrait-finetune.md`; none cleared
  the acceptance rule. v9 came closest (composite +0.0402, 10/12 wins, but 95% CI
  -0.0015 to +0.0900 crosses zero and edge F1 falls 0.0172). v10 edge-cell loss
  weighting was worse (composite 0.3598, edge 0.619). v11 running with a
  differentiable brightness-gradient loss term (`--edge-loss-weight 0.5`).
- Bugs fixed on the way: printable-ASCII line-art validation and duplicate
  signature; Commons revision recording/retries and CC BY/BY-SA 2.0-3.0 licence
  versions; cached DejaVu font fallback for AsciiNet; OpenCV below 5 pin for Haar
  cascades; contact-sheet font fallback; validate keeps newest regenerated
  candidate; missing source titles added to fetch configs; teacher options reach
  the pipeline and cache fingerprint; benchmark scores against the latest run's
  teacher options; fetch restores missing manifest images by recorded Commons
  title on a clean checkout.

## Current numbers

| item | value |
|---|---|
| tests on main | 92 passing |
| accepted rows | 213 (34 face, 35 general_object, 74 detailed_shading, 70 line_art) |
| captions | all 213 accepted rows human_curated, none heuristic/VLM |
| portrait sources | 61 with images and curated captions |
| released AsciiNet on the 12 held-out portraits | composite 0.3231, edge F1 0.6475 |
| best fine-tune so far (v9 step 75, 12 held out) | composite 0.3634 (+0.0402), wins 10/12, CI -0.0015 to +0.0900, edge F1 0.6303 (-0.0172): loss |
| clean checkout | setup, fetch (incl. restore missing), SVE import, line-art generate/validate, review merge, export and splits verified so far |

## Next

1. Let v11 finish; score snapshots on the 12 held-out portraits and benchmark the
   best checkpoint under the pre-registered rule (composite +0.02, win rate 0.6,
   CI excluding zero, edge F1 not falling) plus the eye check.
2. If a run wins, re-benchmark the face converter against the released one and
   say in plain words whether bulk face generation can be ungated.
3. Finish the clean-checkout run for all four categories (generate, validate,
   review with saved decisions, export, splits).
