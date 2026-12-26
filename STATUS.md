# Status

Updated after each push to main. Numbers are from local runs; datasets, images and
weights stay out of git.

## Done

- Captioned dataset pipeline with four independently configured categories (face,
  general_object, detailed_shading, line_art), per-category quality gates, durable
  manual review and a resumable generate -> validate -> review -> export flow.
- Portrait fine-tune experiments v1 to v5 recorded in `docs/portrait-finetune.md`;
  none cleared the pre-registered acceptance rule, so the released checkpoint is
  still the face converter and bulk face generation stays gated.
- Line art: 67 captioned drawings from the pinned SVE dataset revision (CC BY-NC
  4.0, research_only) plus 3 project drawings; all 70 line-art rows pass.
- General objects: Commons fetch of 49 images, hand-written captions for every
  row, 35 pass validation with curated captions.
- Detailed shading: Commons fetch of 63 images, hand-written captions for every
  row, Grainrad renders all 66 (including 3 earlier rows) and all pass.
- Bugs fixed on the way: printable-ASCII line-art validation and duplicate
  signature; Commons revision recording/retries and CC BY/BY-SA 2.0-3.0 licence
  versions; cached DejaVu font fallback for AsciiNet on fontless containers;
  contact-sheet font fallback; validate keeps the newest regenerated candidate.

## Current numbers

| item | value |
|---|---|
| tests on main | 81 passing |
| accepted rows | 171 (35 general_object, 66 detailed_shading, 70 line_art; face rows to regenerate) |
| captions | all 171 accepted rows human_curated, none heuristic/VLM |
| portrait sources | 41 manifest rows (31 with images on this VM) |
| released AsciiNet on held-out portraits | composite 0.2744, edge F1 0.6121, tone -0.0209, SSIM 0.2625 |
| best fine-tune so far (v5 step 100) | composite 0.2949 (+0.0205), CI -0.0077 to +0.0475, edge F1 0.5668 (-0.0453): loss |

## Next

1. Fetch the missing portrait images and the 9 new OpenHands-branch portraits,
   caption them, regenerate and validate the 21 face rows.
2. Make the face fine-tune win under the pre-registered rule without losing edge F1.
3. Re-benchmark the face converter against the released one if a run wins.
4. Test the whole pipeline from a clean checkout and add a test for each fix.
