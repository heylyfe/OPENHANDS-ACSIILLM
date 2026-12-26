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
- Line art grown with 67 captioned drawings from the pinned SVE dataset revision
  (CC BY-NC 4.0, research_only) plus 3 project drawings; all 70 line-art rows pass
  validation.
- Line-art validation fixed: printable ASCII letters are allowed, ink density
  covers all printable ASCII, and sparse light_on_dark art no longer collapses to
  one duplicate signature.
- Source fetcher records Commons revision id, timestamp and file hash in the
  manifest and retries busy search errors.

## Current numbers

| item | value |
|---|---|
| tests on main | 76 passing |
| accepted rows | 97 (21 face, 3 general_object, 3 detailed_shading, 70 line_art) |
| portrait sources | 43 |
| released AsciiNet on held-out portraits | composite 0.2744, edge F1 0.6121, tone -0.0209, SSIM 0.2625 |
| best fine-tune so far (v5 step 100) | composite 0.2949 (+0.0205), CI -0.0077 to +0.0475, edge F1 0.5668 (-0.0453): loss |

## Next

1. Grow the dataset towards a few hundred accepted rows: fetch, caption and
   validate general_object and detailed_shading batches, then faces.
2. Make the face fine-tune win under the pre-registered rule without losing edge F1.
3. Re-benchmark the face converter against the released one if a run wins.
4. Test the whole pipeline from a clean checkout and add a test for each fix.
