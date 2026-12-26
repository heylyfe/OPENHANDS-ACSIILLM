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

## Current numbers

| item | value |
|---|---|
| tests on main | 66 passing |
| accepted rows | 30 (21 face, 3 general_object, 3 detailed_shading, 3 line_art) |
| portrait sources | 43 |
| released AsciiNet on held-out portraits | composite 0.2744, edge F1 0.6121, tone -0.0209, SSIM 0.2625 |
| best fine-tune so far (v5 step 100) | composite 0.2949 (+0.0205), CI -0.0077 to +0.0475, edge F1 0.5668 (-0.0453): loss |

## Next

1. Grow the dataset towards a few hundred accepted rows, one category per batch,
   with curated captions and recorded licence and revision.
2. Make the face fine-tune win under the pre-registered rule without losing edge F1.
3. Re-benchmark the face converter against the released one if a run wins.
4. Test the whole pipeline from a clean checkout and add a test for each fix.
