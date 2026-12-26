# Status

Updated after every commit. Numbers are from the last local run, not from a
committed artefact (datasets, weights and images stay out of git).

## Done

- Captioned dataset pipeline with four independently configured converters
  (face, general_object, detailed_shading, line_art), per-category quality gates,
  durable manual review and a resumable generate → validate → review → export flow.
- Portrait fine-tune machinery: distilled teacher, snapshot scoring, visual
  benchmark report, and four recorded runs (v4, v5, v6, v7). None adopted yet.
- Teacher ceiling measured: the teacher itself scores composite 0.3174 / edge F1
  0.6086, so a perfect student would beat the released model on tone and SSIM with
  edges at parity. The gap to close is imitation, not the teacher.
- Bug fix: teacher cache files are keyed by corpus fingerprint, so two fine-tunes
  over different portrait sets no longer truncate each other's cache.

## Current numbers

| item | value |
|---|---|
| tests | 67 passing |
| accepted rows | 30 (21 face, 3 object, 3 shading, 3 line art) |
| rejected rows (kept) | 23 |
| splits | train 20 / val 9 / test 1 |
| portrait sources | 52 (51 with a detectable face) |
| released AsciiNet on held-out portraits | composite 0.2744, edge F1 0.6121, tone -0.0209, SSIM 0.2625 |
| teacher on the same portraits | composite 0.3174, edge F1 0.6086, tone +0.3121, SSIM 0.3276 |
| best fine-tune so far (v6 step100) | composite 0.2966, edge F1 0.5668, tone +0.0610, SSIM 0.2623 |

## Next

1. Grow the dataset towards a few hundred accepted rows, one category per batch,
   authoring captions by eye from contact sheets.
2. Finish the face comparison: v8 (52 portraits, 36 train / 16 held out) is
   training; score its snapshots, benchmark the best, and apply the pre-registered
   rule (composite +0.02, wins ≥ 0.6, CI excluding zero, edge F1 not falling).
3. Record every run in `docs/portrait-finetune.md` and the README log, win or loss.
4. End-to-end test from a clean checkout, with a test for each bug it turns up.
