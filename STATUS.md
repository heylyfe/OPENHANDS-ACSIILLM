# Status

Updated after each push to main. Numbers are from local runs; datasets, images and
weights stay out of git.

## Done

- Captioned dataset pipeline with four independently configured categories (face,
  general_object, detailed_shading, line_art), per-category quality gates, durable
  manual review and a resumable generate -> validate -> review -> export flow.
- Portrait pool of 110 sources with 112 curated caption entries; recorded held-out
  split `data/state/held_out.json` (50 held out, 60 train, seed 1337). Fine-tune and
  benchmark refuse overlap. Portrait fine-tune v11 stopped at step 50; the
  v-numbered loss-trick line is closed at the teacher cap.
- Human ASCII imports (research-only, bulk data out of git): Pickapic 6,858 accepted
  (of 10,000 scanned) and SVE 10,969 accepted (12,122 fit 64x32 imported). Local full
  accepted dataset: 17,973 rows = 34 face, 35 general_object, 74 detailed_shading,
  17,830 line_art (6,858 Pickapic + 10,969 SVE + 3 project). Tracked baseline manifest
  307 rows / 213 accepted without research-only imports.
- Multi-caption sidecars and teacher audit (`docs/teachers.md`).
- ASCII-GPT now has two conditioning modes in the same model class, selected by
  `--mode`: image+caption (unchanged legacy behavior, old checkpoint loads strictly)
  and text/style (caption + style tag only; no source image).
- Improved image conditioning: attentive BiGRU caption encoder with learned gain, PAD
  target class for cells outside the artwork content box (rendered as space, never
  content), top-k/temperature sample defaults (0.9 / 20), explicit per-cell argmax
  decode option, val pad accuracy tracking. Run 002: 693,618 params, 143 rows
  (129/14), 12 epochs, 193.95s; train loss 2.5612 -> 1.2859, val loss 1.2909 ->
  1.0722, val char acc 0.7026, non-space 0.5068, pad 0.9404. Samples still not
  readable; val loss/char slightly worse than run 001, non-space better.
- Recorded line-art split `data/state/held_out_lineart.json`: 2,000 held out (757
  Pickapic, 1,243 SVE), 15,830 train, seed 1337; text/style training refuses missing
  ids and source overlap.
- Run 003 text/style on full line-art corpus: 1,016,034 params (large caption vocab
  13,249), 40x20 grid, d_model 64, 1 layer, attentive caption encoder, PAD, 1 full
  epoch over all 15,830 train rows in 510s. Train loss 1.3324, val loss 1.1806, val
  char acc 0.6733, non-space 0.4577, pad 0.7685. Samples not readable after one epoch.
- Held-out portrait evaluation (`experiments/asciigpt-heldout-eval.md`): 50 recorded
  portraits, same top-k decode, targets regenerated with released `asciinet_face`.
  Baseline vs improved: char acc 0.4651 vs 0.3727; non-space 0.0593 vs 0.1997; ink F1
  0.3530 vs 0.4963; blank acc 0.7205 vs 0.4692. Unseen-35 subset same pattern.
  15/50 portraits were in accepted image training rows historically; improved is
  better on ink scores but worse on overall/blank scores and neither is readable.

## Current numbers

| item | value |
|---|---|
| tests on main | 131 passing |
| tracked baseline accepted rows | 213 (34 face, 35 general_object, 74 detailed_shading, 70 line_art) |
| local full accepted rows (incl. research-only imports) | 17,973 (34 face, 35 general_object, 74 detailed_shading, 17,830 line_art) |
| portrait sources / curated caption entries | 110 / 112 |
| held-out portraits / training portraits | 50 / 60 in `data/state/held_out.json` |
| held-out line art / training line art | 2,000 / 15,830 in `data/state/held_out_lineart.json` |
| Pickapic accepted / imported | 6,858 / 6,858 (of 10,000 scanned) |
| SVE accepted / imported | 10,969 / 12,137 rows in manifest |
| ASCII-GPT run 001 | 431,439 params; 143 rows; train 2.2947 -> 1.1973; val 1.1857 -> 1.0371; char 0.7046, non-space 0.4872 |
| ASCII-GPT run 002 | 693,618 params; 143 rows; train 2.5612 -> 1.2859; val 1.2909 -> 1.0722; char 0.7026, non-space 0.5068, pad 0.9404 |
| ASCII-GPT run 003 | 1,016,034 params; 15,830/2,000 train/val; 1 epoch; train 1.3324; val 1.1806; char 0.6733, non-space 0.4577, pad 0.7685 |
| held-out portrait eval (50 / unseen 35) | baseline char 0.4651 / 0.4773, ink 0.0593 / 0.0528; improved char 0.3727 / 0.3656, ink 0.1997 / 0.1853 |

Checkpoints and reports (all gitignored): `data/checkpoints/asciigpt_tiny_001.pt`,
`asciigpt_tiny_v2_001.pt`, `asciigpt_lineart_text_001.pt`; reports under
`data/reports/asciigpt/001-tiny-baseline/`, `002-improved-image/`,
`003-lineart-text/`, `heldout-eval/`.

## Next

1. Train the text/style line-art model for more epochs / a larger model and check
   samples by eye; one epoch is not readable.
2. Get a clean image+caption comparison: train without the 15 accepted rows that
   overlap the 50-portrait held-out split, and grow the image+caption pool beyond 143.
3. Improve ink/blank calibration (the improved model draws too much ink) and keep
   evaluating on the recorded held-out split without tuning on it.
4. Delete the temporary deploy key and local SSH files used for this job.
