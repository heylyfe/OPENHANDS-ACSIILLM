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
- Held-out leak fix (commit `057efad`): image training refuses rows whose id or
  provenance source id is in `--held-out-file` (default `data/state/held_out.json`);
  `--drop-held-out` excludes them instead and records count/ids. Tests cover refusal,
  dropping, missing files and CLI flags.
- Training-loop upgrades (commits `d1d812d`, `f28df2f`): cosine/plateau/constant LR
  schedules, best-validation-loss checkpoint selection, unique per-epoch snapshots with
  resume and validation, confidence-hybrid decode (argmax on high-confidence cells,
  low-temperature top-k elsewhere), fused SDPA causal attention on the training/prefill
  path. **140 tests passing at that point (147 now)**.
- Run 004 clean no-leak image+caption: 690,034 params (754-token vocab), 128 clean rows
  (115/13; 15 held-out face rows dropped), 60 epochs, cosine 0.003 -> 0.0003, best val
  epoch 11 (val loss 1.2760, val char 0.6238, non-space 0.5177). Clean held-out: char
  0.4945, non-space 0.0480, ink F1 0.2623, blank 0.7751 (unseen 35: 0.4729 / 0.0494 /
  0.2796 / 0.7298). Blank-dominated; not readable.
- Run 005 line-art text/style, 6 epochs on 15,830 train / 2,000 val: best val epoch 6
  (val loss 1.0283, val char 0.6888, non-space 0.4705, pad 0.9877; train 1.0163).
  Confidence-hybrid samples all blank; top-k probes are unreadable fragments. Epoch 1
  was manual attention (1047s), epochs 2-6 resumed with fused SDPA (126-140s each; total
  1716s training). Samples not readable. Held-out line-art (2,000 rows, sample decode
  0.9/20/1337): char 0.4228, non-space 0.0470, ink F1 0.4568, blank 0.5717.
- Masked per-cell decoder + local image patch cross-attention (commits `9d012e8`,
  `558fa19`, `ce6667a`): `masked_cell` is the default decoder for new configs/CLI, with
  per-cell row/col queries (target-independent parallel logits), Conv2d `PatchEncoder`
  patch tokens and a `local_patch_mask` (`patch_window=1`, 3x3 patches around each cell's
  patch) with **no global image pooling**; caption + style tokens join memory. Image
  preprocessing `matched` applies the converter's stored crop box and grayscale; legacy
  checkpoints infer `legacy` raw RGB and causal decoder and still load strictly. Masked
  image runs are conditioned on style tags `portrait`/`object`/`shading` (face,
  general_object, detailed_shading); text/style uses `line_art`.
- GitHub Actions pytest workflow (`.github/workflows/tests.yml`, commit `f735fd6`):
  ubuntu, Python 3.11, installs requirements, runs `python -m pytest tests -q` on every
  push/PR with Hugging Face offline env vars (synthetic/smoke tests only, no downloads or
  real training). **147 tests passing** locally.
- Run 006 clean masked image model (`data/checkpoints/asciigpt_masked_image_001.pt`):
  460,034 params, 128 clean rows (115/13 after dropping 15 held-out face rows), 60 epochs
  cosine, best val epoch 26 (val loss 1.5725, val char 0.4800, non-space 0.4338; 164.01s).
  Clean held-out: char 0.4870, non-space 0.2115, ink F1 0.5477, blank 0.6639 (all 50),
  unseen 35: 0.4647 / 0.2016 / 0.5309 / 0.6296; argmax all 50: 0.5537 / 0.2528 / 0.5064
  / 0.7395. Clean ink F1 more than doubles vs causal run 004 (0.2623) and rises 55%
  vs baseline (0.3530), and beats historical leaked run 002 (0.4963) without overlap;
  still not readable.
- Run 007 masked text/style line-art model (`data/checkpoints/asciigpt_masked_lineart_001.pt`):
  962,722 params, 15,830/2,000 split, 40x20, 5 epochs cosine, best val epoch 3 (val loss
  2.0502, char 0.3815, non-space 0.0372; 351.93s). Held-out line-art 2,000 rows: char
  0.3994, non-space 0.0529, ink F1 0.5230, blank 0.5248 (sample decode); argmax 0.4903 /
  0.0333 / 0.3171 / 0.7577. Old causal run 005 side-by-side: 0.4228 / 0.0470 / 0.4568 /
  0.5717. Masked sample mode has higher ink F1 but lower char/blank accuracy; dense
  glyph noise, argmax mostly blank; not readable. Full report with 6 portrait + 6
  line-art actual samples: `experiments/asciigpt-masked-decoder.md`.
- Data growth (Dec 2026): accepted rows 17,973 -> 26,404 (+8,431). Image-backed rows
  143 -> 3,903 (+3,760 Pickapic pairs); clean image rows after dropping 15 held-out face
  rows 128 -> 3,888, including 2,569 clean portrait/object rows (1,688 face + 881
  general_object; old 54). Human ASCII rows added 4,671 (apehex 2,033 AGPL-3.0; Csplk
  2,500 CC BY-NC-SA 4.0; amwhoi 138 CC0 1.0), line-art text/style rows 17,830 -> 22,501.
  Pins/licences in `docs/teachers.md` §8; held-out splits untouched; data gitignored.
- Run 008 masked image v2 (`data/checkpoints/asciigpt_masked_v2_image_001.pt`): 862,274
  params, 3,888 clean rows (3,499/389), 48x24, local attention radius 1, structure loss
  0.1, blank class weight 0.5 / blank penalty 0.05, 3 epochs cosine, selected epoch 3
  (val loss 1.7394, char 0.3854, non-space 0.4049; ~808s). Held-out portrait sample:
  char 0.0459, non-space 0.0167, ink F1 0.5483, blank 0.0657; argmax 0.0451 / 0.0150 /
  0.5569 / 0.0662. Negative shape result: overdraws 1,080 ink cells vs 457 target (2.4x)
  and loses char/blank accuracy vs run 006.
- Run 009 masked line-art v2 (`data/checkpoints/asciigpt_masked_v2_lineart_001.pt`):
  1,031,714 params, 22,501 rows (20,501/2,000), 40x20, local attention radius 1,
  structure loss 0.1, blank class weight 0.5 / blank penalty 0.15, 2 epochs cosine,
  selected epoch 2 (val loss 2.4011, char 0.3734, non-space 0.0498, pad 0.6510; ~912s).
  Held-out line-art sample: char 0.3493, non-space 0.0642, ink F1 0.5762, blank 0.4267;
  argmax with blank logit margin 1.0: 0.3783 / 0.1041 / 0.6302 / 0.4355 (raw margin 0.0:
  0.4798 / 0.0433 / 0.3879 / 0.6173). Old masked argmax 0.4903 / 0.0333 / 0.3171 /
  0.7577 fails the new blank check. New eval `BlankCollapseError` check added; both
  modes still not readable. Full report + 12 actual held-out samples:
  `experiments/asciigpt-masked-decoder.md`.
- Density-balanced sampling, ink-amount/contour losses, wider decoder and text spatial latent
  (commit `b1d8c14`): image rows bucketed by target ink density (before 0/5/34/3,460 train
  rows in 0-10/10-25/25-50/>50%); sparse-weighted balanced sampling with 1,536 draws/epoch
  and max 4 row repeats gives 0/20/136/1,380 draws (sparse 1.1% -> 10.2%); `ink_amount_loss`
  (0.5), blurred-silhouette `contour_loss` (0.3), early stopping, optional text/style
  `spatial_latent_blocks`; 171 tests passing.
- Run 010 masked image v3 (`data/checkpoints/asciigpt_masked_v3_image_001.pt`): 1,263,842
  params, 3,888 clean rows (3,499/389), 48x24, D128/3L/FF256/patch dim 64, balanced draws
  1,536/epoch, 8 epochs cosine, selected epoch 8 (val loss 1.7296, char 0.4043, non-space
  0.3995, ink gap 0.0382; ~1,848s / 30.8 min CPU; early stop not triggered). Held-out
  portrait sample: char 0.3311, non-space 0.1392, ink F1 0.5554, blank 0.4608, 711.7 vs
  456.7 target ink cells (1.56x; run 008 2.37x); argmax 0.4178 / 0.1710 / 0.4938 / 0.5770,
  565.7 cells (1.24x). Still below old run 006 on char/non-space/blank; blank check passes.
- Run 011 masked line-art v3 (`data/checkpoints/asciigpt_masked_v3_lineart_001.pt`):
  1,414,050 params, 22,501 rows (20,501/2,000), 40x20, D96/2L/FF192 + 1 spatial latent block,
  4 epochs cosine, selected epoch 3 (val loss 2.5198, char 0.3777, non-space 0.0473, pad
  0.6221; epoch 4 val rose to 2.5336; ~5,332s / 88.9 min CPU). Held-out line-art sample:
  char 0.3796, non-space 0.0572, ink F1 0.5533, blank 0.4795, 433.2 vs 409.9 target ink
  cells (1.06x; old run 009 474.1/1.16x); raw argmax margin 0 passes blank check (0.6231
  blank acc, ink F1 0.3737, 305.6 cells 0.75x). 12 actual held-out samples in
  `experiments/asciigpt-masked-decoder.md`; ink amount only partly matches target; both
  modes still not readable.
- Sparse converter targets, glyph cap and shape losses (commit `d19ce2f`):
  `scripts/import_converter_targets.py` added 1,728 derived converter-target rows from
  existing images (1,669 Pickapic portrait image rows re-rendered with held-out
  `asciinet_face` settings, 41 rights-clear face + 18 rights-clear object images; 0 new
  human art rows). Image density buckets 0/9/46/3,848 -> 14/152/884/4,581; clean train
  buckets 11/133/793/4,117 (mean density 0.896 -> 0.765). Added optional decoded
  `--glyph-cap` (top N non-blank training glyphs), `continuity_loss` (0.3) and
  `glyph_class_loss` (0.2); 176 tests passing.
- Run 012 masked image v4 (`data/checkpoints/asciigpt_masked_v4_image_001.pt`):
  1,277,282 params, 5,616 clean rows (5,054/562), balanced draws 44/532/653/307, glyph cap
  12 (`#%*+-.:;=?@\``), 8 epochs cosine, selected epoch 7 (val loss 3.1058, char 0.2490,
  non-space 0.2183; ~1,537s / 25.6 min CPU). Held-out portrait sample: char 0.5386,
  non-space 0.1860, ink F1 0.5564, blank 0.7614, 423.4 vs 456.7 target ink cells (0.93x;
  run 010 1.56x), mean abs gap 169.5; argmax 0.6012 / 0.2277 / 0.5109 / 0.8346, 344.5
  cells (0.75x). Blank check passes in both modes (high blank acc watched); still not
  readable.
- Run 013 masked line-art v4 (`data/checkpoints/asciigpt_masked_v4_lineart_001.pt`):
  1,710,322 params (D112/2L/FF224 + 2 spatial latent blocks), 22,501 rows (20,501/2,000),
  glyph cap 16, continuity/glyph class losses, 3 epochs cosine, selected epoch 3 (val loss
  2.8886, char 0.3617, non-space 0.0508, pad 0.5094; ~5,402s / 90.0 min CPU). Held-out
  line-art sample: char 0.3865, non-space 0.0586, ink F1 0.5506, blank 0.4886, 425.8 vs
  409.9 target ink cells (1.04x); raw argmax 0.4834 / 0.0454 / 0.3857 / 0.6181, 311.7
  cells (0.76x). Blank check passes; 12 actual held-out samples in
  `experiments/asciigpt-masked-decoder.md`; still not readable.

## Current numbers

| item | value |
|---|---|
| tests on main | 176 passing |
| tracked baseline accepted rows | 213 (34 face, 35 general_object, 74 detailed_shading, 70 line_art) |
| local full accepted rows (incl. research-only imports) | 28,132 (3,413 face, 899 general_object, 1,319 detailed_shading, 22,501 line_art); +1,728 derived converter targets (1,669 research_only from Pickapic images, 59 rights-clear), 0 new human art rows |
| clean image rows for training | 5,616 (3,398 face, 899 general_object, 1,319 detailed_shading); 4,297 portrait/object |
| image density buckets (clean train rows) | 11 / 133 / 793 / 4,117 in 0-10 / 10-25 / 25-50 / >50%; mean density 0.765 (was 0 / 5 / 34 / 3,460, mean 0.896) |
| portrait sources / curated caption entries | 110 / 112 |
| held-out portraits / training portraits | 50 / 60 in `data/state/held_out.json` |
| held-out line art / training line art | 2,000 / 20,501 in `data/state/held_out_lineart.json` (22,501 total) |
| Pickapic accepted / imported | 6,858 / 6,858 (of 10,000 scanned); 3,760 paired with pinned Pickapic_v1 source images |
| SVE accepted / imported | 10,969 / 12,137 rows in manifest |
| ASCII-GPT run 001 | 431,439 params; 143 rows; train 2.2947 -> 1.1973; val 1.1857 -> 1.0371; char 0.7046, non-space 0.4872 |
| ASCII-GPT run 002 | 693,618 params; 143 rows; train 2.5612 -> 1.2859; val 1.2909 -> 1.0722; char 0.7026, non-space 0.5068, pad 0.9404 |
| ASCII-GPT run 003 | 1,016,034 params; 15,830/2,000 train/val; 1 epoch; train 1.3324; val 1.1806; char 0.6733, non-space 0.4577, pad 0.7685 |
| ASCII-GPT run 004 (clean image) | 690,034 params; 128 clean rows (115/13), 60 epochs cosine, selected epoch 11: train 1.2479, val 1.2760, char 0.6238, non-space 0.5177 |
| ASCII-GPT run 005 (line-art 6 epochs) | 1,016,034 params; 15,830/2,000 train/val; 6 epochs cosine, selected epoch 6: train 1.0163, val 1.0283, char 0.6888, non-space 0.4705, pad 0.9877 |
| ASCII-GPT run 006 (masked image) | 460,034 params; 128 clean rows (115/13), 60 epochs, selected epoch 26: val 1.5725, char 0.4800, non-space 0.4338 |
| ASCII-GPT run 007 (masked line-art) | 962,722 params; 15,830/2,000 split, 5 epochs, selected epoch 3: val 2.0502, char 0.3815, non-space 0.0372 |
| ASCII-GPT run 008 (masked image v2) | 862,274 params; 3,888 clean rows (3,499/389), 3 epochs, selected epoch 3: val 1.7394, char 0.3854, non-space 0.4049 |
| ASCII-GPT run 009 (masked line-art v2) | 1,031,714 params; 22,501 rows (20,501/2,000), 2 epochs, selected epoch 2: val 2.4011, char 0.3734, non-space 0.0498, pad 0.6510 |
| ASCII-GPT run 010 (masked image v3) | 1,263,842 params; 3,888 clean rows (3,499/389), 1,536 balanced draws/epoch, 8 epochs, selected epoch 8: val 1.7296, char 0.4043, non-space 0.3995 |
| ASCII-GPT run 011 (masked line-art v3) | 1,414,050 params; 22,501 rows (20,501/2,000), 4 epochs, selected epoch 3: val 2.5198, char 0.3777, non-space 0.0473, pad 0.6221 |
| ASCII-GPT run 012 (masked image v4) | 1,277,282 params; 5,616 clean rows (5,054/562), balanced draws 44/532/653/307, 8 epochs, selected epoch 7: val 3.1058, char 0.2490, non-space 0.2183 |
| ASCII-GPT run 013 (masked line-art v4) | 1,710,322 params; 22,501 rows (20,501/2,000), D112/2L/FF224 + 2 spatial blocks, 3 epochs, selected epoch 3: val 2.8886, char 0.3617, non-space 0.0508, pad 0.5094 |
| held-out portrait eval (50 / unseen 35) | baseline char 0.4651 / 0.4773, ink 0.0593 / 0.0528; improved char 0.3727 / 0.3656, ink 0.1997 / 0.1853; improved_clean no-leak char 0.4945 / 0.4729, ink 0.0480 / 0.0494, ink F1 0.2623 / 0.2796; masked_clean sample char 0.4870 / 0.4647, ink 0.2115 / 0.2016, ink F1 0.5477 / 0.5309; masked argmax char 0.5537 / 0.5216, ink 0.2528 / 0.2385, ink F1 0.5064 / 0.4753 |
| held-out line-art eval (2,000) | causal run 005 char 0.4228, ink 0.0470, ink F1 0.4568; masked run 007 sample char 0.3994, ink 0.0529, ink F1 0.5230; argmax char 0.4903, ink F1 0.3171; masked_v2 run 009 sample char 0.3493, ink 0.0642, ink F1 0.5762; argmax + margin 1.0 char 0.3783, ink 0.1041, ink F1 0.6302, blank 0.4355 |
| held-out portrait eval new run 008 | sample char 0.0459, ink 0.0167, ink F1 0.5483, blank 0.0657; argmax char 0.0451, ink 0.0150, ink F1 0.5569, blank 0.0662; generated ink 1080 vs target 457 |
| held-out portrait eval new run 010 | sample char 0.3311, ink 0.1392, ink F1 0.5554, blank 0.4608, generated ink 712 vs target 457 (1.56x); argmax char 0.4178, ink 0.1710, ink F1 0.4938, blank 0.5770, 566 vs 457 (1.24x) |
| held-out line-art eval new run 011 | sample char 0.3796, ink 0.0572, ink F1 0.5533, blank 0.4795, generated ink 433 vs target 410 (1.06x); raw argmax margin 0 char 0.4852, ink 0.0428, ink F1 0.3737, blank 0.6231 (passes blank check), 306 vs 410 (0.75x) |
| held-out portrait eval new run 012 | sample char 0.5386, ink 0.1860, ink F1 0.5564, blank 0.7614, generated ink 423 vs target 457 (0.93x), mean gap 169.5; argmax char 0.6012, ink 0.2277, ink F1 0.5109, blank 0.8346, 344 vs 457 (0.75x), gap 216.7; blank check passes |
| held-out line-art eval new run 013 | sample char 0.3865, ink 0.0586, ink F1 0.5506, blank 0.4886, generated ink 426 vs target 410 (1.04x), mean gap 99.1; raw argmax char 0.4834, ink 0.0454, ink F1 0.3857, blank 0.6181, 312 vs 410 (0.76x), gap 157.8; blank check passes |

Checkpoints and reports (all gitignored): `data/checkpoints/asciigpt_tiny_001.pt`,
`asciigpt_tiny_v2_001.pt`, `asciigpt_tiny_v2_002_clean.pt`,
`asciigpt_lineart_text_001.pt`, `asciigpt_lineart_text_002.pt`,
`asciigpt_masked_image_001.pt`, `asciigpt_masked_lineart_001.pt`,
`asciigpt_masked_v2_image_001.pt`, `asciigpt_masked_v2_lineart_001.pt`,
`asciigpt_masked_v3_image_001.pt`, `asciigpt_masked_v3_lineart_001.pt`,
`asciigpt_masked_v4_image_001.pt`, `asciigpt_masked_v4_lineart_001.pt`; reports under
`data/reports/asciigpt/001-tiny-baseline/`, `002-improved-image/`,
`003-lineart-text/`, `004-image-clean/`, `005-lineart-text-long/`,
`006-image-masked-clean/`, `007-lineart-masked/`, `008-image-masked-v2/`,
`009-lineart-masked-v2/`, `010-image-masked-v3/`, `011-lineart-masked-v3/`,
`012-image-masked-v4/`, `013-lineart-masked-v4/`, `heldout-eval/`,
`heldout-eval-clean/`, `heldout-eval-masked/`, `heldout-eval-lineart/`,
`heldout-eval-v2-portrait/`, `heldout-eval-v2-portrait-argmax/`,
`heldout-eval-v2-lineart/`, `heldout-eval-v2-lineart-argmax/`,
`heldout-eval-v2-lineart-argmax-p1/`, `heldout-eval-v3-portrait/`,
`heldout-eval-v3-portrait-argmax/`, `heldout-eval-v3-lineart/`,
`heldout-eval-v3-lineart-argmax/`, `heldout-eval-v4-portrait/`,
`heldout-eval-v4-portrait-argmax/`, `heldout-eval-v4-lineart/`,
`heldout-eval-v4-lineart-argmax/`, plus `converter_target_import.json` and old argmax
probe dirs; snapshots under `data/checkpoints/snapshots/`.

## Next

1. Image readability is still **no**. Run 012 (converter-style sparse targets, balanced
   buckets, glyph cap 12, continuity + glyph-class losses) now matches held-out portrait ink
   amount in sample mode (423 vs 457 cells, 0.93x; argmax under-draws 0.75x), and raises
   sample char acc to 0.5386 and ink F1 to 0.5564, but blank acc rose to 0.7614 sample /
   0.8346 argmax and samples are still `@` texture without readable portraits. Next: check
   spatial conditioning (radius-1 local attention, no global shape plan), sharper portrait
   captions/targets, and watch blank accuracy; keep the recorded 50-portrait split.
2. Text/style run 013 (D112/2L/FF224 + 2 spatial blocks, glyph cap 16, 3 epochs) moved sample
   char acc to 0.3865 and ink F1 0.5506, matches sample ink (426 vs 410 cells, 1.04x), but
   glyph noise remains and val loss was still falling at epoch 3. More epochs/capacity or
   image conditioning are still needed; keep the recorded 2,000-row held-out split.
3. Keep reporting ink precision/recall alongside blank accuracy so blank collapse is
   not mistaken for a win; do not tune on the held-out splits.
4. Pickapic rows stay `research_only` until Nate decides the licence; AGPL-3.0 and
   CC BY-NC-SA 4.0 human rows stay gitignored with their licences recorded; temporary
   deploy key and local SSH files are removed after the final push.
