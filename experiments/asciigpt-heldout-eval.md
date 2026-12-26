# ASCII-GPT held-out portrait evaluation (50 portraits)

**Question.** How do the run 001 image+caption baseline, the run 002 improved model and
the run 004 clean no-leak model score on the recorded 50-portrait held-out split from
`data/state/held_out.json`? The split was not used for tuning. All models were scored
with the same decode settings.

## Command and setup

```sh
# Original baseline/improved reports (already cached targets):
HF_HOME=$PWD/.cache/hf python scripts/evaluate_asciigpt_heldout.py --rebuild-targets

# Clean no-leak run 004 checkpoint, same decode settings:
python scripts/evaluate_asciigpt_heldout.py \
  --checkpoint improved_clean=data/checkpoints/asciigpt_tiny_v2_002_clean.pt \
  --out-dir data/reports/asciigpt/heldout-eval-clean \
  --decode-mode sample --temperature 0.9 --top-k 20 --seed 1337
```

- Held-out rows: 50 portrait source ids from `data/state/held_out.json`, with their
  curated captions from `data/sources/portraits/captions.jsonl`.
- Targets: released `asciinet_face` converter (face-aware crop, 128 columns,
  `configs/pipeline.yaml`), regenerated for all 50 and cached under
  `data/reports/asciigpt/heldout-eval/heldout_eval_rows.jsonl` (gitignored).
- Inputs to the image models: the source portrait image resized to 48x24 RGB + the
  caption. Outputs are 48x24 ASCII grids decoded with the same settings: top-k
  temperature sampling, temperature 0.9, top-k 20, seed 1337, batch 4. No loss
  weighting or decoder tuning was done on the held-out scores.
- Models:
  - **baseline** = run 001 `data/checkpoints/asciigpt_tiny_001.pt`, 431,439 parameters
    (legacy 95-class head, mean-pool caption encoder).
  - **improved** = run 002 `data/checkpoints/asciigpt_tiny_v2_001.pt`, 693,618
    parameters (d_model 128, attentive caption encoder, PAD target class, 96-class
    head; historical 143-row training set that still included the 15 leaked portraits).
  - **improved_clean** = run 004 `data/checkpoints/asciigpt_tiny_v2_002_clean.pt`,
    **690,034 parameters** (same architecture/config as improved; caption vocab 754
    tokens because the 15 held-out face rows were dropped), trained on **128 clean
    image rows** (115 train / 13 val) with `--drop-held-out`, 60 epochs, cosine LR
    0.003 -> 0.0003, best validation-loss epoch selected (epoch 11, val loss
    1.275982). The clean checkpoint never saw any of the 50 held-out portraits.
- Metrics compare the decoded grid with the resampled target grid cell by cell:
  `char_acc` = exact cell match over all 48x24 cells; `non-space acc` = exact match on
  target non-space cells; `ink F1` = binary overlap of non-space positions; `blank acc`
  = fraction of target blank cells left blank.

## Historical training overlap (important caveat)

The recorded 50-portrait split was added after the first accepted image+caption rows
were built. **15 of the 50 held-out portraits appear as accepted face rows** in
`data/dataset/accepted.jsonl` (the 34 accepted face rows), so both run 001 and run 002
trained on the same 143 image+caption rows that include those 15 portraits. The
remaining **35 portraits were unseen** by both models. This is historical leakage from
before the held-out file existed; the 35-portrait subset is the cleaner check for those
two runs. The script records the overlap ids in `summary.json`.

Run 004 is the clean follow-up: its image-mode training refuses matched held-out rows
unless `--drop-held-out` is passed, and run 004 used `--drop-held-out` to drop all 15
matched accepted rows (143 -> 128 rows). So for `improved_clean`, the all-50 column is a
true no-leak score, and the unseen-35 subset is still shown for direct comparison with
the earlier rows.

## Score table (before and after; clean rows added)

| model | rows | char acc | non-space acc | ink F1 | blank acc |
|---|---|---|---|---|---|
| baseline (run 001) | 50 (all) | 0.4651 | 0.0593 | 0.3530 | 0.7205 |
| improved (run 002) | 50 (all) | 0.3727 | 0.1997 | 0.4963 | 0.4692 |
| improved_clean (run 004, no-leak) | 50 (all) | 0.4945 | 0.0480 | 0.2623 | 0.7751 |
| **masked_clean (run 006, no-leak, sample)** | 50 (all) | 0.4870 | **0.2115** | **0.5477** | 0.6639 |
| masked_clean (run 006, no-leak, argmax) | 50 (all) | **0.5537** | 0.2528 | 0.5064 | **0.7395** |
| baseline (run 001), unseen subset | 35 | **0.4773** | 0.0528 | 0.3380 | **0.7342** |
| improved (run 002), unseen subset | 35 | 0.3656 | 0.1853 | 0.4827 | 0.4651 |
| improved_clean (run 004, no-leak), unseen subset | 35 | 0.4729 | 0.0494 | 0.2796 | 0.7298 |
| **masked_clean (run 006, no-leak, sample), unseen** | 35 | 0.4647 | **0.2016** | **0.5309** | 0.6296 |
| masked_clean (run 006, no-leak, argmax), unseen | 35 | **0.5216** | 0.2385 | 0.4753 | 0.6933 |

The clean causal run 004 has high char/blank accuracy only because it draws much less
ink: 276 generated ink cells per portrait on all 50, versus 457 in the target. The new
masked decoder run 006 (460,034 params, per-cell queries + local 3x3-patch
cross-attention, matched crop/grayscale + style token) improves clean no-leak ink
placement clearly: sample-mode ink F1 0.5477 vs baseline 0.3530 (+0.1947) and clean run
004 0.2623 (+0.2854); non-space accuracy 0.2115 vs 0.0593 / 0.0480. It also beats the
historical leaked run 002 ink F1 (0.4963) and non-space accuracy (0.1997) without seeing
any held-out portrait. The gain repeats on the 35 unseen portraits (ink F1 0.5309,
non-space 0.2016). Sample-mode all-50 char accuracy 0.4870 is above baseline 0.4651 but
slightly below clean run 004's 0.4945; unseen-35 char 0.4647 is slightly below baseline
0.4773. Argmax has the best char/blank scores (0.5537 / 0.7395 all 50) because it draws
cleaner blank background, while sample mode has the highest ink F1.

## Line-art held-out evaluation (2,000 recorded rows)

Same top-k decode (temperature 0.9, top-k 20, seed 1337) on the recorded
`data/state/held_out_lineart.json` split:

| model | rows | char acc | non-space acc | ink F1 | blank acc |
|---|---|---|---|---|---|
| lineart_causal (run 005, old baseline) | 2000 | **0.4228** | 0.0470 | 0.4568 | **0.5717** |
| lineart_masked (run 007, new, sample) | 2000 | 0.3994 | **0.0529** | **0.5230** | 0.5248 |
| lineart_masked (run 007, new, argmax) | 2000 | 0.4903 | 0.0333 | 0.3171 | 0.7577 |

The new masked text/style model has higher sample-mode ink F1 (+0.0662) and non-space
accuracy (+0.0059) but lower char accuracy (-0.0234) and blank accuracy (-0.0469);
argmax is mostly blank. Neither the old causal fragments nor the new dense glyph noise
is readable line art. Full commands and 12 actual samples are in
[asciigpt-masked-decoder.md](asciigpt-masked-decoder.md).

Training validation numbers for context (note the clean split is different):

| model | params | selected epoch | val loss | val char acc | val non-space acc |
|---|---|---|---|---|---|
| baseline (run 001) | 431,439 | 10 (last) | **1.0371** | **0.7046** | 0.4872 |
| improved (run 002) | 693,618 | 12 (last) | 1.0722 | 0.7026 | **0.5068** |
| improved_clean (run 004, 115/13 clean split) | 690,034 | 11 (best val) | 1.2760 | 0.6238 | 0.5177 |

## Findings

- **The improved run 002 is not a clear win.** On its historical split it is clearly
  better at drawing ink in the right cells: non-space accuracy rises from 0.0593 to
  0.1997 (+0.1404) and ink F1 from 0.3530 to 0.4963 (+0.1433). It is worse on overall
  cell accuracy and blank cells: char accuracy falls from 0.4651 to 0.3727 and blank
  accuracy from 0.7205 to 0.4692 (about 655 generated ink cells per portrait vs 457 in
  the target and 354 for the baseline).
- **The clean no-leak run 004 moves the other way.** With the 15 leaked portraits
  removed and 60 cosine-scheduled epochs, validation loss was best at epoch 11
  (1.2760) and then worsened to 1.3642 by epoch 60 while training loss fell from
  1.2479 to 1.0434: the model overfits the 115 clean training rows. On the true clean
  held-out split it scores char 0.4945, non-space 0.0480, ink F1 0.2623, blank 0.7751
  (unseen 35: 0.4729 / 0.0494 / 0.2796 / 0.7298). It learned to leave most of the grid
  blank; the apparent char/blank lead is blank collapse, not readable drawing.
- **No model produces readable portrait ASCII.** The top-k outputs are noisy glyph
  blocks; per-cell argmax and the confidence-hybrid decode (argmax on cells with
  softmax confidence >= 0.6, low-temperature sample elsewhere) collapse to mostly
  blank grids because the PAD/blank class dominates. Run 004's generated samples:
  5 of 6 confidence-hybrid samples are blank and 1 is a solid `*` grid; sample-mode
  top-k outputs are blocks of `@`/`|`-like noise, not a person. Neither model is
  readable.
- **Masked decoder follow-up (run 006) lifts clean held-out ink F1** from 0.2623 to
  0.5477 (more than doubles vs clean causal run 004) and from 0.3530 to 0.5477 (+55%
  vs baseline) with per-cell queries and local 3x3-patch cross-attention, and beats the
  historical leaked run 002 on ink F1 and non-space accuracy without any held-out
  overlap. It is still **not readable**: the actual held-out samples are abstract glyph
  blocks/silhouettes.
  Text/style masked run 007 also trains/evaluates but is blank-biased/unreadable. See
  [asciigpt-masked-decoder.md](asciigpt-masked-decoder.md).
- Sample pairs (first 3 held-out portraits, target and generated text) are saved out of
  git at `data/reports/asciigpt/heldout-eval/baseline_samples/`,
  `data/reports/asciigpt/heldout-eval/improved_samples/` and
  `data/reports/asciigpt/heldout-eval-clean/improved_clean_samples/`. Raw per-model
  reports and `summary.json` are in `data/reports/asciigpt/heldout-eval/` and
  `data/reports/asciigpt/heldout-eval-clean/`.
- The held-out scores were read only after models had fixed configs; no tuning or
  checkpoint selection used them. Run 002 and run 004 are reported as-is, not
  cherry-picked. Run 004's sample files are under
  `data/reports/asciigpt/004-image-clean/` (6 validation rows, target vs generated
  pasted in the hand-off note).

## What to try next

- **Spatial conditioning is now implemented (run 006).** `PatchEncoder` (Conv2d 3x3
  patches) + per-cell masked queries attend only to local patches (`patch_window=1`),
  with no global pooling, matched crop/grayscale input and a category style token. This
  is the best clean image model so far on held-out ink F1/non-space accuracy, but still
  not readable. Remaining image gaps: a clean image+caption pool beyond 128 rows, more
  decoder capacity (or local cell self-attention to coordinate strokes), and better
  glyph/contour losses or teachers. Do not tune on the held-out portraits.
- **Exposure bias is fixed by the masked decoder, but layout is still crude.** The
  per-cell decoder does not copy a PAD prefix; argmax now draws cleaner blank
  background and silhouettes, yet the generated grids remain abstract glyph blocks.
- **Calibrate blank versus ink.** Keep evaluating on the recorded split; report
  non-space accuracy, ink F1 and ink counts alongside blank accuracy so blank collapse
  cannot look like a char-accuracy win.
- **Line-art text/style masked run 007 is a negative result.** It trains/evaluates but
  underfits (val loss 2.0502 vs causal run 005 1.0283; argmax blank; sample mode dense
  glyph noise) because 800 independent cell queries conditioned only on a caption have
  no image or prefix context. Needs a spatial latent/self-attention, larger capacity or
  an anti-blank-collapse autoregressive recipe; keep the recorded 2,000-row split for
  honest checks.
