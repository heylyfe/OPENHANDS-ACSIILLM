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
| baseline (run 001) | 50 (all) | **0.4651** | 0.0593 | 0.3530 | **0.7205** |
| improved (run 002) | 50 (all) | 0.3727 | **0.1997** | **0.4963** | 0.4692 |
| improved_clean (run 004, no-leak) | 50 (all) | 0.4945 | 0.0480 | 0.2623 | 0.7751 |
| baseline (run 001), unseen subset | 35 | **0.4773** | 0.0528 | 0.3380 | **0.7342** |
| improved (run 002), unseen subset | 35 | 0.3656 | **0.1853** | **0.4827** | 0.4651 |
| improved_clean (run 004, no-leak), unseen subset | 35 | 0.4729 | 0.0494 | 0.2796 | 0.7298 |

The clean run has the highest overall char accuracy and blank accuracy only because it
draws much less ink: 276 generated ink cells per portrait on all 50, versus 457 in the
target (the earlier improved model drew about 655). Its non-space accuracy and ink F1
are below the baseline and well below the leaked run 002. The historical run 002 ink
gain did not survive removing the 15 leaked portraits and selecting the checkpoint on
clean validation loss.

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

- **Spatial conditioning is the blocker.** `ImageEncoder` shrinks the image through a
  CNN and adaptive-average-pools it to one 2x3 map (a single 128-d vector), so the
  causal decoder gets no per-cell spatial layout. A 693k model fed one global image
  vector plus a caption cannot map pixels to 1,152 grid cells from 115 examples.
  Next: use image patch tokens with cross-attention (or a per-cell feature map/CNN
  upsampler) and a bigger clean image+caption pool beyond 128 rows.
- **Exposure bias/decoding.** The decoder copies its own prefix: greedy generation
  immediately collapses to `PAD`/`*` runs even on training rows, and confidence-hybrid
  decoding falls into the same trap. Next: scheduled-sampling/noisy-prefix training,
  or a non-autoregressive per-cell classification decoder (masked grid) so each cell is
  predicted from the image features without feeding previous glyphs.
- **Calibrate blank versus ink.** Keep evaluating on the recorded split; report
  per-cell precision/recall and ink counts alongside blank accuracy so blank collapse
  cannot look like a char-accuracy win.
- **Line-art text/style** has the same validation-loss improvement but blank collapse
  (run 005, 6 epochs: val loss 1.1751 -> 1.0283, pad accuracy 0.9877; confidence
  samples blank, top-k samples glyph fragments). See
  `experiments/asciigpt-baseline.md` for run 005 and the decode probes.
