# ASCII-GPT held-out portrait evaluation (50 portraits)

**Question.** How do the run 001 image+caption baseline and the run 002 improved model
score on the recorded 50-portrait held-out split from `data/state/held_out.json`? The
split was not used for tuning. Both models were scored with the same decode settings.

## Command and setup

```sh
HF_HOME=$PWD/.cache/hf python scripts/evaluate_asciigpt_heldout.py --rebuild-targets
```

- Held-out rows: 50 portrait source ids from `data/state/held_out.json`, with their
  curated captions from `data/sources/portraits/captions.jsonl`.
- Targets: released `asciinet_face` converter (face-aware crop, 128 columns,
  `configs/pipeline.yaml`), regenerated for all 50 and cached under
  `data/reports/asciigpt/heldout-eval/heldout_eval_rows.jsonl` (gitignored).
- Inputs to both models: the source portrait image resized to 48x24 RGB + the caption.
  Outputs are 48x24 ASCII grids decoded with the same settings: top-k temperature
  sampling, temperature 0.9, top-k 20, seed 1337, batch 4. No loss weighting or decoder
  tuning was done on the held-out scores.
- Models:
  - **baseline** = run 001 `data/checkpoints/asciigpt_tiny_001.pt`, 431,439 parameters
    (legacy 95-class head, mean-pool caption encoder).
  - **improved** = run 002 `data/checkpoints/asciigpt_tiny_v2_001.pt`, 693,618
    parameters (d_model 128, attentive caption encoder, PAD target class, 96-class
    head).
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
before the held-out file existed; both models saw the same rows, so the comparison is
matched, but the all-50 column is not a clean held-out score. The 35-portrait subset is
the cleaner check. The script records the overlap ids in `summary.json`.

## Score table (before and after)

| model | rows | char acc | non-space acc | ink F1 | blank acc |
|---|---|---|---|---|---|
| baseline (run 001) | 50 (all) | **0.4651** | 0.0593 | 0.3530 | **0.7205** |
| improved (run 002) | 50 (all) | 0.3727 | **0.1997** | **0.4963** | 0.4692 |
| baseline (run 001), unseen subset | 35 | **0.4773** | 0.0528 | 0.3380 | **0.7342** |
| improved (run 002), unseen subset | 35 | 0.3656 | **0.1853** | **0.4827** | 0.4651 |

Training validation numbers for context (same 143 rows, 129 train / 14 val):

| model | params | final val loss | val char acc | val non-space acc |
|---|---|---|---|---|
| baseline (run 001, epoch 10) | 431,439 | **1.0371** | **0.7046** | 0.4872 |
| improved (run 002, epoch 12) | 693,618 | 1.0722 | 0.7026 | **0.5068** |

## Findings

- **The improved model is not a clear win.** It is clearly better at drawing ink in the
  right cells: non-space accuracy rises from 0.0593 to 0.1997 (+0.1404) and ink F1 from
  0.3530 to 0.4963 (+0.1433). The unseen-35 subset shows the same pattern.
- **It is worse on overall cell accuracy and blank cells.** Char accuracy falls from
  0.4651 to 0.3727 and blank accuracy from 0.7205 to 0.4692. The improved model draws
  too much ink on average (about 655 generated ink cells per portrait vs 457 in the
  target and 354 for the baseline). It learned to put marks in roughly the right area
  but not which cells should stay blank.
- **Neither model produces readable portrait ASCII.** The top-k outputs are noisy glyph
  patterns; per-cell argmax collapses to a mostly blank grid because the PAD/blank class
  dominates. The image+caption library is far too small (129 training rows) and the
  model is tiny (431k-694k parameters).
- Sample pairs (first 3 held-out portraits, target and generated text) are saved out of
  git at `data/reports/asciigpt/heldout-eval/baseline_samples/` and
  `data/reports/asciigpt/heldout-eval/improved_samples/`. Raw per-model reports and
  `summary.json` are in `data/reports/asciigpt/heldout-eval/`.
- The held-out scores were read only after both models had fixed configs; no tuning or
  checkpoint selection used them. Run 002 is reported as-is, not cherry-picked.

## What to try next

- Train image+caption on much more data and a larger model; the tiny 143-row pool cannot
  support readable portraits.
- Use the text/style line-art corpus for a larger text/style model over more epochs
  (run 003 one epoch is a baseline; its samples are not readable either).
- Improve ink/blank calibration (for example a predicate or explicit occupancy head) and
  keep evaluating on the recorded split; first train without the 15 leaked accepted rows
  for a clean final number.
