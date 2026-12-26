# ASCII-GPT tiny runs (001 baseline, 002 improved image, 003 text/style)

**Question.** Does the image+caption -> ASCII training loop work end to end on CPU with
real accepted dataset rows, real losses and saved samples? This is a working baseline, not
a final model and not the proposed 500M model.

## Exact command

```sh
python scripts/train_asciigpt.py --dataset data/dataset/accepted.jsonl --out data/checkpoints/asciigpt_tiny_001.pt --report-dir data/reports/asciigpt/001-tiny-baseline --preset tiny --epochs 10 --batch-size 8 --lr 0.003 --weight-decay 0.01 --seed 1337
```

Run from the repo root with the project venv. Checkpoint:
`data/checkpoints/asciigpt_tiny_001.pt` (1.7 MB, gitignored, never overwritten).
Report: `data/reports/asciigpt/001-tiny-baseline/report.md` and `report.json`
(gitignored); sample files in the same report directory.

## Setup

- Hardware: CPU, Linux-7.0.0-38-generic-x86_64-with-glibc2.39, 4 logical cores,
  PyTorch 2.16.0+cpu, Python 3.12.3, no GPU.
- Model: `tiny` preset, **431,439 parameters** (CNN image encoder +
  mean-pooled caption encoder + 2-layer causal transformer over a 48x24 ASCII grid,
  d_model=96, 4 heads, 48x24=1,152 output characters, 95 printable ASCII classes plus BOS).
- Data: `data/dataset/accepted.jsonl` image+caption rows only; **143 rows**
  (129 train / 14 val grouped by source key, seed
  1337): {'general_object': 35, 'detailed_shading': 74, 'face': 34}. Excluded 17830
  line_art rows with no source image (total accepted rows scanned: 17973).
- Caption vocabulary: 810 tokens built from training captions only.
- Loss: plain cross-entropy over all 48x24 cells, no loss weighting.
  AdamW lr 0.003, weight decay 0.01,
  batch 8, epochs 10.
- Sampling: temperature 0.9, top-k 20,
  seed 1337; greedy files are also saved for diagnosis.
- Training time: 183.13s.

## Loss curve

| epoch | train_loss | train_char_acc | val_loss | val_char_acc | val_ink_acc | seconds |
|---|---|---|---|---|---|---|
| 1 | 2.2947 | 0.486 | 1.1857 | 0.701 | 0.471 | 18.1 |
| 2 | 1.3243 | 0.618 | 1.0837 | 0.704 | 0.479 | 18.7 |
| 3 | 1.2710 | 0.619 | 1.0562 | 0.711 | 0.488 | 18.5 |
| 4 | 1.2638 | 0.614 | 1.0511 | 0.708 | 0.501 | 18.2 |
| 5 | 1.2262 | 0.629 | 1.0402 | 0.708 | 0.497 | 18.1 |
| 6 | 1.2278 | 0.620 | 1.0454 | 0.704 | 0.504 | 18.4 |
| 7 | 1.1944 | 0.633 | 1.0877 | 0.701 | 0.509 | 19.2 |
| 8 | 1.2156 | 0.628 | 1.0353 | 0.704 | 0.504 | 18.1 |
| 9 | 1.1910 | 0.637 | 1.0456 | 0.706 | 0.505 | 17.5 |
| 10 | 1.1973 | 0.630 | 1.0371 | 0.705 | 0.487 | 18.5 |

Val char accuracy (0.705) is inflated by spaces;
non-space (ink) cell accuracy is 0.487. Train loss fell
from 2.2947 to 1.1973;
val loss fell from 1.1857 to 1.0371
and plateaued after epoch 3 (small model, 129 training rows, 10 epochs).

## Samples

All sample files (target, top-k generated, greedy) are listed here:

- `object_2a530f4776` (general_object): generated `data/reports/asciigpt/001-tiny-baseline/sample_00_object_2a530f4776_generated.txt`, target `data/reports/asciigpt/001-tiny-baseline/sample_00_object_2a530f4776_target.txt`, greedy `data/reports/asciigpt/001-tiny-baseline/sample_00_object_2a530f4776_greedy.txt`
- `object_d15708197f` (general_object): generated `data/reports/asciigpt/001-tiny-baseline/sample_01_object_d15708197f_generated.txt`, target `data/reports/asciigpt/001-tiny-baseline/sample_01_object_d15708197f_target.txt`, greedy `data/reports/asciigpt/001-tiny-baseline/sample_01_object_d15708197f_greedy.txt`
- `object_a2a099538a` (general_object): generated `data/reports/asciigpt/001-tiny-baseline/sample_02_object_a2a099538a_generated.txt`, target `data/reports/asciigpt/001-tiny-baseline/sample_02_object_a2a099538a_target.txt`, greedy `data/reports/asciigpt/001-tiny-baseline/sample_02_object_a2a099538a_greedy.txt`
- `object_99c38b2583` (general_object): generated `data/reports/asciigpt/001-tiny-baseline/sample_03_object_99c38b2583_generated.txt`, target `data/reports/asciigpt/001-tiny-baseline/sample_03_object_99c38b2583_target.txt`, greedy `data/reports/asciigpt/001-tiny-baseline/sample_03_object_99c38b2583_greedy.txt`

Sample `object_2a530f4776` caption: Two young women in vintage sportswear pose on a grassy field, one in a green sweater and white skirt, the other in a blue shirt and white shorts.

Target (48x24 grid, downsampled from the accepted 128x80 artwork):

```text



                              ^`<^^%@|
 _\|||@@@@                   /|(  :`|@
 |^` `:|@@\                 @</` \^/
||\/ /^|@@@                  "`` :`\
:|| _@-||@@@                 @@`-  /
|`^ >^:@_<,`|@||\^            _   _^
,!@^,` `   -@@@@@@@^``) :`|;^,/\,       :`_>^
\/:@\|`_` _@|  |,@@@|:::-:|::             |  |`_
:!\|@||\ | /|  |@@ <^ -:::|            :::    ::
><||@\|| : \ /|||@    |:      ||      ::||: : ::
^ ``  @     `||/@@|            ::     |@>^` |<\
  |:  `    /|/@@@@@    :            |||:|,     \
  /@`    ,//@@@@@@@             ::: ! ;@^:_
 @,    ,|^@@@@@@@@@            @:::;|(`<<
 /    _|@`@@@@@@||@@    :        _|`| ,
    ^/^|@@@@@@@|||@@@                   ^ @
 ,    @@@@@@@\|||||@@                    @@@
    ||@@@@@@/||||/|@@     _              |.@
     \|^;@||||||||| <|                    ;
      <   |     .<          /             -@
                                   -    - :@@
```

Generated with top-k temperature sampling (visible but noisy, as expected for a tiny
undertrained baseline):

```text
:----------=.::.--::::::...=-........  ....
             . .     .
                 .
    :::                    : .
      |::::::::::::::::                ::
  -.
              .:.:.                            :
:.::::   .

            `----;:: .                      ::
      `.@@@@\
      ------::           -::
         :.           @@@\       :``

          @@           @@\::

        ..:                                -
                 @@|||@@@@||--:   `
           .

                                   .
 .:                                      @@@@@@@
@@@@@>`/                          ::--
       `:--                    /`
```

Greedy decoding collapsed to a uniform `=` grid on every sample (saved in
`data/reports/asciigpt/001-tiny-baseline/sample_*_greedy.txt`), so top-k sampling is the
reported sample mode. This is an exposure-bias failure of the untrained baseline, not a
claim of usable generation.

## Findings and limits

- The full loop works: dataset loading -> preprocessing -> grouped split -> forward/backward
  -> checkpoint (outside git, never overwritten) -> per-epoch and per-step loss records ->
  sample files -> report JSON/Markdown.
- It is tiny (431k parameters) and trains on the 143 image+caption accepted rows; the
  research-only line_art rows imported from SVE/Pickapic have no local source image and are
  excluded from this image-conditioned baseline.
- Greedy generation degenerates; more training, better conditioning (caption/image
  cross-attention or a masked-grid decoder), and the full accepted dataset including
  line_art (for a text-only teacher or rendering input images) are next steps.
- Smoke test: `python scripts/train_asciigpt.py --smoke --out /tmp/smoke.pt --report-dir /tmp/smoke-report`
  trains 2 epochs on a 4-sample synthetic batch; `tests/test_asciigpt_training.py` also
  covers forward/backward, KV-cache generation and the training loop.

## Run 002 - improved image+caption conditioning

**Question.** Can wider conditioning, an attentive caption encoder and an explicit padding
class fix the greedy collapse and improve non-space accuracy on the same 143 accepted
image+caption rows (129 train / 14 val, same grouped split, seed 1337)?

```sh
python scripts/train_asciigpt.py --dataset data/dataset/accepted.jsonl --out data/checkpoints/asciigpt_tiny_v2_001.pt --report-dir data/reports/asciigpt/002-improved-image --preset tiny --d-model 128 --ff 256 --caption-encoder attentive --pad-token --epochs 12 --batch-size 16 --lr 0.003 --weight-decay 0.01 --seed 1337 --sample-count 4 --decode-mode sample --sample-temperature 0.9 --sample-top-k 20
```

- Model: `tiny` preset widened to d_model=128, dim_feedforward=256, 2 layers, 4 heads;
  attentive BiGRU caption encoder with attention + mean pooling and a learned caption
  gain (softplus starts near 2.13); **693,618 parameters**. 48x24 grid.
- Padding: targets add a PAD class (id 95, 96 classes total) for cells outside the
  artwork content bounding box; PAD renders as a blank space, never as content. Plain
  cross-entropy over all cells, no loss weighting.
- Decode: default sample mode is top-k 20, temperature 0.9; `decode_mode="argmax"`
  (CLI `--decode-mode argmax`) is the per-cell argmax option. Old run 001 checkpoints
  still load strictly with the legacy 95-class head.
- Training: 12 epochs, batch 16, AdamW lr 0.003, weight decay 0.01, seed 1337, 193.95s
  on CPU. Checkpoint `data/checkpoints/asciigpt_tiny_v2_001.pt` (gitignored, never
  overwritten); report `data/reports/asciigpt/002-improved-image/report.{md,json}`.

| epoch | train_loss | train_char_acc | val_loss | val_char_acc | val_ink_acc | val_pad_acc | seconds |
|---|---|---|---|---|---|---|---|
| 1 | 2.5612 | 0.437 | 1.290907 | 0.6832 | 0.4269 | 0.9482 | 18.53 |
| 3 | 1.3807 | 0.593 | 1.169173 | 0.6954 | 0.4816 | 0.9512 | 15.28 |
| 6 | 1.3004 | 0.597 | 1.095288 | 0.7041 | 0.5034 | 0.9478 | 14.13 |
| 9 | 1.2550 | 0.626 | 1.086098 | 0.7036 | 0.4971 | 0.9504 | 16.40 |
| 12 | 1.2859 | 0.591 | 1.072174 | 0.7026 | 0.5068 | 0.9404 | 16.44 |

Final: train loss **1.2859** (2.5612 -> 1.2859), val loss **1.0722** (1.2909 ->
1.0722), val char accuracy **0.7026**, non-space accuracy **0.5068**, padding accuracy
**0.9404**. Against run 001 (val loss 1.0371, val char 0.7046, non-space 0.4872): non-space
accuracy is +0.0196, but val loss and char accuracy are slightly worse (the improved head
has an extra PAD class, so the loss is over 96 classes, not the same 95-class scale).
This is a mixed result, not a clear win.

Sample pairs are in `data/reports/asciigpt/002-improved-image/` for
`object_2a530f4776`, `object_d15708197f`, `object_a2a099538a` and `object_99c38b2583`
(each `sample_*_target.txt`, `sample_*_generated.txt`, `sample_*_greedy.txt`). Top-k
samples have more ink than run 001 and do not collapse to `=`, but they are still messy
blocks of glyphs, not readable pictures. Per-cell argmax now predicts padding correctly
(`val_pad_acc` 0.94) and therefore collapses to a mostly blank grid rather than `=`.

## Run 003 - text/style line-art training

**Question.** Can the 17,830 human line-art accepted rows (6,858 Pickapic + 10,969 SVE
+ 3 project) train without source images using only a caption and a style tag? This is
the `--mode text_style` path; image+caption mode is unchanged.

- Split: `data/state/held_out_lineart.json`, recorded like the portrait split (seed
  1337): **2,000 held out** (757 Pickapic, 1,243 SVE) and **15,830 train** (6,101
  Pickapic, 9,726 SVE, 3 project). Training refuses overlap or missing ids.
- Command (one full epoch over every training row; wall clock was 510s on CPU):

```sh
python scripts/train_asciigpt.py --mode text_style --categories line_art --split-file data/state/held_out_lineart.json --dataset data/dataset/accepted.jsonl --out data/checkpoints/asciigpt_lineart_text_001.pt --report-dir data/reports/asciigpt/003-lineart-text --preset tiny --grid-cols 40 --grid-rows 20 --d-model 64 --layers 1 --ff 128 --caption-encoder attentive --pad-token --epochs 1 --batch-size 64 --lr 0.005 --weight-decay 0.01 --seed 1337 --sample-count 4 --decode-mode sample --sample-temperature 0.9 --sample-top-k 20
```

- Model: same `AsciiGPT` class with `conditioning="text_style"` (no image encoder;
  caption vector + style embedding prefix). 40x20 grid, d_model=64, 1 layer, 4 heads,
  attentive caption encoder, PAD class, **1,016,034 parameters**; most parameters are the
  13,249-token caption embedding because SVE/Pickapic captions are very varied.
- Loss: plain cross-entropy, no weighting. Batch 64, AdamW lr 0.005, weight decay 0.01.
- Result: train loss **1.3324**, val loss **1.1806**, val char accuracy **0.6733**,
  non-space accuracy **0.4577**, padding accuracy **0.7685** (val char accuracy 0.6544
  on train batches). Checkpoint `data/checkpoints/asciigpt_lineart_text_001.pt`
  (gitignored, never overwritten); report `data/reports/asciigpt/003-lineart-text/`.

Samples are saved for `lineart_f334d85ba1`, `lineart_50a61b964c`, `lineart_f44911dbec`
and `lineart_e381ba3f4f` as target/generated/greedy text files in
`data/reports/asciigpt/003-lineart-text/`. Generated grids show sparse glyph fragments
and noise; per-cell argmax is mostly blank. They are not readable line art after one
epoch on CPU. The corpus is usable as text/style training data, but one epoch of this
small model is a baseline, not a usable generator.

## Run 004 - clean no-leak image+caption training

**Question.** With the 15 accepted face rows that overlap the recorded 50-portrait
held-out split removed (`--drop-held-out`), does the 693k architecture become readable
when trained much longer with a cosine LR schedule and best-val-loss checkpoint
selection?

```sh
python scripts/train_asciigpt.py --mode image_caption --drop-held-out \
  --dataset data/dataset/accepted.jsonl \
  --out data/checkpoints/asciigpt_tiny_v2_002_clean.pt \
  --report-dir data/reports/asciigpt/004-image-clean \
  --preset tiny --d-model 128 --ff 256 --layers 2 --caption-encoder attentive --pad-token \
  --lr-schedule cosine --min-lr-ratio 0.1 --epochs 60 --batch-size 16 \
  --lr 0.003 --weight-decay 0.01 --seed 1337 --sample-count 6 \
  --decode-mode confidence --confidence-threshold 0.6 \
  --sample-temperature 0.5 --sample-top-k 10 \
  --snapshot-dir data/checkpoints/snapshots/asciigpt_image_clean
```

- Data: `data/dataset/accepted.jsonl` image+caption rows after `--drop-held-out`
  **dropped 15 held-out face rows** (`held_out_dropped=15`, `held_out_dropped_ids` saved
  in the report): **128 clean rows** (19 face, 35 general_object, 74 detailed_shading),
  split grouped by source key into **115 train / 13 val**, seed 1337. Caption vocab is
  754 tokens (vs 810 before dropping the 15 rows).
- Model: same `tiny` widening as run 002 (48x24 grid, d_model=128, 2 layers, 4 heads,
  ff=256, attentive BiGRU caption encoder, PAD target class); **690,034 parameters**
  (the difference from run 002's 693,618 is the smaller clean caption vocabulary).
- Training: 60 epochs, batch 16, AdamW lr 0.003, weight decay 0.01, cosine schedule to
  0.0003 (`min_lr_ratio=0.1`), seed 1337. Per-epoch snapshots saved under
  `data/checkpoints/snapshots/asciigpt_image_clean/`; best validation-loss state chosen
  as the final checkpoint (`selected_epoch=11`, val loss 1.275982). Total training
  time was 1400.96s (~23.3 min) on CPU; report `data/reports/asciigpt/004-image-clean/`.

| epoch | lr | train_loss | val_loss | val_char_acc | val_ink_acc | val_pad_acc | seconds |
|---|---|---|---|---|---|---|---|
| 1 | 0.003000 | 2.6669 | 1.523735 | 0.6076 | 0.4908 | 0.9441 | 26.70 |
| 5 | 0.002971 | 1.2677 | 1.300839 | 0.6245 | 0.5298 | 0.9402 | 31.84 |
| 10 | 0.002853 | 1.2631 | 1.286718 | 0.6261 | 0.5239 | 0.9364 | 23.13 |
| **11 (selected)** | 0.002819 | 1.2479 | **1.275982** | 0.6238 | 0.5177 | 0.9412 | 21.39 |
| 20 | 0.002385 | 1.2083 | 1.288683 | 0.6171 | 0.5156 | 0.9286 | 17.79 |
| 40 | 0.001037 | 1.1197 | 1.318031 | 0.6015 | 0.4984 | 0.9585 | 22.81 |
| 60 | 0.000302 | 1.0434 | 1.364241 | 0.5785 | 0.4653 | 0.9248 | 21.82 |

- Val loss rose after epoch 11 while train loss kept falling; best-val selection used
  epoch 11. The clean held-out evaluation is in `experiments/asciigpt-heldout-eval.md`:
  char 0.4945, non-space 0.0480, ink F1 0.2623, blank 0.7751 (unseen 35: 0.4729 /
  0.0494 / 0.2796 / 0.7298). It is blank-dominated and not readable.
- The 6 report samples (validation rows) are in `data/reports/asciigpt/004-image-clean/`
  (`sample_*_target.txt`, `sample_*_generated.txt`, `sample_*_greedy.txt`). With the
  report's confidence-hybrid decode (threshold 0.6, temperature 0.5, top-k 10):
  **5 of 6 generated grids are blank** and 1 (shading) is a solid `*` grid. Greedy is
  blank on 5 of 6 for the same reason. Additional decode probes on the same checkpoint:
  sample mode (temperature 0.9, top-k 20) gives noisy `@`/`|` blocks on all 6 (unreadable);
  confidence thresholds 0.85/0.90/0.95 still give 5/6 blank; threshold 0.99 with
  temperature 1.0/top-k 30 gives non-blank noisy blocks but still no recognizable
  person/object. Per-cell teacher-forced argmax suggests the model has some local
  spatially varying signal, but autoregressive decoding copies its own PAD/`*` prefix
  and never recovers.

## Run 005 - line-art text/style for 6 epochs

**Question.** Does the 40x20 text/style line-art model (1,016,034 parameters) improve
with 6 epochs on the 15,830 recorded training rows, cosine LR schedule and best
validation-loss checkpoint selection?

```sh
python scripts/train_asciigpt.py --mode text_style --categories line_art \
  --split-file data/state/held_out_lineart.json \
  --dataset data/dataset/accepted.jsonl \
  --out data/checkpoints/asciigpt_lineart_text_002.pt \
  --report-dir data/reports/asciigpt/005-lineart-text-long \
  --preset tiny --grid-cols 40 --grid-rows 20 --d-model 64 --layers 1 --ff 128 \
  --caption-encoder attentive --pad-token \
  --lr-schedule cosine --min-lr-ratio 0.1 --epochs 6 --batch-size 64 \
  --lr 0.005 --weight-decay 0.01 --seed 1337 --sample-count 6 \
  --decode-mode confidence --confidence-threshold 0.6 \
  --sample-temperature 0.5 --sample-top-k 10 \
  --snapshot-dir data/checkpoints/snapshots/asciigpt_lineart_long \
  --resume-from data/checkpoints/snapshots/asciigpt_lineart_long/asciigpt_lineart_text_002_epoch_01.pt
```

- Data: recorded split `data/state/held_out_lineart.json`, **15,830 train / 2,000 val**
  (17,830 line_art rows total). Imported Pickapic rows remain `research_only`.
- Model: 1,016,034 params, 40x20 grid, d_model 64, 1 layer, 4 heads, ff 128, attentive
  caption encoder, PAD class, style vocab `{'line_art': 0}`, caption vocab 13,249.
  Batch 64, AdamW lr 0.005, weight decay 0.01, cosine to 0.0005, seed 1337.
- Speed/resume note: epoch 1 ran before the fused causal attention change (commit
  `f28df2f`) and took **1047.07s**. Epoch 2 was interrupted after ~2 min and training
  was resumed from the saved `epoch_01.pt` snapshot with the fused SDPA training path
  (same config/vocab/optimizer/scheduler state); epochs 2-6 then took **137.21s,
  126.15s, 131.26s, 134.50s, 139.85s**. Total training time across the two processes
  was 1716.04s (~28.6 min); the resumed process's report `elapsed_seconds` is 669.11s.
  Checkpoint `data/checkpoints/asciigpt_lineart_text_002.pt` (gitignored), report
  `data/reports/asciigpt/005-lineart-text-long/`.

| epoch | lr | train_loss | val_loss | val_char_acc | val_ink_acc | val_pad_acc | seconds |
|---|---|---|---|---|---|---|---|
| 1 | 0.005000 | 1.3269 | 1.175102 | 0.6729 | 0.4569 | 0.7695 | 1047.07 |
| 2 | 0.004699 | 1.1321 | 1.103854 | 0.6774 | 0.4554 | 0.9341 | 137.21 |
| 3 | 0.003875 | 1.0702 | 1.062740 | 0.6830 | 0.4700 | 0.9815 | 126.15 |
| 4 | 0.002750 | 1.0401 | 1.042294 | 0.6866 | 0.4672 | 0.9830 | 131.26 |
| 5 | 0.001625 | 1.0245 | 1.032693 | 0.6881 | 0.4693 | 0.9875 | 134.50 |
| **6 (selected)** | 0.000801 | 1.0163 | **1.028269** | **0.6888** | **0.4705** | **0.9877** | 139.85 |

- Val loss fell every epoch and was best at epoch 6, so the final checkpoint is the
  epoch-6 best state. Train loss 1.3269 -> 1.0163; val loss 1.1751 -> 1.0283; val char
  accuracy 0.6888, non-space 0.4705, pad accuracy 0.9877 (padding increased sharply
  from epoch 1's 0.7695 once the model learned the blank background).
- Held-out line-art evaluation (2,000 recorded rows, sample decode top-k 0.9/20, seed
  1337): char 0.4228, non-space 0.0470, ink F1 0.4568, blank 0.5717; generated 352.6
  ink cells vs 409.9 target. Still unreadable; table in
  [asciigpt-masked-decoder.md](asciigpt-masked-decoder.md).
- Samples (6 validation rows: castle, ghost, angel, pelican, bison, skier) are in
  `data/reports/asciigpt/005-lineart-text-long/`. With the report's confidence-hybrid
  decode (threshold 0.6, temperature 0.5, top-k 10), **all 6 generated grids are
  blank** (greedy is blank too). Decode probes on the same checkpoint: confidence
  thresholds 0.85/0.95/0.98/0.99 with low temperature remain blank or nearly blank
  (pad probability is very high); sample mode temperature 0.9/top-k 20 gives sparse
  glyph fragments on 5 of 6 samples (0-518 non-space cells) but does not form a
  recognizable castle, ghost, angel, pelican, bison or skier; threshold 0.99 with
  temperature 1.0/top-k 30 gives noisier shapes, still unreadable. The model learned
  the blank background and caption-conditioned glyph texture, not the requested
  drawing.

## Training-loop changes added for runs 004/005

- `--lr-schedule {constant,cosine,plateau}`, `--min-lr-ratio`, `--snapshot-dir`,
  `--resume-from`, `--decode-mode confidence`, `--confidence-threshold`; best
  validation-loss state is selected for the final checkpoint and samples
  (`selection.best_epoch`, `best_val_loss`, `selected_epoch` in the checkpoint).
- Per-epoch snapshots include model/optimizer/scheduler state, history, best state,
  vocab and config; names include the output stem and epoch, and existing snapshots
  are never overwritten (`FileExistsError`). Resume validates config/vocab and rejects
  a snapshot already at or past the target epoch count.
- Fused causal attention (`F.scaled_dot_product_attention` with `is_causal`) on the
  training/prefill path avoids the seq x seq score matrix; cached single-token decode
  keeps the manual path. A test checks streamed KV-cache output matches the fused path
  and that future tokens do not affect earlier positions.

## Runs 006/007 - masked per-cell decoder

Per-cell masked decoder with local image patch cross-attention, matched crop/grayscale
preprocessing and style conditioning are implemented in commits `9d012e8`, `558fa19`,
`ce6667a`. Run 006 is a clean image model (**460,034 params**, 128 rows after
`--drop-held-out`, 60 epochs, best val epoch 26 val loss 1.5725); run 007 is the masked
text/style line-art model (**962,722 params**, 15,830/2,000 split, 5 epochs, best val
epoch 3 val loss 2.0502). Clean held-out portrait results: run 006 char 0.4870, non-space
0.2115, ink F1 0.5477, blank 0.6639 (baseline 0.4651 / 0.0593 / 0.3530 / 0.7205; clean
causal run 004 0.4945 / 0.0480 / 0.2623 / 0.7751); argmax char 0.5537, non-space 0.2528,
ink F1 0.5064. Line-art held-out: old causal run 005 char 0.4228, non-space 0.0470, ink
F1 0.4568; new masked run 007 char 0.3994, non-space 0.0529, ink F1 0.5230. Neither
mode is readable yet. Full commands, tables and 12 actual generated samples are in
[asciigpt-masked-decoder.md](asciigpt-masked-decoder.md).
