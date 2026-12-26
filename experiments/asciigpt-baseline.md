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
