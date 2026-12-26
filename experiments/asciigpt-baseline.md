# ASCII-GPT tiny baseline (run 001)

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
