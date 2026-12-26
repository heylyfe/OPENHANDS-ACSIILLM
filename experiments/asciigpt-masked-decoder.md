# ASCII-GPT masked per-cell decoder with local image patch cross-attention

**Question.** The earlier tiny ASCII-GPT models pooled the whole image through a CNN into
one vector, so no output cell knew what belonged at its own grid position. Does replacing
that global vector with a per-cell masked decoder plus local image-patch cross-attention
fix ink placement on the recorded held-out portrait and line-art splits, and does either
mode become readable?

## What changed

- **Per-cell masked decoder** (`decoder="masked_cell"`, default for new configs and the
  CLI `--decoder masked_cell`). Every one of the 48x24 image cells (40x20 for line art)
  has its own query from its row and column position and predicts its own character in
  parallel; logits do not depend on the target grid. The legacy `causal` decoder stays
  available; old checkpoints whose config payload has no `decoder` field load as `causal`
  and keep loading strictly.
- **Local image patch cross-attention, no global pooling.** The image path uses
  `PatchEncoder` (Conv2d patchify, `patch_size=3`, `patch_dim=48`) to produce patch
  tokens from the 48x24 input. Caption tokens and an optional style token join them in the
  cross-attention memory. A registered `local_patch_mask` lets each cell at `(y, x)`
  attend only to patches inside a `patch_window=1` window around the patch that contains
  its own location (3x3 patches = 9x9 input cells). There is no global image vector.
- **Both modes use the masked decoder.** `image_caption` uses local image patches +
  caption + style token; `text_style` uses caption + style token and no image. Both train
  and both are evaluable (`scripts/evaluate_asciigpt_heldout.py --task portrait|lineart`).
- **Image preprocessing `matched`** (default for new runs): apply the converter's stored
  crop box (`provenance.crop.crop_box`) and grayscale, so the model input has the same
  geometry as the ASCII target. Legacy checkpoints infer `image_preprocessing="legacy"`
  (raw RGB resized), so their held-out scores stay comparable; the old checkpoints were
  not modified.
- **Style token for masked image runs** comes from the category: `portrait` (face, 19
  rows), `object` (general_object, 35 rows), `shading` (detailed_shading, 74 rows).
  Text/style uses `line_art`. Old causal image checkpoints have `style_embedding=None` and
  ignore styles.
- **CI:** `.github/workflows/tests.yml` (ubuntu, Python 3.11) installs requirements and
  runs `python -m pytest tests -q` on every push and pull request with Hugging Face offline
  env vars; tests use synthetic/smoke inputs only (no downloads, no real training). Local
  suite: **147 passing**.

## Commands

```sh
# Run 006: clean masked image model, 128 rows after dropping the 15 held-out face rows
python scripts/train_asciigpt.py --mode image_caption --decoder masked_cell \
  --drop-held-out --dataset data/dataset/accepted.jsonl \
  --out data/checkpoints/asciigpt_masked_image_001.pt \
  --report-dir data/reports/asciigpt/006-image-masked-clean \
  --preset tiny --d-model 128 --ff 256 --layers 2 --caption-encoder attentive \
  --pad-token --patch-size 3 --patch-dim 48 --patch-window 1 \
  --image-preprocessing matched --lr-schedule cosine --min-lr-ratio 0.1 \
  --epochs 60 --batch-size 16 --lr 0.003 --weight-decay 0.01 --seed 1337 \
  --sample-count 8 --decode-mode argmax

# Run 007: masked text/style line-art model on the recorded split
python scripts/train_asciigpt.py --mode text_style --decoder masked_cell \
  --categories line_art --split-file data/state/held_out_lineart.json \
  --dataset data/dataset/accepted.jsonl \
  --out data/checkpoints/asciigpt_masked_lineart_001.pt \
  --report-dir data/reports/asciigpt/007-lineart-masked \
  --preset tiny --grid-cols 40 --grid-rows 20 --d-model 64 --layers 1 --ff 128 \
  --caption-encoder attentive --pad-token --image-preprocessing matched \
  --lr-schedule cosine --min-lr-ratio 0.1 --epochs 5 --batch-size 64 \
  --lr 0.005 --weight-decay 0.01 --seed 1337 --sample-count 8 --decode-mode argmax

# Held-out checks, identical sample decode for old and new checkpoints
python scripts/evaluate_asciigpt_heldout.py \
  --checkpoint baseline=data/checkpoints/asciigpt_tiny_001.pt \
  --checkpoint improved=data/checkpoints/asciigpt_tiny_v2_001.pt \
  --checkpoint improved_clean=data/checkpoints/asciigpt_tiny_v2_002_clean.pt \
  --checkpoint masked_clean=data/checkpoints/asciigpt_masked_image_001.pt \
  --out-dir data/reports/asciigpt/heldout-eval-masked \
  --decode-mode sample --temperature 0.9 --top-k 20 --seed 1337

python scripts/evaluate_asciigpt_heldout.py --task lineart \
  --checkpoint lineart_causal=data/checkpoints/asciigpt_lineart_text_002.pt \
  --checkpoint lineart_masked=data/checkpoints/asciigpt_masked_lineart_001.pt \
  --out-dir data/reports/asciigpt/heldout-eval-lineart \
  --decode-mode sample --temperature 0.9 --top-k 20 --seed 1337 --batch-size 64

# Extra per-cell argmax probes
python scripts/evaluate_asciigpt_heldout.py \
  --checkpoint masked_clean=data/checkpoints/asciigpt_masked_image_001.pt \
  --out-dir data/reports/asciigpt/heldout-eval-masked-argmax \
  --decode-mode argmax --seed 1337
python scripts/evaluate_asciigpt_heldout.py --task lineart \
  --checkpoint lineart_masked=data/checkpoints/asciigpt_masked_lineart_001.pt \
  --out-dir data/reports/asciigpt/heldout-eval-lineart-argmax \
  --decode-mode argmax --seed 1337
```

The held-out rows are the recorded split files (`data/state/held_out.json`, 50 portraits;
`data/state/held_out_lineart.json`, 2,000 line-art rows). Targets for portraits are the
recorded cached `asciinet_face` outputs; line-art targets are the human `ascii_output`
grids from accepted rows. No held-out rows were added to training: run 006 used
`--drop-held-out` (128 clean image rows: 115 train / 13 val), and run 007 used the
recorded line-art split (15,830 train / 2,000 val). Reports, checkpoints and raw sample
files stay out of git.

## Training runs

### Run 006 - clean masked image model

- **460,034 parameters** (PatchEncoder 3x3 patches, d_model 128, 2 layers, 4 heads,
  attentive caption encoder, PAD target class, style vocab `{'object': 0, 'portrait': 1,
  'shading': 2}`). 128 clean rows after dropping 15 held-out face rows (19 face, 35
  general_object, 74 detailed_shading; **115 train / 13 val**).
- 60 epochs, batch 16, AdamW lr 0.003 cosine to 0.0003, seed 1337, **164.01s** on CPU.
  Best validation-loss checkpoint was epoch **26** (val loss 1.5725). Val loss is higher
  than the causal run 004's 1.2760 because independent exact-glyph classification is
  harder than next-glyph prediction given the true prefix; compare decoder methods on the
  held-out cell metrics below, not on validation loss across decoders.

| epoch | train_loss | val_loss | val_char_acc | val_ink_acc | val_pad_acc | seconds |
|---|---|---|---|---|---|---|
| 1 | 3.2275 | 2.611782 | 0.2264 | 0.0000 | 0.0000 | 2.94 |
| 4 | 2.1869 | 1.909694 | 0.3613 | 0.2170 | 0.1099 | 3.04 |
| 10 | 1.6443 | 1.748204 | 0.3789 | 0.3616 | 0.3558 | 2.96 |
| 16 | 1.4663 | 1.645856 | 0.4430 | 0.4028 | 0.2353 | 2.95 |
| **26 (selected)** | 1.2896 | **1.572484** | 0.4800 | 0.4338 | 0.2141 | 2.85 |
| 40 | 1.1873 | 1.578953 | 0.4971 | 0.4924 | 0.2700 | 2.74 |
| 60 | 1.0784 | 1.703910 | 0.4854 | 0.4996 | 0.1475 | 2.37 |

- The PAD accuracy is noisy because PAD and space both render as blank and the model
  uses both symbols for background; cell metrics below treat PAD as blank. Report:
  `data/reports/asciigpt/006-image-masked-clean/report.{md,json}`; checkpoint
  `data/checkpoints/asciigpt_masked_image_001.pt` (gitignored).

### Run 007 - masked text/style line-art model

- **962,722 parameters** (40x20 grid, d_model 64, 1 layer, 4 heads, attentive caption
  encoder, PAD target class, style vocab `{'line_art': 0}`, caption vocab 13,249).
  15,830 train / 2,000 val from the recorded line-art split.
- 5 epochs, batch 64, lr 0.005 cosine to 0.0005, seed 1337, **351.93s** on CPU; best
  validation-loss epoch 3 (val loss 2.0502).

| epoch | train_loss | val_loss | val_char_acc | val_ink_acc | val_pad_acc | seconds |
|---|---|---|---|---|---|---|
| 1 | 2.2325 | 2.074744 | 0.3736 | 0.0310 | 0.6282 | 64.00 |
| 2 | 2.0587 | 2.053467 | 0.3784 | 0.0341 | 0.6271 | 75.40 |
| **3 (selected)** | 2.0041 | **2.050248** | 0.3815 | 0.0372 | 0.5955 | 76.97 |
| 4 | 1.9601 | 2.072345 | 0.3796 | 0.0384 | 0.5867 | 72.07 |
| 5 | 1.9222 | 2.080028 | 0.3828 | 0.0328 | 0.6082 | 63.50 |

- This run is much worse than the causal run 005 in teacher-forced validation (val loss
  2.0502 vs 1.0283; val char 0.3815 vs 0.6888). With no image and no previous-cell
  prefix, 800 independent cell queries conditioned only on a caption underfit and
  mostly predict blank/background; argmax on the validation report samples is all blank.
  Report: `data/reports/asciigpt/007-lineart-masked/report.{md,json}`; checkpoint
  `data/checkpoints/asciigpt_masked_lineart_001.pt` (gitignored).

## Held-out score tables

### Portrait held-out (50 recorded portraits / 35 unseen subset)

Sample decode is top-k temperature sampling (temperature 0.9, top-k 20, seed 1337) for
every model, the same setting as the earlier held-out report. `non-space acc` is exact
match on target non-blank cells (`ink_acc` in script output); `ink F1` is binary
overlap of non-blank cells; `blank acc` is fraction of target blank cells left blank.

| model | rows | char acc | non-space acc | ink F1 | blank acc |
|---|---|---|---|---|---|
| baseline (run 001) | 50 (all) | 0.4651 | 0.0593 | 0.3530 | 0.7205 |
| improved (run 002, historical leakage) | 50 (all) | 0.3727 | 0.1997 | 0.4963 | 0.4692 |
| improved_clean (run 004, no leak) | 50 (all) | 0.4945 | 0.0480 | 0.2623 | 0.7751 |
| **masked_clean (run 006, no leak, sample)** | 50 (all) | 0.4870 | **0.2115** | **0.5477** | 0.6639 |
| masked_clean (run 006, no leak, argmax) | 50 (all) | **0.5537** | 0.2528 | 0.5064 | **0.7395** |
| baseline (run 001), unseen subset | 35 | **0.4773** | 0.0528 | 0.3380 | **0.7342** |
| improved (run 002), unseen subset | 35 | 0.3656 | 0.1853 | 0.4827 | 0.4651 |
| improved_clean (run 004, no leak), unseen subset | 35 | 0.4729 | 0.0494 | 0.2796 | 0.7298 |
| **masked_clean (run 006, no leak, sample), unseen** | 35 | 0.4647 | **0.2016** | **0.5309** | 0.6296 |
| masked_clean (run 006, no leak, argmax), unseen | 35 | **0.5216** | 0.2385 | 0.4753 | 0.6933 |

- On the clean all-50 split, run 006 raises ink F1 from 0.3530 (baseline) and 0.2623
  (clean causal run 004) to **0.5477**, and non-space accuracy from 0.0593 / 0.0480 to
  **0.2115**. It also beats the historical leaked run 002 ink F1 (0.4963) and non-space
  accuracy (0.1997) without touching the held-out portraits. The gain repeats on the 35
  unseen portraits (0.5309 ink F1, 0.2016 non-space).
- Overall char accuracy is mixed: sample-mode masked is 0.4870 all-50 (above baseline
  0.4651, below clean causal 0.4945), and 0.4647 on unseen-35 (slightly below baseline
  0.4773 and clean 0.4729). Per-cell argmax gives the best char accuracy (0.5537 all /
  0.5216 unseen) and blank accuracy because it is cleaner at leaving background blank,
  while sample mode has the best ink F1 (it draws slightly more ink: 517.4 generated vs
  456.7 target ink cells; argmax 423.1).

### Line-art held-out (2,000 recorded rows)

Same sample decode (temperature 0.9, top-k 20, seed 1337) for the old causal run 005
and the new masked run 007 on the recorded `data/state/held_out_lineart.json` split:

| model | rows | char acc | non-space acc | ink F1 | blank acc | generated / target ink cells |
|---|---|---|---|---|---|---|
| lineart_causal (run 005, old baseline) | 2000 | **0.4228** | 0.0470 | 0.4568 | **0.5717** | 352.6 / 409.9 |
| lineart_masked (run 007, new, sample) | 2000 | 0.3994 | **0.0529** | **0.5230** | 0.5248 | 392.5 / 409.9 |
| lineart_masked (run 007, new, argmax) | 2000 | 0.4903 | 0.0333 | 0.3171 | 0.7577 | - |

- Masked sample mode has a higher ink F1 (0.5230 vs 0.4568) and slightly higher
  non-space accuracy (0.0529 vs 0.0470), but lower char accuracy (0.3994 vs 0.4228) and
  lower blank accuracy (0.5248 vs 0.5717). Its generated ink cell count is closer to the
  target (392.5 vs 409.9), but the pasted samples show dense glyph noise rather than
  coherent drawings. Argmax is cleaner on overall char/blank accuracy but mostly blank
  and has the lowest ink F1. The old line-art baseline was evaluated on this recorded
  split for the first time here; both old and new models remain unreadable.

## Readability verdict

- **Portrait mode: no, still not readable.** The masked decoder clearly fixes the cause
  named earlier: ink is now placed by local image patches and the held-out ink F1 rises
  by about 55% versus the baseline (0.3530 -> 0.5477) and more than doubles versus the
  clean causal run 004 (0.2623 -> 0.5477). However, a person looking at the six actual
  sample-mode grids below cannot reliably recognize the person or object: they are
  abstract glyph blocks / `@`/`|`-dense textures. Argmax produces cleaner blocky
  silhouettes with rough subject masses and better char/blank scores, but still no
  clearly recognizable portrait. The quantitative improvement is real; readability is
  not there yet.
- **Text/style line-art mode: no, not readable.** The six actual sample-mode grids below
  are scattered glyph fragments or dense punctuation noise, and argmax on the validation
  report is blank. The old causal run 005 is also unreadable. The per-cell masked decoder
  has no image patches for this mode, and 800 independently queried cells conditioned only
  on a caption underfit on 15,830 rows; this is an honest negative result for masked
  text/style at 1M parameters, not a readability win.
- Samples below are the first six held-out rows from the fixed checkpoints and the same
  decode used in the tables (sample mode, temperature 0.9, top-k 20, seed 1337), not
  cherry-picked. Target grids are saved out of git next to generated grids under
  `data/reports/asciigpt/heldout-eval-masked/masked_clean_samples/` and
  `data/reports/asciigpt/heldout-eval-lineart/lineart_masked_samples/`.

## Samples

### Portrait mode - 6 actual generated held-out samples (masked_clean, sample decode 0.9/top20/seed 1337)

**Held-out portrait 1: `portrait_19th_century_portrait_miniature_of_sitti`**  
Caption: A framed miniature portrait painting of a seated woman in a pale blue and white gown, displayed inside an ornate gilded frame on a grey museum wall with a small scale bar beside it.

```text
            :  // :@ @|        ^      `  `
:  @(  @@@/@ ||@ @ @@@@@@@.@@"@@^|` | @ |  @
|@  |@|@@@@@``|||@|| @@@@@@.@@ :@@  @`@ @@
 :   @@@@|@ _||`|-@:|||/@|@@| :|||@@ ||@@@@
 @@ @@|/||@@_@@|||||;| @^@@>@^||.|`|||    :
||:@@| |_>|||:@:<@:@|@/:>"  |/:| |:@@   @||@::|:
| |`|@|@/@@@|/@|||:@`:^:|<``<@|`@|,@ |: ||)\ :>
|: ||`|@|@@!|.`||||:@-| ": /_^\:|@||-::|||:
  |::|@@@:||@|^@||:@-  :--/@ /|@` |@|\|\!- @: @
 -||||| :-| |_@|@^:@`> "` -^-  @@|@||` :| ::|-@
|.:@|_@-|:@_||^||:@@_-|-. `  :^@;||@|@|:|/`|-||
 `| |||:||,|@|||/:,  ^ :  : > `|`@-:_ @||:|@:@@
:-|-` :::\: :-@``             -:-@@/|@` |:@ ,:@-
   |:: :||:: ,_ :_      ,     `:-`:-@@: /:@|@@`
 | `|||:|:| |^     ,  `    ``  ^``:/|::::@|@ @ :
 /|:||`: :::-::|: -       - "-;`;|:: =:;|||  |@`
|:|:: ::`;:>`::-:\^; -_-_ - ::|@`::|/   |,||  /`
 _ /:^:-::::    `;:`  | `  :.</||: :|:-_:::|`, ^
      -`  ``   | : _:. ` /:__\@|.:|^!`/ @|@@@@@@
  :=:=:>:`:--- - :|;:: ``> |::::  :| |  |@@@_|@`
::  :> :` : `  ::\<\- \;\: ;  ::: :: .||@|||,|||
  : :`-:.-  ::-:: -::>^_|:::_::::_ @`||@|@|||@^@
    : -     --`| .  :. `:/`: .!::@: !`:` @@@|| |
  `  . ` : - `> ,  ` :::|: :: |@ : : @ |   @.| @
```

**Held-out portrait 2: `portrait_Ada_Lovelace_portrait_jpg`**  
Caption: A painted portrait of a seated young woman with dark hair parted in the middle, wearing a dark dress with lace at the sleeves and a light shawl, shown from the waist up and turned slightly to her right against a plain dark background.

```text

                          -
                     :   @=  |
                |  ||:/-  :|    `@@     @@  @
           : || || |/| @:-@/|--:@|   @ @  :
            |!|:|^  :||: |:<|- |@@ @ @  @ @
            - | |||@ :|   ; @| | @@@ @
             |`||| |@::@ -@ .@: ,@|        @
         .: |:||| |-| |    ^@ | :@ @@
    /     -@/@ @_@^ \       -  : @ @ |       @
     :  @@||@ @@@@         @      @  @@     @
=    :  :  @@@@@@              @ @@  @@       @
          @@@@@|@                @@@@@@ @@   @@
  |   @     @@ | :@ ,           @@@  @@@ @   @
    | @    @|@| |          \  `|_|@ @@ @@
        <@@@@@<@@@| ^     ::    `@@@@  @@ @ .
            ; |/@|    | ^   -   /@ @@   @   @
`            @@|@:@|\,%` `   @@  @@ @@ @@ | @@
           @|@ |@|@@ @ @  .  @ @@@@ @ @  @@ @@
    -|   | ^@:`@|@@`/@%^   @ @@@.@@ @|@ @
     |   |  ||||@@@@@@@|`\ @@@@@@@@@@@@ @@@
     -      ,|@@@@@@@@@@@|@@@@@@@@@@@    @
    @       @@ @@@@@ @@@@@@@@@@%@@ @ `  @  @
              @@@@ @ @@@@@| @@ @@   @ @ @`  @,
```

**Held-out portrait 3: `portrait_Adele_McNeilan_Ballard_approximately_190`**  
Caption: A sepia studio portrait photograph of a woman with dark curly hair pinned up, wearing a high-necked dark dress with lace trim and turned slightly to her left against a plain dark background.

```text
                                <|
   @ ` \ @ @  @@@ @  @   @; @@@  `  |  @`|@   |
 |@ :       @   | @|@@|@|||^@ < @         : @
  |    @ @||@|@@|@ ,|@_|| @ | || @ |@@
   @@| `@ |@|\@ `@)|_ `@@:|@||@| _@ |  @
    @ @   @@@@@|@@@@\||||||||||/:- @|| |@@@@  _|
 |  @@   @@ |<@@@@/|@>_@`@| @(@|| `    ^   @
  @@@ |@ @@|@^|||@`||^@||  @ @@_|| @| @@| @@  @
 @ ||  / _@  @`@_@|||%/@@ @|@@@@@@@@|:@| @,   @`
|  @@@  @@ @  @|@|@ ^ |  @:  ` |@ @    @    `|
@:@@`  @|@ @:@ @|^||_= @ : \:|`` @;@|  ^@  @
@@@@ @ @ @@@| | @|@_ |`@_`;@|:@@| ./_@|`@@|@  @
 @|^_@@@|@ |@@@@||` /.`^- :::;::-@@@@@ @@@@@  @
@  |  |^/ @ ||<|<< ::^:`|!:. |_:-|  @@@@ @  @
  @  @ @@||@  @^||   : |: --:;|`-| @|,@@    @ @)
@@ |@@   @ @/@`<@|`_:::-::  :|`/:| @@@|    @   @
@  | ||@    @|@,@@: -`: |:`:` :.:|/@  |@| @^@
|  @@@ @@@@|@@\\|/|  `|-|::: ;. \@@@@@ @| @@ @|@
  @@@||  @@|@@@ ,|@@,_^@@@|: |:@` |@@  @| @ @|
  |@  @|| @|@|@@@@|@@|^@@^@@^@@:|@@@@@@|@@@@@  @
  @||@ @| __@@@@@)@@@@@|@|/ @||@@@|@@  |@   @@ @
   @@`  @@|||\ |@@@@^@| @@ @ @|@@@@@@ @\|@|@@| @
| @`@  @ @@@@|@@,@@`@||| @@||||||@@ @@@ |@|@  @@
    @@@@:_@ \|||@@|@|@|@ @||@@@@@:|@_|@|@ @| ,/@
```

**Held-out portrait 4: `portrait_Amelia_Earhart_1928_jpg`**  
Caption: Young woman in a leather flying helmet with the chin strap fastened and a heavy coat with a wide collar, standing in front of a brick wall and looking up to her left.

```text
                           @     @             ,
                :       -
       :     -  :  :   : -       : :    ::
       :    ::>    -         -< :- .   :
   -:::- ::`>:>:-     - `    :;> ||^  =  -
 : >: |::: !:  :-  |       /: ,:   | : ::  -
  -:`::-:_:_`|:= `` `   -^|\:/ |@\_@|\ `   - -
 -:|  :=, :|::| - :  _ ,,@@:\>::@ |_ |   .
 |:|.--|| - :!--   >  || :  :.@/`@@^  _::::: :
|:||| :|@\`:| ,-      :/:::^|@|@ @:  `` `:
@||/@|@| ||:>:::      - -||_:|;@_>:@,/:|  ; :
@||@:@:|`^|| @^-     /`|-::|./ @@ @ %@|@  :
@@@||@@|@`||@@@|      ` @|@|@ |@|`|-:@@@ ^:|:`
@@@@@|@@|\_|@@@/:    : :`|:|@@@|.@^@@@ @@@::  `
 @|.@|.:/@@@. \:@ .>    ,>/ @@|:@@@@@@ @@@
|| ||||@:;||@@@^@@@@` % @@@@@@@@@@_@@@@@@@:   ,
| ||:|||@@@@@`@|@|@@:@ _@\@@@@@;@:@  @\@@@<`@
- `@.@/@@|@@@@@@@@\@|@@@@@@@|@ @| !|@@@|@ @@@:::
/@@@@/@@@@@@@@@@@./@@@@@@@  @@      @  ,|@@@@@@
@@|@@@@@@ @@@@@@@_@`@@@@@@@@|@|     :-||:@@@@  /
@ @@@@@@@@@@_@@@|@/@@@@@@@@@_@ _   ! @@@@@@|@@ @
 @@@@@@@@@@@@@@||@@|@@ @@@@@@@^@ |,-@@@|.@:@|@ @
@ @@@@@@@ @\@@@@@@@@ @_@@@@@` ^@@|@@|@@@@@@@ @@@
@@, @@@@@@@  @ @@@@^@@@@@@@@@@@@@@@@@@|@@@@@@@@@
```

**Held-out portrait 5: `portrait_Bill_Clinton_jpg`**  
Caption: A colour portrait photograph of a grey-haired man smiling at the camera, wearing a dark suit, a light blue shirt and a patterned red and blue tie, framed from the chest up with a bookshelf and a flag behind him in soft indoor light.

```text

                 |
   @       @    | ` @  -  ||<   |
     @  @@      |  |@ @| `     ||   ,   @
   @     @ @@@@ @@@|\@.| :| -:@ @   |   @|
@  @ @  @ :    ^ :@@@@`| : : || @- |  @
@     @   @@ -      @  `   |  :  ||  @@@ @  @ @
@      @  @@ @@        :  -   :  - :|@ @@@    @
/@   @@@@ :  @`       ` :   : | @:|@/@@ @   @@
`  @@|@@@     @ -  :   :   :`:::-   | :@ @
 <@@@@@  :@@@@     :  :::` ^`;|- -|  @ @  @@ @
     @@ @ @@@@     :  :; ` >   :-  ||  | @@|@@
  @@@@    @@@|@         ^_` `` :   :@@ @ @ @  @
     @@ @   @@            :|  _ |@|@ @@ @@ @
  @@@ @@  @@@@@ `     `` -   |:: @ @@ @ @   @@
     @@@ @@@@@@@@    - ^   :@-@ @ @@ @@@@   @
    @@@@ @@@ @@ @     -  -|:  `|   @@@@@  @ @@
   @@ /@@@  @@@@@@|    :    :  ` |@ @@@     ^@<
 @@  @  @ @   @@@@@ @ @@@ @    @@ @@@@@  @  @@
   @@    @  @ @@@@@@ @@ @ @@  @>@%@@@@ @@ @ @
  @  @@@ @@@@@@@@@@@. @  @@@@@@ @@@@^@@@  @ @@
    @ @  @ @ @@@@@@@@ @@@@@ @@@@@ @ @@@@@@ @@@@
      @ @@\@@@@@@@@@@ @@@@@@@@@@@@@@@@@@@@@@@ @
 @@@ @   @ @@@ @@@@  .@@@ @@@@@@@@ @@ @ @@@@@@ @
```

**Held-out portrait 6: `portrait_Black_and_white_portrait_of_emperor_Meij`**  
Caption: A black-and-white formal portrait of Emperor Meiji of Japan with short dark hair and a moustache, wearing an ornate dark military uniform with a sash and decorations.

```text
                      <
       \                 @
             :|,@|@@@@@@@@@  \|@ @   _
         @ @  @  ,         @|@@@@@|  |
@  | @   | / \        @@    @@ |@@@   |       |
  |  /                      @|@@@@@  @       /
 @    ^@ _          `   @  @. @ @;            /
 @@@@  @     `      _    `%/ <^@:|  `         |
@@@ @ @@                   ,@@>@:@ @_  |@
 |     @|  ,          |  @ |@@\@@` |   @
@ @ @` |@             :` ^|@@/@@@     ||
  @ | @@@ |          @ @@@@@@:@@@@  | |  @
@ @@@@ @ :@   _  @@@@@ |@ @@@@@@^|||  @@
 @@ @@@@`  |   @@@@@@@@@@\@@@@@@@|,
)@  @@ @@@  @ @@@@@@@@@@@@@|@@@@@@| |:  |
 @^@   | @@ @ @ \@@@@@@@@@@@@`@@|||@ @ |      \
 `   % |@@  @@@@@|@;@ @@@@@@@@|.@|@@@@@.| |
@_ |     @ `  |@@@@@@@@@@ @@@@@@@@@|- _
| _  |@ | `:` @ @ @@@@ @`|@ @@@@@@|@@      @ @ @
^     ||: @  @ @@@@| @@-@@@|@| @_|||||  :@@ @@@:
        @  |@@||_`@:|:;@@@@,@,<| | @|| |||@@`||
 | ||     % @|| |@ @ @  @@ :: -|| ^|   ^ @  |
 :    @ | `@|  | _: @` @: `% -: ||||.`|_ |     @
    | |   |> | @@@`@%:`@/@:  ^     @|||  @    |
```

### Text/style mode - 6 actual generated held-out samples (lineart_masked, sample decode 0.9/top20/seed 1337)

**Held-out line art 1: `lineart_002e822e19`**  
Caption: Two Sesame Street characters, Bert and Ernie, standing side by side facing forward

```text
                               ,

                            .
   `         .                      \
       /           _
              - -    -  ,
         (   _   __      ~
              . |    |      |
              : -_   |     ; `
    \.        .   |         _         -
             .  -- _ )  ~/'.
     |     -   o;  '\_-              |
       ' _ .  |  -   _\_| -
                                      |
     -           |       )

 .            _
    _
                            8  -
         _                      /
```

**Held-out line art 2: `lineart_0052397707`**  
Caption: Scarlet johannson sitting on a couch. 5 star hotel. Tower in Tokyo. Neonlight. Modern.

```text
:.-.*.+:## -.`?`.*..=: -;-.?:* -++-`*.+:
-:*=:`#+.?:+*-.*+:`-;%=*.+` -+=`- `: ;*-
=:`..?*;;#.??%-;#`;* .+= ;==*:=;*:?`:**;
.:? :;`.`=* ?-;:% ;?+=??;;-`+*?*-=-`+.`-
;;=-.**:`??``:.++%%%;`%*#*=+=`--;=?`*+.:
.*+.%+;?#=%; `:`-%:;`#;;?;:*==`.:=:=.;.`
=.+ *?;;;:*=+`---%  `*=-* -.`:`*`:#+-?`.
=#:*`  #%::?*;+-.-**=-?=+=:-?`:` ;`-?` `
?+ ;--;?+--;=:*+`#;:`-%.-=;`-=-*??-==`+?
`?;-`:++-=:=:+?--;.*`.==?+-.? - ?*+`%*..
; ;`:`::;=?:;*%.:`  ;*`+#.;# %.=%:`#.%=*
#**?`=:.?+ .:?.?;;=.;` ? -%.?;-`#. *==;;
.+ *;= `;-?.`.. `**`; +``??#;:::=`-.==*:
 =.;#=`* ``?* *.;#?#.?-*`.;; `*??.;-:..`
;-= *+;:=:.::;;?:?# `;=+;;+.-.;.`-*-?#*=
.+ -.=?`:.+;. -?` *%*=- =*?`==``=;-`?:``
:-;`:-+`:`*:-;`%*  =-.+ ::=.:;:``%;:;;;?
#-*?+:*;%;::``: =-++-? ;?:*`=`: * ;*+--=
#.**%*%#= . *`=-  ;. `:-=*;*-=.+:-;*:*;#
*.#:..-- -*;*`?- *; *?;`; :`+`+.`;%??:-?
```

**Held-out line art 3: `lineart_0080d1d826`**  
Caption: A picture of a cute girl at a meadow, smiling, at night, in anime style

```text
*`:.#?`?-;--*-.=:- -=;**:`:*`=--?`;:=``=
-*;;%== +`.-==`*:*`.=:::=+*..-#=+++;-?=?
?;..;;+*:=-?.=+=? =--??*--.;=;;?`-;?#=`*
*+ ==*;=;;`**`?-+:.=-  .:.;=::#`=%:=?;?*
.-.- -+-`*-+.-+..??--;--`.-;;;;;=:=-+;`?
+=?:`-.?;*:*;:`=; `=*``+#:+.:=- ?;=:;:=?
-.#=%:?%?:;#-.;+?. :**?%?:`=;*+*#=-:`:=?
@+?.=-*=-=:`*+;# ?-:`?*#=+%?=-#=;*:.?==.
. -=%%#? `-..+*; ``:*;: :* -: .;*= +:%-.
- =`-=.+.*.-:*=  ` -#=+:-:`??*=-:-#=*-*;
#`+-==?.:=;`?`-*.*.*-``-?+?``;`*;`:?`:=`
+; ;=*-#=: %*=?+``; **= `.- .;;:+:: *=.*
==.; ;?.+:`+ .?=?  ++.#: -;.;.?;?:%..;#.
..-??=:;   :;*##=++*=+#=`*;-`-:-::-?`;.;
-=?.*.;.=+=:+.=  `#;.? :.:-.+?:?-*:=?`.*
 `;* ;+;-==%-`# `?;?`-`;``= ?=?*`:+%.+;.
=*;.+..` ?;;.`+:- :``*:?.`?*;+=:..;-;=.=
 =.+?#++:#? ;**:; `` +=;-:+?- :`+*=*..+-
=**?*;.?=+ =-**=:-;*.%`;;#=--;?`??..-:*%
*`?. =*=#:;-*:= :: *.; ``:=*.  =:.*?*.==
```

**Held-out line art 4: `lineart_00b335fa49`**  
Caption: Desktop computer setup with monitor, tower, keyboard, mouse, and speakers facing forward

```text
    \    _ _  .   \_       \_ `/,
  ' _       -   ' __     |_,  -  \
   _  |o  \   _      | \  _ _- _\ ( '_\
        |._ _        -  | |     |      |
               /|(_  \  ' |( /.| _ |
~         /   . \  | o  _ \'   - | . /
             /)  _/  - _. /    \   .| _|
|       -\ |  _\ )  | / '    =  _
    _ '_|-. ` --|  __     \ -; /|./ /
 -|   _|   __ /    \// _ :  / ( |  _' |
 |  '  \ _    /\| (    -      -\  |   |
    -       _ \ '\= :___ ):-- |_  |.' _|
   |'   |  |      /  ~ -\ _  -  /   / )
 . .| '|  |_   \\_  / ) |,   . _\) : \/
           $(  ~ . |   /  _    /    | |'
        |   _. =|      "   _        \ _,
                 _   ;_._   _' _ |_| | |
       .  -     ' | '  , /'   | |_ /  -\
              \\ .   '.      \( .    '`
   \  _      __'_\   / "~   ."_`   _ ".
```

**Held-out line art 5: `lineart_00d3b5fe0f`**  
Caption: Photo of a pigeon in a well tailored suit getting a cup of coffee in a cafe in the morning

```text
`;=*`:-%;:..=`;``-=;::%+==*=`=*;=?-?=:-#
#;+;: . =*#-++#=??.% :? `%=;++#-; ?*+:``
 .==` =- `*;= .?%?`--;= *;=?:=:-==+*#:..
=:`-;+;-?#..:*-:.%?#.*==*%;*...#`.-;:*+`
?.+::---=.-.*=*.;** +:++;;+  ==*== ;+:`:
`*?`?==`?=+=;:*?;*  *.+ *=?+  ;?;`:.=;.=
?*.: ?``*=-*`#-+ ??.*;+*%-?=*``#` * ==?`
=?=-``?+`::-`.?:#*; `#*?? `.+-# ?==-?%*-
-.** -=*.```+*-.+``;*: :`;?:+:`:-::`+-..
#;=*%:.=-* +.:++*--+;;#*+` +.=`;-`+ :?:-
: `?::=-. . =`.*++:* -;+--++::::;;?.*.-;
=*``.*?:#+*-#: :.%;.%.;+%;`+%-;`-.*=?-?-
` :;-+#:`-*=-:;; -#=#-=?% :%? -*;*.?.*=?
. ?#`=?=` -?#%#=#  ?;# ;-%:#: ? :+.+.: .
=.:::-?=:.=? # .***-`% =?=`.%.;*--:=``*#
%:==%`-:=;` `*#?+;+ #-;+== *- ``?;.`;*`:
``. *.`=`.===-:`?: ?*-::? =*?#;#:*:. `+:
;`  :== `#?++-=*.#= * =.;```=#-%=`+*;=-=
=`?.`; -. -`=.#*:+?;`==+-;`?:;%  +.:: -=
.`:?`?*=?-;=%#`=; *`-;;.`-* .  ;:+;;==*;
```

**Held-out line art 6: `lineart_00e382e7e3`**  
Caption: A tall penguin character standing upright with flippers extended and a small beak, facing left

```text
     :_         __ ___._  : __.)_____\ .
      _      \_   _  \   .  .    - . \ .
         '\   _ |_            | / /
      \.   |   /-   __,-  ,`_ / -,"_  |/
       / |  _ /   _     |(  \  _  :  |(
          / /     \ ) `_        ;;"  . |
    (  - )|    ,    | '   ,\- /  _\ | '
         '/ _  /  _._ | |_"|   _   \  |
     \           \. -     __ -   |  _  ,
_  -  | _        _   )   )--  _  |o   ''
  /  /_ '    _ `;_/- .-   '/. :'_ .
 -  -  .   "|      __ ` _   / _  \\ /| |
_    _ |    ' / _| =  \_\ - | |  '~-|\
   `  |_      /  " |._  ,_  _ _      '_
  `   - | ;  '   _ /(     \ -/  |-  . ||
    '   _ |    _ \~  /     _    |  _- .)
              `       . ._   o  ||
\ / $   _ /_ __/  _ - '  | |   /   -   '
       ' '_ =\  _   _   ~  / _ .'.   /
   =    '- _   _ /         '"  '__'  '
```

## Findings and what remains

- The per-cell masked decoder with local patch cross-attention removes the global image
  bottleneck and produces a clear, non-leaky held-out gain on portrait ink placement.
  Combined with matched crop/grayscale preprocessing and a category style token, it is
  the best clean image model so far on ink F1 and non-space accuracy.
- Readability is still **not achieved** in either mode. Remaining work for images:
  larger clean image+caption pool beyond 128 rows, stronger per-cell decoder capacity or
  local cell self-attention to coordinate strokes, glyph-level/contour loss and better
  teachers; do not tune on the held-out split.
- Remaining work for line-art text/style: the independent masked decoder underfits
  caption-only generation at this scale; either add spatial latent/self-attention
  conditioning, a larger model/training budget, or keep an autoregressive decoder with
  anti-blank-collapse training. Keep the recorded 2,000-row split for honest checks.
- All checkpoints, raw reports, caches and sample files stay out of git; old checkpoints
  and both held-out split files were left untouched.

## Follow-up (runs 008-009): larger clean pool, local cell attention, structure loss and blank fix

**Question.** Does growing the clean image pool from 128 rows to thousands, adding local
cell self-attention and a silhouette edge/gradient loss, and adding a blank class
weight/penalty make the masked decoder hold a shape and stop text/style argmax from
going empty?

### 1. Data growth (pinned sources; pins and licences in `docs/teachers.md` §8)

All data, checkpoints and raw reports stay gitignored. The recorded held-out split files
were not touched (`data/state/held_out.json`: 50 portraits; `data/state/held_out_lineart.json`:
2,000 line-art rows).

| pool | before | after | added |
|---|---|---|---|
| accepted rows (all) | 17,973 | 26,404 | +8,431 |
| image-backed rows | 143 | 3,903 | +3,760 |
| clean image rows after dropping 15 held-out face rows | 128 | 3,888 | +3,760 |
| clean portrait/object rows | 54 (19 portrait + 35 object) | **2,569 (1,688 face + 881 object)** | +2,515 |
| clean shading rows | 74 | 1,319 | +1,245 |
| line-art text/style rows | 17,830 | 22,501 | +4,671 |

- **Pickapic:** all 6,858 imported Pickapic ASCII rows are in the text/style pool (6,101
  train / 757 held-out); 3,760 now have paired source JPEGs from pinned
  `pickapic-anonymous/pickapic_v1` (`8e69b58d729339cb7771133c70ee18b527fd4ae3`):
  2,515 portrait/object (1,669 face + 846 general_object) + 1,245 shading. The importer
  scanned four pinned shards (4,503 UID hits), excluded 506 held-out-lineart ids and
  skipped 237 duplicate/unmapped hits. Licence is not stated by the uploader, so these
  rows remain `research_only`/non-redistributable.
- **Human ASCII added (text/style only, captions from labels/title/tags):** `apehex/ascii-art`
  revision `0669726cf305d48dd0e02426d136c9e92a2f476e` (AGPL-3.0) 2,033 rows;
  `Csplk/The.ASCII.Art.Emporium.labelled` revision `e1c6a6be514b7803b8afe651865eef42a9595cfe`
  (CC BY-NC-SA 4.0) 2,500 rows; `amwhoi/ascii-bin` commit
  `dcf36ba643ee607916e899e3a756fa679e52153a` (CC0 1.0) 138 rows. Total styles:
  19,136 `line_art`, 2,803 `object`, 562 `portrait`.
- Importers: `scripts/import_pickapic_images.py`, `scripts/import_ascii_sources.py`;
  reports under `data/reports/asciigpt/pickapic_image_import.json` and
  `human_ascii_import.json` (gitignored).

### 2. Model, loss and blank-collapse changes

- **Local cell self-attention:** `LocalCellAttention` (shifted-window attention over the
  (2r+1)x(2r+1) nearby cells, radius 1 default) runs in each `MaskedCrossBlock` before
  image/caption cross-attention. Radius 0 disables it; old masked checkpoints without the
  field load with radius 0 and strict weights unchanged.
- **Structure loss:** `structure_loss` compares horizontal and vertical L1 gradients of
  the predicted ink-probability map with the target ink mask, added next to character
  cross-entropy at weight 0.1. Blank-probability penalty on ink target cells is 0.05
  (image) / 0.15 (text/style).
- **Blank collapse fix:** space/PAD class weight 0.5 in cross-entropy plus the blank
  penalty during training; text/style argmax also applies a blank logit margin of 1.0
  (subtracted from space/PAD logits, calibrated on 96 training line-art rows, sample
  decode unchanged). `check_blank_collapse` raises `BlankCollapseError` when
  `blank_acc >= 0.70` and `ink_f1 < 0.35`; the held-out eval runs it for every checkpoint
  and writes the summary before failing loudly.
- **Tests:** 163 passing, including new data loader paths, local attention locality,
  structure/blank losses, blank-collapse check and blank logit margin.

### 3. Training runs 008/009

| run | mode | clean rows train/val | grid | model config | params | epochs | best epoch | val loss | val char | val non-space | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 008 | image_caption, masked_cell | 3,888 (3,499/389) | 48x24 | D96, 2 layers, 4 heads, FF192, patch 3/48/window 1, local radius 1, attentive caption, PAD token, matched images | 862,274 | 3 | 3 | 1.7394 | 0.3854 | 0.4049 | 3 epochs bs32 lr 0.003 cosine wd 0.01, seed 1337, ~808s CPU; 15 held-out face rows dropped |
| 009 | text_style, masked_cell | 22,501 (20,501/2,000) | 40x20 | D64, 1 layer, 4 heads, FF128, local radius 1, attentive caption, PAD token | 1,031,714 | 2 | 2 | 2.4011 | 0.3734 | 0.0498 | 2 epochs bs64 lr 0.004 cosine wd 0.01, seed 1337, ~912s CPU; val pad_acc 0.6510; blank logit margin 1.0 in checkpoint config |

- Run 008 epoch history (val loss / val char / val non-space): epoch 1 1.9689 / 0.2924
  / 0.3248; epoch 2 1.7992 / 0.3687 / 0.3746; epoch 3 1.7394 / 0.3854 / 0.4049.
  Val `pad_acc` was 0.0 because the 0.5 PAD class weight stops the head from emitting
  the separate PAD class; PAD renders as a space, so visible grids and held-out metrics
  are unaffected.
- Run 009 epoch history (val loss / val char / val non-space / val pad): epoch 1 2.4476
  / 0.3609 / 0.0369 / 0.7174; epoch 2 2.4011 / 0.3734 / 0.0498 / 0.6510. Training
  report greedy samples still had blank grids on 2 of 4 rows; the blank logit margin
  fixes the argmax decision (see line-art table). The checkpoint was patched after
  training with `blank_logit_penalty=1.0` (no other weights changed).

### 4. Held-out before/after tables

#### Portrait held-out (50 recorded portraits; 35 unseen subset)

Sample decode is top-k temperature sampling (temperature 0.9, top-k 20, seed 1337) for
old and new checkpoints. `non-space acc` is `ink_acc` (exact match on target non-blank
cells); `ink F1` is binary ink overlap; `blank acc` is fraction of target blank cells
left blank. `gen/target ink` is generated vs target ink cells per grid.

| model | rows | char acc | non-space acc | ink F1 | blank acc | gen/target ink |
|---|---|---|---|---|---|---|
| baseline (run 001), sample | 50 | 0.4651 | 0.0593 | 0.3530 | 0.7205 | 354.5 / 456.7 |
| improved (run 002, historical leakage), sample | 50 | 0.3727 | 0.1997 | 0.4963 | 0.4692 | 655.5 / 456.7 |
| improved_clean (run 004, no leak), sample | 50 | 0.4945 | 0.0480 | 0.2623 | 0.7751 | 276.2 / 456.7 |
| masked_clean (run 006, no leak), sample | 50 | 0.4870 | 0.2115 | 0.5477 | 0.6639 | 517.4 / 456.7 |
| masked_clean (run 006, no leak), argmax | 50 | 0.5537 | 0.2528 | 0.5064 | 0.7395 | 423.1 / 456.7 |
| **masked_v2 (run 008, no leak), sample** | 50 | 0.0459 | 0.0167 | 0.5483 | 0.0657 | 1080.4 / 456.7 |
| masked_v2 (run 008, no leak), argmax | 50 | 0.0451 | 0.0150 | 0.5569 | 0.0662 | 1088.3 / 456.7 |
| baseline (run 001), sample, unseen | 35 | 0.4773 | 0.0528 | 0.3380 | 0.7342 | 332.7 / 452.3 |
| improved_clean (run 004), sample, unseen | 35 | 0.4729 | 0.0494 | 0.2796 | 0.7298 | 327.0 / 452.3 |
| masked_clean (run 006), sample, unseen | 35 | 0.4647 | 0.2016 | 0.5309 | 0.6296 | 543.1 / 452.3 |
| masked_clean (run 006), argmax, unseen | 35 | 0.5216 | 0.2385 | 0.4753 | 0.6933 | 455.8 / 452.3 |
| **masked_v2 (run 008), sample, unseen** | 35 | 0.0576 | 0.0193 | 0.5456 | 0.0843 | 1065.1 / 452.3 |
| masked_v2 (run 008), argmax, unseen | 35 | 0.0598 | 0.0180 | 0.5557 | 0.0898 | 1069.4 / 452.3 |

- **Image result is a negative result.** Run 008 keeps ink F1 at 0.5483 (old masked run
  006: 0.5477) but collapses non-space accuracy from 0.2115 to 0.0167, blank accuracy
  from 0.6639 to 0.0657 and char accuracy from 0.4870 to 0.0459. It draws **1,080.4**
  ink cells vs **456.7** target cells (2.4x, old run 0.66x): the bigger dense Pickapic
  teacher pool shifted the decoder to overdraw glyph texture everywhere. Local
  attention, structure loss and 3 CPU epochs did not fix shape holding.

#### Line-art held-out (2,000 recorded rows)

Sample decode is the same temperature 0.9 / top-k 20 / seed 1337 for old and new; the
blank logit margin applies to argmax only.

| model | rows | char acc | non-space acc | ink F1 | blank acc | gen/target ink |
|---|---|---|---|---|---|---|
| lineart_causal (run 005, old baseline), sample | 2000 | 0.4228 | 0.0470 | 0.4568 | 0.5717 | 352.6 / 409.9 |
| lineart_masked (run 007, old masked), sample | 2000 | 0.3994 | 0.0529 | 0.5230 | 0.5248 | 392.5 / 409.9 |
| lineart_masked (run 007, old masked), argmax (would fail new blank check) | 2000 | 0.4903 | 0.0333 | 0.3171 | 0.7577 | 223.8 / 409.9 |
| **lineart_masked_v2 (run 009), sample** | 2000 | 0.3493 | 0.0642 | 0.5762 | 0.4267 | 474.1 / 409.9 |
| lineart_masked_v2 (run 009), raw argmax (margin 0.0) | 2000 | 0.4798 | 0.0433 | 0.3879 | 0.6173 | 313.4 / 409.9 |
| **lineart_masked_v2 (run 009), argmax + blank logit margin 1.0 (checkpoint default)** | 2000 | 0.3783 | 0.1041 | 0.6302 | 0.4355 | 479.1 / 409.9 |

- **Text/style ink and argmax improved.** Sample mode raises ink F1 from 0.5230 (old
  masked) / 0.4568 (old causal) to **0.5762** and non-space accuracy to 0.0642, while
  char accuracy drops to 0.3493 and blank accuracy to 0.4267. Raw argmax (`margin 0.0`)
  still under-inks (313.4 ink cells vs 409.9 target; ink F1 0.3879, blank acc 0.6173,
  which narrowly misses the 0.70 blank-check threshold). With the checkpoint's blank
  logit margin 1.0, argmax generates **479.1** ink cells vs 409.9 target, non-space
  accuracy rises to **0.1041** and ink F1 to **0.6302**; blank acc is 0.4355. The old
  masked run 007 argmax (0.7577 blank acc, 0.3171 ink F1) is the loud blank-collapse
  failure that the new eval check now catches with `BlankCollapseError`.
- All old checkpoints (`asciigpt_masked_image_001.pt`, `asciigpt_masked_lineart_001.pt`,
  `asciigpt_lineart_text_002.pt`, `asciigpt_tiny_001.pt`) still load strictly; nothing
  old was deleted or modified.

### 5. Twelve actual held-out samples (6 per mode, same sample decode, not cherry-picked)

Rows are the first six in sorted held-out id order for each split, generated with
`decode_mode=sample, temperature=0.9, top_k=20, seed=1337`. Targets and raw files stay
gitignored under `data/reports/asciigpt/heldout-eval-v2-portrait/masked_v2_samples/` and
`data/reports/asciigpt/heldout-eval-v2-lineart/lineart_masked_v2_samples/`.

#### Portrait mode - 6 generated held-out samples (run 008, masked_v2, sample decode)

**1. `portrait_19th_century_portrait_miniature_of_sitti`**
Caption: A framed miniature portrait painting of a seated woman in a pale blue and white gown, displayed inside an ornate gilded frame on a grey museum wall with a small scale bar beside it.

```text
:`:.::-.:::.:.--:`::.:`:.`:::..;:::::--:`-..`:::
=..:...:..*.`..:--...:..:.:.....:.=:::.:`..::.::
-::-.:..:...==-.-::.`::::::@..-::::.:=::::::::::
:=::-::::.::;:::::-::-:?:.::.`:::::.:..::..::::-
:.:-::.:..:::::::-::::=-=:::``:::::::-:.::`:::::
::--.:-..:....::--.-::+:+--=::::-:---.:::::.:.-.
=--::-.:.::.::::::--==??;;;+.:.`-:-::::-::::.:::
=:--:`.:..:.:::::::.;+????+?+;:-:-::-:::::.:::::
---:=:::.-...: -::-.*#?+#*???+::=-:-:-:::-.:::::
------:..:::.=:::-:...+?#?*-+:`:::.::::-:.:--`.:
:-:.--:`--..:::::=::+-=#;?#?=:`-`::::.:-:::---::
---=---:--.:::::-=%+??%#+?+++?=-=.:-:`.::-:--:::
-;:-::--=#-::+;=*?+?+#+++?+???##===::::-:..=:`:-
?:;=--;=-=---%;?#=++++++#++#++*?++*-.===:....:=.
=--*==-==-==;:?#?+++#+#++++?#++:-:;+-::.-.:::.`;
  --:=:=;=-=;*?#-*#?+#?+??*?*#.;+:-=;*;-:.-=:=*.
.=:-*;**;:;#;?*?*`--+++*-*+*??`.;---?*-*:#--*=+*
-*-:-.#;***:???*-.+*?+?+??*?+; ::-;--=*?..==*`-*
=.?`*#;?;;=+*??#?*+%++?#?`*:?=*-#-=?|?.=-=-::=::
??++=:;;==*;;+*++?-%#;+#;??***=-:=?*#%=:--==?.:`
?+?*?=?*+?*?;?*??  ++??-`*;`??=--;=*:%-;=*:-`..-
++?++**?%##??*+*+?#?+?=#===*-*:--*.+`:=:==:-.:?:
+?++#+#+++++#++-?;+#?-?;=:****%?*`-:;==;*==?-:`.
?#?++++*+?+?++%?:+?#+?*-;--**+::=::-:::=-;=`;:`:
```

**2. `portrait_Ada_Lovelace_portrait_jpg`**
Caption: A painted portrait of a seated young woman with dark hair parted in the middle, wearing a dark dress with lace at the sleeves and a light shawl, shown from the waist up and turned slightly to her right against a plain dark background.

```text
-=:----------.--:-----------:-=--=-=-----------=
-------:=-----------------=---------------------
----------------------------------------::----=-
------:::-----:-:--:-=-.--=:-----::-:-::`::#.---
-:---:---:-=-::-------:.:-- ------::-:`:. @-....
-=----:------------:---::--------::-`::.:--:` ..
-----=-::-----::----:=-:.-::---:::..`:`.#-```-`-
--------:-:-::`-----.:=.:?:*-:=-.:-:.**=++.+?`-%
---=-----:=-:.---:-::-:-.*.*=:--`:.:*.=;.+.???-`
----%--::-|-*`. ; ;-##%%%#%%;%# %`.``::%-#=``?``
------:-=:-:.``.``-%%%##%%#+%%%#%. %`==`%#%??-%
------:-`.`*=.``` `#?##%%%%%%#%#+` #?``;;+#``;.`
=------`:. ``.  ..`+*?:?%#%#=#-%-#-`%`` ``  `  =
------=-:`..`.`:`-??:?%%###%*?++#-:-  =` `  `.`.
------=::..`.=`.:;`?*##:-+%?*=?:#. -*````      `
--------:::--:-:..===??*+#?*#?## . ` `` ` ` ;` `
---------::---= .-;+?==?%+#+*#?:;` `   ``  `````
 --:-----:-----..-:#.# *+?#+?#?.. .     ` : ` ``
----:::--:---=:-.`. .`*??+ *+;+``:` ``.:   `   `
:-----::--:--.`;`.: ; @*+*`: .. =``..`.:``` ````
-----.---=:-:-::.`:. -`: +`:` `:````...```:``:-`
=-------:-:---=.`.``.``-`. :.`  ``=.:..:=``````
:---`-:-:----:: . ` ``    ```?.% .;- ?;;*+`..```
---::----:---:-:`-  ` `.  . `` ``.:;*+?+?`.` %``
```

**3. `portrait_Adele_McNeilan_Ballard_approximately_190`**
Caption: A sepia studio portrait photograph of a woman with dark curly hair pinned up, wearing a high-necked dark dress with lace trim and turned slightly to her left against a plain dark background.

```text
:...::`::-..-::...:..:..-:..:.:.\-.:`.:.`:....:.
....:.::..:.::...:.::.:::.::..:..::.::.::::..`-.
.:.::.::::::..-:..:-::.:...:...:.:::`:::.:..`...
..:.:..::..`:.:..:::.::-:=-..-:::.::::`::.:.:.`.
.:...-:.:::::::`.:.::.`:-.=:-:`:=:-::::..:.:::::
-....::.:::::::.:::::::::--:-:-*=.-::::::..:...-
...-:.:.:..:.::::..:.:-:=:.=`.-::-:.::::.:::...:
..:...::...::..:.-=::;:--=; -=` :.::-::.`:.:..:.
.:.`.::.:..:`:.:-::::-?`.-+ =:=...::-:.-`.@...:=
`..::::...:::-:.-:.:;;=**=??*=.`:.:::::.....?-..
.::...:.`..:::-::--:+.*-*;;:+*-.....:::....:..:.
..:...:.:....:.`.:=`;=+#:+ +??;=;..:?.`-::`::.::
... .:..:..:.::..:**;%;==;;*+:+*?:::..:.::.:-::-
:.:`:::...:....:-=;;;;*;+;*+;-:*:*.:::...:...:..
...:......`:::::.:===*?=;*??-:?-?:-``......:.:::
::.:..::::.:-:=@::-.==*?*****+-+;:-:.:`:`:.::.:`
.-:.:.-..:....::::`=?-;;+*+*+**;;.`:.:`.:.....::
..:::..::::..:.-.-:==**;=*;=;?_-`-::.-:.`.::::`:
...::::-`::.:::``.::: `:::.``:..=`:.:::....::`..
..::..:::.:.:.::.:::.:-:`-..-...:.....:`:...:..:
...:...:....:.::`:.....:::``.:::..:..`.:.:::..::
::::::..::-...`:..:`-..-:.-.`.:.:.:.:.:*:..::`:.
::..::.:.::..:..:::=...-.-::......:-:::.=.:.:...
:::::.:::.::`:::...:::.:-::`::::.?.:`:.`::.::..:
```

**4. `portrait_Amelia_Earhart_1928_jpg`**
Caption: Young woman in a leather flying helmet with the chin strap fastened and a heavy coat with a wide collar, standing in front of a brick wall and looking up to her left.

```text
;**;*;*?==+*:==;*#+;?;???+?*+?*?*?=;;*;****;**=#
;;;;;**=;**;;*:-*;:***?+++??+?*??*;*;***;**?;;;;
;;;?*=?===;**?+==:**?*?+?+?+?+????*;****;;**=**;
:;-;??*;:=?+;;;.=++*?+?+%;+?+***+=?-?;*?*******;
=.:*;?*??;-=--+#=????+#?#???;*:#?;;:*?%**;*?;;?*
--=*;;*==-;#=;*;+*?%?++?#?%`*?.??*;=..--?**;-**?
--;-;---=-=-**`;?+#+*+++*=+.=%*=#+?.:|..=**;*;#?
-;:=:---=====-;-+?+++-+#.=#*%-*#.-:*`:.:-+**?**=
-::: ;-==-=-=-.=+?+ +;;%:?-;*?= =?;-..`:????*;*?
-*---=-?=.*--*:=?+###%#`**`#;=;=;*+..--;+?**?***
:==*-;;:=*-:-====%%+++++%==.*;.;`|?=%#.+**?*?+**
..::-.-==-=:=.?:+#%+#.+%==-*.`*:=#-;-.:;***;;;+;
::.:::::.=::--...`#+#*#=+;;;.=.:.=:%-`` *:;-;?*;
.:...::::.;::--. %++#?*+=-.=..-:;=..` ` ``:=*;-*
:.::.::::::-.-` ``%+?#%.: =`..: :*`?:*```:;;*=#*
:`.:--:``-::=:.``.?-#% `:#;. .:.::*-*-*:``*`;*%*
;-:;.-:. .::.?`:.:.;@`.- +:.-.:-`=;==.+`:`*-=:?=
;=.:;=?:.:::....`:;:```.. ...-:-*?**.#=-:..=.:=;
 .. .=```..`:.`::`:...``:...=;;##%%%%+*+`:.=.-`;
:`:..?```:......:..:....` .`?+=+#+##+=..:...`:.?
`` =?*=`... *.`...:::```.-`.*?+++##;#::.:..::.`.
 ```-` ..:.`.:.`:..`.:.:` ``*#?%##;|:.`:-.;.:`.`
` ````...`.@.. :``..`.;`` `.@ :+*:..:.:......```
``` `.-.-..``.```:.-:.````.``-`?? ...:::..``:```
```

**5. `portrait_Bill_Clinton_jpg`**
Caption: A colour portrait photograph of a grey-haired man smiling at the camera, wearing a dark suit, a light blue shirt and a patterned red and blue tie, framed from the chest up with a bookshelf and a flag behind him in soft indoor light.

```text
.;: ` `.- @+:;-:::-=:--=-;*;.-?=;?***;**:`=--:::
%`  `.:`.::.:-=--.-:::==#?:==-?;=*+;**?*;*=.*-;-
`:::.``=`*: :::=:-;:-:-.::;:`.:=;--`-;**#.=;-.--
:;` `   ` = .:::-=.-:::=::::::-::-:- --;.:`..:.:
 `-.`.  `:.*:..:::::::::-.--:..-----=:::` `.:.=:
%`  `.`` --#::.?:*---:.:-=-::-:-.--:-:.:.: .`.:-
.  ```;.`*`.;+`+?--?%?+;?**=--=-::=---.`....`.::
` ```??  .:-.=;*???++++???;**=;::;-::::..:`.`-:.
=`  . =. .=. =-++??++?#++??*;*--*=:-+:.-`...::.:
-``? :-   ```**++?%+++++??*?=*==*=-;=-`. :`::-`:
   `+- ``# . ;+*???+??*;*;?#=:?=*?;*.-:....:.:.-
 .@+`- ```  `.?????+#?*.#=*;=*;*=;=;=::-.:.-`:..
`: .-.``-`  `.*+????????-:=;;;;;-+.*-*-.- .`..-.
-%=- ` `@`.``;+?#;???#?##:;=?;*=*-=-::. .``.:`..
+`*.;.- .-@`` `-+#*??+*+*=**?-=-+* #`  -`  :...:
`#+%`# ```   -````.++#?;?**;?-;%?.+#````@ .```.`
%#;*# :`-   `  ` ` *??#??+#+?`#*#:`..  `` `` ``:
#+%%% =`  ``    ``. ?#++#=.*;*+%+.``  :.`` `; ``
`      ` ` ``` `  ``.*??+` #?-%- -       ` `````
 .`  `` `  ` `      ``+`:-?**#.;.@` ````` ` `  `
 ` `      `         `..`.*`?%-:.` ` :  `  ` ````
```` ` `` ` ``..  ``  ..`  ``:.-````  `  `. ````
  @` ` `` ``  ` ` `     ```.  ``  ``` ```` `` ``
 ``   ``` .   ``   ``-`.- :- - `=` `` `  `` ````
```

**6. `portrait_Black_and_white_portrait_of_emperor_Meij`**
Caption: A black-and-white formal portrait of Emperor Meiji of Japan with short dark hair and a moustache, wearing an ornate dark military uniform with a sash and decorations.

```text
-::::-.::------::--:-:|:`::---:-:-::-::::::::::.
-:------::---------:-::::.:::-:-::--::::::::.:.:
::-----------.: -=----?=:`:.--:::---:-::::::-:..
:--::.:::--::-=:?*==-?*+#%+:-:.: :.::.:::::::..:
:`..:..`-.:-:  `####:++?++#%-.`:.::-::::::::::-:
..`-: .-::::-=;##+;##%#%#%%-.-..:.:::::::.:::?::
`..:-.-;`?--:=?######+?+#:*#@:: .%:::::::-:-:-?:
.....  .?;:;*%?###+?==-+%%?`; ;- :-:=:--:----:.:
...... .:=#-+ #+++# +?#++- `;;@. `::?--:=------:
` ..`..-`++.++#+#+%#%%%#++-+=.?`.`-:----::------
``.`.?. ?=-+#++++#%+%%;?+*= ?=-.:.:---::--------
..````-`#`??%+?+###?%*##-?.`  .`-:--:-:--=------
`.`...`..+*??%?%*-...=:--`.`.`.- --::-==--------
.``.`... =?#=.*..`......-*..`....::-------------
`.....`.`.*@:#+:`......-`.:```.`.::-:---:-------
`` `-.`:``?%;%.=+`.``.` :..`.-....:::.---::::=%-
=; ::=.`.;?*-=?=*:`.`.-:.`....:::.::::-:.::--=-=
- -==-`*=`#* ;-#..``````.:.....::::-:::::::-:--=
:=+:-=:-*%:*;-;`+.:.`.`. :.`-.:::::.::;::::::.:.
------:?:=;?+::=...:`.-#-.::+=`:+.::--:::.::...:
=--;-;:-;:-=-:-;;  -:-`;::: `%.:-:--::::.:::?--:
==.--`=-:-.-:*`:=.*.+:.::`.:?+;?:=-:.::::-::.:::
+#?%*;;===`=:-::*.=-#=.*==:*%%??*::::`-::-:::::.
+??;;=----:;`:*==;-: ==.+?*?+?*;?:-.---:`.::::-:
```

### Line-art mode - 6 generated held-out samples (run 009, lineart_masked_v2, sample decode)

**1. `lineart_002e822e19`**
Caption: Two Sesame Street characters, Bert and Ernie, standing side by side facing forward

```text
            , =( _-  _ _   _   )   ( =)
 -  _   .   o     ) _   .         )  8
  |             _  =    `- .||_|~   |
   =       _ -           | o_  |  //)  .
       '     -\   __ __ _  .\  (`_     .
    .       = | |  ,_|  ` \       | \
      _ /=   _8 =  _ _. :~ , .'-o   .
     _ __  - _. /. _ / ~  _ \ / \( \: |_
  , |     ;(;\: |_  `-_ '  ; )\\    /.'
)   ./(_)  :\ -"  | _ `    _    \_= _ '|
        |_=  '  --,_`` :" .- /_  _     `
     /     | ( ;# \.\_-   -  /|  | ../|
   |   / _ .  /   __\|-|/ |   ~|(    8 \
         - _      )  .    .  \_     ` '|
     |     `     / o _  -"   -_||  ` |
         __   /   _(`| )  _   |      -
|\            _      _ .\(    |  |   |
    _      \        _  -   -   |       \
                  _     |   , .|    /;
         '   =   ~ \'    \-|  |_~
```

**2. `lineart_0052397707`**
Caption: Scarlet johannson sitting on a couch. 5 star hotel. Tower in Tokyo. Neonlight. Modern.

```text
:=.-:;?;++ -;*#;.#. ;:%-;..#?`+.?+-*+-+*
 +:-;*# +#;+:-=% ? .* -#*%`+;?-=-+==+..=
=.* = ?;; ##.`;=`-*.@=:--*.;#*.+.=`@=`=|
:-?`;;:#?=-:?%-# ?*-:;=?-*%*:+-#.;*-#`.*
;==-:#?;=? #=*.:- @ ## ?`*#:*-`;%-:-+#:=
.+#:%+`: -`-?;#+*`=%%`#``-#=;_-:-;;`:;`.
=.# :#;;-*+=+-;.=?--%*#;;- %; -?-.%+*`;*
=+-:; ` `;#*=%+. ;;: #`.*  %|%=*+;--+*+.
 +=-`-; :=.| .:; *.% =? ;  ;:-;#%+*;;*#?
%`-;.*%`=-;-;**-;##' %. ``;#%=;?##`- :=-
;`%*-:*;=+*=##?`% --?; +*``+:?%; %*%- `-
# `?*=*::%*;=%`:%=.`% -;-:?;*=`-%:#:*=.;
`#`.%-.+==|.-.`- :; %-* _:;+.+`*;-*.`.:*
-=-;#-*#.=`#+-# =+?+=%#:-= ?``%_?*`=-==`
``-# #=*=*; |  +; +-=.= -? `#;`-==:;?%:.
*#.#:/+*`?#%+-:+--:+#.:-=#?-`*=`*+=*?*``
``:=`; =:-.:`=; #--`?=+-*.;*?;`;= `.*;;#
# .?#*?;%;:?-`? ;*++`#.`#;?`;.*?:?;:_--;
#;:+% %#``;* -;*`-;=#-:;.?.?-=;+;-.:.:.#
.;#*:;-` -?*?-+%:=*:;+*-. ``#-#*`. ??*-?
```

**3. `lineart_0080d1d826`**
Caption: A picture of a cute girl at a meadow, smiling, at night, in anime style

```text
`-:=%?:?=*=-`--;%*+=*=`:```:.==-?*.`;`-=
-.-- *=#+??---.`.:***;:.-+?*-#%;%+%--?-?
+*-?=;+.?*=`:*#*:`*=-+`:??.**;=*=-*? ;;:
`#+=*.;*=;-`#;--*%?%+.:=-`=;=?%-*-?*?;?:
`=.=#;+=-.*:#;#+-==-;*=-*;-***;=*?=*+;;?
=;`??=.`;:??;=+*=;**.=;#%=#`-*=##;*-=.=?
*.%= ?```-;%-`?%#;*?.`% #-=;;`+.%*??*.=?
=#``;=?;;=;?.+.::.=#=++:;: #*=%*?*?:?=*-
`.==  %.+?=`.+.`?=;;%.+-?#;`-..-:*#+- .?
=+;**;?#...--:=-*--;:=%;`?;+++==`;%*:*:`
%-#;==::%=-*+;?#`.`++-=*+#+-***:?*?.=`#;
-*?-=:=%*-: :;:`-`+-.#=--*%;``--+;.#.--.
=;*`?`:`#**`=;:;.--:#;%*`?*=`=%?.` %:=%.
:*-++=?`.:?.`:%%?#%:;#%=`:*.;.?=``-?;-.;
`;+;?`*:;#*.#-`-`%%.;?=*=;:*#;:+-.:=?;:.
:;---`#`*== .=%==?`:-.*.``-=#;+:=`# :+*-
;;.*#`;;=+:=-;#:.*.;-?.+*;+?-#*:*`=-.*.=
-=;#+%##.%+.;??:?` =;#;;*:#+*..`#:*.;=+-
`|?+?.-+;#-*=??; ;.?` -:;%;.`*+`++;-=.:%
?==*; ?` ?.-?`=;;:.? ;:=-:.?*:?=.*:+:=**
```

**4. `lineart_00b335fa49`**
Caption: Desktop computer setup with monitor, tower, keyboard, mouse, and speakers facing forward

```text
    =    _ _  .  _,  _     \  '|,.__. __
  ( _  -  _`\   , __     \ ,_ /_  ,__.,
   _  -)  |   _      \ |  _ _-  |'` )\|
        _._ _   _   .-,=| | _   | |    |
    :         ./|`   \= / |; /'||_" _|
~    =. / / _:. \ || ~ __|\'  _. |_' : |
     =__   _ \), _\  / _ /_)  |\_ |.___|
_    -  \- |, _/ ) || \ .    ;- | "-  /
    _'$ |\. : \\|  __\%- ,\'.$ /_'/ / \
 _|  -_| _ __ /\   -\- _ :_\- `\ \ _. \
 _  '" - |" '_/\| , _' // -)  -\_\  | |
    -  _  |'_ -\'/) :___ `:-. _ || .' _
   -.   | ||      - :) \/'_  -  \ \ \
   '| '| \| _/|\/_ |-_) :,.  .._/) "|_
  ;  |     $( =) ' |   / \ -| ,/   '/\|'
  _  \ -|_ |_' (|  #_  ~- ~|  |   |   ':
       )      ~: _   (_$_   |' | _'  /'|
       .  - ''  /:|'/  = '/ ' |  //_|' /
    |         \\ . __(_'_    /; -    /-
   ~  _    \ __'_|   /_.`   ~- )  '/_)~
```

**5. `lineart_00d3b5fe0f`**
Caption: Photo of a pigeon in a well tailored suit getting a cup of coffee in a cafe in the morning

```text
.-*:..- *`;=*.*..***```#.*:-.=:=.?;?;*=%
%-#.-#*#;:%-++%*:+= +.+:= ;-++%;*#?:+*#.
?-==.#*;+?.-*+.: `-=-?;=%-*`?*?*;;+:?``=
=:*;=+==%%%=?+-;=%=-;.;*:%-:-*.%=.==-:+`
..#?-;**;:*.+?+?+-#?:`::=;#++=*.;*#=+`;=
-:`-`;;=:*#-;=:.+`*;`.:;#*`##+;*;--`*;.`
...?+`:--==`=%#%?+`=..:+=%+;`-?%%#:#*-?;
;`;*??`%=*;;;``;:?+-= +`#:-`+=%+.*;=?-:.
;*`.:=;:.??*::``%:?`%*-`*`:*+?*?*?--+-=*
%*;` *?;;`+#.-:%#++?.?:#:*-#?**%*=+#-?==
`?*.**;=`:?:;;?#%:++-`?:*.##=`**?`::.?-;
=?==.:?-%#:;%-=`% ?. =?# ?=*%--;-::=?*?.
;*`?.#%-;;:;.;.+`?%=%*;: `= ;;*::?`?`:`?
*;+%;;+;; ;+% %*%`-#.%`.. =%-;+.%#%#-`#-
;`.:-=+=??;+-% -++?.- =;+*=` `%.--.`;;:%
%.%` ;*-;?*`=:%+#`#=%.?#*-`:?:==+;`=.:`.
=**;?`-;%`-``-:*+`=#.?.`+=;.#%*%`?.;+;+*
*```?`=?=%+##`;?-%;=:`;-.```-%` -=#:.=**
`=+-=:;-;-- *-%?.#+:-**;.*=+:; ::#-.;+*;
*=:+=+?`+=:` %`;:*?-=;.=--?;=-:;;#*.=;:=
```

**6. `lineart_00e382e7e3`**
Caption: A tall penguin character standing upright with flippers extended and a small beak, facing left

```text
     (_       _ __ _  .   o___./_____  .
             -_   _  \   \ o\    ,  _\
         '|   _ \_ '       :  \ / .   |
      //   -  \.-   '_,.  ::_ .')'"|  _/
   ) /   -  __.  -_    ||=  \ '_= = _ =
          / / (   \ _ ,_"  _    "~` -' |
   /,  -_)| ` _` |\ | '_/ (|- / |_\ )|'
         .//_  \_)_._\|||_;|- \__  \ |
   . /   '  $  ).-. /   /___/..\/_| _|
|  -  | _        _ \ .   '-   |  _$_| .'
 )-  \_ .   |_ )#_-/|./ . ./. ,._ - ;
 /  /_ '   ;|      __'`__  \  _  /\ \\ |
|    _ |    . /-_| =  \_/ - _  ._'"- _
   `  |_      \  ~= ._|8,_'   _     | '
  (  _/ | ;  '   _ /(  _  \ '/  _-  .|||
    _   _ |    _.-"  \     _    _  /- ).
              `     ( . ._   $  __ " |
  ' $   _ -_ __'  _ - /- | |   /  ')   '
       / -_ ("  _  '_   " '/._ -_"   \
   a     -     _ /         _\  /''   '
```


### Readability verdict (plain)

**No. A person cannot read these as portraits, objects or scenes.** The six portrait
grids are dense punctuation/glyph noise with at most a vague central mass (sample 2 has
a face-like dark blob) and no recognizable person or object; the six line-art grids are
irregular punctuation/character fragments, some dense and some sparse, and none clearly
depicts the caption. The metrics show real movement on ink placement (portrait ink F1
flat at 0.55; line-art ink F1 up to 0.576 sample / 0.630 argmax), but readability is
still not achieved in either mode.

### 6. What still blocks readability

- **Image mode:** the clean pool is now large, but it is dominated by dense Pickapic
  ASCII art targets (3,760 rows) while held-out portraits use sparse converter targets;
  the model overdraws 2.4x target ink. Three CPU epochs on 3,888 rows underfit (val char
  0.3854), radius-1 local attention only sees a 3x3 neighborhood and gives no global
  shape plan, and the coarse L1 edge/gradient loss at weight 0.1 is too weak against
  character cross-entropy. A 0.86M-parameter 48x24 model still cannot encode facial
  geometry; better balanced teacher sampling, a glyph/contour perception loss, more
  capacity/epochs, or a shape-conditioned intermediate representation are needed.
- **Text/style mode:** a 1M-parameter, one-layer caption-only decoder still underfits
  (val loss 2.4011 vs old causal 1.0283); the blank margin stops empty argmax and
  improves ink F1, but it cannot invent coherent spatial structure from a caption alone.
  Needs a spatial latent/self-attention stack, much more capacity/data, or image
  conditioning; the recorded 2,000-row split stays for honest checks.

## Follow-up (runs 010-011): density-balanced teachers, ink-amount + contour losses, wider decoder and text spatial latent

**Question.** Can density-balanced teacher sampling, an ink-amount loss, a blurred-silhouette
loss, more decoder capacity/epochs and a text/style spatial latent stop the 2.4x overdraw
and improve held-out shape and readability?

### 1. What changed

- **Balanced teacher sampling (image mode).** `run_training`/`train_epochs` now compute each
  row's target ink density (fraction of non-space, non-PAD cells in the resampled grid) and
  split training rows into buckets `0-10%`, `10-25%`, `25-50%`, `>50%`. With
  `--balanced-density-sampling`, each epoch draws `--density-epoch-size` rows with bucket
  weights (default `0.30,0.25,0.25,0.20`, renormalized over non-empty buckets), weighted to
  the sparse buckets that match the held-out converter style. `--density-max-row-repeats`
  caps how often one row can be drawn in one epoch; unspent quota moves to other buckets.
  Bucket counts before/after are written to `report.json` under `density_sampling` and
  printed in the training log.
- **Ink-amount loss.** `ink_amount_loss` penalises the absolute gap between expected inked
  cells `(1 - blank_probability).sum` and the target ink-cell count, divided by grid cells.
  Weight 0.5 in both new runs.
- **Glyph/contour perception loss.** `contour_loss` box-blurs (kernel 5) the predicted and
  target ink masks and compares them with L1, so the loss sees a coarse silhouette rather
  than single cells. Weight 0.3 in both new runs. The earlier edge/gradient `structure_loss`
  (0.1) and blank penalty (0.05 image / 0.15 text) stay on.
- **Capacity and steps.** Image decoder widened from D96/2 layers to D128/3 layers/FF256/
  patch dim 64 (1,263,842 params vs 862,274) and trained 8 epochs (vs 3) with early stopping
  patience 3. Text/style decoder widened from D64/1 layer to D96/2 layers/FF192 (1,414,050
  params vs 1,031,714), plus one spatial latent block, and trained up to 4 epochs (vs 2),
  patience 2. Optimizer: AdamW, cosine LR, seed 1337.
- **Spatial latent (text/style).** `AsciiGPT` gets an optional learned grid
  (`spatial_latent`, one vector per grid cell) plus `spatial_latent_blocks` masked
  cross-attention blocks. The layout grid starts from the learned positions, attends to
  caption/style memory, and is added to the cell queries before the decoder blocks.
  `spatial_latent_blocks=0` (default) keeps old checkpoints loading strictly (`from_dict`
  fills 0 when the field is absent).
- **Early stopping.** `--early-stopping-patience` stops a run when validation loss has not
  improved for N epochs and keeps the best state.
- **Tests.** 171 tests pass (163 old + 8 new): density bucket counts/balanced sampling/repeat
  cap, ink-amount loss, contour loss, loss wiring, spatial latent forward/legacy load, early
  stopping, CLI flags.

### 2. Ink-density buckets before and after (image training rows)

Held-out portrait converter targets average 39.6% non-space cells (31/50 rows in 25-50%,
12/50 over 50%, 6/50 in 10-25%, 1/50 in 0-10%). The clean image pool is almost all dense
Pickapic teacher art, so the sparse buckets are very small:

| bucket | unique train rows (before) | val rows | balanced draws per epoch (after) | epoch share |
|---|---|---|---|---|
| 0-10% | 0 | 0 | 0 | 0.0000 |
| 10-25% | 5 | 2 | 20 | 0.0130 |
| 25-50% | 34 | 2 | 136 | 0.0885 |
| >50% | 3,460 | 385 | 1,380 | 0.8984 |

- Before: 39 of 3,499 train rows (1.1%) are below 50% ink; mean target density 0.8964.
- After: 156 of 1,536 draws per epoch (10.2%) come from the sparse buckets (~9x natural
  share), with `max_row_repeats=4` capping each row: the 5-row bucket contributes 20 draws,
  the 34-row bucket 136 draws, the rest fills from >50%. The repeat cap keeps the 5 sparse
  rows from filling 40% of every epoch, but the pool still lacks enough converter-style
  sparse examples: 0-10% is empty. Text/style natural buckets (not resampled): 3,845 /
  3,138 / 3,096 / 10,422, mean 0.4983.

### 3. Training runs 010/011

| run | mode | clean rows train/val | grid | model config | params | epochs (best) | best val loss | val char | val non-space | notes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 010 | image_caption, masked_cell | 3,888 (3,499/389); 1,536 balanced draws/epoch | 48x24 | D128, 3 layers, 4 heads, FF256, patch 3/64/window1, local radius 1, attentive caption, PAD token, matched images; ink amount 0.5, contour 0.3 (blur 5), structure 0.1, blank class 0.5, blank penalty 0.05 | 1,263,842 | 8 (8) | 1.7296 | 0.4043 | 0.3995 | bs32 lr 0.003 cosine wd 0.01, seed 1337, ~1,848s (~30.8 min) CPU; early stop patience 3 not triggered |
| 011 | text_style, masked_cell | 22,501 (20,501/2,000) | 40x20 | D96, 2 layers, 4 heads, FF192, local radius 1, 1 spatial latent block, attentive caption, PAD token; ink amount 0.5, contour 0.3 (blur 5), structure 0.1, blank class 0.5, blank penalty 0.15 | 1,414,050 | 4 (3) | 2.5198 | 0.3777 | 0.0473 | bs64 lr 0.003 cosine wd 0.01, seed 1337, ~5,332s (~88.9 min) CPU; epoch 4 val loss rose to 2.5336, selected epoch 3; no blank margin |

- Run 010 epoch history (val loss / val char / val non-space / val ink gap): 1: 2.2955 /
  0.1987 / 0.1876 / 0.0579; 2: 2.0496 / 0.2694 / 0.2929 / 0.0563; 3: 1.9409 / 0.3306 /
  0.3319 / 0.0505; 4: 1.8855 / 0.3521 / 0.3479 / 0.0422; 5: 1.8191 / 0.3838 / 0.3772 /
  0.0386; 6: 1.7706 / 0.3983 / 0.3860 / 0.0355; 7: 1.7535 / 0.4042 / 0.3862 / 0.0322;
  8: 1.7296 / 0.4043 / 0.3995 / 0.0382. Validation loss still improved at epoch 8.
- Run 011 epoch history (val loss / val char / val non-space / val ink gap / val pad): 1:
  2.5922 / 0.3612 / 0.0363 / 0.1366 / 0.7102; 2: 2.5402 / 0.3716 / 0.0456 / 0.1438 /
  0.6094; 3: 2.5198 / 0.3777 / 0.0473 / 0.1385 / 0.6221; 4: 2.5336 / 0.3733 / 0.0567 /
  0.1364 / 0.5743. Best epoch 3. Val losses include the new weighted loss terms, so they are
  not directly comparable to runs 008/009 val losses.

### 4. Held-out before/after tables

#### Portrait held-out (50 recorded portraits; 35 unseen subset)

Sample decode is top-k temperature sampling (temperature 0.9, top-k 20, seed 1337) for
old and new checkpoints; `gen/target ink` is generated vs target ink cells per grid
(1,152 cells). All new evals run with the blank-collapse check; run 010 passes it
(sample blank acc 0.4608, ink F1 0.5554; argmax blank acc 0.5770, ink F1 0.4938).

| model | rows | char acc | non-space acc | ink F1 | blank acc | gen/target ink |
|---|---|---|---|---|---|---|
| baseline (run 001), sample | 50 | 0.4651 | 0.0593 | 0.3530 | 0.7205 | 354.5 / 456.7 |
| improved_clean (run 004), sample | 50 | 0.4945 | 0.0480 | 0.2623 | 0.7751 | 276.2 / 456.7 |
| masked_clean (run 006), sample | 50 | 0.4870 | 0.2115 | 0.5477 | 0.6639 | 517.4 / 456.7 |
| masked_clean (run 006), argmax | 50 | 0.5537 | 0.2528 | 0.5064 | 0.7395 | 423.1 / 456.7 |
| masked_v2 (run 008), sample | 50 | 0.0459 | 0.0167 | 0.5483 | 0.0657 | 1,080.4 / 456.7 |
| masked_v2 (run 008), argmax | 50 | 0.0451 | 0.0150 | 0.5569 | 0.0662 | 1,088.3 / 456.7 |
| **masked_v3 (run 010), sample** | 50 | **0.3311** | **0.1392** | **0.5554** | **0.4608** | **711.7 / 456.7** |
| **masked_v3 (run 010), argmax** | 50 | **0.4178** | **0.1710** | **0.4938** | **0.5770** | **565.7 / 456.7** |
| masked_clean (run 006), sample, unseen | 35 | 0.4647 | 0.2016 | 0.5309 | 0.6296 | 543.1 / 452.3 |
| masked_clean (run 006), argmax, unseen | 35 | 0.5216 | 0.2385 | 0.4753 | 0.6933 | 455.8 / 452.3 |
| masked_v2 (run 008), sample, unseen | 35 | 0.0576 | 0.0193 | 0.5456 | 0.0843 | 1,065.1 / 452.3 |
| masked_v2 (run 008), argmax, unseen | 35 | 0.0598 | 0.0180 | 0.5557 | 0.0898 | 1,069.4 / 452.3 |
| **masked_v3 (run 010), sample, unseen** | 35 | **0.3305** | **0.1295** | **0.5428** | **0.4589** | **701.4 / 452.3** |
| **masked_v3 (run 010), argmax, unseen** | 35 | **0.4198** | **0.1574** | **0.4686** | **0.5773** | **543.6 / 452.3** |

- **Portrait: large recovery from run 008, still worse than run 006 on accuracy.** Run 010
  cuts overdraw from 1,080.4 to 711.7 ink cells (2.37x -> 1.56x target; argmax 1,088.3 ->
  565.7, 2.38x -> 1.24x) and raises sample char acc 0.0459 -> 0.3311, non-space 0.0167 ->
  0.1392, blank acc 0.0657 -> 0.4608, ink F1 0.5483 -> 0.5554. Per-sample mean absolute ink
  gap is 291.3 cells (sample) / 293.3 cells (argmax) out of 1,152. It is still below old
  masked run 006 on char acc (0.4870), non-space (0.2115) and blank acc (0.6639), and old
  run 006 already drew closer to the target ink amount (517.4, 1.13x). Overdraw is reduced,
  not removed.

#### Line-art held-out (2,000 recorded rows)

Sample decode is the same temperature 0.9 / top-k 20 / seed 1337. Run 011 has no blank
logit margin (`blank_logit_penalty=0`). Both new evals pass the blank-collapse check:
sample blank acc 0.4795 and ink F1 0.5533; raw argmax blank acc 0.6231 and ink F1 0.3737.

| model | rows | char acc | non-space acc | ink F1 | blank acc | gen/target ink |
|---|---|---|---|---|---|---|
| lineart_causal (run 005), sample | 2000 | 0.4228 | 0.0470 | 0.4568 | 0.5717 | 352.6 / 409.9 |
| lineart_masked (run 007), sample | 2000 | 0.3994 | 0.0529 | 0.5230 | 0.5248 | 392.5 / 409.9 |
| lineart_masked (run 007), argmax (would fail new blank check) | 2000 | 0.4903 | 0.0333 | 0.3171 | 0.7577 | 223.8 / 409.9 |
| lineart_masked_v2 (run 009), sample | 2000 | 0.3493 | 0.0642 | 0.5762 | 0.4267 | 474.1 / 409.9 |
| lineart_masked_v2 (run 009), raw argmax (margin 0.0) | 2000 | 0.4798 | 0.0433 | 0.3879 | 0.6173 | 313.4 / 409.9 |
| lineart_masked_v2 (run 009), argmax + margin 1.0 | 2000 | 0.3783 | 0.1041 | 0.6302 | 0.4355 | 479.1 / 409.9 |
| **lineart_masked_v3 (run 011), sample** | 2000 | **0.3796** | **0.0572** | **0.5533** | **0.4795** | **433.2 / 409.9** |
| **lineart_masked_v3 (run 011), argmax (margin 0.0)** | 2000 | **0.4852** | **0.0428** | **0.3737** | **0.6231** | **305.6 / 409.9** |

- **Line-art: ink amount in sample mode now nearly matches the target, but readability did
  not improve.** Run 011 sample draws 433.2 ink cells vs 409.9 target (1.06x; old run 009
  sample 474.1, 1.16x), raises char acc 0.3493 -> 0.3796 and blank acc 0.4267 -> 0.4795, but
  non-space drops 0.0642 -> 0.0572 and ink F1 drops 0.5762 -> 0.5533. Raw argmax also
  passes the blank check (0.6231 blank acc, 0.3737 ink F1) without the margin patch (run 009
  needed margin 1.0), and has higher char acc (0.4852) but underdraws (305.6 cells, 0.75x)
  with lower ink F1 0.3737. Text/style still underfits: validation loss fell to epoch 3 then
  rose at epoch 4, and the one spatial latent block + 2 layers + 4 epochs only moved scores
  modestly.

### 5. Twelve actual held-out samples (6 per mode, same sample decode, not cherry-picked)

Rows are the first six in sorted held-out id order for each split, generated with
`decode_mode=sample, temperature=0.9, top_k=20, seed=1337`. Targets and raw files stay
gitignored under `data/reports/asciigpt/heldout-eval-v3-portrait/masked_v3_samples/` and
`data/reports/asciigpt/heldout-eval-v3-lineart/lineart_v3_samples/`.

#### Portrait mode - 6 generated held-out samples (run 010, masked_v3, sample decode)

**1. `portrait_19th_century_portrait_miniature_of_sitti`**
Caption: A framed miniature portrait painting of a seated woman in a pale blue and white gown, displayed inside an ornate gilded frame on a grey museum wall with a small scale bar beside it.

```text
*`-.:.:.:`:.::--:`::.:`:.`.::.` :::.:`-.`-..`:::
=.::..::..:.`..:-:.:::::...::.:.:-=:::.:.:..:.::
-::-.:......==-..:..`::::::.:.-:::.-:=::::::::::
:=:::::::.::.:::::-::.:?:.::.`:::::.:..::..::::-
:.:-::.::.::::-:::::::=-`::::`::::-::-::::::::::
-:---::..::...:::::-:-+?.---::::::---.:::::-:.-.
=--::-.:.::.::::::-.`:-?=#==.:.:-:-::::-::::::::
=:--:=..::..:::::::-.;????+??;:.:-::-:::::.:::::
---:.::.:.:..::.::-.*`?+#*??=`::=-:-:-::::.:::::
------:--:::::.::-:==+?-#??-.-`:::.::::::::--`-:
:-:.--:;--..:::::=--;;=#;?#?+:;-:::::.:-:::::-::
---=---:--.:::::::#?*=*?+?++*?+.=-:-::.::-::-:::
-;:-:=--*--::?=.+++?+?++++++?+#`=..::::::--::::-
.:;=-=;===---%-+#=++++++#+++++#?;-*:=.=::..::.`:
--;*=--==-==;:?*+?++#+#++++?#+?-=.=--::.-::..:`;
  ::-::;;=;;=??==?*?+#?+;?*?**?:+--=:*;-:.-=::*:
;=:. -;*+:;#;?*?: --++?*-?+*??#.;-:-`;;*:::-==`*
:`:-=*`;**?%???*=+?*?+?;?*??;;%::-;--=*....=.?-*
+#;#*`==;?++???=*-;?+*+#?`?:;-*-*-=`=?`*--:::`::
??+==:;;?+*;;+*#*?=`-;?*;*?*;;?=:=?-::*---==:::`
++?*#-=*+?;?;?-?? =**++-`*?`=-;=:;;-:`-*-*::`:.-
++?++##+=**++*+++?#???=%?;=;#*+=:*.?` .:===.:.*:
+?++?+#??+++#*;%##?#?-?+=**;+*%?*- := -`*=: `:`.
+*??+%+#??+#+;%?:+?#++*+%-;;*+:=.:: ..:.;;=`;:-.
```

**2. `portrait_Ada_Lovelace_portrait_jpg`**
Caption: A painted portrait of a seated young woman with dark hair parted in the middle, wearing a dark dress with lace at the sleeves and a light shawl, shown from the waist up and turned slightly to her right against a plain dark background.

```text
-=:--=-------.--:-----------:-=--=-=--------=--=
-=-----:=-----------------=---------=------==-=-
-------------------------%----:=----=---::----==
-------::-----:-:--:-=-:--=:-----::-:--:=::?=:--
-.---:---:-=-::-------:-:--%-------:-:`..=+ -:-.
-=----:----------------::--------::- `... :``-::
-----=-::-----::----:=:--:-::::--:-.``  +:     :
--------:-:-::@-------=::#-`:-=.-:-:::??%%+-+  .
---=-----:--:.---:-::-=#=:`+;#:-=:*`* + :`##:`%
----#:---:.:* -`;.=:%+%%%+%%?%#+%:`` .-?.##.?+``
------::=  `.`     %%%##%%%+%%%#%=`: .# %=#++=+=
 ----::-`:`*=    `  ?##%%%%%%%%#+.`%`  * .  `+ `
:----=-=:::`` :.` .?*?.?%%%%=%=% `= +  ```  .` -
@--=-==-:::````.`-:?:%%%#%%+*++%?* .`.=  `   .
----;-=::.` :- ..;#?*#?+-%+%?-?#-. -*   `   `%=;
--------:::---`:.`-#%?+#++%?#?+=?.   `  ` ` * `.
---------::---=;.`=;?==?%##+%#?:; `     `  .   `
 --:-----:------ -.%::*+%?#+?#?``  `  `   : `` `
----:::--:--==--.: ?:;*?++-?+ `  : ` `-.``  `` `
:-----::--:--.`::.: ; @*=* :`.  =  ` -:    :   `
-----.---=:-:-:.. ::   .:+`:   :    `::-  :  :
:---------:---=:..` .   `. :.`    =` ::-- `-  `
:--- ---:----::  `  `         .#``=:+-?+*?` .```
---::----:---::-`-`    .  .`  `   `=-.*-.=  `?`
```

**3. `portrait_Adele_McNeilan_Ballard_approximately_190`**
Caption: A sepia studio portrait photograph of a woman with dark curly hair pinned up, wearing a high-necked dark dress with lace trim and turned slightly to her left against a plain dark background.

```text
                 >              ,.  @
       _       @@     @   )      `      |
    `      @ ||   .  @  @ :`  _@|@  @       @
    .     @@  @@ : ^ @`  :.|||   @ @  |
     | :  @ @^@ :@  -|- |:@|  :|:.@ @
| |     |   @@@ @@@@/@|||@@@ @..:,|@ : @ @     |
 @ @  @@:@@  \@@@|-@ _^@` |::)@  |- @@|-@| ^
 @  @@||@@@ @-\, |` @-@ |` \|@@.  |@|@@ :@@@
:. @   .@^ ||@.@-@ - >=@| %  @@@`@:@|^^|  -    :
@      :@@ @@ @`: - -@:  @@/ ||:@ @  @.:@  |.|
 _@@|    @  `@|@|: :`> |@:<**`|`|@>@ @ ..@.    :
  @    @ @@@.@  @@`;:|-|*;+-.`@@` _.`@ |   @@ :
 @ :^@@@ @ |@@@@@@@*^\:|-@% @;; -@@@.@ @ \  |
  |  :  .|@|@@_@:<   **-;+ %`|; @| @@@@@@ @%  @,
   |@@@@@@|@|@@@|@`=:|`|| ``@;,-` |@  @@ @ @   =
  @   @@@@|@.@.,@@`=;= , < :;|-^:@ @@,|||   @  @
 ||@@  @@@  @@@^@@` =;;--^-@-  /|``@|@|@ | . @@
@  @: |@@@@|@@ \@^@:--:-` :||-> .@@@@:_@:@    @
   |@ |: @@|@@@ ^|@@\/:@@@|: ^/@` |@@  @@@   @
  @| |@@ @@,@:@@ @|@@|:@@:@@:@@/|@,@@@@|@@ @
      @@ |-`@@@@ <@@@^@|^@. @@`@@@|@@| |@@@@|
   @@.@ @@|||/ |@@@ :@` @@   @|@@@@@@ @/|@ @ @
@@@:@@ @|@@@@@@@\@@`@||| |@@| |@|@@ @@@ .
     @@^-^@ \|||@@|||@|@ :@:@@@@@-.`^| |@@@  /`
```

**4. `portrait_Amelia_Earhart_1928_jpg`**
Caption: Young woman in a leather flying helmet with the chin strap fastened and a heavy coat with a wide collar, standing in front of a brick wall and looking up to her left.

```text
;==;**=:-*:;+--**+.?;+#??+?*+??**?=**;*?*;;;*=*:
;;;;==;=;;;**?:-*=:*?*?*%+?++?*??*******;**?;=*;
;;;?;?===*;=;=-*;:%*?*?++%?+++????*;;***;;**?**;
:=*;=?**:=.+-==.=-+*?#?+%;+++*#*+==+;?*;**;*;**=
#;-*;?*??;=**-.#=??+?+#?#???;+-#?;;:;= **?*;??**
-`;-;?*===;%=;**+*+-?++?+?.`?*.??*;=*=-?;**?#**?
`=:-`---=-=-**#??;=+*+++#-+#;%*;++*.:..-?**?+?;?
-::=:--=-====;-=+??++#+#.*#* ?. .:`*`:..-+;*?**=
=;::*;--=-=-=*??*;++-;%*#.*.`%;#.? -..::??;?*;*?
-:--::-=;=-=-*?*?+###++%%?%:*+?;;-=`.--*???*=?*+
:-=*-`:-.=-=*=-;=?%##%++*-+.?%#:+:?.%#`-**#*;+**
.:.:-.-:-.=:.;?=+??+#%%*%::*` `.-`?`%.:=**=-;;?;
::.::..:.:::.-...:%#+%#=*.=::=:.: `%-   -+;-=?;*
.:...::::.:::.-: :++#?++--.=::-:; .`; `  ``;;;-*
:.::.::::::.--` ``.+??%.#%=-.`:=:;;=**`` :==-=:;
::-:.:.``.:::::-`.?##%?-*#;. .:.::+:?`*` `-?#;%=
:-*:*-::;.::.*`:-:--@% :.::=:-``-`;...+.:`*:::?=
;:*=;=*`.:......::;  %`   :;.-:?==;?:#*::.. #:;-
 ::?.;```..`:.`::-....``````?;###?%%%?;+`:. .`-=
:::``?``.`......:..:..`.` .::+=##+##+=.::...`:.?
 ` =?;. `.. *.:.:::::```.-.: ;+++#+;?...:..::...
.``:-`:``.``.:.`:..`.:.:` `.*`.%#?*.::.:-.;.:`.`
`     ...```.. :``..``;`` `.?`:=-:..:.:......```
```` .-.-..``.```:.-.`````. ;-.-;....:::...`:```
```

**5. `portrait_Bill_Clinton_jpg`**
Caption: A colour portrait photograph of a grey-haired man smiling at the camera, wearing a dark suit, a light blue shirt and a patterned red and blue tie, framed from the chest up with a bookshelf and a flag behind him in soft indoor light.

```text
@ `    @ :=  :     |       |@
   @ @ @@ @  )  @@ |||  ;` @!@  | ^       |   :
  @ @ @@@ @-@@@||:` @. `@-@|%-@ |  @@   _ |:
 @  @ @@ @@)@  @|`@|  |@ -:    ||   \   @@@  @
    @@@@ @   @@@@@ |- >`||@@ @|     @    `  @:`
|@@@    @@:_@@ ^@.   @`@:||@ @@ ::    @  |:
 @@@@@:| @@@@<.` -- _ :| % :  @| ||  @|`@@@@ -@
 @ @@@_@@ @@@@`:       `  :>  @`|:|:|@@@@  @ |
: @ <  @@@:@@ |@  #  *: ` _ < @=-|:`^@@`  |
`@@ @|@@@   @=`:: +`` ``-.|:|  |:;|% @/@`    |@
 <   :> @_@| )`.   `+ `%`- @|@|:|* `` @ @@@ @  |
 |\@ :@ @@@@@   +/ `- `^@- %-^:|:/ @|@@|@ ||
@@  @@  ^@@@@|@  #?   \%@;:,::  `- `@/@@@@@ @@@
 _ @|@@@/@| @@@ `?   |<+;@`| :.^``|  @@`@ @= @
@@, @@@@|@@@@@@^` ``>`:`=:   ;``@@. @||@@   @@ @
:@|>@@@@  @@@@@@  @@@- | - :`-` @%,@ @@@@@ @  @
  _ @ @@ @@@ @@|@ @@  -\ :|:` |: @ @@@@@ `    @@
@  @@ /@@@ @@@@@@@|  | `,|*`|` ` |@ @@.  @@@
   @@@@ @ @ @ @@@@@ @|  @-_  ^@ @@@@@@@ @@ @   @
   @@ @@@@@ @ @@@@@@ @@ @ @%%@.=@/@@@@ @@  @
  @ @@@@@@ @@@@@@@@@< @ @@@% `@ @@@@.@@@  @@
    @ @@ @ @ @@@@@@@@ .@@ @ @:@.@ @ @@@@@@ @ @
@@| @ @ @@<@@@@@@@@@@ |@@@@@@@@@@@@@@@@@@@@@
@@ @@@   @ @@@ @@@@  .@@@ @@@.@@ @ @@ @ @@@@
```

**6. `portrait_Black_and_white_portrait_of_emperor_Meij`**
Caption: A black-and-white formal portrait of Emperor Meiji of Japan with short dark hair and a moustache, wearing an ornate dark military uniform with a sash and decorations.

```text
                      , |
       /                 @@ ^
             | ,      _  :
       ;     ,|@@| @ |-| >  @ @@: @
 @     |@    / %@@< _``@<    @ |@             @
   | . |    @ @  %_  + . %, ||@@@            .
   @|  /@\  | |     ` @ @   >@@@@-      \     ^
 @@  | @,  , `   `  %%%  @>/`,`@@ @-          @
   @   @ @   - %%\ #  +  <-\` -@` .@^   |
 | .  @@|  ^ ?` \ # %#_@ @@||@,@@`,  | | |
  @  :@|@ ,   - ` >@% ,%@`|@@/@@@  |    |
@( @. @@<@|@  |    <    @@@@@`@@@|  |:   |:
 @ @@@@@@_`@` `| @@@@@ |@ @@@@@@@@ @@ @|  @
 @  @@@@ ,@|\@ @@@@@@@@@@\@@@@@@@@\
>  @@@@@ @@.|@@||@@@@@@@@@@|@@@@@@@
  ^  @@@ @@|@%@ .@@@@@@@@@@@@@@@||    ^  ^@   \
 `<@@-|@@@^@@@@@_ @(@@@@@@@@@@|<@|@ @@@>|
@/-|@@@@@ @^ @|@@@@@@@@@@|@@@@@@@@  ) /
 @_` || @,:`^@@|,|@@@@|@:|@ @@@@@@@ @@^ @@@
- |   `.`  @-  @@@@@|@@,@@@ /|^@,@@ @@  ^@
     :  @|> @ | ^@@: :;|@@@-_,.||@|     @   `@
    |   @ ! |@@|| @@@@||@_@ @ ^  |  |  \ @
 `  |@@||_`@@@@|@/>@ :@@| :; :@ ||@@ < /@
           <`|- |@:=,`| /||  _|. |@|@@@ |
```

#### Line-art mode - 6 generated held-out samples (run 011, lineart_v3, sample decode)

**1. `lineart_002e822e19`**
Caption: Two Sesame Street characters, Bert and Ernie, standing side by side facing forward

```text
                 _-   _        )      ,
            "     ,     .         )  7
                   :        \\      .
   ,         .             =        '  _
       (           _ `      \          /
              - -  `--  `         _ _
         :   _  =__   |_:~   -
              \ /          _/ \ \/     /
          ~`8 : -_   .  '  ~ )/      '
    \/      /  ~  -         _         _|
         _   '  /| _ `  "\.\
     -     - ) 8$ /\._|   \  -       /
   |   / _ '  |  -  \_\_| |          $ \
         /        `  \    .           /
     -     `     |       (      |
          _       _ (  `      |      )
 .            _      _   ,
    _      .                           \
                            ,  |    |
         -         =     `   '| "
```

**2. `lineart_0052397707`**
Caption: Scarlet johannson sitting on a couch. 5 star hotel. Tower in Tokyo. Neonlight. Modern.

```text
;.-.?=+`#%%:=`*`.;. =?+-=.=*+?%.%+:=#`+;
`#?:=`%+?*`+?:=; ;`-= -?`+=#:+-*:#``#`?=
:;`??*`--%;** .-%?:; `#-:---;=-%;`*=`?*.
?`*+-;;;=:=#`=:- *:=#?;;.:;.+**`-:.`+;.;
..:.;;`:=; =-`;*:   .: +%=.#.-%:..;=;+;.
?= ? +-;%: :+``.= +::%.%%:-=?%;+.:?:?:?`
:?-+;*-?:-=?#.=-+ ??:=.=;:;=.=-`.?%+-*:;
:#=;`#%% --;+-#--=**`-;`%`?+;`--#-=.*`#`
+ :-..-*#-?:..;:`%`:?: ?;:??+?.`**=::-+*
%*=-`= #?:.:-#*:+:-;`%..;#;=*--+*`+; ?;;
.*%=?;`.. *??;%=-.`` *.#%+-%+ *: ?=%; `?
#?**`:`?*#+=-*?;=+-?=.`;`+%=;??:%?#;.-.:
; ?-%:?`..#-`?-`:**:+`#.%;+#?%?-.:-?..*-
-:`-#:=#;.:*+`+:= % :;;+`=-#:. +*?---;;`
.-.?* `.`=-;:?=*-+#`:?- =% -;.``:`;.*%?.
? ;-?:+.=? `=`;*:`+%+?;`-*:`??::.--`*=``
;=;:=- `?:*;=.`%*``-;. `=?-=;.=::%..-::#
#-* +=*-%-?;::;...  `+=`+=*:-`=-#*`;#:-.
#=*#%*%#``=?*:=-``=`#`;?-*-*`-= :`:;=*:#
*;#;?;`:;.*-*` `-:-;; =`:#`` . =`-%***.?
```

**3. `lineart_0080d1d826`**
Caption: A picture of a cute girl at a meadow, smiling, at night, in anime style

```text
?=;:#*?*:-::?:.`%-+:`:;?;;;?=`..*=.;:-`=
-=`-%.:#+==:.-;;`;?..-;;-+;``.%:%+%`:*:*
+:`;.-+;`:.*`:#:**:.-;+*=``:-:.*.`-* ``?
??+::`-:--``*?=`:`-%;*+-;=-:?=%?: =:*`*?
?-;:#:;-=?:+*.#=`---.?.-:*-?::-=:`.:+::*
.::`=-?*.?.`?.=:-:?:*`:#%.#;.:-#*--.`=.*
`?#: == *?-%- .#=`?-=*% =`:::;+`%:``-;.*
..*?:.=:-:.-=#+%% ??`=;%:` *:.%:`;`?*``=
;*.:  %*+??==#;=`?-:=++.-;:=?;;.;:#+. ;*
.`:-.:=#===`?=:``?`:%.#.+?.**+:-=.%:?-?:
%;#.::*;%:?-*:?;+*-;:..=;.*.``:;=..*-=``
;`*`:?- :-+%+?*:..=`;;:`.? :?-?`+-=#?.=?
.:`=?=?; -:-:.+-= `##: ?`=--?- =*= %;-%=
-`=++:;=;*;=?+##-# +?# -`+?=.;;`==`*:-;:
.:+.*=.;`#`; .-``  =.+`?..;-#.?+-?;:*`;?
=.;=--#=`::%?`#`.+-.:=`?.:`:+=+;:=  ;+.;
`:;`#=`.`+;.`% ;?`;.`*?+`:+*-#`?.=``;=;.
-:. +# -? `;-**;;=%:? -#-;:+:??:#?-;--+=
`**+.;`+-`-=.**=%-:*`%:?`#==:-+.++-::;*%
*.`-=#*:#*;`*.:==;?%%=%``?-*:-*:;-?+?:--
```

**4. `lineart_00b335fa49`**
Caption: Desktop computer setup with monitor, tower, keyboard, mouse, and speakers facing forward

```text
    /      _ ..   \_     __\__'|\.__.\_
    _     .`\   ) __     \_- -/   /.../
      -#  /   _      . \  _ _) _\,; )\|
        _/_ _   _    -'/\ \     \ _)/  \
              ./-$_  |: ._|( .)\\_`_ \
8    $.   /  (. |  - 8  _ \'  _/ | ' /_|
             /): _/  / _ //)   \| -/\ .|
_       ||    _. )  - / .    "- | ;-  .
    _'"_|\\ ) /|-  __ ~| $/'.= /_'/ __\
 _|  -_| _ __ \/   -/| _ ,  - $ |\ \. \
 _  '" /  ~.' /-| =  ' \\  )  -\_ |   |
    -  -  -'_ - '/: (___ )(\  __  ,''  |
   -.   | |       -  : \-'_  -  \   _ .
   '| '| )|__- \-_  /_` :('  . __) ` \_
           8$  : ' |   - -_\ |$/  .' \|'
     . -|   _' ~|  #   $\  |        \ '`
       =       ` _   =_._   |\ | /\| //|
       '  |  \  - | -  = -/ - | |'/\|'-/
              .. .   ,. _    -$ -    |~
   `  _      -_-_"   /_`.   \\_`. '_/).'
```

**5. `lineart_00d3b5fe0f`**
Caption: Photo of a pigeon in a well tailored suit getting a cup of coffee in a cafe in the morning

```text
=`-?=`. -;-.`====-==;; #-`?:=`?`-*:*:%-#
%` =`#`#.?%:++%-*+: +?+*- -.++%:=#*?+;``
=`::=#:.+=?-:+;+ *-.-`.;%=-*=-`::++?*;;;
:=-..+-.`%#=?*`..%. .*::+%-*=-`%.;.--?+.
*?;``:-:.?:;=-+-+.+-#=##..#+#--;--#.+;:-
-;*=*::`;:#:?.**+*??*+#.*:+##+?*=..?::;.
*?=;+*;=`:?;:%;#:=*`=+#* +*:=--%%#;#-.*`
:*:-=;*%=-.?.;*?%*=.` ;;=.:=#.%#*:--* *-
.%??*.:;=?-?#=++#?-=;+.-`=*?#--=*?`=+...
#-:? -;:-;*#;.##*--#;;%*#`:#-:?%..+#.*.;
;?-*--:.?*;+`::;##+;`?=#+?##.``-==*;?*=:
:*%:;?*` #;.#.`:  =- :=#%+:= ??:-;?:*`?;
:`;;;# -:.*`;.+=`= ? +?+%`.%+.`*??;*=*`*
-:+ :.+::%.+#%#? ``*+ `=+%- ?:+*%#%#==#.
`-;;-:+:;;.+`#%:**+=:%`-*?:-%. *-`;`:`*%
%?#-%..-.;`::*#* - ` ;;#-:.*;:::+-=:;?`;
:``.*=-.:=-==-;`+=`++=?=+.`*+ ` =*;-+`+:
-``.?`:#:#+% ` *.#?: -?`%:::?#.%-:#?`=:.
`: `:?-.-.`%=`#*? +;:== -;`+?.%-?#:;=+:.
=.. ` *:+`-.%#`=?-*..=;:``*=-#:==#-=:=*.
```

**6. `lineart_00e382e7e3`**
Caption: A tall penguin character standing upright with flippers extended and a small beak, facing left

```text
     ~_         __  _ ._  o _  /    _  .
              _   _  \   \  \    , \.\
         '/     .             . / |   |
      |        /\    _,-  ::  | ',".  ./
              |   _     .`  \  _  $   `
          |       .   , "       88;  ' |
    `  | (  $  : -  _ '   /|. /  |_ ) '
         \|    .  _|_ - -_=_       _
     /      8    /\ |   | __\.         ,
|  -  - _ _      _   \   ' -     _=   _'
     ._ \    ) ($_|. \. \ \/. :-  -
    -  '   $_      __'`\_  -- _      | |
|      -    \ | _ .:  |_- \ _  . '`  \
   (  |_      .  , _' - ,             '
  '     - $  \   _ |=     / \/  -   . |
        _ -    _ /"  /     |        -
              (       . .    8   '
  . ^     .   _   _   -  |     _   .
       /    ^.  _   _   ~  /)  ./
         '     _ "          `        '
```

### 6. Readability verdict (plain)

**No. A person cannot read these as portraits, objects or scenes.** The six portrait grids are
dense punctuation/glyph noise, with at best a vague central darker mass (samples 2 and 5);
no face, person or object is recognizable. The six line-art grids are either sparse
character fragments (samples 1, 4, 6) or dense punctuation noise (samples 2, 3, 5); none
clearly shows the caption subject. Metrics improved in places (portrait sample ink F1
0.5554 vs old run 006 0.5477 and run 008 0.5483; line-art sample char acc 0.3796 vs run 009
0.3493), but readability is still not achieved in either mode.

### 7. Did the ink amount match the target?

**Partly, not fully.**

- **Portrait mode:** overdraw fell from 2.37x (1,080.4 ink cells vs 456.7 target) to 1.56x in
  sample mode (711.7) and 1.24x in argmax (565.7). Per-sample mean absolute ink gap is 291.3
  cells (sample) / 293.3 cells (argmax) on a 1,152-cell grid. It still over-inks, and old run
  006 was closer already (517.4, 1.13x).
- **Line-art mode:** sample mode now nearly matches the target: 433.2 ink cells vs 409.9
  (1.06x; old run 009 sample 474.1, 1.16x), with mean per-sample gap 99.8 cells on an
  800-cell grid. Raw argmax under-inks: 305.6 cells (0.75x, mean gap 163.7).

So density-balanced sampling plus the ink-amount loss clearly cut the overdraw, but the
portrait model still over-draws and line-art argmax under-draws. The ink amount does not
fully match the target yet.

### 8. What still blocks readability

- **Image mode:** the clean pool still has almost no sparse converter-style rows (0 in
  0-10%, 5 in 10-25%, 34 in 25-50%; 3,460 dense Pickapic rows). Balanced sampling with a
  repeat cap lifts sparse draws to 10.2% of each epoch, but 5 rows in 10-25% cannot teach
  general sparse shape; converter-target rows for the Pickapic source images (same pinned
  converter as the held-out split) or many more sparse clean rows are needed. Overdraw is
  still 1.56x in sample mode; the 39 sparse rows are object-heavy vs held-out portraits;
  radius-1 local attention still lacks a global shape plan; and validation loss was still
  improving at epoch 8 (1.7296).
- **Text/style mode:** 1.41M params, 2 layers, one spatial latent block and 4 epochs only
  moved char acc 0.3493 -> 0.3796, while ink F1 fell 0.5762 -> 0.5533; validation stopped
  improving after epoch 3 (2.5198 -> 2.5336), and 20,501 caption-only rows still cannot
  produce a coherent layout. Raw argmax ink F1 is 0.3737. Needs more capacity/rows or image
  conditioning.
- **Both modes:** generated grids still look like glyph noise, not drawings. Keep reporting
  ink precision/recall and blank accuracy alongside blank collapse checks; do not tune on
  the held-out splits.

## Follow-up round 2 (runs 012-013): converter-style sparse targets, glyph cap and losses

### 1. What changed in this round

- **New sparse converter-style targets.** `scripts/import_converter_targets.py` rendered
  1,728 new rows from images the project already has, with the held-out face category
  settings (`asciinet_face`, face-aware crop, aspect 0.8, 128 columns, classic_ascii) for
  face rows and the matching category settings for object rows:
  - 1,669 derived converter targets from the existing Pickapic portrait image rows
    (`research_only`, re-rendered from the same source JPEG already in the clean pool);
  - 41 derived converter targets from rights-clear (public domain / CC) local face images
    that are NOT in the held-out split and had no accepted converter row yet;
  - 18 derived converter targets from rights-clear local general_object images.
  - **New rows: 1,728 derived converter targets, 0 new real human ASCII art rows.** No new
    images were downloaded and no human artwork was added; every new row is derived from
    art already in the project. Held-out split files were only read to exclude their ids,
    and no held-out row or old checkpoint was removed or changed.
- **Ink-density buckets before and after (all image rows in `accepted.jsonl`):**

  | stage | rows | 0-10% | 10-25% | 25-50% | >50% |
  |---|---|---|---|---|---|
  | before (runs 010/011 pool) | 3,903 | 0 | 9 | 46 | 3,848 |
  | after adding derived targets | 5,631 | 14 | 152 | 884 | 4,581 |
  | clean training rows after held-out drop (15 rows) | 5,616 | 11 | 133 | 793 | 4,117 |

  Mean target ink density on clean training rows fell from 0.8964 (run 010) to 0.7650.
  Balanced draws after the change (1,536 draws/epoch, max 4 repeats per row): 0-10% 44,
  10-25% 532, 25-50% 653, >50% 307. Sparse buckets now hold 37.5% of each epoch (was
  10.2%), and the previously empty 0-10% bucket is populated. The 0-10% bucket still has
  only 11 unique rows, so its 4x repeat cap limits it to 44 draws per epoch.
- **Glyph-noise changes (optional flags, off by default; old checkpoints still load):**
  - `--glyph-cap N` caps decoded cells to space plus the top N non-blank glyph types by
    training-target frequency (image run used N=12 glyph types, text run used N=16; the
    exact list is stored in `allowed_glyphs` in the checkpoint config). The cap applies to
    all decode modes
    (sample, argmax, confidence) in `generate` and in held-out evaluation.
  - `--continuity-weight` adds a local stroke-continuity loss on horizontal and vertical
    neighbour pairs: it matches the predicted probability that both cells are inked with
    the target both-inked state, and both-blank with target both-blank. Used 0.3 in both
    runs.
  - `--glyph-class-weight` adds a glyph ink-weight class cross-entropy (blank / light /
    medium / heavy), so punctuation glyphs must match the target cell's visual weight.
    Used 0.2 in both runs.
  - Tests: 5 new tests in `tests/test_glyph_and_continuity.py` cover continuity loss,
    glyph-class loss, glyph-cap selection, decode masking and old-config loading; 176 tests
    pass in total. Code change is commit `d19ce2f`.

### 2. Run 012 (image, masked_v4) config and history

| item | value |
|---|---|
| run | 012 image masked_v4 (`data/checkpoints/asciigpt_masked_v4_image_001.pt`) |
| rows | 5,616 clean image+caption rows (5,054 train / 562 val); 15 held-out face rows dropped as before |
| grid / model | 48x24; D128, 3 layers, 4 heads, FF256, patch 3/64/window 1, local radius 1, attentive caption, PAD token, matched image preprocessing; 1,277,282 params |
| losses | structure 0.1, blank class 0.5, blank penalty 0.05, ink amount 0.5, contour 0.3 (blur 5), continuity 0.3, glyph class 0.2, glyph cap 12 |
| sampling | balanced density buckets, 1,536 draws/epoch, max 4 repeats per row, weights 0.30/0.25/0.25/0.20 |
| optimisation | bs32, lr 0.003 cosine wd 0.01, seed 1337, 8 epochs, early stopping patience 3 (not triggered), best epoch 7 by val loss 3.1058; elapsed 1,537s (~25.6 min) CPU |

Epoch history (val loss / val char / val non-space / val ink gap / val pad):

| epoch | val_loss | val_char | val_ink | val_ink_gap | val_pad | seconds |
|---|---|---|---|---|---|---|
| 1 | 3.6471 | 0.1691 | 0.0819 | 0.2088 | 0.3479 | 170.20 |
| 2 | 3.4852 | 0.2227 | 0.0854 | 0.2319 | 0.1787 | 173.46 |
| 3 | 3.2841 | 0.2225 | 0.1420 | 0.1879 | 0.3302 | 203.25 |
| 4 | 3.2013 | 0.2440 | 0.1738 | 0.1932 | 0.2113 | 243.84 |
| 5 | 3.1515 | 0.2435 | 0.1672 | 0.1829 | 0.1938 | 179.23 |
| 6 | 3.2157 | 0.2485 | 0.1930 | 0.1832 | 0.1414 | 200.18 |
| 7 | 3.1058 | 0.2490 | 0.2183 | 0.1790 | 0.1573 | 180.46 |
| 8 | 3.1318 | 0.2609 | 0.1927 | 0.1852 | 0.1927 | 186.64 |

Validation loss here includes the new continuity and glyph-class terms and a different val
split (more converter-style rows), so it is not directly comparable to run 010's val loss.

### 3. Portrait held-out before/after (runs 006, 008, 010, 012)

Same recorded 50-portrait split and same targets as earlier tables. Generated/target ink
is average ink cells per 1,152-cell grid. The blank-collapse check passes for run 012 in
both modes (ink F1 > 0.35), although blank accuracy is high and should be watched.

| model | rows | char acc | non-space acc | ink F1 | blank acc | gen/target ink |
|---|---|---|---|---|---|---|
| masked_clean (run 006), sample | 50 | 0.4870 | 0.2115 | 0.5477 | 0.6639 | 517.4 / 456.7 (1.13x) |
| masked_v2 (run 008), sample | 50 | 0.0459 | 0.0167 | 0.5483 | 0.0657 | 1,080.4 / 456.7 (2.37x) |
| masked_v3 (run 010), sample | 50 | 0.3311 | 0.1392 | 0.5554 | 0.4608 | 711.7 / 456.7 (1.56x) |
| **masked_v4 (run 012), sample** | 50 | **0.5386** | **0.1860** | **0.5564** | **0.7614** | **423.4 / 456.7 (0.93x)** |
| masked_v3 (run 010), argmax | 50 | 0.4178 | 0.1710 | 0.4938 | 0.5770 | 565.7 / 456.7 (1.24x) |
| **masked_v4 (run 012), argmax** | 50 | **0.6012** | **0.2277** | **0.5109** | **0.8346** | **344.5 / 456.7 (0.75x)** |
| masked_clean (run 006), sample, unseen 35 | 35 | 0.4647 | 0.2016 | 0.5309 | 0.6296 | 543.1 / 452.3 (1.20x) |
| masked_v3 (run 010), sample, unseen 35 | 35 | 0.3305 | 0.1295 | 0.5428 | 0.4589 | 701.4 / 452.3 (1.55x) |
| **masked_v4 (run 012), sample, unseen 35** | 35 | **0.5283** | **0.1806** | **0.5497** | **0.7443** | **438.5 / 452.3 (0.97x)** |
| **masked_v4 (run 012), argmax, unseen 35** | 35 | **0.5892** | **0.2189** | **0.5056** | **0.8185** | **358.1 / 452.3 (0.79x)** |

- **Ink amount now nearly matches in sample mode.** Run 012 draws 423.4 ink cells vs
  456.7 target (0.93x; run 010 was 1.56x, run 008 2.37x). Mean per-sample absolute ink
  gap is 169.5 cells of 1,152 (run 010: 291.3). Argmax under-draws (344.5, 0.75x; mean gap
  216.7 cells).
- **Char and ink F1 moved.** Sample char acc 0.3311 -> 0.5386 (above old run 006's
  0.4870, best on this split so far), non-space 0.1392 -> 0.1860 (still below run 006's
  0.2115), ink F1 0.5554 -> 0.5564 (best so far), blank acc 0.4608 -> 0.7614. The high
  blank acc means part of the char-acc gain comes from predicting more blank/PAD cells;
  the ink F1 gain is small. On the unseen 35, sample char 0.5283, non-space 0.1806, ink F1
  0.5497, ink 438.5 vs 452.3 (0.97x).
- **Blank check:** passes overall and unseen in both modes (ink F1 0.5564 sample /
  0.5109 argmax, both above the 0.35 floor). But sample blank acc 0.7614 and argmax blank
  acc 0.8346 are above the 0.70 warning level, so monitor this in the next round.

### 4. Twelve actual held-out samples (6 portrait + 6 line-art, same sample decode)

Rows are the first six in sorted held-out id order for each split, sample decode
temperature 0.9 / top-k 20 / seed 1337, not cherry-picked. Raw files stay gitignored
under `data/reports/asciigpt/heldout-eval-v4-portrait/masked_v4_samples/` and
`data/reports/asciigpt/heldout-eval-v4-lineart/lineart_v4_samples/`.

#### Portrait mode - 6 generated held-out samples (run 012, masked_v4, sample decode, glyph cap 12)

**1. `portrait_19th_century_portrait_miniature_of_sitti`**
Caption: A framed miniature portrait painting of a seated woman in a pale blue and white gown, displayed inside an ornate gilded frame on a grey museum wall with a small scale bar beside it.

```text
            -    .    @        @      :  :  .
`               .         -       -
            @@      :     ``-        -
 -          =  :   `   ; @         -
       - -            :@:    :            . :
  @   @@-`   @   ::@@@=` @@`@=
        .        @@:-@; -=:-: @`
-    :        -  @   `.-%  @*.@  @        -
    -   -      @ @@@;   :` @:`@@-         `
       -      @  @ @:# +@ -?;@`              .
; =- ` = :@;  -  :```:?:- @ @`-:`      :  @
 @ :   @ @    @ @ + @`@`  ``+ - -.@:;--  `
 @  =   @  :  `@:` # ``` % ````@:::    ` .     *
             ?: :.   ` `# @:?@:@: @` : `.`  @ `
 ::-::      `  @` @+` ``   `@ @.`.@.@  :  @@@@@
..  ::=          `:` :` ? : ::?-*:@ `@@@@  `@@@:
;@   -   * ;;  ` %?* :;:*  :  @:;@:@=`@-@%@@@@=.
   : =     =    :+ -  *? #  @:+@@@`@.@`;@:@ . @@
    `- :       - `  `* : % ?@`:@+@ =#-?@@ @@@@@@
   ?   .    ::`:  -%` `::``-  ; : ;:@@ @ @@.- @@
     *      @    # #: #?% @?:`   :@@ *:: -  @  .
      ` -: `  :`` : ` ;.@   *    =: -  :@@   @=@
      `       @  - *`? : `` :    `` ;- .@@@;@
     ? : `   @. -+ @ @@ .@@  @ `:: `@  : @:@- .@
```

**2. `portrait_Ada_Lovelace_portrait_jpg`**
Caption: A painted portrait of a seated young woman with dark hair parted in the middle, wearing a dark dress with lace at the sleeves and a light shawl, shown from the waist up and turned slightly to her right against a plain dark background.

```text
            :=
   =                      =       =
                     :   .   :
                                .          ?@
 ;         -        .  -   `   .    @ :  -*
                             -  ` @ .@  @ @  :
        @            @@      @@ @@  @ @  .
            @ `     `  : .  = : ?@@@@:@ ``@`@@@@
         =  @.@@  @;  ` @@ :@ @ :@@@@@@@ ` @@``@
    *     + ;@ @;@.@%? ` @  +  :@ @@@``@@@ @  @@
     :   @ :@ @@@@@@@ @@- @`` @ @@ :@`+@@@@@ @
*      .   ;@@@@@ @`: @    @ @@ `  @ @@@@@@@@@ @
         @@@@@@`@@@@@:#: :- - @@@`@@@@@ @@@@@  @
:      @    @@ `@.`@?        @@@ %@` @@@@ @@@`@
      @    ``:`@`@@@@:` #`:. -:`@`@:@@@@@@@@@@@@
       ; @=@@ @@@@@@- @  @`:@`@@`@@@@@@@ @@@%@ @
          @@@@:@@@@@@   -@@@: @@%@@@@@@@ @@ @@@@
;           @@@@@@ @@+@@ `@@@ @ @@@@@@@@@@.@  @@
             :  @ @@ @ @ @ `@@ @@.@@@@@@  @@   @
    :         -@ @@.%@@- : @ `@@%@@ @`@@@@@.@@ :
     =      @   @@@@@@@`:? @@@@@@@@@@@@@@@@@@ :
            `  @@ @@@@@@@`@@@ @@@@-@ @@@.@@@@@@@
    ;        @@.  @@ @@@@@@@@@@*@@- @.   @@ @@@@
             @@ @. @ @@`@@` @@ @@  @  `@ .@@ @ @
```

**3. `portrait_Adele_McNeilan_Ballard_approximately_190`**
Caption: A sepia studio portrait photograph of a woman with dark curly hair pinned up, wearing a high-necked dark dress with lace trim and turned slightly to her left against a plain dark background.

```text
                                 :
                                 -
                                    .

                                @

                      @ :              -
                 @   - @`@@   @:
                    @  @ @@ @@@         . =    `
                 @@ .@`  ::@@@@@ @          `
              @ @:  .@ ; @    ..@
               @ @`*  :@=-+@    @@ @- @
   `             @:@@?`;:@@  .@@
                 @ @@* :-  %@-@@ @
                @@@ @`@-  `  .@ :  @
              :  @@@@ @`   @  @@    @ @
                 @- @  @- : - @   @ @ @
                 =@ @ :   @ @
               @  @@@ :@@@ :`@@@: @ @
                  @ @ ` @`@ `
                 @ @@@@   .@ @@      @
          @   @     :@@` @`@  @
                   : @@@ @  @      @
                    @ @          -
```

**4. `portrait_Amelia_Earhart_1928_jpg`**
Caption: Young woman in a leather flying helmet with the chin strap fastened and a heavy coat with a wide collar, standing in front of a brick wall and looking up to her left.

```text
                  +           :  *             ?
     ;         ?        *                  *
   = ;       ;           :     @
:   =     -      = `         `# ;: `
 ; =   =   -  *=      @ @   @@ # `@-  .  *
      ;   ;+  :    -  `      @?@@@`@ +
; -      . .=-   :: :   :;`? %@` %=@       *
  =:  -?+` ;  ::` `    `%::@=@ @:` =@    *
 @  `-=@ @;@ #=@   =    ` ``@#`@@@@:@@*
 @   :   ?- @``@     *@.@@@;@: ` @.`@@: :@
      @ -   @@@ :`@%-```-  *@@@`* :@+@ .@ =  *
     @  -*;@:;.` @@` *` @ @@;@:@``@@+ : @ #@  *+
   @@   @ @@@ @@@  @ :`@@@`@@. @ .@@.@@@@@ : :
 @   @    -@@ @@:`@@  @ :@@@@@:@;@@@@@ @@@-@  =*
@ @: @ -    @:`.@ **` `@%@: @@ -@@@@@@ ;@:% ` =
    @@@@:@@@@@@`@@@@ @@@:@@@@@ @@@%@ @@@@@.@@ ?
    @@@ @ @@@=@ @ @@=@ .@?:@@@ @@:@@`@? @@+:  ;
  `@` @ @ @@@@@@@@%@ @@ @@ @ @``` @`@@@`@ @.@@@@
.@@@@-@@@@@@@@@@@@@@@@@@@@  @@@@@@@@@ @@`@@:@@.@
 @`@@@@@@ @@@@@@@ @-@@@ @@@@ @%@@ %@ @` =@@@@ @;
  : @@ @@@@:=@@@ @@@@@@@@:@@.@@+ @@@` @@@@@  @
 @@@:@.@@@@ @@@ `@@ @@ :@@@@@@.@ `; @@@ :@-@`@ @
@ @@@@@@@ @@@@.`  @@ @ @@ @`# :@@ @@ @ @@@@@ @.@
@@* @@:@.@@  @   @@:@@@@@@@@@.@@@@  @   @@ @  @
```

**5. `portrait_Bill_Clinton_jpg`**
Caption: A colour portrait photograph of a grey-haired man smiling at the camera, wearing a dark suit, a light blue shirt and a patterned red and blue tie, framed from the chest up with a bookshelf and a flag behind him in soft indoor light.

```text
@ `@ @  .:@  -     @    -  -. `
   @  @ @@@      . @@=  ;@;@: . @ -@ @@     ` :
 `   @@:@@ =   : -=` . ;-=:@=;@ :  -:@  . @    ;
. @ @ @@ @@@ @@.:.@`@ @`-=-    @@   *   @@@  @
 @  @@@@ @     @@@ `*  ;@:@@;%:.=@@@ @  `:@ @-`
  @ @@  @::@@@@=@;@@@`-``- ` @@ --@ @@   @-@:@@@
`@@@@@@` @@@@ @` *::+ @: ` :  @    ;@ ..@ @@@@@@
 @ @@@@@@@@@@  `@@`  :-```:-  @= -@:  @@@ .@@`.
: @ @@.@@ - @  .  *  %: : . : @ ; :`;  .@@@@  :@
 @@@ .@@@ @@@@ @@ +`` ``  @:@   @@@@`@`@:  . .`
 #@@@:@@@*@` @@#   `  `:`-`;@*`:@- @.@@ @@@   @`
@@@@@@@ @@@@@ @ .  `@ `.;- `-+:: @@::@@`@ @`  @
@@ @@@  :@@@@`@ @@      ;?:` `@ `@@:@@@@.:@ @@ @
@- @`@@@@@` @@@@ @ @ -%-@ `-: =?`:`@@@@.@ @ .@@@
@@- @@@@`@@@@@@@ @  +`@:`:`:;- := @@@``@@`@@  @.
@ `@@@@@@ @@@@@@ @`  : -:: ` ; @ @@@@@@@@@`@@@`@
@@@@ @@@:@@@ @@.@ @@@ :` @-` `:-@@@@@@@@ .@@@@@`
 @@@@`%@@@ @@@@@@`` @:@@:-* : @`@`@@@@ `@@@@@ @@
@  @@@@ . @ @ @@@@@ ``@@ @@@@@@@@:@@@@@ @@@@@@@
 @ @@  @ @@ @@@@@@@@ @@ @@@@- @@@%@@@@ @. @@@  @
@@@ @@@@`@@@@@@@@@@@? @@@@@@@`@`@@@@ @@@  @  @
  : @ @@ @@@ @@@@@@:@ @@@@@ @:@:@ @ @@@@ @ .   @
@@  @@@ @@@@@@@@@@@@@ `@@@@@@@@@@@@@@@@@@ @` @ @
   @@@ @@@ @@@  @@@@`:@@@ @@@:@@@@ @@ @ @    @@
```

**6. `portrait_Black_and_white_portrait_of_emperor_Meij`**
Caption: A black-and-white formal portrait of Emperor Meiji of Japan with short dark hair and a moustache, wearing an ornate dark military uniform with a sash and decorations.

```text
                      + `
                         @  -
             - *       ` :@
              @      @:  @@@ @
                @@  @`` @@@@@@
     `           `-  @ @ @@@@`@@@            `
      `     @       @ ` @  @  @               `
     ``   @% @   `  +      @ *-@ @@ @         -
        @@   + ``@ ;     @@@@@@@.   =   -
 `     @   ;  @   @ @ ` @@@`@@@@
     -    % @ @@@ @` @ : :`@@-@
@   `@ @@@``  -@ @@ @@@@@@@@@.@ @        -=
     @ @@   `@`@ @@@@@ `@ @@@@@ @      -
   @ @@@:  `@@ @@@@@@@@@@%@@@@@@
 @  @@ @ @ @`@@@ @@@@@@@@@@ @ @@
@@:@  @  @@`@.@ @@@@@@@@@@@@@.@@@@
@:   @@@ @:@@@@@@`@@@@:@@@@@@@ - @
         @ . @`@@@@@@@@@@`@@@@@@@
@`=  @  @?-:- @ @ @@@@ @. @`@@        -
;     -@` `@   @@@@@ @@ @@@ @           `
        :  @     @@:@@:@@@@@@@ @@  @        .
            @  @@ @@ @   @ @@ @`@   @
 @      @@-:@  @ @@   @@`@-` :@ `@
          @` @ @ @ @  @@ ``  `    @@
```

### 5. Run 013 (text/style, masked_v4) config and history

| item | value |
|---|---|
| run | 013 line-art masked_v4 (`data/checkpoints/asciigpt_masked_v4_lineart_001.pt`) |
| rows | 22,501 line_art rows (20,501 train / 2,000 recorded held-out val); derived face/object rows excluded by `--categories line_art` |
| grid / model | 40x20; D112 (was D96), 2 layers, 4 heads, FF224 (was 192), local radius 1, 2 spatial latent blocks (was 1), attentive caption, PAD token; 1,710,322 params (was 1,414,050, +21%) |
| losses | structure 0.1, blank class 0.5, blank penalty 0.15, ink amount 0.5, contour 0.3 (blur 5), continuity 0.3, glyph class 0.2, glyph cap 16 |
| optimisation | bs64, lr 0.003 cosine wd 0.01, seed 1337, 3 epochs, early stopping patience 2, best epoch 3 by val loss 2.8886; elapsed 5,402s (~90.0 min) CPU |

Epoch history (val loss / val char / val non-space / val ink gap / val pad):

| epoch | val_loss | val_char | val_ink | val_ink_gap | val_pad | seconds |
|---|---|---|---|---|---|---|
| 1 | 2.9467 | 0.3651 | 0.0393 | 0.1464 | 0.6118 | 1854.12 |
| 2 | 2.9060 | 0.3582 | 0.0483 | 0.1376 | 0.5021 | 1835.28 |
| 3 | 2.8886 | 0.3617 | 0.0508 | 0.1412 | 0.5094 | 1712.37 |

Val loss still fell at epoch 3, so the larger model had not clearly saturated yet; 3 epochs
was the time budget chosen for this CPU round. Val loss includes the new loss terms, so it
is not comparable to run 011's val loss.

### 6. Line-art held-out before/after (runs 005, 007, 009, 011, 013)

Same recorded 2,000-row split and same targets as earlier tables. Generated/target ink is
average ink cells per 800-cell grid. Run 013 passes the blank-collapse check in both sample
and argmax mode (ink F1 > 0.35).

| model | rows | char acc | non-space acc | ink F1 | blank acc | gen/target ink |
|---|---|---|---|---|---|---|
| lineart_causal (run 005), sample | 2000 | 0.4228 | 0.0470 | 0.4568 | 0.5717 | 352.6 / 409.9 (0.86x) |
| lineart_masked (run 007), sample | 2000 | 0.3994 | 0.0529 | 0.5230 | 0.5248 | 392.5 / 409.9 (0.96x) |
| lineart_masked_v2 (run 009), sample | 2000 | 0.3493 | 0.0642 | 0.5762 | 0.4267 | 474.1 / 409.9 (1.16x) |
| lineart_masked_v3 (run 011), sample | 2000 | 0.3796 | 0.0572 | 0.5533 | 0.4795 | 433.2 / 409.9 (1.06x) |
| **lineart_masked_v4 (run 013), sample** | 2000 | **0.3865** | **0.0586** | **0.5506** | **0.4886** | **425.8 / 409.9 (1.04x)** |
| lineart_masked_v3 (run 011), raw argmax | 2000 | 0.4852 | 0.0428 | 0.3737 | 0.6231 | 305.6 / 409.9 (0.75x) |
| **lineart_masked_v4 (run 013), raw argmax** | 2000 | **0.4834** | **0.0454** | **0.3857** | **0.6181** | **311.7 / 409.9 (0.76x)** |

- **Text/style moved only a little.** Sample char acc 0.3796 -> 0.3865 (run 009 0.3493);
  non-space 0.0572 -> 0.0586; ink F1 0.5506 (was 0.5533, still below run 009's 0.5762);
  blank acc 0.4795 -> 0.4886. Sample ink 425.8 vs 409.9 (1.04x; mean per-sample absolute
  gap 99.1 cells of 800). Raw argmax ink F1 0.3737 -> 0.3857 and char 0.4834, but argmax
  under-draws (311.7, 0.76x; mean gap 157.8 cells) and no longer needs a blank margin to
  pass the blank check.
- **More capacity (1.71M params, D112, second spatial block) did not stop the glyph noise.**
  Validation loss still improved at epoch 3, but held-out metrics changed by <0.01 and the
  samples are still glyph noise. The capacity increase is not enough on its own.

#### Line-art mode - 6 generated held-out samples (run 013, lineart_v4, sample decode, glyph cap 16)

**1. `lineart_002e822e19`**
Caption: Two Sesame Street characters, Bert and Ernie, standing side by side facing forward

```text
                 _    _        /     _.
        .         ' _   .         /
                _  #     |  \\      .
   :         .                    //'  |
       '           _ __     .          _
    .         - -  :--  =         . |
        .\   _   __   |_|    -       \ |
             _. .|   .     _/ | |.  ;  /
             /# -_   \  '  + `/      '_
    ./        /   / /       _    '    '
         _   '  |- \ =  %..-           \
     /     -/= '/ |.\_-      /       /
   |   | _ '  /  -__|-\ - /   |        |
         | _      `  .    .           '
     |     `     /  .   \=   -
          _       _ :- `      _      `
|'            _      _ .'     /
    _      .        _  '   \           /
                  _     /      /    /
         -          '    : |   '\      '
```

**2. `lineart_0052397707`**
Caption: Scarlet johannson sitting on a couch. 5 star hotel. Tower in Tokyo. Neonlight. Modern.

```text
` . `=;?##+... ?.;._.:+-...;..#.%+-: -+*
.%` .?#;+-?;+-?:%:%-*%.;?+. -`=*-#**#..*
 `:*-`?=.#*++#= #-.:|:`..-..;=.%..?\= =
-?``==::?-?`* =.%`. ;-**=-:= +=;-.=;+;.*
:= -**.-.:%? ?*;-% %=.%+#:=`=*%._=..;+=`
`.+.%+=*#-%-*?. ?%:..#=;#-?*-_*`*...`.`.
 `++:`= -.#=;-:?-;--.` :?-` =#?;*:%+-?.;
 #.*=++#%  *?`;==:++ =+-*  ?|::?#-*|?* .
;+; `==`+==_..+%.# `.?;-?  =*.=;+`=..:+?
%*:-.?%+=- -`;*`:`=%.=  *#?:;`: `?+: ;;=
 *%: ?: =-*.`*%?.- -;+-%;?=#`%;=%%: ; =-
#?*.?-::*-*:.+=.?:`=`  # ?%:;``-#*|`-``:
-+?*%-? ==_= =. -+* :-;-_-*#`%::.-`*--;;
. ==#-:#*  ;* *`:# #`**?-:.#.`#_;*`='*-.
::`.*+=` .`?_.:+=*#- .=+-%+.?==`-=?.?%*:
?+.+?\;=.?+ .-?+ -*%-.?- *-`::--`==`?=.`
-:. :=+ :-*?.  %*-- ?`+-::.:*`:--%`*=.`#
#-*;+:*`% :.--?=``++`=:-; *-.=:.#?-; .=:
#:*#%*%#``.:*-.=--.=#-?:.*. `.: --.;:`-#
*.#.?:  *-*=*-;-= =:?; -.#``+-+*`=%;;:-;
```

**3. `lineart_0080d1d826`**
Caption: A picture of a cute girl at a meadow, smiling, at night, in anime style

```text
?=;:#*?*:-::?:.`%.+.`-;?;;;*=-:.?=.;:-`=
==`-%=:#+`;:==.;.;.==:;?:+;..`%:%+%.`?:?
+.`;.-+`=:-*`:#:**:?`.+*==;-:-=*=.-? ``*
- +::?=:==;`*-.=:`=%=++-..-:==%?- .-?`?*
?`;:#:`=.?:+*-#=`---.:..:*.?::-=-;=-+:`?
.:*``.?*=`-.?-=`-`:?*`?#%`#*-:=#*--`=..?
`?%: -* *=-%. .#+??-=*% *.:::;+;%:``-;.?
.#*?:.;:.:.-=#=%% :?.;+%:# +..%:??.;?-:-
-*.:  %*+=.=?#++`.+.=--`;*`*?=;=;:#+. ;?
.`:-.:;#??;`-*:``:`.%?#:=?`+++ .`=%:*`*:
#;#=::*?%:-=::-+=*?;?::=*#+....;?-.?=.``
-`*`:?.%:-*%.:*.::;`+*.`:-%`?-?-+-=#*-=*
`:`=?=?; -:%:.+-;%`##.%-`=--?-%?*= %;-%=
-`=++:;=?*;?=*##?# *-# ?`*?;`;=.==-?:-;:
.:-.*=-;`#%;#.-``  =.+`?..;-#%?=-?;:?`;*
-`;=--#=`::%?:#`:*-;:=:=::.`+?+;:=  :+.;
`:;` =...+;.`% ;?`;::*?+.:+*- .?:=:`;=;.
-`: +# -?#.;-**;;=%`= -#-; +`;;. *-*--+=
:** *;. - -=:**=%-:*:%.?.#==:-+`++-::;*%
*:`:=#?:#*;`*.:==?`%%=%``?-?--?:;-*+*:--
```

**4. `lineart_00b335fa49`**
Caption: Desktop computer setup with monitor, tower, keyboard, mouse, and speakers facing forward

```text
    \      _ .. __\   _ _ \-. `:\ __ \__
    _     - \   '_   _  _\ '_ -|_ - \\/_
      -;  .   _    __\ |_    -  . = ' |_
        _._ _  _     | .\ \   _    |/ .|
              /|-;|  \  -_|# /' |_ |\|\_
         _\ _ . \  |    _//'  \.'_ ' / \
   :         \:  _|  | _'/-    /_||.| /\
/       -  -  _\ `  - / .    %  \ -:/| |
    _ ' |   = /|-  __  /  \ .. .\'  __ |
 _|   _| _ __ \|   -|| _ = \- #/\/|_.| |
 _  '  / _ '  /-| %  ' \\  :  ./_ \ ||\|
    -  -  / _ - '/# :___ ` -. _\||;.'| \
   -.   | -|      -  = \/'_  '    _ _ .|
   '| '| \||_/|./_  \_: /;.  . /_: =| .|
            ;  # ' -   -  |-|_ /|  '//\'
        |    ' *|   _ _%\_ | |    | \' ;
                     ; .    |'  |/'   /_
       .  |  \  - | -  * -/ ' | |/'\|/`'
              \\ . _ |. _    -% -  '  ;
      _      -_-_|   |__\   .`_*'' / -`
```

**5. `lineart_00d3b5fe0f`**
Caption: Photo of a pigeon in a well tailored suit getting a cup of coffee in a cafe in the morning

```text
=--?==. -;-.=``==.``;; #`-?.=-*-:?`?:%-%
%- ==#=#-?%:++%=*+: +.+*=  =++%:.#?*+;``
;-::`#:-+;?=:+.+ *=-``?.%`-*?:.--:+*?;;-
:=--.+--`%%;?*;-=%- -+:?+%=`.-`%:;=..*+.
*?;;-:=:-`:`;?*.*.*-#+##.:#+#?-`=-#=+;`;
;;*.*::?;:*:?-++*+::*=#?+:*##+?*-`?.::;.
*?``+*?.`:?;:%;#:+*.=+#* ;+:*`-%%#.#-=?`
:*:.``*%??-:.;+?%*;`. ++*``=#.%#*:::? *=
. ??*.:`;=??`*;+#%+==-`-:=+?#-`.*;;.+..:
 =:? .;:.;+#?.##*==#;+%*#::#=:`%=-+#.?.=
-?=*..:.?*?*:::+##-*`.+#=-##`...?`*;*?-:
:*%:;?*`%#;. .`.% +- .;#%=:# ??:-;?:?`?-
:`;;;# -`.*:=.;;`; ?%=?*%`.%`:.*??;?=*:?
=:+ :.+::%.+#%#? ``+; `;=%? =`+;%#%#==#;
`-;;-:+:;?.+: %%++*=:%`-+-`-%. *..;.:`*%
%?#-%.`-.?`=:*#+ - `#=; -.:;?:::+-=:;*`=
:.`.*=-.:=-==-;:+=`+*??=+`.*+#.#=?;-+`+:
=:``?`:#:#+% `=*.#=` -=:%```=#`%-`#*:=..
:` :.?-:-:`%=`#*?  *.==+-?:+?;%-* :;=+:.
=:: ` ?` .-:%#:=;-*`.=;:`.*=-#*== -=:=*:
```

**6. `lineart_00e382e7e3`**
Caption: A tall penguin character standing upright with flippers extended and a small beak, facing left

```text
     :_         __    ._  .  _.'_____\ .
             ._   _  \   \  \\   - \_
         '\     .             . /.|  _\
      |.   -   /\    _`/  ;;_ | ';.\   _
              /   _     \|  . '_  #  |=
          \ |     \   :         /.=  '\|
    ;  / :-    #    - '   .\. |  \_ \ '_
         .\ _  \  _._ - /_ \  |\   /
     /      /    /. |   | __|..|/|  |  -
|  -  | _ _      _   .    --  _/ |'   _.
  \  \_ .    : `+_/\/.\ \ ./. =-\ -
 /  -  '   /-      __'`._  \\ /  // '| |
|    _ -    . / _-';  /_/ - _  . ':-|/
   `  |_      \  '  '_| |     /       /
  `   | -    .   _ |%     \ -/  -.  .  |
        _ -    _ /;  /     _       /- __
              :       . .       //
  '     _ '_  _   _   -  .     _   .   '
       |-   +\  _       `  |   ./\   \
         '     _  '         .  /  '  '
```

### 7. Did a person read the samples? (plain yes or no)

**No. A person still cannot read these 12 samples as portraits, objects or scenes.**

The six portrait samples are mostly `@` blobs and punctuation texture. Some have a vague
central mass (for example sample 2 and sample 6), but no face, person or object is
recognizable. The six line-art samples are sparse fragments or dense punctuation noise;
none shows the caption subject. The glyph cap removed the rarest glyph types (sample
portrait output now uses only the 12 allowed glyphs; line-art uses 16) and the continuity
and glyph-class losses changed the training signal, but the output is still glyph noise,
not readable shapes.

### 8. Did the ink amount match the target?

**Yes in sample mode for both modes, no in argmax mode.**

- **Portrait mode (1,152-cell grid, target 456.7):** sample mode draws 423.4 ink cells
  (0.93x; run 010 was 1.56x, run 008 2.37x), mean per-sample absolute gap 169.5 cells
  (run 010 291.3). Argmax draws 344.5 cells (0.75x, gap 216.7).
- **Line-art mode (800-cell grid, target 409.9):** sample mode draws 425.8 cells (1.04x;
  run 011 1.06x, run 009 1.16x), mean gap 99.1 cells. Argmax draws 311.7 cells (0.76x,
  gap 157.8).
- So the sparse converter targets plus balanced buckets and the ink-amount loss brought
  the portrait overdraw down to a small under-draw in sample mode; argmax still
  under-draws in both modes.

### 9. What still blocks readability

- **Portrait mode:** the training pool now matches the held-out converter style and
  density much better (clean training buckets 11 / 133 / 793 / 4,117; mean density 0.765
  vs 0.896), and ink amount is close. But the samples are `@` texture without clear
  portraits. Possible causes: the derived source images are Pickapic prompts, not curated
  portrait photos (their captions are short prompts, not visual descriptions); the masked
  decoder still uses radius-1 local attention with no global shape plan; blank accuracy is
  high (0.7614 sample / 0.8346 argmax) so the model buys char accuracy with blank cells;
  the 0-10% bucket still has only 11 unique rows.
- **Text/style mode:** more capacity (1.71M params, D112, 2 spatial blocks) gave only a
  small char-acc gain (0.3796 -> 0.3865) and ink F1 stayed flat (0.5506); val loss was
  still falling at epoch 3, so more epochs may help, but caption-only conditioning still
  cannot make a coherent layout. Image conditioning or much more capacity/data is still
  needed.
- **Both modes:** glyph noise remains. The glyph cap is a decode-time cap only; it does
  not make the model use glyphs as strokes of a shape. Next steps should target spatial
  conditioning (wider local attention or global shape plan), stronger shape targets, or
  image conditioning for text/style mode; keep the blank check and do not tune on the
  held-out splits.