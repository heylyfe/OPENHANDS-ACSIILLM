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
