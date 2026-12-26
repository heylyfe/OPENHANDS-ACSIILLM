# Status

Updated after each push to main. Numbers are from local runs; datasets, images and
weights stay out of git.

## Done

- Captioned dataset pipeline with four independently configured categories (face,
  general_object, detailed_shading, line_art), per-category quality gates, durable
  manual review and a resumable generate -> validate -> review -> export flow.
- Portrait pool grown to 110 sources with 112 curated caption entries (49 new
  fetched portraits, all captioned by eye). Recorded held-out split at
  `data/state/held_out.json`: 50 held-out portraits, 60 training portraits (seed
  1337). Fine-tune and benchmark use the recorded split; overlap is refused.
- Human ASCII art importers added, bulk data kept out of git:
  - Pickapic ASCII (`wendlerc/pickapic-ascii-art-small`, revision `91f84f17...`):
    licence not stated on the card, imported as `research_only` with provenance.
    6,858 of 10,000 rows imported (caption length/safety/placeholder, printable
    ASCII, dimensions, ink and duplicate checks); all 6,858 pass validation.
  - SVE (`p-hoep/ascii-art-sve-10k`, revision `6a4f4b75...`, CC BY-NC 4.0,
    `research_only`): all 12,122 originals fitting 64×32 imported with source
    descriptions as captions; 10,969 accepted after validation (825 duplicate,
    339 too short, 4 placeholder, 1 too little ink).
- Local full-manifest validation now has 17,973 accepted rows: 17,830 line_art
  (6,858 Pickapic + 10,969 SVE + 3 project), 34 face, 35 general_object, 74
  detailed_shading. Tracked baseline manifest still has 307 source rows and 213
  accepted rows without research-only imports.
- Portrait fine-tune v11 was stopped at step 50 when the plan changed (partial
  snapshots at steps 25/50, val_acc 0.844; no final checkpoint/report). The
  v-numbered loss-trick line is closed: v9/v10 showed the teacher ceiling.
- Earlier fixes kept: printable-ASCII line-art validation and duplicate
  signature; Commons licence versions and search retries; font fallback;
  validate keeps newest regenerated candidate; teacher options reach pipeline
  cache and benchmark; fetch restores missing manifest images.
- Caption precedence fixed: manifest captions are added without overwriting
  curated sidecars and keep their real caption provider (`sve_description`,
  `source_caption`) instead of being labelled `human_curated`.
- ASCII-GPT baseline added and trained (run 001): 431,439 params, 48x24 grid,
  143 image+caption accepted rows (129 train / 14 val), 10 epochs in 183s.
  Train loss 2.2947 -> 1.1973, val loss 1.1857 -> 1.0371, val char acc 0.7046
  (non-space 0.4872). Checkpoint `data/checkpoints/asciigpt_tiny_001.pt` and
  samples/report under `data/reports/asciigpt/001-tiny-baseline/` (gitignored).
  Greedy decoding collapsed to `=`; top-k samples are saved. Smoke test included.

## Current numbers

| item | value |
|---|---|
| tests on main | 107 passing |
| tracked baseline accepted rows | 213 (34 face, 35 general_object, 74 detailed_shading, 70 line_art) |
| local full accepted rows (incl. research-only imports) | 17,973 (34 face, 35 general_object, 74 detailed_shading, 17,830 line_art) |
| portrait sources / curated caption entries | 110 / 112 |
| held-out portraits / training portraits | 50 / 60 recorded in `data/state/held_out.json` |
| Pickapic accepted / imported | 6,858 / 6,858 (of 10,000 scanned) |
| SVE accepted / imported | 10,969 / 12,137 rows in manifest (12,122 fit 64×32 plus 15 earlier 80×40) |
| ASCII-GPT baseline | 431,439 params; 143 rows (129/14); train loss 2.2947 -> 1.1973, val loss 1.1857 -> 1.0371; val char acc 0.7046 |
| clean checkout | earlier full line-art/review/export test at cbdd597; full four-category rerun pending |

## Next

1. Multi-caption support per source image and teacher weakness/better-teacher
   documentation.
2. Full clean-checkout pipeline rerun for all four categories (fetch, generate,
   validate, review with saved decisions, export, splits).
3. Delete temporary deploy key `174528034` and local SSH files when done.
