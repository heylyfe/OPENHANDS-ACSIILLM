# Status

Updated after each push to main. Numbers are from local runs; datasets, images and
weights stay out of git.

## Done

- Captioned dataset pipeline with four independently configured categories (face,
  general_object, detailed_shading, line_art), per-category quality gates, durable
  manual review and a resumable generate -> validate -> review -> export flow.
- Dataset grown to 213 accepted rows, all with hand-written captions: 34 face, 35
  general_object, 74 detailed_shading, 70 line_art.
- Line art: 67 captioned drawings from the pinned SVE dataset revision (CC BY-NC
  4.0, research_only) plus 3 project drawings; all 70 pass.
- General objects: 53 Commons sources fetched with licence and revision, all
  captioned by eye, 35 pass validation.
- Detailed shading: 74 Commons sources fetched, all captioned by eye, Grainrad
  renders all 74 and all pass.
- Faces: 61 portrait sources with images and captions (45 from Commons, plus
  restored historical portraits and new searches); released AsciiNet renders all
  61, 34 pass validation with curated captions.
- Portrait fine-tune v1-v5 recorded in `docs/portrait-finetune.md`; none cleared
  the acceptance rule. v9 running: 61 portraits, no-fade teacher, inverse_sqrt
  loss weighting.
- Bugs fixed on the way: printable-ASCII line-art validation and duplicate
  signature; Commons revision recording/retries and CC BY/BY-SA 2.0-3.0 licence
  versions; cached DejaVu font fallback for AsciiNet; OpenCV below 5 pin for Haar
  cascades; contact-sheet font fallback; validate keeps newest regenerated
  candidate; missing source titles added to fetch configs.

## Current numbers

| item | value |
|---|---|
| tests on main | 85 passing |
| accepted rows | 213 (34 face, 35 general_object, 74 detailed_shading, 70 line_art) |
| captions | all 213 accepted rows human_curated, none heuristic/VLM |
| portrait sources | 61 with images and curated captions |
| released AsciiNet on the 60 rendered portraits | composite 0.3118, edge F1 0.6556 |
| no-fade teacher on the 61 portraits | composite 0.3532, edge F1 0.6350 |
| best fine-tune so far (v5 step 100, 9 held out) | composite 0.2949 (+0.0205), CI -0.0077 to +0.0475, edge F1 0.5668 (-0.0453): loss |

## Next

1. Let v9 fine-tune finish, score snapshots on its 12 held-out portraits, and
   benchmark the best checkpoint under the pre-registered rule (composite +0.02,
   win rate 0.6, CI excluding zero, edge F1 not falling).
2. If a run wins, re-benchmark against the released checkpoint and decide whether
   bulk face generation can be ungated.
3. Test the whole pipeline from a clean checkout and add a test for each fix.
