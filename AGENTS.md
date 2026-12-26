# Repository notes

ASCII-GPT research repo: a captioned ASCII-art dataset pipeline plus the model work that
will consume it. Local-first; datasets, checkpoints and images stay out of git.

## Layout

- `asciigpt/` — package. `converters/` (asciinet, grainrad, lineart), `quality/`
  (validator, metrics, report), `pipeline/` (generate, validate, export, splits),
  `asciinet/finetune.py` (portrait distillation), `cli.py` (all commands).
- `configs/pipeline.yaml` — every category and converter is configured independently.
  Category → converter mapping is the switchboard; thresholds live under `quality`.
- `scripts/` — source fetching, line-art import, snapshot scoring, contact sheets.
- `docs/dataset-pipeline.md`, `docs/portrait-finetune.md`, `docs/audit.md` — design,
  experiment record, and what changed versus the previous code.
- `data/` — gitignored except `data/state/review_decisions.json` and
  `data/reports/reviews/*.json` (human annotations, worth versioning).

## Commands

```sh
python -m pytest tests -q
python -m asciigpt generate --category face      # resumable
python -m asciigpt validate
python -m asciigpt review                        # -> data/reports/review.html
python -m asciigpt review --merge decisions.json
python -m asciigpt export
python -m asciigpt finetune --cols 128 --snapshot-every 25 --teacher-mode pipeline
python -m asciigpt benchmark --cols 128 [--finetuned-checkpoint path]
python scripts/score_snapshots.py data/checkpoints/snapshots/<run>
```

Long runs (finetune, benchmark, batch generate) take 5+ minutes: start them with
`nohup ... &` and poll the log rather than blocking the shell.

## Conventions and gotchas

- Never overwrite a checkpoint. `run_finetune` raises `FileExistsError` on an existing
  path; write a new name (`..._v5.pt`) and keep older runs for comparison.
- `validate` rebuilds `accepted.jsonl` / `rejected.jsonl` from the candidate list on every
  run, so manual verdicts must live in `data/state/review_decisions.json`; they are
  re-applied automatically. Both files share one flat schema (example fields at the top
  level) so a row can move between them unchanged.
- Quality thresholds are per category (`quality.category_thresholds`). The composite score
  is not comparable across renderers: AsciiNet sits near 0.3, Grainrad near 0.8. A global
  cut-off rejects every AsciiNet portrait.
- The composite score correlates only loosely with legibility, and face IoU rewards smooth
  tonal blobs — the opposite of what a glyph grid does well. Visual inspection is part of
  the pipeline, not a nicety.
- Do not generate faces at scale. The portrait fine-tune never cleared its pre-registered
  rule (see `docs/portrait-finetune.md`); the released checkpoint is the face converter and
  bulk generation stays gated until a run clears it.
- Never train the 500M ASCII-GPT model in this repo yet, and never discard an earlier
  experiment: append results to the docs and the README experiment log.
- Held-out portrait ids for the fine-tune live in `data/state/held_out.json`; do not
  generate dataset rows from them.
