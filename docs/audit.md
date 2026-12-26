# Audit of the previous implementation

Completed 2026-12-25, before the pipeline rewrite.

## What was in the repository

The checkout contained no dataset code, no training code and no configuration. It contained:

- `README.md` — the ASCII LLM proposal (Fast/Heavy models) and an experiment log.
- `experiments/sve-audit/` — a script that downloads the pinned SVE line-art parquet, verifies its SHA-256 and counts how many drawings fit a given canvas. Conclusion: 12,122 originals fit 64×32, 13,647 are printable ASCII, and a blank grid would already score 92.6% character accuracy.
- `experiments/asciinet-faces/` — the released AsciiNet evaluated on two portraits at 128–384 columns. Conclusion: tight crops and light backgrounds helped, full portraits lost facial detail at 64–128 columns.
- `experiments/grainrad/` — Grainrad renders of one portrait plus `settings.json`. Conclusion: Unicode blocks preserved the most detail, the standard charset was the best printable option, and cell proportions needed correcting.

An earlier scratch tree in this workspace (a hand-rolled converter, a small trainable ASCII model and an ad-hoc CLI) was not part of the repository, had no licence provenance for its data and duplicated work the proposal defers. It was removed rather than merged; nothing from it is referenced below.

## What was missing

| Area | State before | Consequence |
|---|---|---|
| Dataset format | none | no way to store `image → caption → ASCII` |
| Image→ASCII code | experiment scripts only (`run_faces.py`, one-off) | no reusable converter, no per-category settings |
| Captions | none | artworks had no text supervision |
| AsciiNet integration | cloned ad hoc inside an experiment | no pinned revision, no weight verification, no reuse |
| Portrait specialisation | none | release loses facial detail exactly where the dataset needs it |
| Validation | none | duplicates, blank renders and unlicensed sources would enter the dataset silently |
| Splits / export | none | no reproducible training set |

## What was preserved

- Every experiment directory and its conclusions; the README experiment log is intact and gained one row (007).
- The SVE audit's pinned revision and checksum, now used by `scripts/import_sve.py` so the import is byte-identical to the audited file.
- The AsciiNet findings (crop, light background, column count) became the defaults of the `asciinet` converter and of the portrait teacher.
- The Grainrad findings became the `grainrad` converter: the standard charset for printable ASCII, blocks for Unicode, and cell-aspect compensation on by default.

## What was added

```
asciigpt/
  ascii_art.py        ramps, glyph density, ink grids, rendering helpers
  imaging.py          loading, cropping, face detection, stats, phash
  sources.py          source manifest, licence registry
  schema.py           the training-example record
  portrait.py         face-aware teacher used for the fine-tune
  config.py           defaults + YAML merge, per-converter sections
  cli.py              audit, converters, generate, validate, export,
                      finetune, benchmark, review, verify-grainrad, status, caption
  captions/           sidecar (curated) → VLM (BLIP) → heuristic
  converters/         classic, grainrad, lineart, asciinet, registry
  quality/            metrics, validator, review report
  pipeline/           state, splits, generate, validate, export, benchmark
  asciinet/           fine-tuning on the released checkpoint
scripts/              setup_asciinet.sh, fetch_sources.py, contact_sheet.py,
                      import_lineart.py, import_sve.py
configs/              pipeline.yaml, sources/*.json
tests/                schema, converters, quality, validator, captions, pipeline
```

## Deliberate decisions

- **No main-model training.** The 500M ASCII-GPT model is out of scope; the repository only produces its dataset.
- **Checkpoints are read-only inputs.** `data/checkpoints/asciinet_general.pt` is the verified release; the fine-tune writes a separate file.
- **Grainrad is a renderer.** Its character mapping was fitted against saved exports (92.8% cell agreement on printable ASCII, 96.6% with blocks) instead of being treated as a trainable model.
- **Captions are not invented.** Missing captions are recorded as missing and the row is held back, rather than filled with a plausible-sounding guess.
- **Nothing is deleted by validation.** Rejected rows go to `rejected.jsonl` with their findings.
- **Licences are first-class.** Every manifest entry carries a licence key from `sources.LICENSES`; unknown licences are rejected at fetch time and `research_only` rows are marked non-redistributable.

## Known gaps left open

- The internal Grainrad reproduction is a fit, not the real tool; `verify-grainrad` exists to check it against exports when they are available.
- Captions for landscapes and still life are still being curated; only portraits and the three project-authored line-art pieces have human captions today.
- The portrait fine-tune is trained on 19 images and evaluated on 5. It is a first signal, not a conclusion.
- No licence audit of the portrait set beyond the Wikimedia metadata: attribution is recorded per row, but redistribution of the images themselves was not reviewed.
