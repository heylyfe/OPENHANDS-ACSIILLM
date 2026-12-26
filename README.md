# ASCII LLM

Generate detailed, shaded ASCII art directly from text. Image converters are for preparing training examples only. At inference, the model draws characters.

- **Fast** aims for a complete drawing in under one second. Our first candidate is a small masked transformer that fills a grid in parallel.
- **Heavy** will explore planning individual objects, placing them together and revising the drawing with visual feedback.

Both are proposals. We haven't trained or timed either model yet.

## Dataset pipeline (v0.2)

The 500M ASCII-GPT model is not trained yet. This repository builds the captioned ASCII artwork dataset first, plus small CPU baseline training loops: 0.43M image+caption model and a 1.0M text/style model that can use the human line-art corpus without source images.

| Category | Generation source | Converter |
|---|---|---|
| Faces and portraits | Released AsciiNet (portrait profile) | `asciinet_face` |
| General objects | Original AsciiNet | `asciinet_general` |
| Detailed shading | Grainrad | `grainrad` (internal reproduction, or the real tool) |
| Line art | Existing human-created artwork | `lineart_human` |

Every example stores `image → caption → ASCII artwork` plus full provenance (source file, licence, converter, checkpoint, rendering options, quality metrics). The released AsciiNet checkpoint stays untouched; the portrait fine-tune is a separate file.

```sh
pip install -r requirements.txt
./scripts/setup_asciinet.sh                     # pinned AsciiNet code + verified weights
python scripts/fetch_sources.py configs/sources/portraits.json
python scripts/import_lineart.py data/human_lineart
python scripts/import_pickapic.py                # research_only, not stated licence
python scripts/import_sve.py --all --min-quality 0 --canvas 64x32   # research_only, CC BY-NC 4.0
python scripts/train_asciigpt.py --preset tiny --epochs 10   # small CPU baseline
python -m asciigpt finetune --cols 128 --steps 200
python -m asciigpt benchmark --cols 128         # released vs fine-tuned, held-out portraits
python -m asciigpt generate                     # batch, resumable
python -m asciigpt validate                     # quality control
python -m asciigpt export                       # dataset.jsonl + splits + card
python -m asciigpt review                       # manual inspection page
```

Start with [docs/dataset-pipeline.md](docs/dataset-pipeline.md). The portrait experiment is written up in [docs/portrait-finetune.md](docs/portrait-finetune.md); what changed relative to the previous code is in [docs/audit.md](docs/audit.md).

## Experiment log

| ID | Experiment | Status | Finding or next check |
|---|---|---|---|
| 001 | [ASCII line art audit](experiments/sve-audit/) | Complete | 12,122 originals fit 64×32. Padding leaves 92.6% of cells blank. |
| 002 | AsciiNet defaults | Complete | CPU medians ranged from 60 to 336 ms per image. Full portraits lost facial detail at 64–128 columns. |
| 003 | [Fast baseline](experiments/fast.md) | Proposed | Can it draw a recognizable subject from a fully masked grid? |
| 004 | [AsciiNet portraits](experiments/asciinet-faces/) | Complete | Tight crops and light backgrounds at 256–384 columns improved both faces. Test more subjects before bulk conversion. |
| 005 | [Grainrad portraits](experiments/grainrad/) | Complete | Unicode blocks preserved the most detail on one portrait. Standard was the best printable ASCII option. Correct cell proportions before training. |
| 006 | [Mistral 7B ASCII adapter](https://huggingface.co/wendlerc/asciiart-mistral-7b-v2-qlora-64-16-padtok) | Checked (not benchmarked) | Adapter revision `e3272797...` has card licence `More Information Needed`; base `unsloth/mistral-7b-v0.2-bnb-4bit` revision `27d5a4f8...` is Apache-2.0. Linked Pickapic ASCII dataset revision `91f84f17...` declares no licence → imported as research_only (6,858 accepted). Direct adapter vs Fast benchmark still pending. |
| 007 | [Captioned dataset pipeline](docs/dataset-pipeline.md) | Complete | Four specialised converters, curated captions, per-category QC and export. 30 captioned rows: 21 face, 3 object, 3 shading, 3 line art. Thresholds had to be split per category; one global cut-off rejected every AsciiNet portrait. |
| 008 | [Portrait fine-tune](docs/portrait-finetune.md) | Complete (rejected) | Three strategies, 43 curated portraits, nine held out. Best run (v5) reached +0.0205 composite, 6/9 wins, but the CI crossed zero and edge F1 fell 0.045. The eye agrees with the CI: tone up, structure down. Release stays the face converter; bulk face generation stays gated. |
| 009 | Captioned dataset growth | Complete | Source pool grown to 258 manifest rows and 213 accepted rows, all with hand-written captions: 34 face, 35 general_object, 74 detailed_shading, 70 line_art (67 from the pinned SVE revision, CC BY-NC 4.0 research_only, plus 3 project drawings). |
| 010 | [Portrait fine-tune v9](docs/portrait-finetune.md) | Complete (rejected) | 61 portraits (49 train / 12 held out), no-fade teacher, `inverse_sqrt` loss. Best snapshot step 75: composite +0.0402, wins 10/12, but 95% CI -0.0015 to +0.0900 and edge F1 -0.0172. Student matches the teacher ceiling; v10 tries edge-cell loss weighting. |
| 011 | [Portrait fine-tune v10 / v11](docs/portrait-finetune.md) | Complete (rejected); v11 stopped | Same split and teacher as v9 with `inverse_sqrt_edge` contour-cell weighting. Best snapshot step 100: composite 0.3598, edge F1 0.619, both below v9; not benchmarked. v11 (brightness-gradient loss) stopped at step 50 when the plan changed (partial snapshots only, no final checkpoint/report). The teacher cap (edge ceiling 0.6270-0.6312 vs released 0.6475) is the finding; no more v-numbered loss tricks. |
| 012 | [Human ASCII art imports](docs/dataset-pipeline.md#11-human-ascii-art-imports-research-only) | Complete | Pickapic ASCII (`wendlerc/pickapic-ascii-art-small`, revision `91f84f17...`, licence not stated → `research_only`): 6,858 of 10,000 rows imported and all 6,858 pass validation. SVE full import (revision `6a4f4b75...`, CC BY-NC 4.0 → `research_only`): 12,122 originals fit 64×32 imported with source descriptions, 10,969 accepted. Both importers keep bulk files out of git and record revision/SHA/provenance. |
| 013 | [ASCII-GPT tiny baseline](experiments/asciigpt-baseline.md) | Complete (baseline) | First working image+caption -> ASCII loop: 431,439-parameter CNN+caption-encoder+2-layer causal transformer on a 48×24 grid, trained 10 epochs on 143 accepted image+caption rows (129 train / 14 val). Train loss 2.2947 -> 1.1973, val loss 1.1857 -> 1.0371 (val char acc 0.7046, non-space 0.4872). Checkpoint `data/checkpoints/asciigpt_tiny_001.pt` and samples/report under `data/reports/asciigpt/001-tiny-baseline/` (all gitignored). Greedy decoding collapses to `=`; top-k samples saved. Not a final model. |
| 014 | [Teacher converter audit](docs/teachers.md) + multi-caption sidecars | Complete | Documented weaknesses and better-teacher directions for `asciinet_face`, `asciinet_general`, `grainrad` and `lineart_human`; closed portrait loss-weighting line at the teacher cap. Sidecars accept multiple captions per source (list or repeated records); generate writes one example per caption with `_c2` ids and state keys, validator allows same-source multi-caption artworks, no loss weighting added. |
| 015 | [ASCII-GPT improved image run](experiments/asciigpt-baseline.md) | Complete (mixed) | Text/style flag added to the same model; improved image mode adds attentive caption encoder, PAD target class and top-k/per-cell-argmax decode. 693,618 params, 143 rows (129/14), 12 epochs: train loss 2.5612 -> 1.2859, val loss 1.2909 -> 1.0722, val char 0.7026, non-space 0.5068, pad 0.9404. Samples still not readable; val loss slightly worse than run 001. |
| 016 | [ASCII-GPT text/style line-art run](experiments/asciigpt-baseline.md) | Complete (baseline) | Recorded split `data/state/held_out_lineart.json` (2,000 held out, 15,830 train). Text/style model (1,016,034 params, 40x20) trained 1 full epoch in 510s: train loss 1.3324, val loss 1.1806, val char 0.6733, non-space 0.4577, pad 0.7685. Samples not readable yet; checkpoint/report gitignored. |
| 017 | [Held-out portrait evaluation](experiments/asciigpt-heldout-eval.md) | Complete (mixed) | 50-portrait recorded split, same top-k decode. Baseline vs improved: char acc 0.4651 vs 0.3727, non-space 0.0593 vs 0.1997, ink F1 0.3530 vs 0.4963, blank acc 0.7205 vs 0.4692; unseen-35 subset shows same pattern. 15/50 had historical training overlap; improved is better on ink scores but worse on overall and blank scores, and neither is readable. |
| 018 | [Clean no-leak image run](experiments/asciigpt-baseline.md) | Complete (still unreadable) | Held-out guard refuses leaked rows; `--drop-held-out` dropped 15 face rows, leaving 128 clean image rows (115/13). 690,034-param model, 60 epochs cosine, best val epoch 11 (val loss 1.2760, char 0.6238, non-space 0.5177). Clean held-out: char 0.4945, non-space 0.0480, ink F1 0.2623, blank 0.7751 (unseen 35: 0.4729 / 0.0494 / 0.2796 / 0.7298). Samples blank/solid `*`; confidence and top-k probes still unreadable. |
| 019 | [Line-art 6-epoch text/style run](experiments/asciigpt-baseline.md) | Complete (still unreadable) | 1,016,034 params, 40x20, 6 epochs on 15,830 train / 2,000 val, cosine schedule, best val epoch 6 (val loss 1.0283, char 0.6888, non-space 0.4705, pad 0.9877; train 1.0163). Confidence samples all blank; top-k probes are unreadable glyph fragments. Epoch 1 took 1047s before fused attention; epochs 2-6 resumed at 126-140s each. |
| 020 | Training-loop upgrades | Complete | Cosine/plateau/constant LR schedules, best-val-loss checkpoint selection, unique resumable snapshots, confidence-hybrid decode, fused SDPA causal attention; 140 tests passing (leak guard + schedules/resume/confidence + attention equivalence). |
| 021 | [Masked per-cell decoder + local patch cross-attention](experiments/asciigpt-masked-decoder.md) | Complete | Default `masked_cell` decoder (per-cell queries, Conv2d patch tokens, local `patch_window=1` cross-attention, no global pooling), matched crop/grayscale + category style token, legacy causal checkpoints unchanged; both image and text/style modes train and evaluate. Pytest GitHub Actions CI (ubuntu, Python 3.11, offline smoke, no downloads/real training); 147 tests passing. |
| 022 | [Masked clean image run 006 + line-art run 007](experiments/asciigpt-masked-decoder.md) | Complete (still not readable) | Run 006: 460,034 params, 128 clean rows (115/13), 60 epochs, best val epoch 26 (val loss 1.5725). Clean held-out: char 0.4870, non-space 0.2115, ink F1 0.5477, blank 0.6639 (baseline 0.4651 / 0.0593 / 0.3530 / 0.7205; clean causal run 004 0.4945 / 0.0480 / 0.2623 / 0.7751); unseen 35: 0.4647 / 0.2016 / 0.5309 / 0.6296; argmax char 0.5537, ink F1 0.5064. Run 007 masked line-art: char 0.3994, non-space 0.0529, ink F1 0.5230 vs old causal run 005 0.4228 / 0.0470 / 0.4568; argmax blank-biased. 6 portrait + 6 line-art actual held-out samples pasted; both modes still not readable. |
| 023 | [Pinned data growth, local cell attention, structure loss and blank fix](experiments/asciigpt-masked-decoder.md) | Complete | Accepted rows 17,973 -> 26,404 (+8,431); clean image rows 128 -> 3,888 (portrait/object 54 -> 2,569); line-art rows 17,830 -> 22,501 (+4,671 human ASCII). Sources pinned with licences in `docs/teachers.md` §8. `LocalCellAttention` radius 1, `structure_loss` 0.1, blank class weight 0.5 + blank penalty, text/style argmax blank logit margin 1.0, `BlankCollapseError` eval check (blank_acc >= 0.70 and ink_f1 < 0.35); 163 tests passing, held-out splits untouched. |
| 024 | [Masked v2 runs 008 (image) + 009 (text/style)](experiments/asciigpt-masked-decoder.md) | Complete (still not readable) | Run 008: 862,274 params, 3,888 clean rows (3,499/389), 48x24, 3 epochs, val 1.7394 / char 0.3854 / non-space 0.4049. Held-out portrait sample: char 0.0459, non-space 0.0167, ink F1 0.5483, blank 0.0657 (old masked 0.4870 / 0.2115 / 0.5477 / 0.6639); overdraws 1,080 vs 457 ink cells. Run 009: 1,031,714 params, 22,501 rows (20,501/2,000), 40x20, 2 epochs, val 2.4011 / char 0.3734. Held-out line-art sample: char 0.3493, non-space 0.0642, ink F1 0.5762, blank 0.4267 (old masked 0.3994 / 0.0529 / 0.5230 / 0.5248); argmax with blank margin 1.0: 0.3783 / 0.1041 / 0.6302 / 0.4355 (old masked argmax 0.4903 / 0.0333 / 0.3171 / 0.7577 fails new blank check). 12 actual held-out samples pasted; both modes still not readable. |
| 025 | [Density-balanced teachers, ink-amount + contour losses, spatial latent](experiments/asciigpt-masked-decoder.md) | Complete | Image rows bucketed by target ink density (0/5/34/3,460 train rows in 0-10/10-25/25-50/>50%); sparse-weighted balanced sampling with 1,536 draws/epoch and max 4 row repeats lifts sparse draws from 1.1% to 10.2%, but 0-10% is empty. Added `ink_amount_loss` (0.5), blurred-silhouette `contour_loss` (0.3), image decoder D128/3L (1,263,842 params), text/style D96/2L + 1 spatial latent block (1,414,050 params), early stopping; old checkpoints still load strictly. 171 tests passing. |
| 026 | [Masked v3 runs 010 (image) + 011 (text/style)](experiments/asciigpt-masked-decoder.md) | Complete (still not readable) | Run 010: 8 epochs best 8, val 1.7296 / char 0.4043 / non-space 0.3995, ~30.8 min CPU. Held-out portrait sample: char 0.3311, non-space 0.1392, ink F1 0.5554, blank 0.4608, 711.7 vs 456.7 ink cells (1.56x; run 008 2.37x; argmax 1.24x); old masked run 006 still better on char 0.4870 / non-space 0.2115 / blank 0.6639. Run 011: 4 epochs best 3, val 2.5198 / char 0.3777 / non-space 0.0473, ~88.9 min CPU. Held-out line-art sample: char 0.3796, non-space 0.0572, ink F1 0.5533, blank 0.4795, 433.2 vs 409.9 ink cells (1.06x; old run 009 474.1/1.16x); raw argmax passes blank check (0.6231 blank acc, ink F1 0.3737, 305.6 cells 0.75x). 12 actual held-out samples pasted; ink amount only partly matches target; both modes still not readable. |

## Adding a run

Copy [the template](experiments/TEMPLATE.md) into a new experiment folder. Update the row above when you start and when you finish. Include the command, hardware, a few representative outputs and a failure case. Keep weights and datasets local. Link the source and record its revision so someone else can repeat the run.
