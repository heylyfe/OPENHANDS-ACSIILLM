# 004 · AsciiNet faces: same weights, better input and settings

Completed 2026-12-25. Run from the repository root; the clone, venv and model cache all live outside this repo.

**Question.** Experiment 002 found that pretrained [AsciiNet](https://huggingface.co/SamuelReeder/asciinet) fails on portraits — eyes, nose and mouth are not legible and shading is blotchy. Can the **same weights** (no retraining) produce decent shaded faces through input cropping and settings changes alone?

**Result.** Both faces became recognizable without retraining. Crop tightly, set `background=light`, keep inversion and focus automatic, and try 256–384 columns. Grayscale helped the color portrait. Highlights still wash out and shadows show bands.

| Default crop settings, 256 columns | Same crop, grayscale and light background, 384 columns |
|---|---|
| ![front default](outputs/p1_front_face_256c_render.png) | ![front tuned](outputs/gray_front_384c_light_render.png) |
| ![sidelit default](outputs/p1_sidelit_face_256c_render.png) | ![sidelit tuned](outputs/gray_sidelit_384c_light_render.png) |

These examples combine changes. The settings sweep below compares individual options. [Front ASCII](outputs/gray_front_384c_light.txt) · [Side-lit ASCII](outputs/gray_sidelit_384c_light.txt)

Gamma/contrast preprocessing and `focus=off` are marginal compared to these three.

---

## Setup

- **Code:** [SamuelReeder/text-to-ascii-ai](https://github.com/SamuelReeder/text-to-ascii-ai) at commit `5ab4da6`, isolated CPU venv, Python 3.12.3, torch 2.13.0+cpu. Same clone and venv as experiment 002.
- **Weights:** released `SamuelReeder/asciinet` at pinned revision `55c4588a`, step 20,000, 27,869,358 parameters. **Identical weights to experiment 002** — no training, no fine-tuning.
- **Hardware:** CPU only, 12 logical cores, torch uses 6 threads.
- **Samples:** two public portraits (licenses and URLs in [samples/provenance.json](samples/provenance.json)):
  - `portrait_front.jpg` — official Obama portrait (public domain), front-facing, even lighting. Reused from experiment 002.
  - `portrait_sidelit.png` — Marlene Dietrich publicity photo (public domain), three-quarter view with strong directional side lighting. New for this experiment.
- **Face crops:** manually specified bounding boxes (fractions in provenance.json) to make the face fill ~80% of the frame.

## What the neural net actually consumes

Reading `asciiart/neural.py` and `asciiart/model.py`: the net takes the grid image, a ~384px context image, and a conditioning index over **background × invert × focus** (2×3×2 = 12 combinations). It does **not** consume `fill`, `local_contrast`, `edge_sensitivity`, `tone_weight` or any other pipeline option — those affect only the pipeline engine. Gamma and contrast were therefore applied as **image preprocessing** before inference.

| Option | Affects net output? | Notes |
|---|---|---|
| `cols` | Yes | Grid width; 64–384 tested |
| `background` | Yes | `dark` or `light` — **largest single quality factor** |
| `invert` | Yes | `auto` / `yes` / `no`; interacts with `background` |
| `focus` | Yes | `auto` or `off` (any other value maps to `auto`) |
| `fill` | **No** | Pipeline-only; net was trained on `fill=match` output |
| `local_contrast`, `edge_*`, `tone_weight` | **No** | Pipeline-only |
| gamma, contrast (preprocessing) | Yes (indirect) | Applied to input pixels before inference |

## Experiment matrix

**Phase 1 — full portrait vs face crop** (default settings: `bg=dark, invert=auto, focus=auto`; widths 64/128/192/256; both portraits).

**Phase 2 — settings sweep** on the Obama face crop (widths 128/192; all 12 combinations of `background × invert × focus`).

**Phase 3 — preprocessing sweep** on the Obama face crop (`bg=dark, invert=auto, focus=off`; gamma 0.6–1.6; contrast 1.0–2.0; combinations; widths 128/192/256).

**Phase 4 — validation** on the side-lit Dietrich face crop (best settings from phases 1–3; widths 128/192/256/384).

**Follow-up — best-settings confirmation** at 192/256/384 columns with `bg=light` on both portraits.

To reproduce phases 1–4, clone the pinned upstream code, run its setup.sh, then use the command below. For the follow-up, use the grayscale CLI recipe below on the generated face crops.

```sh
HF_HOME=/path/to/hf-cache /path/to/text-to-ascii-ai/.venv/bin/python \
  experiments/asciinet-faces/run_faces.py --clone /path/to/text-to-ascii-ai
```

## Results

### Phase 1: face crop vs full portrait (default settings)

| Input | 64c ink | 128c ink | 192c ink | 256c ink |
|---|---:|---:|---:|---:|
| Obama full | 30.8% | 22.5% | 20.7% | 20.4% |
| Obama face crop | 41.3% | 39.6% | 38.2% | 37.7% |
| Dietrich full | 42.5% | 40.4% | 38.0% | 37.4% |
| Dietrich face crop | 50.8% | 48.4% | 46.8% | 46.4% |

The face crop roughly doubles ink coverage and eliminates wasted cells on background. But at default `bg=dark` the face is still a blotchy `@` mass — cropping alone does not fix legibility.

### Phase 2: settings sweep — the key finding

At 128 columns on the Obama face crop:

| background | invert | focus | ink | Legibility |
|---|---|---|---:|---|
| dark | auto | auto | 39.6% | `@` mass, features are holes — poor |
| dark | auto | **off** | 73.7% | denser but still bimodal — poor |
| **light** | auto | auto | 48.4% | **features drawn as dark strokes — good** |
| **light** | auto | **off** | 88.4% | good face, but background clutter |
| light | yes | auto | 39.2% | similar to dark/auto (double inversion cancels) |
| dark | yes | auto | 48.3% | similar to light/auto (inversion cancels) |

**`background=light` with `focus=auto` is the sweet spot**: the face is drawn with dark features on a light field, and the background is cleanly faded. `focus=off` preserves more detail but adds background clutter (curtains, flags). The `background` and `invert` options interact: `bg=light, invert=auto` and `bg=dark, invert=yes` produce similar polarity (they differ only in what the model believes about the terminal).

### Phase 3: gamma/contrast preprocessing (at `bg=dark`)

Gamma >1 (brightening) increases ink (g1.6 → ~80% vs g1.0 → ~74%); contrast >1 decreases ink (c2.0 → ~62%). None of these change the fundamental bimodal character at `bg=dark`. Preprocessing is a second-order effect compared to the `background` setting. At `bg=light`, gamma 1.3 slightly increased unique character count (24 vs 22) but did not visibly improve legibility.

### Phase 4 + follow-up: best settings validated on both portraits

Best configuration: **face crop + `background=light` + `invert=auto` + `focus=auto` + 256–384 columns**.

| Portrait | Width | Ink | Unique chars | Eyes | Nose | Mouth | Shading |
|---|---|---:|---:|---|---|---|---|
| Obama | 128c | 48% | 23 | hinted | hinted | hinted | bimodal |
| Obama | 256c | 45% | 22 | **legible** | **legible** | **legible** (smile, teeth) | graded, some midtones |
| Obama | 384c | 45% | 23 | **clear** (pupils, lids, brows) | **clear** (nostrils) | **clear** (teeth) | graded, `=` appears |
| Dietrich | 128c | 68% | 22 | hinted | hinted | hinted | side light lost |
| Dietrich | 256c | 68% | 22 | **legible** (lashes) | **legible** | **legible** (lips) | side light partial |
| Dietrich | 384c | 67% | 21 | **clear** (lashes, brows) | **clear** | **clear** (lip line) | side light partial |

All outputs verified printable ASCII (0x20–0x7E) plus line feeds only.

### Palette findings

- The released charset is 26 printable ASCII characters: ` .:-=+*#%@|/\_()<>^,'`;~"!`
- Outputs use 21–24 of them. **`=` appears for the first time at 384c** (experiment 002 never saw it at any width). `*` appears regularly at all widths with `bg=light`.
- **`+` and `#` still never appear** in any output. The mid-density ramp remains underutilized — the model strongly prefers `@`/`%` for dense areas and punctuation for light areas.
- With `bg=light`, the effective palette shifts: dense `@`/`|` draws features (eyes, brows, lip line), while the face body uses light punctuation (`` ` ``, `'`, `.`, `:`). This is the opposite of the default mapping.

### Grayscale input (follow-up)

The model consumes RGB + computed luminance as 4 input channels. Converting the input to grayscale (R=G=B=luminance) before inference tests whether color information helps or hurts.

| Portrait | Source | Cell-level diff (color vs gray) | `@` count (color → gray) | Visual effect |
|---|---|---:|---:|---|
| Obama 256c | Color photo | 8.8% | 4,873 → 3,031 | **Cleaner skin, less noise** — smoother forehead and cheeks |
| Obama 384c | Color photo | 8.5% | 10,640 → 7,078 | **Cleaner skin, less noise** — facial features equally legible |
| Dietrich 256c | Already B&W | 1.1% | 18,213 → 18,340 | Negligible — source is already grayscale |
| Dietrich 384c | Already B&W | 1.1% | 41,444 → 41,745 | Negligible — source is already grayscale |

Run `python3 experiments/asciinet-faces/check_grayscale.py` from the repo root. It restores trailing spaces to each row before comparing all cells. The color portrait looks smoother after conversion. The monochrome portrait changed little. Cell changes measure differences, not quality.

**Recommendation:** Convert color inputs to grayscale before inference. See [gray_vs_color_comparison.png](outputs/gray_vs_color_comparison.png) and [gray_vs_color_face_zoom.png](outputs/gray_vs_color_face_zoom.png).

## Comparison to the two reference targets

| Criterion | Target A (keyboard) | Target B (blocks) | AsciiNet default (exp 002) | AsciiNet best (this exp) |
|---|---|---|---|---|
| Facial detail | eyes, brows, nose, mouth, jaw legible | photographic: lashes, lip line | none legible | **eyes, brows, nose, mouth legible at 256c+; lashes and lip line at 384c** |
| Contours | clean density edges | crisp continuous profile | ragged, no interior contours | jaw and cheek contours visible; interior contours softer than Target A |
| Lighting | soft, even, smoothly graded | strong directional | direction lost; blotchy | even lighting captured; **directional side light partially preserved** (Dietrich) |
| Smooth shading | many intermediate levels | photographic gradients | bimodal `@` vs punctuation; no mid-ramp | still bimodal but `=` and `*` now appear; more gradation at 384c |
| Ink coverage | near-full | near-full | 20–40% | 45–68% (face crop + `bg=light`) |
| Charset | printable ASCII | block elements + extended | printable ASCII only | printable ASCII only |

**Target A: partially met.** At 256–384 columns with face crop and `background=light`, the Obama portrait has legible eyes, brows, nose and mouth — the minimum bar for Target A. The shading is more graded than experiment 002 but still not as smooth as Target A's density ramp, and contour lines are softer. This is a quality gap that more columns narrows but does not close.

**Target B: not met, and unreachable by construction.** The released model emits only 26 printable ASCII characters — no block elements or extended symbols. The side-lit Dietrich at 384c shows that directional lighting can be *partially* preserved (bright cheek vs shadow side), but the crisp photographic profile contour and sub-cell detail of Target B would require a different renderer and charset.

## Best settings (summary)

```
Input:    face-filling crop (face occupies ~80% of frame width)
          + grayscale conversion (reduces skin-tone noise on color photos)
Engine:   net (released SamuelReeder/asciinet weights, step 20000)
Cols:     256 minimum, 384 preferred
Options:  background=light, invert=auto, focus=auto
Output:   monochrome printable ASCII
```

Equivalent CLI invocation:

```sh
# Convert to grayscale first, then run AsciiNet
python -c "from PIL import Image; Image.open('face_crop.png').convert('L').convert('RGB').save('face_crop_gray.png')"
python ascii.py face_crop_gray.png -w 384 --background light --engine net
```

## Limitations

1. **Palette is still bimodal.** `+` and `#` never appear; `=` appears only at 384c. Smooth photographic shading (Target A's density ramp, Target B's gradients) was not achieved in these tests. The model was trained on SANA-Sprint illustrations with BiRefNet teacher labels — flat illustrations, not photos.
2. **`fill` is not tunable on the net.** The `fill=match/ramp` option is pipeline-only. The net's glyph choice behavior is baked into the weights.
3. **Face crop must be manual** (or from a face detector). The net has no internal face detection; a bad crop wastes the benefit.
4. **`background=light` assumes a light terminal/page.** On a dark terminal the output would appear inverted (dark face on light background). The ASCII text itself is polarity-agnostic — only the rendering depends on the viewer's background.
5. **Side lighting is only partially preserved.** The Dietrich's dramatic bright-to-shadow gradient comes through as a density difference but not as a smooth gradient.
6. **License:** code and weights are GPL-3.0. Clarify whether generated ASCII output is encumbered before building a dataset with it.

## Decision

Keep this recipe for a larger pilot. Two portraits are too few to validate bulk conversion. Compare multiple lighting conditions and skin tones at the intended training width before adopting it. A 384-column success does not establish quality at the Fast baseline’s 64 columns.
