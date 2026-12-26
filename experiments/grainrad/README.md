# 005 · Grainrad (grainrad.com) as an image→ASCII training-data converter

Tested 2026-12-25. Hands-on in a browser, plus byte-level verification of exports. Run from the repository root.

**Question.** Can [Grainrad](https://grainrad.com/) — a free browser-based "WebGPU-powered ASCII, dithering, and retro effects" tool — turn the same public-domain portrait used in experiment 002 (AsciiNet) into usable shaded-ASCII training examples, and does its Text export give real printable ASCII?

## Decision

Keep printable ASCII and Unicode blocks as separate training modes. For this single portrait, STANDARD gave the clearest keyboard-only export. BLOCKS preserved the eyes and smile better, with visible steps in the shading. Test more subjects before choosing a converter for the full dataset.

| [Standard ASCII text](samples/face-standard-ow240.txt) | [Unicode block text](samples/face-blocks-ow240.txt) |
|---|---|
| ![Standard](renders/face-standard-ow240.png) | ![Blocks](renders/face-blocks-ow240.png) |

Both grids are 214×240, shown with square cells. See the [terminal proportions](renders/face-blocks-ow240-terminal-ratio.png) before using the raw text.

**Setup.**

- The shared preview browser cannot run the app: it reports **"WebGPU not available — No compatible renderer available"** (`navigator.gpu.requestAdapter()` returns `null`; the app's renderer chain is webgpu → webgl2 → cpu, and its `cpu` case is unimplemented). Per the app's own error, hands-on testing moved to a local headless Chrome 159 driven by puppeteer-core with software WebGL2 (SwiftShader), where the app initializes its **WEBGL2** renderer and works.
- Samples: `experiments/asciinet-faces/samples/portrait_front.jpg` (official Obama portrait, public domain, 1280×1599) and a 500×560 face crop of it (`samples/face-crop.jpg`, same provenance).
- Settings: see [settings.json](settings.json). All runs used effect=ASCII, Scale=2, color mode Mono, all post-processing off (grain is **on by default** in the UI), adjustments at defaults unless noted. The "Output Width" slider (0–500) sets grid **rows**; cols = rows × image aspect. Scale changes only preview pixel size, not the exported grid. Output Width 0 yields a degenerate 1×1 grid.
- Reference targets: the same two reviewer artworks as in 002 (described in words only; the private screenshot stays out of this repo): **Target A** — front-facing male portrait built from standard keyboard characters, features legible at a glance, smooth density ramp with many intermediate levels, near-full ink coverage; **Target B** — photographic side profile in block characters/extended symbols with crisp contour, smooth directional lighting, sub-cell detail (aspirational).

**What Grainrad is (from its JS bundle).** A client-side PWA (service worker precaches all assets). The ASCII conversion itself — per-cell brightness sampling (2×2 subsamples per cell, "fast" match quality) mapped linearly onto a charset ramp — runs in **JavaScript on the CPU**; WebGL2/WebGPU only draws the glyph preview. Char sets: STANDARD ` .:-=+*#%@` (10), DETAILED (70-char classic ramp), MINIMAL, ALPHABETIC, NUMERIC, BINARY, MATH and SYMBOLS (both contain non-ASCII), BLOCKS ` ░▒▓█` (Unicode U+2591–U+2588), and CUSTOM (arbitrary string). Export formats: PNG, JPEG, GIF, MP4, SVG, **Text (.txt)**, Three.js HTML.

**Export format verification (byte-level).** The .txt export is the raw character grid, rows joined by `\n` — no ANSI color, no metadata, no raster data. Color mode and post-processing (grain/bloom) verified **byte-identical** .txt output (they affect only the preview). Repeated exports are **byte-identical** (deterministic).

| Charset | Non-ASCII bytes | Verdict |
|---|---|---|
| STANDARD / DETAILED / MINIMAL / CUSTOM | 0 (100% 0x20–0x7E + LF) | **actual printable ASCII text** |
| CUSTOM with all 95 printable chars (measured density ramp, `reproduce/custom-ramp.txt`) | 0; 94 of 95 chars emitted | full printable-ASCII vocabulary works |
| BLOCKS | UTF-8 multibyte (░▒▓█) | Unicode, not ASCII |
| MATH / SYMBOLS | contain × ÷ ≠ ≤ ≥ ∞ etc. | Unicode, not ASCII |

Brightness→ramp-index mapping is clean and monotonic: Pearson correlation 0.98–0.99 against the source (measured on exports). Ink coverage 81–100% of cells depending on image/config.

**Results** (renders in [renders/](renders/), square-cell = natural aspect; see Limits for the stretch caveat):

| Sample | Grid | Charset | Facial detail | Contours | Shading |
|---|---|---|---|---|---|
| face, ow=240 | 214×240 | BLOCKS | **best of all tests** — eyes, brows, nose, mouth/teeth, jaw clearly recognizable ([render](renders/face-blocks-ow240.png)) | crisp, from density edges | 5 flat levels, posterized but smooth-looking (blocks tile seamlessly) |
| face, ow=240 | 214×240 | STANDARD | eye sockets, nose and mouth shadows visible; features hinted, not crisp ([render](renders/face-standard-ow240.png)) | readable density edges | 10 clean levels, uniform ~0.1 brightness steps |
| face, ow=160 | 143×160 | STANDARD | same structure, coarser ([render](renders/face-standard.png)) | readable | 10 levels |
| portrait, ow=160 | 128×160 | STANDARD | figure and flags read; face too small to judge ([render](renders/portrait-standard.png)) | scene contours read | 10 levels |
| face, ow=160 | 143×160 | DETAILED (70) | **noise — unreadable** ([render](renders/face-detailed.png)) | none | 70 levels but glyph shapes dominate density → visual chaos |
| face, ow=160 | 143×160 | CUSTOM 95-char | **noise — unreadable** ([render](renders/face-custom95.png)) | none | same failure as DETAILED |
| face, ow=160 | 143×160 | STANDARD + Shape Matching 0.5 / Edge Enhance / contrast+sharpness tuning | no improvement; shape matching produced horizontal banding artifacts | worse | — |

**Vs the two reference targets.**

- **Target A (keyboard characters): partially met.** Charset ✓ (pure printable ASCII), near-full ink ✓ (99.7%), clean monotonic density mapping ✓ — but only **10 density levels** with STANDARD (not "many intermediate levels"), and facial features are hinted rather than legible at a glance. The obvious fix for "more levels" (DETAILED or a 95-char custom ramp) makes output *worse* — long density-sorted ramps render as noise on photos because glyph shape outweighs density. Best approach to Target A: STANDARD at high grid resolution (ow≥240).
- **Target B (blocks, photographic): not met, but closest approach.** BLOCKS gives the most photographic result of everything tested — a clearly recognizable face — but with only **5 flat levels** (space/░/▒/▓/█): posterized, no smooth gradients, no sub-cell detail (no half-blocks). Target B remains aspirational.

**Comparison limits.** The [tuned AsciiNet experiment](../asciinet-faces/) used different crops, resolutions and rendering settings. These runs do not establish which converter is better across portraits.

**Local use.** The browser successfully reloaded and exported text offline after caching. The test automated 17 exports in one session. The included driver processes one image per invocation. We found no built-in batch queue or clear licensing terms during testing.

**Limits.**

1. **No cell-aspect compensation.** Grid cols:rows = image aspect, but terminal cells are ~1:2 (w:h), so output looks vertically stretched ~2× in a terminal ([example](renders/face-blocks-ow240-terminal-ratio.png)). Render with square cells or drop ~half the rows for correct aspect. AsciiNet compensates; Grainrad does not.
2. **Preview breaks at high Output Width** when canvas height exceeds the GPU max texture size (8192 under SwiftShader; commonly 16384 on real GPUs): GL errors, black/corrupted preview — but the .txt export is unaffected (CPU-side), verified at ow=240.
3. **"Output Width" sets rows, not columns** (misleading label); 0 gives a 1×1 grid.
4. **Requires WebGL2/WebGPU.** No CPU renderer fallback exists in the app (the `cpu` case returns null); browsers without either cannot run it at all.
5. **Grain post-processing is on by default** and heavy — disable it for clean previews (does not affect .txt).
6. Long ramps (DETAILED, 95-char custom) are counterproductive on photos; SHORT ramps (STANDARD) or BLOCKS read best.
7. Tested via software WebGL2 (SwiftShader) in headless Chrome; the WebGPU path and the app's own PNG/SVG exports were not exercised. The in-app glyph preview rendered with artifacts under SwiftShader (thin vertical slices instead of full glyphs) — a software-GL rendering issue, not a data issue; exports were verified numerically instead.

## Reproduce

From the repository root, render the saved exports with Pillow and DejaVu Sans Mono. The first PNG for each palette uses terminal proportions and the second uses square cells.

```sh
cd experiments/grainrad
out=$(mktemp -d)
for palette in standard blocks; do
  python3 reproduce/render.py "samples/face-$palette-ow240.txt" "$out/$palette"
done
```

To repeat browser exports from the same directory, use Node.js and Chrome. Check the browser path in [drive.mjs](reproduce/drive.mjs). The driver depends on the live site's controls, which may change.

```sh
work=$(mktemp -d)
cp reproduce/drive.mjs "$work/"
npm install --prefix "$work" puppeteer-core
node "$work/drive.mjs" "$PWD/samples/face-crop.jpg" "$work/standard" 240 STANDARD
node "$work/drive.mjs" "$PWD/samples/face-crop.jpg" "$work/blocks" 240 BLOCKS
```

The [custom palette](reproduce/custom-ramp.txt) was ordered by measured ink density in DejaVu Sans Mono.
