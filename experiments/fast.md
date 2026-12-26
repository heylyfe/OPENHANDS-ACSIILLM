# 003 · Fast baseline proposal

**Question.** Can a model draw from a caption alone, including combinations it never saw during training?

- Start with a 64×32 grid, 95 printable characters and a separate mask token. A space is a real prediction.
- Try a ~10M-parameter [MaskGIT-style](https://arxiv.org/abs/2202.04200) transformer with 2D positions and a frozen CLIP text encoder. Cache caption embeddings for training.
- Start with AdamW, learning rate 0.0002 and effective batch size 32. Compare 8 and 16 refinement passes. These are untested settings.
- Include fully masked examples alongside random masks. Test generation with every cell masked. Score partial repairs separately.
- Inspect [Pickapic ASCII](https://huggingface.co/datasets/wendlerc/pickapic-ascii-art-small) and experiment 002 for shading. Check palette, dimensions and usage terms before choosing data. Keep variants of each source together across splits.

## Evaluation

Hold out subject combinations such as a cat riding a bicycle. Also test the cat and bicycle separately to distinguish drawing failures from placement failures. Save the same prompts and seeds for every run. Compare subject recognition, relationships and shading by eye, including failures.

Time single prompts from raw text to completed ASCII, including text encoding. Record hardware, cold startup separately, and warm median and p95 over at least 30 prompts. The target is under one second. Try larger grids only after checking quality and memory.
