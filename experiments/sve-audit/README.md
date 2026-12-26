# 001 · How much line art fits our canvas?

Completed 2026-12-25. Run from the repository root with [uv](https://docs.astral.sh/uv/).

```sh
uv run experiments/sve-audit/check.py
```

The check downloads the pinned [SVE training split](https://huggingface.co/datasets/p-hoep/ascii-art-sve-10k/tree/6a4f4b75df9cf6457de8c8314a328ba040e8999c) if missing and checks its SHA-256. The dataset card lists CC BY-NC 4.0. Keep source and usage restrictions with any derived data.

Of 21,965 rows, 13,738 are distinct original strings and 13,647 use only printable ASCII plus line feeds. We excluded augmentations and preserved spaces. Each row below includes every drawing that fits without resizing. Ratings come from the dataset.

| Canvas | Fits | Rated 4–5 | Spaces after padding |
|---|---:|---:|---:|
| 32×16 | 5,563 | 2,200 | 86.0% |
| 48×24 | 9,213 | 4,256 | 90.1% |
| 64×32 | 12,122 | 5,928 | 92.6% |
| 80×40 | 13,647 | 6,648 | 94.6% |

**Decision.** Use this set for line art and alignment tests. On the padded 64×32 subset a model that always prints spaces would score 92.6% character accuracy. Track foreground precision and recall on reconstruction tasks and judge generated drawings separately. This audit says nothing about shaded portrait quality.
