# /// script
# requires-python = ">=3.10"
# dependencies = ["pyarrow>=18"]
# ///
"""Audit training grids without normalizing away meaningful spaces."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlretrieve

import pyarrow.parquet as pq

revision = "6a4f4b75df9cf6457de8c8314a328ba040e8999c"
url = (f"https://huggingface.co/datasets/p-hoep/ascii-art-sve-10k/resolve/{revision}/"
       "data/train-00000-of-00001.parquet")
path = Path(__file__).resolve().parents[2] / "data/sve-train.parquet"
if not path.exists():
    path.parent.mkdir(exist_ok=True)
    urlretrieve(url, path)
if sha256(path.read_bytes()).hexdigest() != "ad30e514350d30058aad0af5f81bd57327ca49be1abac10930defe9c37e959f4":
    raise ValueError(f"Unexpected dataset checksum. Check {path} before rerunning.")

rows = pq.read_table(path, columns=["ascii_art", "augmentation", "quality_score"])
originals = {r["ascii_art"]: r["quality_score"] for r in rows.to_pylist()
             if r["augmentation"] == "original"}
grids = [(art.splitlines(), score) for art, score in originals.items()
         if all(c == "\n" or " " <= c <= "~" for c in art)]
print(f"{len(rows):,} rows, {len(originals):,} distinct originals, {len(grids):,} printable ASCII")
print("| Canvas | Fits | Rated 4–5 | Spaces after padding |")
print("|---|---:|---:|---:|")
for width, height in [(32, 16), (48, 24), (64, 32), (80, 40)]:
    fits = [(lines, score) for lines, score in grids
            if len(lines) <= height and all(len(line) <= width for line in lines)]
    ink = sum(len(line.replace(" ", "")) for lines, _ in fits for line in lines)
    spaces = 1 - ink / (len(fits) * width * height)
    good = sum(score >= 4 for _, score in fits)
    print(f"| {width}×{height} | {len(fits):,} | {good:,} | {spaces:.1%} |")
