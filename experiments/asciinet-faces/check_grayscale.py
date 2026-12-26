"""Check the fraction of cells changed after grayscale preprocessing."""
from pathlib import Path

outputs = Path(__file__).parent / "outputs"
for subject in ("front", "sidelit"):
    for width in (256, 384):
        grids = []
        for prefix in ("best", "gray"):
            path = outputs / f"{prefix}_{subject}_{width}c_light.txt"
            rows = path.read_text(encoding="ascii").splitlines()
            assert all(len(row) <= width and row.isprintable() for row in rows if row)
            grids.append("".join(row.ljust(width) for row in rows))
        original, gray = grids
        assert len(original) == len(gray)
        changed = sum(a != b for a, b in zip(original, gray))
        print(subject, width, f"{changed / len(gray):.1%}", original.count("@"), gray.count("@"))
