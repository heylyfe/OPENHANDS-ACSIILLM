from __future__ import annotations

import importlib.util
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("contact_sheet", ROOT / "scripts" / "contact_sheet.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_contact_sheet_falls_back_when_mono_font_is_missing(tmp_path, monkeypatch):
    module = _load_script()
    monkeypatch.setattr(module, "FONT_CANDIDATES", (str(tmp_path / "missing.ttf"),))
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (32, 32), (200, 30, 30)).save(images / "a.png")
    Image.new("RGB", (32, 32), (30, 30, 200)).save(images / "b.png")
    out = tmp_path / "sheet.png"
    monkeypatch.setattr(
        "sys.argv",
        ["contact_sheet.py", str(images), "--out", str(out), "--cols", "2", "--thumb", "64"],
    )
    assert module.main() == 0
    assert out.exists()
    with Image.open(out) as sheet:
        assert sheet.width == 128
        assert sheet.height == 64 + 26
