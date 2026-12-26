from __future__ import annotations

import importlib.util
from pathlib import Path

from asciigpt.sources import SourceManifest

ROOT = Path(__file__).resolve().parents[1]


def _load_script():
    spec = importlib.util.spec_from_file_location("fetch_sources", ROOT / "scripts" / "fetch_sources.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _info(**overrides):
    base = {
        "url": "https://upload.wikimedia.org/wikipedia/commons/a/ab/Example.jpg",
        "thumburl": "https://upload.wikimedia.org/wikipedia/commons/thumb/a/ab/Example.jpg/900px-Example.jpg",
        "thumbwidth": 900,
        "thumbheight": 600,
        "width": 1200,
        "height": 800,
        "mime": "image/jpeg",
        "descriptionurl": "https://commons.wikimedia.org/wiki/File:Example.jpg",
        "timestamp": "2026-01-02T03:04:05Z",
        "sha1": "0123456789abcdef0123456789abcdef01234567",
        "revid": 123456,
        "revision_timestamp": "2026-01-03T00:00:00Z",
        "extmetadata": {
            "LicenseShortName": {"value": "Public domain"},
            "Artist": {"value": "Example Artist"},
        },
    }
    base.update(overrides)
    return base


def test_process_candidate_records_licence_and_revision(tmp_path, monkeypatch):
    module = _load_script()
    manifest = SourceManifest(tmp_path / "manifest.jsonl", tmp_path)
    calls = []

    def fake_download(url: str, dest: Path) -> str:
        calls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fake image bytes")
        return "deadbeef"

    monkeypatch.setattr(module, "download", fake_download)
    status = module.process_candidate(
        "Example.jpg",
        _info(),
        category="face",
        out_dir=tmp_path / "images",
        manifest=manifest,
        config={"id_prefix": "portrait"},
        dry_run=False,
        notes="test",
    )
    assert status.startswith("OK")
    item = manifest.get("portrait_Example_jpg")
    assert item is not None
    assert item.license == "public_domain"
    assert item.extra["commons_revid"] == 123456
    assert item.extra["commons_revision_timestamp"] == "2026-01-03T00:00:00Z"
    assert item.extra["commons_file_sha1"] == "0123456789abcdef0123456789abcdef01234567"
    assert item.extra["sha256"] == "deadbeef"
    # The manifest path must be repo-relative style, not crash outside ROOT.
    assert item.path.endswith("images/Example_jpg.jpg")


def test_restore_missing_files_downloads_recorded_commons_title(tmp_path, monkeypatch):
    from asciigpt.sources import SourceItem

    module = _load_script()
    manifest = SourceManifest(tmp_path / "manifest.jsonl", tmp_path)
    manifest.upsert(SourceItem(
        id="portrait_old", path="images/old.jpg", category="face", kind="image",
        license="public_domain", extra={"commons_title": "File:Old portrait.jpg"},
    ))
    manifest.upsert(SourceItem(
        id="portrait_present", path="images/present.jpg", category="face", kind="image",
        license="public_domain", extra={"commons_title": "File:Present.jpg"},
    ))
    present = tmp_path / "images" / "present.jpg"
    present.parent.mkdir(parents=True)
    present.write_bytes(b"already here")
    seen = []

    def fake_fetch_info(title, width):
        seen.append(title)
        return _info(revid=777, revision_timestamp="2026-03-01T00:00:00Z")

    def fake_download(url: str, dest: Path) -> str:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"restored bytes")
        return "cafebabe"

    monkeypatch.setattr(module, "fetch_info", fake_fetch_info)
    monkeypatch.setattr(module, "download", fake_download)
    restored, failed = module.restore_missing_files(
        manifest, category="face", width=900, root=tmp_path
    )
    assert (restored, failed) == (1, 0)
    assert seen == ["File:Old portrait.jpg"]
    assert (tmp_path / "images" / "old.jpg").read_bytes() == b"restored bytes"
    assert manifest.get("portrait_old").extra["sha256"] == "cafebabe"
    assert manifest.get("portrait_old").extra["commons_revid"] == 777


def test_restore_missing_files_records_failures(tmp_path, monkeypatch):
    from asciigpt.sources import SourceItem

    module = _load_script()
    manifest = SourceManifest(tmp_path / "manifest.jsonl", tmp_path)
    manifest.upsert(SourceItem(
        id="portrait_gone", path="images/gone.jpg", category="face", kind="image",
        license="public_domain", extra={"commons_title": "File:Gone.jpg"},
    ))

    def failing_fetch_info(title, width):
        raise LookupError("no imageinfo")

    monkeypatch.setattr(module, "fetch_info", failing_fetch_info)
    restored, failed = module.restore_missing_files(
        manifest, category="face", width=900, root=tmp_path
    )
    assert (restored, failed) == (0, 1)


def test_map_license_keeps_creative_commons_version():
    from asciigpt.sources import LICENSES

    module = _load_script()
    expected = {
        "CC BY 2.0": "cc_by_2_0",
        "CC BY 2.5": "cc_by_2_5",
        "CC BY 3.0": "cc_by_3_0",
        "CC BY 4.0": "cc_by_4_0",
        "CC BY-SA 2.0": "cc_by_sa_2_0",
        "CC BY-SA 2.5": "cc_by_sa_2_5",
        "CC BY-SA 3.0": "cc_by_sa_3_0",
        "CC BY-SA 4.0": "cc_by_sa_4_0",
        "Public domain": "public_domain",
        "CC0": "cc0",
    }
    for short_name, licence in expected.items():
        assert module.map_license(short_name) == licence, short_name
        assert licence in LICENSES, licence
    assert module.map_license("CC BY-NC 2.0") is None


def test_fetch_info_carries_revision_id(monkeypatch):
    module = _load_script()
    module.API_PAUSE = 0
    payload = {
        "query": {
            "pages": {
                "1": {
                    "title": "File:Example.jpg",
                    "imageinfo": [_info()],
                    "revisions": [{"revid": 987654, "timestamp": "2026-02-01T00:00:00Z"}],
                }
            }
        }
    }
    monkeypatch.setattr(module, "api_get", lambda params: payload)
    info = module.fetch_info("Example.jpg", 900)
    assert info["revid"] == 987654
    assert info["revision_timestamp"] == "2026-02-01T00:00:00Z"
