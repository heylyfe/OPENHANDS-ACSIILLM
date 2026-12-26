from __future__ import annotations

import pytest

from asciigpt.quality.validator import DuplicateIndex, Validator
from asciigpt.schema import Example
from asciigpt.sources import SourceItem


def _example(
    text: str = " @@  \n@@@@ \n @@  ",
    caption: str = "A portrait of a man in a suit.",
    category: str = "face",
) -> Example:
    lines = text.split("\n")
    return Example(
        id="portrait_test",
        category=category,
        caption=caption,
        ascii_output=text,
        source="asciinet_face_finetuned",
        rendering_mode="classic_ascii",
        width=max(len(line) for line in lines),
        height=len(lines),
    )


def _item(**kwargs) -> SourceItem:
    base = dict(id="portrait_test", path="x", category="face", license="public_domain",
                attribution="test", license_url=None)
    base.update(kwargs)
    return SourceItem(**base)


def _validator(tmp_path, **quality_overrides) -> Validator:
    from asciigpt.config import load_config

    config = {
        "quality": {"min_score": 0.0, "min_tone_correlation": -1.0, **quality_overrides},
        "captions": {"max_words": 90},
    }
    import yaml

    path = tmp_path / "q.yaml"
    path.write_text(yaml.safe_dump(config))
    return Validator(load_config(path, repo_root=tmp_path), tmp_path)


def test_empty_output_is_rejected(tmp_path):
    validator = _validator(tmp_path)
    result = validator.validate(_example("   \n  "), _item())
    assert not result.passed
    assert any(f.code == "empty_output" for f in result.findings)


def test_missing_caption_is_rejected(tmp_path):
    validator = _validator(tmp_path)
    result = validator.validate(_example(caption=""), _item())
    assert not result.passed
    assert any(f.code == "caption_missing" for f in result.findings)


def test_short_caption_is_rejected(tmp_path):
    validator = _validator(tmp_path)
    result = validator.validate(_example(caption="A man."), _item())
    assert any(f.code == "caption_too_short" for f in result.findings)


def test_face_caption_without_person_word_is_flagged(tmp_path):
    validator = _validator(tmp_path)
    result = validator.validate(_example(caption="A landscape with mountains and a river."), _item())
    assert any(f.code == "caption_subject_mismatch" for f in result.findings)


def test_non_ascii_in_classic_mode_is_rejected(tmp_path):
    validator = _validator(tmp_path)
    example = _example("███\n███\n")
    result = validator.validate(example, _item())
    assert any(f.code == "invalid_characters" for f in result.findings)


def test_line_art_allows_all_printable_ascii_letters(tmp_path):
    validator = _validator(tmp_path)
    art = "   /\\_/\\\n  ( o.o )  jgs\n   > ^ <  Signed T. Example\n"
    example = Example(
        id="lineart_test",
        category="line_art",
        caption="A small ASCII line drawing of a cat sitting upright with pointed ears and whiskers.",
        ascii_output=art,
        source="lineart_human",
        rendering_mode="line_art",
        width=max(len(line) for line in art.split("\n")),
        height=3,
    )
    result = validator.validate(example, _item(category="line_art", kind="ascii", license="research_only"))
    assert not any(f.code == "invalid_characters" for f in result.findings), result.reasons


def test_unicode_blocks_allowed_in_unicode_mode(tmp_path):
    validator = _validator(tmp_path)
    example = _example("░▒▓\n███\n")
    example.rendering_mode = "unicode_blocks"
    result = validator.validate(example, _item())
    assert not any(f.code == "invalid_characters" for f in result.findings)


def test_unlicensed_source_is_rejected(tmp_path):
    validator = _validator(tmp_path)
    result = validator.validate(_example(), _item(license="unknown"))
    assert any(f.code == "licence_missing" for f in result.findings)


def test_disallowed_licence_is_rejected(tmp_path):
    validator = _validator(tmp_path, allowed_licenses=["public_domain"])
    result = validator.validate(_example(), _item(license="cc_by_sa_4_0"))
    assert any(f.code == "licence_not_allowed" for f in result.findings)


def test_dimension_mismatch_is_rejected(tmp_path):
    validator = _validator(tmp_path)
    result = validator.validate(_example(), _item(), requested_cols=200)
    assert any(f.code == "dimension_mismatch" for f in result.findings)


def test_duplicate_detection(tmp_path):
    index = DuplicateIndex(max_hamming=0)
    index.add("first", "@@@@\n@@@\n")
    assert index.find("@@@@\n@@@\n")[0] == "first"
    assert index.find("....\n..\n") is None


def test_near_duplicate_detection():
    index = DuplicateIndex(max_hamming=12)
    index.add("first", "@@@@@@\n@@@@@@\n@@@@@@\n@@@@@@\n@@@@@@\n@@@@@@\n")
    match = index.find("@@@@@@\n@@@@@@\n@@@@@@\n@@@@@@\n@@@@@@\n@@@@@.\n")
    assert match is not None and match[0] == "first"


def test_face_category_requires_a_source_face(tmp_path):
    validator = _validator(tmp_path)
    result = validator.validate(_example(), _item(), face_box=None)
    assert any(f.code == "no_source_face" for f in result.findings)


def test_review_flag_is_recorded(tmp_path):
    validator = _validator(tmp_path)
    result = validator.validate(_example(), _item(), face_box=[1, 1, 5, 5], review_required=True)
    assert result.metrics.get("review_required") is True


def test_generic_caption_is_rejected_for_objects(tmp_path):
    validator = _validator(tmp_path)
    example = _example(category="general_object", caption="A photograph of an object in a scene.")
    result = validator.validate(example, _item())
    assert any(f.code == "caption_subject_mismatch" for f in result.findings)


def test_specific_caption_passes_for_objects(tmp_path):
    validator = _validator(tmp_path)
    example = _example(
        category="general_object",
        caption="A yellow bicycle leans against a red brick wall beside a paved walkway.",
    )
    result = validator.validate(example, _item())
    assert not any(f.code == "caption_subject_mismatch" for f in result.findings)


def test_different_short_artworks_are_not_duplicates():
    index = DuplicateIndex(max_hamming=6)
    index.add("cat", "  /\\_/\\\n ( o.o )\n  > ^ <\n")
    assert index.find("   /\\\n  /  \\\n /____\\\n") is None


def test_letter_heavy_line_art_gets_real_ink_density():
    """Letters outside the converter ramps still count as ink.

    Treating e, g, s, T and y as zero ink made different text-heavy drawings
    hash to the same near-empty signature and get rejected as near duplicates.
    """
    from asciigpt.ascii_art import ink_grid
    from asciigpt.quality.validator import ascii_signature

    first = "egee Test\negee Test\n"
    second = "gggg yyyy\ngggg yyyy\n"
    grid, unknown = ink_grid(first)
    assert grid.max() > 0.05
    assert unknown == 0
    index = DuplicateIndex(max_hamming=0)
    index.add("first", first)
    assert index.find(first)[0] == "first"
    assert not ascii_signature(first) == "0" * 32


def test_different_letter_heavy_line_art_is_not_a_duplicate():
    index = DuplicateIndex(max_hamming=4)
    index.add("first", "M / \\ege\n| |  sss\n")
    assert index.find("@@@@ yy\n@@@@ yy\n") is None


def test_sparse_light_on_dark_line_art_signatures_differ():
    """Sparse light_on_dark drawings must not all collapse to one signature."""
    from asciigpt.quality.validator import ascii_signature

    bat = "        _   _\n  _.--\"\" .\"\"--._\n (  \\.---./ )\n  \\/ e e \\/\n  /  ^  \\\n"
    mountains = "    /\\      /\\\n   /  \\    /  \\\n  /    \\  /    \\\n /      \\/      \\\n"
    sig_a = ascii_signature(bat, "light_on_dark")
    sig_b = ascii_signature(mountains, "light_on_dark")
    assert sig_a != "f" * 32
    assert sig_b != "f" * 32
    assert sig_a != sig_b
    index = DuplicateIndex(max_hamming=4)
    index.add("bat", bat, "light_on_dark")
    assert index.find(mountains, "light_on_dark") is None


def test_category_thresholds_override_global_quality_gate(repo_root):
    from asciigpt.config import load_config

    config = load_config("configs/pipeline.yaml", repo_root=repo_root)
    validator = Validator(config, repo_root)
    assert validator.threshold("face", "min_score", 0.5) < validator.threshold("detailed_shading", "min_score", 0.5)
    assert validator.threshold("detailed_shading", "min_tone_correlation", 0.45) > 0.3
    # Unknown categories and keys fall back to the global value.
    assert validator.threshold("line_art", "min_score", 0.5) == float(config.get("quality.min_score"))
