from __future__ import annotations

from asciigpt.captions.base import CaptionContext
from asciigpt.captions.sidecar import SidecarCaptions
from asciigpt.sources import SourceItem


def test_manifest_caption_does_not_overwrite_curated_sidecar():
    provider = SidecarCaptions()
    provider.add_entries(
        [{"id": "lineart_sve_1", "caption": "Curated caption.", "caption_provider": "human_curated"}]
    )
    provider.add_entries(
        [{"id": "lineart_sve_1", "caption": "SVE description.", "caption_provider": "sve_description"}],
        overwrite=False,
    )
    provider.add_entries(
        [{"id": "pickapic_00000", "caption": "A source caption.", "caption_provider": "source_caption"}],
        overwrite=False,
    )
    context = CaptionContext(
        item=SourceItem(id="lineart_sve_1", path="x.txt", category="line_art", kind="ascii"),
        image=None,
        category="line_art",
        repo_root=".",
        stats={},
    )
    result = provider.caption(context)
    assert result is not None
    assert result.text == "Curated caption."
    assert result.provider == "human_curated"
    pickapic = provider.caption(
        CaptionContext(
            item=SourceItem(id="pickapic_00000", path="y.txt", category="line_art", kind="ascii"),
            image=None,
            category="line_art",
            repo_root=".",
            stats={},
        )
    )
    assert pickapic is not None
    assert pickapic.text == "A source caption."
    assert pickapic.provider == "source_caption"
