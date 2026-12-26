from __future__ import annotations

import json

from asciigpt.captions.base import CaptionContext
from asciigpt.captions.sidecar import SidecarCaptions
from asciigpt.pipeline.export import export_dataset
from asciigpt.pipeline.generate import generate
from asciigpt.pipeline.validate import validate_candidates
from asciigpt.sources import SourceItem
from asciigpt.utils import read_jsonl


def test_sidecar_supports_multiple_captions_and_records(tmp_path):
    index = tmp_path / "captions.jsonl"
    index.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "item",
                        "captions": [
                            "A smooth gradient with a bright blob in the upper middle.",
                            {
                                "text": "Grey horizontal gradient image with a soft bright spot.",
                                "caption_provider": "second_provider",
                                "attributes": {"angle": "horizontal"},
                                "notes": "alternate framing",
                            },
                        ],
                    }
                ),
                json.dumps({"id": "item", "caption": "A third caption from another sidecar record."}),
            ]
        )
        + "\n"
    )
    provider = SidecarCaptions([index])
    context = CaptionContext(
        item=SourceItem(id="item", path="x", category="general_object"),
        image=None,
        category="general_object",
        repo_root=tmp_path,
        stats={},
    )
    results = provider.captions(context)
    assert [result.text for result in results] == [
        "A smooth gradient with a bright blob in the upper middle.",
        "Grey horizontal gradient image with a soft bright spot.",
        "A third caption from another sidecar record.",
    ]
    assert provider.caption(context).text.startswith("A smooth gradient")
    assert results[1].provider == "second_provider"
    assert results[1].attributes == {"angle": "horizontal"}
    assert results[1].notes == "alternate framing"

    # Manifest fallback captions must not replace curated multi-caption entries.
    provider.add_entries([{"id": "item", "caption": "Manifest caption."}], overwrite=False)
    assert len(provider.captions(context)) == 3
    provider.add_entries([{"id": "other", "captions": ["First new.", "Second new."]}], overwrite=True)
    assert len(provider.captions_for_id("other")) == 2


def test_generate_validate_export_multiple_captions_per_source(pipeline_config):
    captions = pipeline_config.path("paths.sources") / "captions.jsonl"
    captions.write_text(
        json.dumps(
            {
                "id": "object_gradient",
                "captions": [
                    "A smooth horizontal gradient image with a soft bright blob in the upper middle, brighter on the right side.",
                    "A grey rectangular gradient with one glowing round patch near the top centre and darker edges.",
                ],
            }
        )
        + "\n"
    )
    summary = generate(pipeline_config, allow_vlm=False)
    assert summary["categories"]["general_object"]["done"] == 1
    assert summary["categories"]["general_object"]["candidates"] == 2
    candidates = list(read_jsonl(pipeline_config.path("paths.staging") / "candidates.jsonl"))
    object_candidates = [c for c in candidates if c["source_item_id"] == "object_gradient"]
    assert len(object_candidates) == 2
    ids = [c["example"]["id"] for c in object_candidates]
    assert len(set(ids)) == 2
    assert object_candidates[0]["example"]["provenance"]["caption_index"] == 0
    assert object_candidates[1]["example"]["provenance"]["caption_index"] == 1
    assert object_candidates[1]["example"]["provenance"]["caption_count"] == 2

    validation = validate_candidates(pipeline_config)
    assert validation["accepted"] == 3, validation["rejection_reasons"]
    accepted = list(read_jsonl(pipeline_config.path("paths.dataset") / "accepted.jsonl"))
    object_captions = {r["caption"] for r in accepted if r["source_item_id" if "source_item_id" in r else "id"].startswith("object")}
    # accepted rows keep the first caption plus the extra caption; duplicate art is allowed for one source
    object_rows = [r for r in accepted if r["category"] == "general_object"]
    assert len(object_rows) == 2
    assert len({r["caption"] for r in object_rows}) == 2
    stats = export_dataset(pipeline_config)
    assert stats["total"] == 3

    # Running again skips both variants of the multi-caption source.
    again = generate(pipeline_config, allow_vlm=False)
    assert again["categories"]["general_object"]["skipped"] == 1

    # Adding a third caption generates only the new variant.
    captions.write_text(
        json.dumps(
            {
                "id": "object_gradient",
                "captions": [
                    "A smooth horizontal gradient image with a soft bright blob in the upper middle, brighter on the right side.",
                    "A grey rectangular gradient with one glowing round patch near the top centre and darker edges.",
                    "A plain light-to-dark grey gradient with a single diffuse bright spot.",
                ],
            }
        )
        + "\n"
    )
    extended = generate(pipeline_config, allow_vlm=False)
    assert extended["categories"]["general_object"]["done"] == 1
    assert extended["categories"]["general_object"]["candidates"] == 1
    all_object = [c for c in read_jsonl(pipeline_config.path("paths.staging") / "candidates.jsonl") if c["source_item_id"] == "object_gradient"]
    assert len(all_object) == 3
    assert all_object[-1]["example"]["provenance"]["caption_index"] == 2
