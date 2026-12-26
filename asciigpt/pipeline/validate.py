"""Validate staged candidates and split them into accepted / rejected files."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from ..quality.report import decisions_path, load_decisions
from ..quality.validator import Validator
from ..schema import Example
from ..sources import SourceManifest
from ..utils import get_logger, read_jsonl, write_jsonl
from .state import StateStore

log = get_logger("pipeline.validate")


def validate_candidates(
    config,
    *,
    candidates_path: str | Path | None = None,
    accepted_path: str | Path | None = None,
    rejected_path: str | Path | None = None,
    check_duplicates: bool = True,
) -> dict[str, Any]:
    repo_root = Path(config.repo_root)
    staging = config.path("paths.staging")
    dataset_dir = config.path("paths.dataset")
    candidates_path = Path(candidates_path) if candidates_path else staging / "candidates.jsonl"
    accepted_path = Path(accepted_path) if accepted_path else dataset_dir / "accepted.jsonl"
    rejected_path = Path(rejected_path) if rejected_path else dataset_dir / "rejected.jsonl"

    manifest = SourceManifest(config.path("paths.sources") / "manifest.jsonl", repo_root)
    validator = Validator(config, repo_root)
    state = StateStore(config.path("paths.state") / "validation_state.jsonl")

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    reason_counter: Counter[str] = Counter()
    per_category: Counter[str] = Counter()

    # Staging is append-only, so a forced regeneration adds a newer candidate
    # under the same example id. Keep the last one: validating the stale first
    # copy silently threw away the regenerated caption and artwork.
    latest: dict[str, dict[str, Any]] = {}
    for candidate in read_jsonl(candidates_path):
        example_id = (candidate.get("example") or {}).get("id")
        if example_id:
            latest[example_id] = candidate

    for candidate in latest.values():
        record = candidate.get("example") or {}
        example_id = record.get("id")
        item = manifest.get(candidate.get("source_item_id", ""))
        if item is None:
            rejected.append(
                {
                    "example": record,
                    "reasons": ["source_missing: no manifest row for this example"],
                    "findings": [{"code": "source_missing", "detail": "source item not in manifest", "blocking": True}],
                    "metrics": {},
                }
            )
            reason_counter["source_missing"] += 1
            continue
        try:
            example = Example.from_record(record)
        except ValueError as exc:
            rejected.append({**record, "reasons": [f"schema_invalid: {exc}"], "findings": [], "metrics": {}})
            reason_counter["schema_invalid"] += 1
            continue

        image_path = candidate.get("image_path")
        absolute_image = str(repo_root / image_path) if image_path else None
        result = validator.validate(
            example,
            item,
            image_path=absolute_image,
            face_box=candidate.get("face_box"),
            requested_cols=candidate.get("requested_cols"),
            polarity=candidate.get("polarity", "dark_on_light"),
            review_required=bool(candidate.get("review_required")),
            check_duplicates=check_duplicates,
        )
        record["metrics"] = result.metrics
        record["quality_score"] = result.score
        if result.passed:
            accepted.append(record)
            validator.duplicates.add(
                example.id,
                example.ascii_output,
                candidate.get("polarity", "dark_on_light"),
                source_id=example.provenance.get("source_item_id"),
            )
            per_category[example.category] += 1
            state.mark(f"{example.id}", "accepted", score=result.score)
        else:
            # Rejected rows keep the example fields at the top level so both files
            # share one schema and a manual "accept" can move a row back unchanged.
            rejected.append(
                {
                    **record,
                    "reasons": result.reasons,
                    "findings": [f.as_dict() for f in result.findings],
                    "metrics": result.metrics,
                    "source_item_id": candidate.get("source_item_id"),
                    "image_path": image_path,
                    "duplicate_of": result.duplicate_of,
                }
            )
            for code in result.metrics.get("findings", []):
                reason_counter[code] += 1
            state.mark(f"{example.id}", "rejected", reasons=result.reasons)

    # Manual review decisions outrank the automatic gate and must survive a re-run:
    # validate rebuilds both files from the candidate list, so decisions live in the
    # state directory and are re-applied on every run.
    decisions = load_decisions(decisions_path(config))
    if decisions:
        kept = []
        for record in accepted:
            decision = decisions.get(record["id"]) or {}
            if decision:
                record.setdefault("metrics", {})["manual_review"] = decision
            if decision.get("decision") == "reject":
                record["reasons"] = [f"manual_review: {decision.get('notes') or 'rejected by reviewer'}"]
                rejected.append(record)
            else:
                kept.append(record)
        accepted = kept
        promoted = []
        for record in list(rejected):
            decision = decisions.get(record["id"]) or {}
            if decision.get("decision") == "accept":
                record.setdefault("metrics", {})["manual_review"] = decision
                record["metrics"].pop("findings", None)
                promoted.append(record)
                rejected.remove(record)
        accepted.extend(promoted)

    write_jsonl(accepted_path, accepted)
    write_jsonl(rejected_path, rejected)
    summary = {
        "candidates": str(candidates_path),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "accepted_by_category": dict(per_category),
        "rejection_reasons": dict(reason_counter.most_common()),
        "accepted_path": str(accepted_path),
        "rejected_path": str(rejected_path),
    }
    log.info(
        "validated %d candidates: %d accepted, %d rejected",
        len(accepted) + len(rejected), len(accepted), len(rejected),
    )
    return summary
