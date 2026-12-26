"""Dataset quality control: structural checks, caption checks, duplicates, scores.

Rejected examples are never deleted: the pipeline writes them to a separate
file with the reasons attached so they can be inspected, fixed and re-run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

import cv2
import numpy as np

from ..ascii_art import ink_grid, unknown_chars
from ..schema import Example, ascii_dims
from ..sources import LICENSES, SourceItem
from ..utils import sha256_text
from . import metrics as M

PLACEHOLDER_TOKENS = ("lorem ipsum", "todo", "tbd", "xxx", "image of a image", "n/a", "placeholder")
FACE_WORDS = ("portrait", "person", "man", "woman", "people", "face", "head", "boy", "girl", "child", "individual")
GENERIC_CAPTION_WORDS = frozenset(
    """
    a an the of with and or in on at by from to into over under for as is are was were be been
    this that these those it its their his her there here
    image picture photo photograph artwork art drawing illustration render scene view shot
    black white grey gray colour color colourful colorful monochrome light dark bright dim plain
    background foreground front back side left right top bottom middle centre center upper lower
    large small big little tall short wide narrow long short close full half whole entire
    very quite rather somewhat slightly mostly partly some any all few many several
    shown showing shows depicted depicts appears appearing looks looking seen
    """.split()
)
BLOCKED_CAPTION_PATTERNS = ("this is a", "an image of an image", "a picture of a picture")


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def ascii_signature(text: str, polarity: str = "dark_on_light", size: int = 8) -> str:
    """128-bit hash of the quantised ink layout (2 bits per cell, 8x8 cells).

    Character n-gram simhashes collide on space-heavy artwork (three different
    line drawings hashed identically), so the signature is computed from the
    density grid instead: two artworks only collide when their ink is laid out
    the same way. Quantising into four density levels rather than thresholding
    the mean keeps uniformly dense grids distinguishable.

    The signature always hashes ink density as-is. Inverting it for
    light_on_dark art turned sparse line drawings into an almost solid bright
    grid, so every one of them hashed to the same all-max signature and was
    rejected as a near duplicate of the first drawing. Polarity is still
    accepted for call compatibility.
    """
    grid, _ = ink_grid(text)
    small = cv2.resize(grid.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    peak = float(small.max())
    if peak > 0:
        small = small / peak
    levels = np.clip((small * 4.0).astype(int), 0, 3)
    packed = 0
    for i, level in enumerate(levels.ravel()):
        packed |= int(level) << (2 * i)
    return f"{packed:032x}"


def ink_aspect(text: str) -> float:
    """Width/height of the artwork in cells, used to gate duplicate matching."""
    grid, _ = ink_grid(text)
    rows, cols = grid.shape
    return float(cols) / float(max(1, rows))


@dataclass
class Finding:
    code: str
    detail: str
    blocking: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "detail": self.detail, "blocking": self.blocking}


@dataclass
class ValidationResult:
    passed: bool
    findings: list[Finding] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    score: float | None = None
    duplicate_of: str | None = None

    @property
    def reasons(self) -> list[str]:
        return [f"{f.code}: {f.detail}" for f in self.findings if f.blocking]

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "findings": [f.as_dict() for f in self.findings],
            "metrics": self.metrics,
            "score": self.score,
            "duplicate_of": self.duplicate_of,
        }


class DuplicateIndex:
    """Exact and near-duplicate detection over ASCII artwork."""

    def __init__(self, max_hamming: int = 6, aspect_tolerance: float = 0.15):
        self.max_hamming = int(max_hamming)
        self.aspect_tolerance = float(aspect_tolerance)
        self._exact: dict[str, tuple[str, str | None]] = {}
        self._hashes: list[tuple[str, str, float, str | None]] = []

    def add(
        self,
        example_id: str,
        text: str,
        polarity: str = "dark_on_light",
        *,
        source_id: str | None = None,
    ) -> None:
        # The same source may carry several captions for the same artwork.
        self._exact[sha256_text(text)] = (example_id, source_id)
        self._hashes.append((example_id, ascii_signature(text, polarity), ink_aspect(text), source_id))

    def find(
        self, text: str, polarity: str = "dark_on_light", *, source_id: str | None = None
    ) -> tuple[str, int] | None:
        exact = self._exact.get(sha256_text(text))
        if exact and not (source_id and exact[1] == source_id):
            return exact[0], 0
        probe = ascii_signature(text, polarity)
        aspect = ink_aspect(text)
        best: tuple[str, int] | None = None
        for example_id, digest, other_aspect, other_source in self._hashes:
            if source_id and other_source == source_id:
                continue
            if abs(aspect - other_aspect) > self.aspect_tolerance * max(aspect, other_aspect):
                continue
            distance = bin(int(probe, 16) ^ int(digest, 16)).count("1")
            if distance <= self.max_hamming and (best is None or distance < best[1]):
                best = (example_id, distance)
        return best


class Validator:
    def __init__(self, config, repo_root):
        self.config = config
        self.repo_root = repo_root
        quality = config.section("quality")
        self.quality = quality
        self.weights = quality.get("composite_weights", {})
        self.duplicates = DuplicateIndex(quality.get("near_duplicate_hamming", 6))

    def threshold(self, category: str, key: str, default: float) -> float:
        """Per-category override for a numeric quality threshold.

        Composite score and tone correlation are not comparable across renderers:
        a stylistic glyph model trades photometric tone for edge structure, while a
        shading renderer is optimised for tone. One global threshold would either
        pass broken shading or reject every stylistic face.
        """
        per_category = (self.quality.get("category_thresholds") or {}).get(category) or {}
        return float(per_category.get(key, self.quality.get(key, default)))

    # -- individual checks -------------------------------------------------
    def _check_license(self, item: SourceItem, findings: list[Finding]) -> None:
        allowed = set(self.quality.get("allowed_licenses", []))
        if self.quality.get("require_license", True):
            if item.license in {"unknown", None}:
                findings.append(Finding("licence_missing", f"{item.id} has no usable licence"))
                return
            if item.license not in allowed:
                findings.append(Finding("licence_not_allowed", f"{item.license} is not allowed for training"))
        if LICENSES.get(item.license, {}).get("attribution_required") and not item.attribution:
            findings.append(Finding("attribution_missing", f"{item.license} requires attribution", blocking=False))

    def _check_caption(self, example: Example, findings: list[Finding]) -> None:
        caption = (example.caption or "").strip()
        min_words = int(self.quality.get("min_caption_words", 6))
        max_words = int(self.config.get("captions.max_words", 90))
        if not caption:
            findings.append(Finding("caption_missing", "caption is empty"))
            return
        words = caption.split()
        if len(words) < min_words:
            findings.append(Finding("caption_too_short", f"{len(words)} words < {min_words}"))
        if len(words) > max_words:
            findings.append(Finding("caption_too_long", f"{len(words)} words > {max_words}"))
        lowered = caption.lower()
        for token in PLACEHOLDER_TOKENS + BLOCKED_CAPTION_PATTERNS:
            if token in lowered:
                findings.append(Finding("caption_placeholder", f"contains {token!r}"))
        if not caption[0].isupper():
            findings.append(Finding("caption_style", "caption should start with a capital letter", blocking=False))
        if not caption.endswith((".", "!", "?")):
            findings.append(Finding("caption_style", "caption should end with punctuation", blocking=False))
        if example.category == "face" and not any(w in lowered for w in FACE_WORDS):
            findings.append(Finding("caption_subject_mismatch", "face example without a person/portrait word"))
        if example.category in {"general_object", "detailed_shading"}:
            content = [w for w in _words(lowered) if w not in GENERIC_CAPTION_WORDS and len(w) > 2]
            if len(content) < 3:
                findings.append(
                    Finding(
                        "caption_subject_mismatch",
                        f"caption has {len(content)} content words; it must name the subject and its parts",
                    )
                )

    def _check_structure(self, example: Example, requested_cols: int | None, findings: list[Finding], polarity: str = "dark_on_light") -> None:
        text = example.ascii_output
        if not text.strip():
            findings.append(Finding("empty_output", "artwork is empty"))
            return
        width, height = ascii_dims(text)
        max_width = int(self.quality.get("max_width", 200))
        if width > max_width:
            findings.append(Finding("too_wide", f"{width} columns > {max_width}"))
        min_rows = int(self.quality.get("min_rows", 4))
        if height < min_rows:
            findings.append(Finding("too_short", f"{height} rows is below the {min_rows}-row minimum"))
        tolerance = int(self.quality.get("dim_tolerance", 1))
        if requested_cols and abs(width - requested_cols) > tolerance:
            findings.append(Finding("dimension_mismatch", f"requested {requested_cols} cols, produced {width}"))
        unicode_ok = example.rendering_mode in {"unicode_blocks", "unicode_art"}
        # Human line art uses the whole printable ASCII range, not only the
        # density ramps the generated converters emit. Flagging letters as
        # "characters with no density mapping" rejected most imported artwork.
        printable_ok = example.category == "line_art" or example.rendering_mode == "line_art"
        allowed_extra = "".join(chr(c) for c in range(0x20, 0x7F)) if printable_ok else ""
        unknown = unknown_chars(text, allowed_extra=allowed_extra)
        non_ascii = sorted({ch for ch in text if ord(ch) > 126 or (ord(ch) < 32 and ch not in "\n\t")})
        if unknown:
            findings.append(Finding("invalid_characters", f"characters with no density mapping {unknown[:8]}"))
        if non_ascii and not unicode_ok:
            findings.append(Finding("invalid_characters", f"non-ASCII characters in a classic ASCII example {non_ascii[:8]}"))
        grid, _ = ink_grid(text)
        blank_ratio = float((grid.sum(axis=1) < 0.05).mean())
        if blank_ratio > float(self.quality.get("max_blank_line_ratio", 0.5)):
            findings.append(Finding("mostly_blank", f"{blank_ratio:.0%} of rows are blank"))
        ink_ratio = float((grid > 0.05).mean())
        if ink_ratio < float(self.quality.get("min_ink_ratio", 0.02)):
            findings.append(Finding("too_little_ink", f"ink ratio {ink_ratio:.3f} is too low"))
        # Dense glyphs are normal for light-on-dark renderers (Grainrad exports are
        # nearly fully inked); the ceiling only applies to dark-ink-on-light output.
        if polarity == "dark_on_light" and ink_ratio > float(self.quality.get("max_ink_ratio", 0.95)):
            findings.append(Finding("too_much_ink", f"ink ratio {ink_ratio:.3f} is too high"))
        # A single repeated row across most of the canvas signals a broken render.
        rows = ["".join(map(str, r)) for r in (grid > 0.05).astype(int)]
        if len(rows) > 8 and rows.count(max(set(rows), key=rows.count)) > len(rows) * 0.6:
            findings.append(Finding("degenerate_repetition", "most rows are identical", blocking=False))

    # -- entry point -------------------------------------------------------
    def validate(
        self,
        example: Example,
        item: SourceItem,
        *,
        image_path: str | None = None,
        face_box: list[int] | None = None,
        requested_cols: int | None = None,
        polarity: str = "dark_on_light",
        review_required: bool = False,
        check_duplicates: bool = True,
    ) -> ValidationResult:
        findings: list[Finding] = []
        self._check_license(item, findings)
        self._check_caption(example, findings)
        self._check_structure(example, requested_cols, findings, polarity)

        metrics: dict[str, Any] = {}
        score: float | None = None
        if example.category != "line_art" and image_path:
            metrics = M.evaluate_artwork(
                image_path, example.ascii_output, face_box=face_box, weights=self.weights, polarity=polarity
            )
            score = metrics["composite_score"]
            min_score = self.threshold(example.category, "min_score", 0.5)
            if score < min_score:
                findings.append(Finding("low_quality", f"composite score {score:.2f} below {min_score:.2f}"))
            min_tone = self.threshold(example.category, "min_tone_correlation", 0.45)
            if metrics["tone_spearman"] < min_tone:
                findings.append(
                    Finding("tone_mismatch", f"tone correlation {metrics['tone_spearman']:.2f} below {min_tone:.2f}")
                )
            if example.category == "face" and metrics.get("face_detected_in_art") is False:
                findings.append(Finding("caption_output_mismatch", "no face is recognisable in the artwork", blocking=False))
        else:
            metrics = M.text_metrics(example.ascii_output)

        if example.category == "face" and face_box is None:
            findings.append(Finding("no_source_face", "face category but no face detected in the source", blocking=True))

        duplicate_of = None
        if check_duplicates:
            source_id = example.provenance.get("source_item_id")
            match = self.duplicates.find(example.ascii_output, polarity, source_id=source_id)
            if match:
                duplicate_of = match[0]
                findings.append(Finding("duplicate", f"matches {match[0]} (hamming {match[1]})"))

        passed = not any(f.blocking for f in findings)
        if review_required:
            metrics["review_required"] = True
        metrics["findings"] = [f.code for f in findings]
        return ValidationResult(passed=passed, findings=findings, metrics=metrics, score=score, duplicate_of=duplicate_of)
