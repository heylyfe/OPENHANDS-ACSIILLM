from __future__ import annotations

import numpy as np

from asciigpt.ascii_art import ink_grid
from asciigpt.quality.metrics import (
    appearance_grid,
    composite_score,
    evaluate_artwork,
    text_metrics,
    tone_metrics,
)


def _ramp_text(rows: int = 20, cols: int = 40) -> str:
    ramp = " .:-=+*#%@"
    lines = []
    for r in range(rows):
        lines.append("".join(ramp[min(len(ramp) - 1, int(c / cols * len(ramp)))] for c in range(cols)))
    return "\n".join(lines)


def test_text_metrics_counts_and_blank_ratio():
    metrics = text_metrics("ab\n\ncd\n")
    assert metrics["rows"] == 3
    assert metrics["cols"] == 2
    assert metrics["blank_line_ratio"] == round(1 / 3, 4)
    assert metrics["unique_chars"] >= 4


def test_appearance_grid_respects_polarity():
    text = "@@\n  \n"
    dark = appearance_grid(text, "dark_on_light")
    light = appearance_grid(text, "light_on_dark")
    assert dark[0, 0] < light[0, 0]


def test_tone_metrics_rewards_aligned_gradient(gradient_image):
    from asciigpt.imaging import load_image_rgb

    image = load_image_rgb(str(gradient_image))
    ramp = " .:-=+*#%@"
    lines = []
    for r in range(20):
        row = []
        for c in range(40):
            row.append(ramp[min(9, int(c / 40 * 10))])
        lines.append("".join(row))
    aligned = "\n".join(lines)
    reversed_text = "\n".join(line[::-1] for line in lines)
    aligned_metrics = tone_metrics(image, aligned, polarity="light_on_dark")
    reversed_metrics = tone_metrics(image, reversed_text, polarity="light_on_dark")
    assert aligned_metrics["tone_spearman"] > reversed_metrics["tone_spearman"]
    assert aligned_metrics["ssim"] > reversed_metrics["ssim"]


def test_composite_score_is_bounded():
    metrics = {"tone_spearman": 1.0, "ssim": 1.0, "contrast_ratio": 1.0, "ink_ratio": 0.5,
               "gradient_correlation": 1.0, "face_iou": 1.0, "face_detected_in_art": True}
    weights = {"tone": 0.3, "structure": 0.25, "contrast": 0.15, "coverage": 0.1,
               "shading": 0.1, "recognisability": 0.1}
    assert composite_score(metrics, weights) <= 1.0
    assert composite_score({}, weights) == 0.0


def test_evaluate_artwork_reports_expected_keys(gradient_image):
    metrics = evaluate_artwork(str(gradient_image), _ramp_text(), polarity="light_on_dark")
    for key in ("composite_score", "tone_spearman", "ssim", "edge_f1", "rows", "cols"):
        assert key in metrics
    assert 0.0 <= metrics["composite_score"] <= 1.0
