"""Quality metrics for generated ASCII artwork.

All metrics compare an ASCII block against its source image at the same cell
grid. They are proxies: they reward tone fidelity, structure and preserved
faces, and they cannot replace a human looking at the artwork. Every metric is
recorded individually so a reviewer can see why a score is high or low.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from ..ascii_art import density_image, ink_grid, text_grid, to_gray01
from ..imaging import FaceBox, FaceDetector, load_image_rgb

_EPS = 1e-6


def _resize(arr: np.ndarray, cols: int, rows: int) -> np.ndarray:
    return cv2.resize(arr.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float64)
    b = b.ravel().astype(np.float64)
    if a.std() < _EPS or b.std() < _EPS:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _rank(a: np.ndarray) -> np.ndarray:
    order = a.ravel().argsort()
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(order))
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3:
        return 0.0
    return _pearson(_rank(a), _rank(b))


def _ssim(a: np.ndarray, b: np.ndarray, win: int = 7) -> float:
    """Local structural similarity on [0,1] grids."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    if a.shape != b.shape or a.size == 0:
        return 0.0
    if a.std() < _EPS and b.std() < _EPS:
        return 1.0
    win = min(win, a.shape[0], a.shape[1])
    if win < 3:
        return float(1.0 - np.abs(a - b).mean())
    kernel = cv2.getGaussianKernel(win, 1.5)
    window = np.outer(kernel, kernel)
    mu_a = cv2.filter2D(a, -1, window)
    mu_b = cv2.filter2D(b, -1, window)
    var_a = cv2.filter2D(a * a, -1, window) - mu_a ** 2
    var_b = cv2.filter2D(b * b, -1, window) - mu_b ** 2
    cov = cv2.filter2D(a * b, -1, window) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return float(np.clip(ssim_map.mean(), 0.0, 1.0))


def _edge_map(grid: np.ndarray, quantile: float = 0.75) -> np.ndarray:
    g = grid.astype(np.float32)
    dx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(dx, dy)
    if mag.max() < _EPS:
        return np.zeros_like(mag, dtype=bool)
    threshold = float(np.quantile(mag, quantile))
    return mag >= threshold


def _edge_f1(a: np.ndarray, b: np.ndarray, quantile: float = 0.75) -> dict[str, float]:
    ea, eb = _edge_map(a, quantile), _edge_map(b, quantile)
    if ea.sum() == 0 or eb.sum() == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    kernel = np.ones((3, 3), np.uint8)
    ea_d = cv2.dilate(ea.astype(np.uint8), kernel) > 0
    eb_d = cv2.dilate(eb.astype(np.uint8), kernel) > 0
    precision = float((eb & ea_d).sum() / max(1, eb.sum()))
    recall = float((ea & eb_d).sum() / max(1, ea.sum()))
    f1 = 2 * precision * recall / max(_EPS, precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1}


def appearance_grid(text: str, polarity: str = "dark_on_light") -> np.ndarray:
    """How bright the artwork looks, in the same orientation as the source.

    dark_on_light: dense glyphs are dark ink on a light page (AsciiNet bg=light).
    light_on_dark: dense glyphs are bright strokes on a dark terminal (Grainrad,
    classic ramps, AsciiNet bg=dark).
    """
    ink, _ = ink_grid(text)
    return np.clip(1.0 - ink if polarity == "dark_on_light" else ink, 0.0, 1.0)


def _blur(grid: np.ndarray, sigma: float = 1.2) -> np.ndarray:
    if min(grid.shape) < 3:
        return grid
    return cv2.GaussianBlur(grid.astype(np.float32), (0, 0), sigma)


def tone_metrics(image_rgb: np.ndarray, text: str, polarity: str = "dark_on_light") -> dict[str, Any]:
    ink, unknown = ink_grid(text)
    rows, cols = ink.shape
    brightness = appearance_grid(text, polarity)
    image_cells = _resize(to_gray01(image_rgb), cols, rows)
    # A cell's glyph weight is not linearly related to luminance; compare ranks
    # and blurred local structure rather than raw pixel error.
    tone_pearson = _pearson(image_cells, brightness)
    tone_spearman = _spearman(image_cells, brightness)
    ssim = _ssim(_blur(_resize(image_cells, 128, 128)), _blur(_resize(brightness, 128, 128)))
    edges = _edge_f1(image_cells, brightness)
    grad_img = np.abs(np.diff(image_cells, axis=1))
    grad_art = np.abs(np.diff(brightness, axis=1))
    grad_corr = _pearson(grad_img, grad_art) if grad_img.size > 2 else 0.0
    std_ratio = float(brightness.std() / max(_EPS, image_cells.std()))
    return {
        "tone_pearson": round(tone_pearson, 4),
        "tone_spearman": round(tone_spearman, 4),
        "ssim": round(ssim, 4),
        "edge_f1": round(edges["f1"], 4),
        "edge_precision": round(edges["precision"], 4),
        "edge_recall": round(edges["recall"], 4),
        "gradient_correlation": round(float(grad_corr), 4),
        "contrast_ratio": round(float(min(std_ratio, 3.0)), 4),
        "ink_ratio": round(float((ink > 0.05).mean()), 4),
        "unknown_chars": int(unknown),
        "rows": int(rows),
        "cols": int(cols),
    }


def text_metrics(text: str) -> dict[str, Any]:
    lines, width, _ = text_grid(text)
    widths = [len(line) for line in lines]
    ink, unknown = ink_grid(text)
    blank = sum(1 for line in lines if not line.strip())
    return {
        "rows": len(lines),
        "cols": width,
        "blank_line_ratio": round(blank / max(1, len(lines)), 4),
        "unique_chars": len(set(text) - {"\n"}),
        "ink_ratio": round(float((ink > 0.05).mean()), 4),
        "unknown_chars": int(unknown),
        "line_width_std": round(float(np.std(widths)), 2) if widths else 0.0,
    }


def face_metrics(
    image_rgb: np.ndarray,
    text: str,
    face_box: list[int] | None = None,
    detector: FaceDetector | None = None,
    polarity: str = "dark_on_light",
) -> dict[str, Any]:
    """Does the artwork still read as a face, and is the face where it was?"""
    detector = detector or FaceDetector()
    grid = appearance_grid(text, polarity)
    appearance = np.asarray(density_image(1.0 - grid, scale=6, cell_aspect=2.0).convert("RGB"))
    detected = detector.detect(appearance)
    best_iou = 0.0
    if face_box and detected:
        height, width = appearance.shape[:2]
        sx = width / max(1, image_rgb.shape[1])
        sy = height / max(1, image_rgb.shape[0])
        target = FaceBox(int(face_box[0] * sx), int(face_box[1] * sy), int(face_box[2] * sx), int(face_box[3] * sy))
        best_iou = max(box.iou(target) for box in detected)
    # Facial detail proxy: local contrast inside the face region vs the frame.
    contrast_in = contrast_out = 0.0
    if face_box:
        x, y, w, h = face_box
        crop = to_gray01(image_rgb)[max(0, y) : y + h, max(0, x) : x + w]
        contrast_in = float(crop.std()) if crop.size else 0.0
    contrast_out = float(to_gray01(image_rgb).std())
    return {
        "face_detected_in_art": bool(detected),
        "face_boxes_in_art": len(detected),
        "face_iou": round(float(best_iou), 4),
        "face_region_contrast": round(contrast_in, 4),
        "frame_contrast": round(contrast_out, 4),
    }


def composite_score(metrics: dict[str, Any], weights: dict[str, float]) -> float:
    """Weighted [0,1] score from the individual metrics (missing ones are skipped)."""

    def norm(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
        return float(np.clip((value - lo) / max(_EPS, hi - lo), 0.0, 1.0))

    parts: dict[str, float] = {}
    if "tone_spearman" in metrics:
        parts["tone"] = norm(metrics["tone_spearman"], 0.2, 1.0)
    if "ssim" in metrics:
        parts["structure"] = norm(metrics["ssim"], 0.3, 0.9)
    if "contrast_ratio" in metrics:
        # 1.0 is ideal; penalise both washed-out and over-contrasted output.
        parts["contrast"] = 1.0 - min(1.0, abs(metrics["contrast_ratio"] - 1.0))
    if "ink_ratio" in metrics:
        ink = metrics["ink_ratio"]
        parts["coverage"] = norm(min(ink, 1.0 - ink) * 4.0, 0.0, 1.0) if ink < 0.5 else norm((1.0 - ink) * 4.0)
    if "gradient_correlation" in metrics:
        parts["shading"] = norm(metrics["gradient_correlation"], -0.2, 0.8)
    if "face_iou" in metrics:
        parts["recognisability"] = norm(metrics["face_iou"], 0.0, 0.5) if metrics.get("face_detected_in_art") else 0.0
    if "edge_f1" in metrics and "structure" not in parts:
        parts["structure"] = norm(metrics["edge_f1"], 0.05, 0.6)

    total_weight = sum(weights.get(k, 0.0) for k in parts)
    if total_weight <= 0:
        return 0.0
    score = sum(weights.get(k, 0.0) * v for k, v in parts.items()) / total_weight
    return round(float(np.clip(score, 0.0, 1.0)), 4)


def score_breakdown(metrics: dict[str, Any], weights: dict[str, float]) -> dict[str, float]:
    """Individual weighted components, for reports and manual review."""
    out: dict[str, float] = {}
    for key, weight in weights.items():
        out[key] = round(float(weight) * float(metrics.get(key, 0.0)), 4)
    return out


def evaluate_artwork(
    image_path: str,
    text: str,
    *,
    face_box: list[int] | None = None,
    weights: dict[str, float] | None = None,
    detector: FaceDetector | None = None,
    polarity: str = "dark_on_light",
) -> dict[str, Any]:
    image = load_image_rgb(image_path)
    metrics = {**text_metrics(text), **tone_metrics(image, text, polarity)}
    if face_box:
        metrics.update(face_metrics(image, text, face_box, detector, polarity))
    weights = weights or {
        "tone": 0.30, "structure": 0.25, "contrast": 0.15,
        "coverage": 0.10, "shading": 0.10, "recognisability": 0.10,
    }
    metrics["composite_score"] = composite_score(metrics, weights)
    return metrics
