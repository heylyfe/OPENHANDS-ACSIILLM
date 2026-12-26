"""Image loading, face-aware cropping, appearance statistics, perceptual hashing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from .ascii_art import to_gray01

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
COLOUR_NAMES = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "magenta")


def load_image_rgb(path: str | Path) -> np.ndarray:
    """Load an image as an RGB uint8 array, honouring EXIF orientation."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        return np.asarray(img)


def load_pil(path: str | Path) -> Image.Image:
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


@dataclass
class FaceBox:
    x: int
    y: int
    w: int
    h: int
    score: float = 1.0

    @property
    def area(self) -> int:
        return self.w * self.h

    def as_dict(self) -> dict[str, Any]:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h, "score": round(self.score, 4)}

    def iou(self, other: "FaceBox") -> float:
        x1, y1 = max(self.x, other.x), max(self.y, other.y)
        x2 = min(self.x + self.w, other.x + other.w)
        y2 = min(self.y + self.h, other.y + other.h)
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        union = self.area + other.area - inter
        return float(inter / union) if union > 0 else 0.0


class FaceDetector:
    """Haar-cascade detector (no model download, deterministic, CPU only)."""

    def __init__(self, scale_factor: float = 1.08, min_neighbors: int = 5, min_face_px: int = 24):
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if not cascade_path.exists():  # pragma: no cover - guarded by requirement check
            raise RuntimeError(
                "OpenCV Haar cascades are missing. Install 'opencv-python-headless==4.12.0.88' "
                "or set the category crop mode to 'center'."
            )
        self._cascade = cv2.CascadeClassifier(str(cascade_path))
        self._eye_cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_eye.xml"))
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_face_px = min_face_px

    def detect(self, image_rgb: np.ndarray, max_side: int = 640) -> list[FaceBox]:
        gray = (to_gray01(image_rgb) * 255).astype(np.uint8)
        h, w = gray.shape
        scale = min(1.0, max_side / max(h, w))
        if scale < 1.0:
            gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        faces = self._cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(self.min_face_px, self.min_face_px),
        )
        boxes = [
            FaceBox(int(x / scale), int(y / scale), int(fw / scale), int(fh / scale), score=1.0)
            for (x, y, fw, fh) in faces
        ]
        return sorted(boxes, key=lambda b: b.area, reverse=True)

    def count_eyes(self, image_rgb: np.ndarray, face: FaceBox) -> int:
        gray = (to_gray01(image_rgb) * 255).astype(np.uint8)
        x, y, w, h = face.x, face.y, face.w, face.h
        upper = gray[max(0, y) : max(0, y + int(h * 0.6)), max(0, x) : max(0, x + w)]
        if upper.size == 0:
            return 0
        eyes = self._eye_cascade.detectMultiScale(
            upper, scaleFactor=1.1, minNeighbors=6, minSize=(max(8, w // 12), max(8, w // 12))
        )
        return int(len(eyes))


def _clamp_box(x: float, y: float, w: float, h: float, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    w = max(8, min(int(round(w)), img_w))
    h = max(8, min(int(round(h)), img_h))
    x = int(round(min(max(0, x), img_w - w)))
    y = int(round(min(max(0, y), img_h - h)))
    return x, y, w, h


def portrait_crop_box(
    face: FaceBox,
    img_w: int,
    img_h: int,
    pad_sides: float = 0.55,
    pad_top: float = 0.75,
    pad_bottom: float = 0.45,
    target_aspect: float = 0.8,
) -> tuple[int, int, int, int]:
    """Head-and-shoulders crop around a detected face, padded and aspect-fixed."""
    cx = face.x + face.w / 2
    half_w = face.w * (0.5 + pad_sides)
    top = face.y - face.h * pad_top
    bottom = face.y + face.h * (1 + pad_bottom)
    height = bottom - top
    width = max(half_w * 2, height * target_aspect)
    height = max(height, width / target_aspect)
    x = cx - width / 2
    y = (top + bottom) / 2 - height / 2
    return _clamp_box(x, y, width, height, img_w, img_h)


def center_crop_box(img_w: int, img_h: int, target_aspect: float = 0.8) -> tuple[int, int, int, int]:
    if img_w / img_h > target_aspect:
        width = int(img_h * target_aspect)
        return (img_w - width) // 2, 0, width, img_h
    height = int(img_w / target_aspect)
    return 0, (img_h - height) // 2, img_w, height


def crop_with_mode(
    image_rgb: np.ndarray,
    mode: str = "none",
    detector: FaceDetector | None = None,
    target_aspect: float = 0.8,
    padding: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Crop an image for a category; returns (crop, metadata about what happened).

    mode: 'none' | 'center' | 'face_aware'. face_aware falls back to center when
    no face is found and records that fallback so downstream QA can flag it.
    """
    h, w = image_rgb.shape[:2]
    meta: dict[str, Any] = {"crop_mode": mode, "source_hw": [h, w]}
    if mode == "none":
        meta["crop_box"] = [0, 0, w, h]
        return image_rgb, meta
    if mode == "center":
        box = center_crop_box(w, h, target_aspect)
        meta.update(crop_box=list(box), face_detected=False)
        x, y, cw, ch = box
        return image_rgb[y : y + ch, x : x + cw], meta
    if mode != "face_aware":
        raise ValueError(f"unknown crop mode {mode!r}")
    detector = detector or FaceDetector()
    faces = detector.detect(image_rgb)
    if not faces:
        box = center_crop_box(w, h, target_aspect)
        meta.update(crop_box=list(box), face_detected=False, fallback="center")
        x, y, cw, ch = box
        return image_rgb[y : y + ch, x : x + cw], meta
    face = faces[0]
    box = portrait_crop_box(face, w, h, target_aspect=target_aspect, **(padding or {}))
    meta.update(
        crop_box=list(box),
        face_detected=True,
        faces=[f.as_dict() for f in faces],
        face_box=[face.x, face.y, face.w, face.h],
        eye_count=detector.count_eyes(image_rgb, face),
    )
    x, y, cw, ch = box
    return image_rgb[y : y + ch, x : x + cw], meta


def image_stats(image_rgb: np.ndarray) -> dict[str, Any]:
    """Measurable appearance facts (safe inputs for conservative captions)."""
    gray = to_gray01(image_rgb)
    h, w = gray.shape
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1].astype(np.float32) / 255.0
    channel_spread = float(np.mean(np.abs(image_rgb.astype(np.int16) - image_rgb[..., :1].astype(np.int16))))
    border = np.concatenate(
        [
            gray[: max(1, h // 12), :].ravel(),
            gray[-max(1, h // 12) :, :].ravel(),
            gray[:, : max(1, w // 12)].ravel(),
            gray[:, -max(1, w // 12) :].ravel(),
        ]
    )
    edges = cv2.Canny((gray * 255).astype(np.uint8), 60, 160)
    border_edges = np.concatenate(
        [
            edges[: max(1, h // 12), :].ravel(),
            edges[-max(1, h // 12) :, :].ravel(),
            edges[:, : max(1, w // 12)].ravel(),
            edges[:, -max(1, w // 12) :].ravel(),
        ]
    )
    hue = hsv[..., 0].astype(np.float32)
    sat_mask = sat > 0.18
    hue_counts: list[float] = []
    if sat_mask.any():
        hist, _ = np.histogram(hue[sat_mask], bins=8, range=(0, 180))
        hue_counts = (hist / max(1, hist.sum())).tolist()
    left, right = float(gray[:, : w // 2].mean()), float(gray[:, w // 2 :].mean())
    top, bottom = float(gray[: h // 2].mean()), float(gray[h // 2 :].mean())
    return {
        "width": int(w),
        "height": int(h),
        "aspect": round(w / h, 4),
        "brightness": round(float(gray.mean()), 4),
        "contrast": round(float(gray.std()), 4),
        "saturation": round(float(sat.mean()), 4),
        "is_grayscale": bool(channel_spread < 6.0 or float(sat.mean()) < 0.06),
        "dominant_hues": {name: round(v, 3) for name, v in zip(COLOUR_NAMES, hue_counts) if v > 0.12},
        "border_contrast": round(float(border.std()), 4),
        "border_edge_density": round(float(border_edges.mean() / 255.0), 4),
        "edge_density": round(float(edges.mean() / 255.0), 4),
        "lighting": {
            "left_vs_right": round(left - right, 4),
            "top_vs_bottom": round(top - bottom, 4),
        },
    }


def phash(image_rgb: np.ndarray, hash_size: int = 8) -> str:
    """DCT-based perceptual hash, hex encoded (64 bits for hash_size=8)."""
    gray = to_gray01(image_rgb)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(small.astype(np.float32))
    low = dct[:hash_size, :hash_size]
    bits = (low > np.median(low)).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return f"{value:0{hash_size * hash_size // 4}x}"


def phash_distance(a: str, b: str) -> int:
    if len(a) != len(b):
        raise ValueError("hash lengths differ")
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def discover_images(root: str | Path) -> list[Path]:
    root = Path(root)
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())
