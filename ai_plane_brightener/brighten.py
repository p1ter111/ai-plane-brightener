from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class BrightenSettings:
    strength: float = 1.0
    shadow_lift: float = 0.45
    contrast: float = 0.08
    feather: int = 45


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def save_image(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, quality=95)


def make_proof_image(image: Image.Image, mask: Image.Image) -> Image.Image:
    base = image.convert("RGBA")
    alpha = np.asarray(mask.convert("L"), dtype=np.uint8)
    overlay = np.zeros((alpha.shape[0], alpha.shape[1], 4), dtype=np.uint8)
    overlay[:, :, 0] = 40
    overlay[:, :, 1] = 199
    overlay[:, :, 2] = 183
    overlay[:, :, 3] = np.where(alpha >= 32, 96, 0).astype(np.uint8)
    proof = Image.alpha_composite(base, Image.fromarray(overlay, mode="RGBA"))

    outline = _mask_outline(alpha)
    outline_rgba = np.zeros((alpha.shape[0], alpha.shape[1], 4), dtype=np.uint8)
    outline_rgba[:, :, 0] = 116
    outline_rgba[:, :, 1] = 240
    outline_rgba[:, :, 2] = 216
    outline_rgba[:, :, 3] = outline
    proof = Image.alpha_composite(proof, Image.fromarray(outline_rgba, mode="RGBA"))
    return proof.convert("RGB")


def _mask_outline(alpha: np.ndarray) -> np.ndarray:
    selected = alpha >= 128
    if selected.shape[0] < 3 or selected.shape[1] < 3:
        return np.zeros(selected.shape, dtype=np.uint8)
    center = selected[1:-1, 1:-1]
    edge = center & (
        ~selected[1:-1, :-2]
        | ~selected[1:-1, 2:]
        | ~selected[:-2, 1:-1]
        | ~selected[2:, 1:-1]
    )
    outline = np.zeros(selected.shape, dtype=np.uint8)
    outline[1:-1, 1:-1] = np.where(edge, 255, 0).astype(np.uint8)
    return outline


def feather_inside_mask(mask: Image.Image, radius: int) -> Image.Image:
    hard = np.asarray(mask.convert("L"), dtype=np.uint8)
    blurred = np.asarray(
        mask.convert("L").filter(ImageFilter.GaussianBlur(radius=radius)),
        dtype=np.uint8,
    )
    inside = np.where(hard >= 128, np.minimum(hard, blurred), 0).astype(np.uint8)
    return Image.fromarray(inside, mode="L")


def grow_dark_silhouette_mask(
    image: Image.Image,
    mask: Image.Image,
    boxes: list[tuple[float, float, float, float]],
    strength: float,
) -> Image.Image:
    if strength <= 0:
        return mask

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    alpha = np.asarray(mask.convert("L"), dtype=np.uint8).copy()
    height, width = alpha.shape
    max_passes = max(1, round(2 + strength * 5))

    for x1, y1, x2, y2 in boxes:
        box_width = max(1.0, x2 - x1)
        box_height = max(1.0, y2 - y1)
        left = max(1, int(np.floor(x1 - box_width * 0.04)))
        top = max(1, int(np.floor(y1 - box_height * 0.04)))
        right = min(width - 1, int(np.ceil(x2 + box_width * 0.04)))
        bottom = min(height - 1, int(np.ceil(y2 + box_height * 0.04)))
        if right <= left or bottom <= top:
            continue

        border = max(3, round(min(right - left, bottom - top) * 0.08))
        region = luma[top:bottom, left:right]
        border_mask = np.ones(region.shape, dtype=bool)
        if region.shape[0] > border * 2 and region.shape[1] > border * 2:
            border_mask[border:-border, border:-border] = False
        border_values = region[border_mask]
        inner = region[
            max(0, int(region.shape[0] * 0.25)) : max(1, int(region.shape[0] * 0.75)),
            max(0, int(region.shape[1] * 0.25)) : max(1, int(region.shape[1] * 0.75)),
        ]
        if border_values.size == 0 or inner.size == 0:
            continue

        border_luma = float(np.median(border_values))
        inner_luma = float(np.median(inner))
        if inner_luma > border_luma + 0.03:
            continue

        deviation = float(np.median(np.abs(border_values - border_luma))) or 0.08
        threshold = max(0.025, deviation * (0.9 + (1 - strength) * 0.9))

        for _ in range(max_passes):
            source = alpha.copy()
            changed = 0
            for y in range(top, bottom):
                for x in range(left, right):
                    if source[y, x] >= 82:
                        continue
                    connected = np.any(source[y - 1 : y + 2, x - 1 : x + 2] >= 82)
                    if not connected:
                        continue
                    dark_contrast = (border_luma - float(luma[y, x])) / threshold
                    spatial = _aircraft_spatial_weight(x, y, left, top, right, bottom)
                    if dark_contrast > 0.45 and spatial > 0.18:
                        alpha[y, x] = max(alpha[y, x], round(255 * min(1.0, 0.55 + strength * 0.45)))
                        changed += 1
            if changed == 0:
                break

    return Image.fromarray(alpha, mode="L")


def grow_connected_subject_mask(
    image: Image.Image,
    mask: Image.Image,
    boxes: list[tuple[float, float, float, float]],
    strength: float,
) -> Image.Image:
    if strength <= 0 or not boxes:
        return mask

    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    alpha = np.asarray(mask.convert("L"), dtype=np.uint8).copy()
    hard = alpha >= 82
    ys, xs = np.nonzero(hard)
    if len(xs) == 0 or len(ys) == 0:
        return mask

    height, width = alpha.shape
    box_left = min(box[0] for box in boxes)
    box_top = min(box[1] for box in boxes)
    box_right = max(box[2] for box in boxes)
    box_bottom = max(box[3] for box in boxes)
    subject_left = min(float(xs.min()), box_left)
    subject_top = min(float(ys.min()), box_top)
    subject_right = max(float(xs.max() + 1), box_right)
    subject_bottom = max(float(ys.max() + 1), box_bottom)
    subject_width = max(1.0, subject_right - subject_left)
    subject_height = max(1.0, subject_bottom - subject_top)

    left = max(0, int(np.floor(subject_left - subject_width * (1.05 + strength * 0.55))))
    right = min(width, int(np.ceil(subject_right + subject_width * (0.55 + strength * 0.35))))
    top = max(0, int(np.floor(subject_top - subject_height * (0.42 + strength * 0.22))))
    bottom = min(height, int(np.ceil(subject_bottom + subject_height * (0.28 + strength * 0.18))))
    if right <= left or bottom <= top:
        return mask

    roi_rgb = rgb[top:bottom, left:right]
    roi_luma = luma[top:bottom, left:right]
    roi_hard = hard[top:bottom, left:right]
    if not np.any(roi_hard):
        return mask

    border = max(3, int(round(min(right - left, bottom - top) * 0.045)))
    border_mask = np.ones(roi_luma.shape, dtype=bool)
    if roi_luma.shape[0] > border * 2 and roi_luma.shape[1] > border * 2:
        border_mask[border:-border, border:-border] = False
    border_values = roi_luma[border_mask]
    seed_values = roi_luma[roi_hard]
    if border_values.size == 0 or seed_values.size == 0:
        return mask

    border_luma = float(np.median(border_values))
    seed_luma = float(np.median(seed_values))
    border_dev = float(np.median(np.abs(border_values - border_luma))) or 0.025
    seed_dev = float(np.median(np.abs(seed_values - seed_luma))) or 0.025
    seed_rgb = np.median(roi_rgb[roi_hard], axis=0)
    border_rgb = np.median(roi_rgb[border_mask], axis=0)

    seed_distance = np.linalg.norm(roi_rgb - seed_rgb, axis=2)
    border_distance = np.linalg.norm(roi_rgb - border_rgb, axis=2)
    contrast_floor = max(0.02, border_dev * 1.15)
    seed_limit = max(0.14, seed_dev * 6.0 + 0.06)
    luma_seed_limit = max(0.12, seed_dev * 5.0 + 0.05)

    visually_subject = (
        (border_distance > contrast_floor)
        & (seed_distance <= np.maximum(seed_limit, border_distance * 0.92))
        & (np.abs(roi_luma - seed_luma) <= luma_seed_limit)
    )
    luma_subject = (
        (np.abs(roi_luma - border_luma) > contrast_floor)
        & (np.abs(roi_luma - seed_luma) <= luma_seed_limit)
    )
    foreground_subject = (
        (np.abs(roi_luma - border_luma) > max(0.04, border_dev * 2.2))
        & (border_distance > max(0.05, contrast_floor * 1.4))
    )
    allowed = visually_subject | luma_subject | foreground_subject | roi_hard
    connected = _connected_pixels_from_seed(allowed, roi_hard)
    if not np.any(connected):
        return mask

    alpha[top:bottom, left:right] = np.where(connected, 255, alpha[top:bottom, left:right]).astype(np.uint8)
    return Image.fromarray(alpha, mode="L")


def _connected_pixels_from_seed(allowed: np.ndarray, seed: np.ndarray) -> np.ndarray:
    connected = np.zeros(allowed.shape, dtype=bool)
    starts = np.argwhere(seed & allowed)
    queue: deque[tuple[int, int]] = deque((int(y), int(x)) for y, x in starts)
    while queue:
        y, x = queue.popleft()
        if connected[y, x]:
            continue
        connected[y, x] = True
        for ny in (y - 1, y, y + 1):
            for nx in (x - 1, x, x + 1):
                if ny == y and nx == x:
                    continue
                if (
                    0 <= ny < allowed.shape[0]
                    and 0 <= nx < allowed.shape[1]
                    and allowed[ny, nx]
                    and not connected[ny, nx]
                ):
                    queue.append((ny, nx))
    return connected


def _aircraft_spatial_weight(x: int, y: int, left: int, top: int, right: int, bottom: int) -> float:
    cx = (left + right) / 2.0
    cy = (top + bottom) / 2.0
    rx = max(1.0, (right - left) / 2.0)
    ry = max(1.0, (bottom - top) / 2.0)
    normalized = ((x - cx) / rx) ** 4 + ((y - cy) / ry) ** 4
    return float(np.clip(1.0 - normalized * 0.22, 0.0, 1.0))


def brighten_with_mask(
    image: Image.Image,
    mask: Image.Image,
    settings: BrightenSettings,
) -> Image.Image:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    alpha = np.asarray(mask.convert("L"), dtype=np.float32)[:, :, None] / 255.0

    luminance = (
        0.2126 * rgb[:, :, 0:1]
        + 0.7152 * rgb[:, :, 1:2]
        + 0.0722 * rgb[:, :, 2:3]
    )
    shadow_weight = np.clip(1.0 - luminance, 0.0, 1.0) ** 1.35

    exposure_gain = 1.0 + 0.75 * settings.strength
    lifted = rgb * exposure_gain
    lifted += settings.shadow_lift * settings.strength * shadow_weight * (1.0 - rgb)

    mean = np.mean(lifted, axis=2, keepdims=True)
    lifted = mean + (lifted - mean) * (1.0 + settings.contrast)
    lifted = np.clip(lifted, 0.0, 1.0)

    blended = rgb * (1.0 - alpha) + lifted * alpha
    return Image.fromarray(np.uint8(np.clip(blended * 255.0, 0, 255)), mode="RGB")
