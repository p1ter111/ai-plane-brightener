from __future__ import annotations

from pathlib import Path
import sys

from PIL import Image, ImageDraw
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_plane_brightener.cli import process_image, write_quality_report
from ai_plane_brightener.brighten import BrightenSettings, save_image
from ai_plane_brightener.detection import AIRPLANE_CLASS_ID


def make_test_image(path: Path) -> Image.Image:
    image = Image.new("RGB", (960, 540), (8, 11, 16))
    draw = ImageDraw.Draw(image)
    for x, y, radius, color in [
        (58, 42, 2, (180, 185, 174)),
        (118, 74, 1, (148, 152, 142)),
        (880, 64, 2, (160, 165, 155)),
        (910, 108, 1, (120, 126, 118)),
        (80, 485, 3, (214, 172, 98)),
        (145, 492, 2, (180, 130, 78)),
        (840, 470, 3, (215, 166, 92)),
    ]:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    for offset in range(0, 80, 12):
        draw.arc((620 + offset, 48 + offset // 2, 940 + offset, 170 + offset // 2), 190, 355, fill=(28, 33, 42), width=2)
    for x in range(30, 930, 36):
        draw.line((x, 505, min(959, x + 16), 506), fill=(70, 54, 38), width=1)
    body = [(210, 255), (700, 235), (820, 270), (700, 305), (210, 285)]
    wing_top = [(410, 252), (575, 125), (630, 132), (530, 268)]
    wing_bottom = [(430, 286), (610, 420), (660, 408), (540, 274)]
    tail_top = [(235, 258), (150, 190), (190, 188), (310, 260)]
    tail_bottom = [(235, 282), (150, 350), (190, 352), (310, 280)]
    for polygon in [wing_top, wing_bottom, tail_top, tail_bottom, body]:
        draw.polygon(polygon, fill=(72, 78, 86))
    draw.ellipse((765, 252, 850, 288), fill=(76, 84, 92))
    save_image(image, path)
    return image


def make_small_test_image(path: Path) -> Image.Image:
    image = Image.new("RGB", (1280, 720), (6, 9, 15))
    draw = ImageDraw.Draw(image)
    for x, y, radius, color in [
        (94, 80, 2, (145, 150, 140)),
        (220, 115, 1, (110, 118, 112)),
        (1120, 155, 2, (160, 145, 125)),
        (1040, 610, 3, (205, 152, 84)),
        (1140, 625, 2, (180, 128, 74)),
    ]:
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
    for x in range(120, 1180, 42):
        draw.line((x, 650, min(1279, x + 14), 651), fill=(58, 45, 34), width=1)

    body = [(455, 350), (735, 338), (806, 358), (735, 376), (455, 366)]
    wing_top = [(568, 348), (650, 272), (686, 276), (632, 360)]
    wing_bottom = [(580, 368), (675, 445), (710, 438), (638, 360)]
    tail_top = [(470, 351), (420, 310), (446, 308), (520, 352)]
    tail_bottom = [(470, 365), (420, 406), (446, 408), (520, 364)]
    aircraft = (58, 64, 74)
    for polygon in [wing_top, wing_bottom, tail_top, tail_bottom, body]:
        draw.polygon(polygon, fill=aircraft)
    draw.ellipse((770, 347, 822, 371), fill=(62, 70, 80))
    save_image(image, path)
    return image


def main() -> int:
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    model_path = Path("yolov8s-seg.onnx")
    if not model_path.exists():
        raise FileNotFoundError("missing yolov8s-seg.onnx")

    test_path = output_dir / "seg_smoke_input.png"
    make_test_image(test_path)
    run_dir = output_dir / "seg_smoke_strict"
    checks = _process_and_measure(
        test_path,
        run_dir,
        model_path,
        {
            "tail": (150, 190, 310, 352),
            "vertical_tail": (575, 125, 630, 170),
            "nose": (760, 250, 850, 290),
            "upper_wing": (410, 125, 630, 270),
            "lower_wing": (430, 275, 665, 420),
            "sky": (20, 20, 130, 90),
            "cloud_noise": (650, 55, 930, 170),
            "ground_lights": (40, 465, 910, 525),
        },
    )
    _assert_min(checks, "tail", 0.35)
    _assert_min(checks, "vertical_tail", 0.30)
    _assert_min(checks, "nose", 0.30)
    _assert_min(checks, "upper_wing", 0.25)
    _assert_min(checks, "lower_wing", 0.25)
    _assert_max(checks, "sky", 0.01)
    _assert_max(checks, "cloud_noise", 0.01)
    _assert_max(checks, "ground_lights", 0.01)

    small_path = output_dir / "seg_smoke_small_input.png"
    make_small_test_image(small_path)
    small_run_dir = output_dir / "seg_smoke_small_strict"
    small_checks = _process_and_measure(
        small_path,
        small_run_dir,
        model_path,
        {
            "tail": (420, 308, 520, 408),
            "nose": (770, 345, 825, 374),
            "upper_wing": (568, 272, 688, 360),
            "lower_wing": (580, 360, 712, 446),
            "sky": (70, 55, 240, 130),
            "ground_lights": (120, 630, 1180, 670),
        },
    )
    _assert_min(small_checks, "tail", 0.22)
    _assert_min(small_checks, "nose", 0.25)
    _assert_min(small_checks, "upper_wing", 0.18)
    _assert_min(small_checks, "lower_wing", 0.18)
    _assert_max(small_checks, "sky", 0.01)
    _assert_max(small_checks, "ground_lights", 0.01)

    jpg_path = output_dir / "seg_smoke_jpg_input.jpg"
    make_test_image(jpg_path)
    jpg_run_dir = output_dir / "seg_smoke_jpg_strict"
    jpg_checks = _process_and_measure(
        jpg_path,
        jpg_run_dir,
        model_path,
        {
            "tail": (150, 190, 310, 352),
            "nose": (760, 250, 850, 290),
            "upper_wing": (410, 125, 630, 270),
            "sky": (20, 20, 130, 90),
            "ground_lights": (40, 465, 910, 525),
        },
    )
    _assert_min(jpg_checks, "tail", 0.35)
    _assert_min(jpg_checks, "nose", 0.30)
    _assert_min(jpg_checks, "upper_wing", 0.25)
    _assert_max(jpg_checks, "sky", 0.01)
    _assert_max(jpg_checks, "ground_lights", 0.01)
    _assert_quality_report_uses_png(jpg_path, output_dir, model_path)

    _assert_detection_only_model_is_rejected(test_path, output_dir)
    return 0


def _assert_quality_report_uses_png(path: Path, output_dir: Path, model_path: Path) -> None:
    report_dir = output_dir / "seg_smoke_quality_report_png"
    result = process_image(
        path=path,
        output_dir=report_dir,
        model_path=model_path,
        confidence=0.01,
        class_id=AIRPLANE_CLASS_ID,
        iou=0.45,
        mask_threshold=0.32,
        refine_crop=True,
        silhouette_grow=0.35,
        settings=BrightenSettings(strength=0.8, shadow_lift=0.45),
        save_mask=False,
        save_proof=False,
    )
    rows = [
        {
            "file": path.name,
            "status": "ok",
            "output": result.output_path.name,
            "error": "",
        }
    ]
    report_path = report_dir / "quality_report.csv"
    write_quality_report(report_path, rows)
    text = report_path.read_text(encoding="utf-8-sig")
    assert "_bright.png" in text, "quality report does not record PNG result output"
    assert "_bright.jpg" not in text, "quality report still records JPEG result output"
    print("strict-smoke-ok quality-report-png-output")


def _assert_detection_only_model_is_rejected(path: Path, output_dir: Path) -> None:
    model_path = Path("yolov8n.onnx")
    if not model_path.exists():
        print("strict-smoke-skip detection-only rejection: missing yolov8n.onnx")
        return
    try:
        process_image(
            path=path,
            output_dir=output_dir / "seg_smoke_detection_only_reject",
            model_path=model_path,
            confidence=0.01,
            class_id=AIRPLANE_CLASS_ID,
            iou=0.45,
            mask_threshold=0.32,
            refine_crop=True,
            silhouette_grow=0.35,
            settings=BrightenSettings(strength=0.8, shadow_lift=0.45),
            save_mask=False,
            save_proof=False,
        )
    except RuntimeError as exc:
        message = str(exc)
        assert "没有分割输出" in message or "分割" in message, message
        print("strict-smoke-ok detection-only-model-rejected")
        return
    raise AssertionError("detection-only ONNX was allowed to produce a non-strict aircraft mask")


def _process_and_measure(
    path: Path,
    run_dir: Path,
    model_path: Path,
    regions: dict[str, tuple[int, int, int, int]],
) -> dict[str, float]:
    process_image(
        path=path,
        output_dir=run_dir,
        model_path=model_path,
        confidence=0.01,
        class_id=AIRPLANE_CLASS_ID,
        iou=0.45,
        mask_threshold=0.32,
        refine_crop=True,
        silhouette_grow=0.35,
        settings=BrightenSettings(strength=0.8, shadow_lift=0.45),
        save_mask=True,
        save_proof=True,
    )
    mask_path = run_dir / f"{path.stem}_mask.png"
    bright_path = run_dir / f"{path.stem}_bright.png"
    mask = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8) >= 32
    _assert_output_only_changes_inside_mask(path, bright_path, mask)
    checks = {key: _coverage(mask, *box) for key, box in regions.items()}
    print(f"strict-smoke-ok {path.name}", " ".join(f"{key}={value:.3f}" for key, value in checks.items()))
    print(f"mask={mask_path}")
    print(f"proof={run_dir / f'{path.stem}_proof.png'}")
    return checks


def _assert_min(checks: dict[str, float], key: str, minimum: float) -> None:
    assert checks[key] > minimum, f"{key} coverage too low: {checks[key]:.3f}"


def _assert_max(checks: dict[str, float], key: str, maximum: float) -> None:
    assert checks[key] < maximum, f"{key} coverage too high: {checks[key]:.3f}"


def _assert_output_only_changes_inside_mask(input_path: Path, bright_path: Path, mask: np.ndarray) -> None:
    original = np.asarray(Image.open(input_path).convert("RGB"), dtype=np.int16)
    bright = np.asarray(Image.open(bright_path).convert("RGB"), dtype=np.int16)
    if original.shape != bright.shape:
        raise AssertionError(f"output shape changed: {original.shape} -> {bright.shape}")
    outside = ~mask
    outside_delta = np.abs(bright[outside] - original[outside])
    inside_delta = np.abs(bright[mask] - original[mask])
    assert int(outside_delta.max(initial=0)) == 0, "brightening changed pixels outside the aircraft mask"
    assert int(inside_delta.max(initial=0)) > 0, "brightening did not change pixels inside the aircraft mask"


def _coverage(mask: np.ndarray, left: int, top: int, right: int, bottom: int) -> float:
    region = mask[top:bottom, left:right]
    return float(np.mean(region)) if region.size else 0.0


if __name__ == "__main__":
    raise SystemExit(main())
