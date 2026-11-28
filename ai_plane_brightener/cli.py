from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .brighten import (
    BrightenSettings,
    brighten_with_mask,
    feather_inside_mask,
    grow_connected_subject_mask,
    grow_dark_silhouette_mask,
    load_rgb,
    make_proof_image,
    save_image,
)
from .detection import (
    cleanup_aircraft_mask_components,
    close_and_fill_aircraft_mask,
    combine_detection_masks,
    detect_airplanes,
    keep_primary_aircraft_component,
    measure_mask_quality,
    validate_mask_quality,
)


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
DEFAULT_MODEL_PATH = (
    Path("yolov8s-seg.onnx")
    if Path("yolov8s-seg.onnx").exists()
    else Path("yolov8n-seg.onnx")
)


@dataclass(frozen=True)
class ProcessResult:
    output_path: Path
    mask_image_coverage: float
    mask_box_image_coverage: float
    mask_image_to_box_ratio: float
    mask_coverage: float
    mask_target: float
    mask_width_span: float
    mask_height_span: float
    mask_left_tip: float
    mask_right_tip: float
    mask_top_tip: float
    mask_bottom_tip: float
    mask_horizontal_slice: float
    mask_vertical_slice: float
    mask_horizontal_weak_run: float
    mask_vertical_weak_run: float
    mask_main_component_ratio: float


def main() -> int:
    parser = argparse.ArgumentParser(description="自动识别夜间照片里的飞机主体并增亮。")
    parser.add_argument("input", type=Path, help="输入图片或文件夹")
    parser.add_argument("-o", "--output", type=Path, default=Path("output"), help="输出文件夹")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="YOLO segmentation ONNX 模型路径")
    parser.add_argument("--confidence", type=float, default=0.25, help="飞机检测置信度")
    parser.add_argument("--class-id", default="4", help="飞机类别 ID；COCO airplane 为 4，单类别专用模型可用 auto")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值")
    parser.add_argument("--mask-threshold", type=float, default=0.32, help="分割蒙版阈值，降低可保留更多机翼/尾翼")
    parser.add_argument("--silhouette-grow", type=float, default=0.35, help="暗部剪影连通补全强度，0 表示关闭")
    parser.add_argument("--no-refine-crop", action="store_true", help="关闭飞机框裁剪二次分割")
    parser.add_argument("--strength", type=float, default=1.0, help="主体增亮强度")
    parser.add_argument("--shadow-lift", type=float, default=0.45, help="暗部提升强度")
    parser.add_argument("--contrast", type=float, default=0.08, help="主体局部对比")
    parser.add_argument("--feather", type=int, default=45, help="蒙版羽化半径")
    parser.add_argument("--save-mask", action="store_true", help="保存检测蒙版")
    parser.add_argument("--save-proof", action="store_true", help="保存原图叠加蒙版和描边的检查图")
    parser.add_argument("--quality-report", action="store_true", help="保存 quality_report.csv 蒙版质量报告")
    args = parser.parse_args()

    paths = collect_images(args.input)
    if not paths:
        print(f"没有找到可处理的图片: {args.input}")
        return 2

    settings = BrightenSettings(
        strength=args.strength,
        shadow_lift=args.shadow_lift,
        contrast=args.contrast,
        feather=args.feather,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    failed = 0
    rows: list[dict[str, str]] = []

    for path in paths:
        try:
            result = process_image(
                path=path,
                output_dir=args.output,
                model_path=args.model,
                confidence=args.confidence,
                class_id=parse_class_id(args.class_id),
                iou=args.iou,
                mask_threshold=args.mask_threshold,
                refine_crop=not args.no_refine_crop,
                silhouette_grow=args.silhouette_grow,
                settings=settings,
                save_mask=args.save_mask,
                save_proof=args.save_proof,
            )
            rows.append(
                {
                    "file": path.name,
                    "status": "ok",
                    "output": result.output_path.name,
                    "image_coverage_percent": f"{result.mask_image_coverage * 100:.2f}",
                    "box_image_coverage_percent": f"{result.mask_box_image_coverage * 100:.2f}",
                    "image_to_box_coverage_ratio": f"{result.mask_image_to_box_ratio:.3f}",
                    "coverage_percent": f"{result.mask_coverage * 100:.2f}",
                    "target_percent": f"{result.mask_target * 100:.2f}",
                    "width_span_percent": f"{result.mask_width_span * 100:.2f}",
                    "height_span_percent": f"{result.mask_height_span * 100:.2f}",
                    "left_tip_percent": f"{result.mask_left_tip * 100:.2f}",
                    "right_tip_percent": f"{result.mask_right_tip * 100:.2f}",
                    "top_tip_percent": f"{result.mask_top_tip * 100:.2f}",
                    "bottom_tip_percent": f"{result.mask_bottom_tip * 100:.2f}",
                    "horizontal_slice_percent": f"{result.mask_horizontal_slice * 100:.2f}",
                    "vertical_slice_percent": f"{result.mask_vertical_slice * 100:.2f}",
                    "horizontal_weak_run_percent": f"{result.mask_horizontal_weak_run * 100:.2f}",
                    "vertical_weak_run_percent": f"{result.mask_vertical_weak_run * 100:.2f}",
                    "main_component_percent": f"{result.mask_main_component_ratio * 100:.2f}",
                    "error": "",
                }
            )
            print(f"OK  {path.name} -> {result.output_path.name}")
        except Exception as exc:
            failed += 1
            rows.append(
                {
                    "file": path.name,
                    "status": "error",
                    "output": "",
                    "image_coverage_percent": "",
                    "box_image_coverage_percent": "",
                    "image_to_box_coverage_ratio": "",
                    "coverage_percent": "",
                    "target_percent": "",
                    "width_span_percent": "",
                    "height_span_percent": "",
                    "left_tip_percent": "",
                    "right_tip_percent": "",
                    "top_tip_percent": "",
                    "bottom_tip_percent": "",
                    "horizontal_slice_percent": "",
                    "vertical_slice_percent": "",
                    "horizontal_weak_run_percent": "",
                    "vertical_weak_run_percent": "",
                    "main_component_percent": "",
                    "error": str(exc),
                }
            )
            print(f"ERR {path}: {exc}")

    if args.quality_report:
        write_quality_report(args.output / "quality_report.csv", rows)

    if failed:
        print(f"完成，但有 {failed} 张处理失败。")
        return 1
    print(f"完成，共处理 {len(paths)} 张。")
    return 0


def collect_images(input_path: Path) -> list[Path]:
    if input_path.is_file() and input_path.suffix.lower() in SUPPORTED_EXTENSIONS:
        return [input_path]
    if input_path.is_dir():
        return sorted(
            path
            for path in input_path.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    return []


def write_quality_report(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "file",
                "status",
                "output",
                "image_coverage_percent",
                "box_image_coverage_percent",
                "image_to_box_coverage_ratio",
                "coverage_percent",
                "target_percent",
                "width_span_percent",
                "height_span_percent",
                "left_tip_percent",
                "right_tip_percent",
                "top_tip_percent",
                "bottom_tip_percent",
                "horizontal_slice_percent",
                "vertical_slice_percent",
                "horizontal_weak_run_percent",
                "vertical_weak_run_percent",
                "main_component_percent",
                "error",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def parse_class_id(value: str) -> int | None:
    if value.lower() == "auto":
        return None
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("--class-id 必须是非负整数或 auto")
    return parsed


def build_best_aircraft_mask(
    image,
    detections,
    boxes,
    settings: BrightenSettings,
    base_silhouette_grow: float,
):
    grow_candidates = [
        0.0,
        max(0.0, base_silhouette_grow),
        max(0.35, base_silhouette_grow),
        max(0.48, base_silhouette_grow),
    ]
    best_mask = None
    best_quality = None
    best_score = -1.0
    best_valid_candidate = None
    best_valid_score = -1.0
    last_error: Exception | None = None

    for grow in dict.fromkeys(grow_candidates):
        mask = combine_detection_masks(image.size, detections, feather=0)
        if mask is None:
            raise RuntimeError(
                "当前模型没有分割输出，只能得到矩形检测框；请使用 yolov8s-seg.onnx 或更强的飞机分割模型。"
            )
        elif grow > 0:
            mask = grow_dark_silhouette_mask(image, mask, boxes, grow)
            mask = grow_connected_subject_mask(image, mask, boxes, grow)
        mask = cleanup_aircraft_mask_components(mask, detections)
        mask = keep_primary_aircraft_component(mask, detections)
        mask = close_and_fill_aircraft_mask(mask, detections, passes=1)
        if settings.feather > 0:
            mask = feather_inside_mask(mask, min(settings.feather, 8))

        quality = measure_mask_quality(mask, detections)
        score = mask_completeness_score(quality) + connected_subject_area_score(mask, image.size)
        if score > best_score:
            best_mask = mask
            best_quality = quality
            best_score = score

        try:
            valid_quality = validate_mask_quality(mask, detections)
            if score > best_valid_score:
                best_valid_candidate = (mask, valid_quality)
                best_valid_score = score
        except RuntimeError as exc:
            last_error = exc

    if best_valid_candidate is not None:
        return best_valid_candidate

    if best_mask is not None and best_quality is not None:
        try:
            return best_mask, validate_mask_quality(best_mask, detections)
        except RuntimeError as exc:
            last_error = exc

    raise last_error or RuntimeError("飞机蒙版质量不足，不能保证完整飞机形状。")


def mask_completeness_score(quality) -> float:
    horizontal_tip_target = max(0.04, quality.target * 0.45)
    vertical_tip_target = max(0.03, quality.target * 0.35)
    max_coverage = min(0.42, max(0.16, quality.target * 4.0))
    max_image_coverage = min(0.48, max(0.04, quality.box_image_coverage * 2.4))
    oversize_penalty = (quality.coverage - max_coverage) / max_coverage if quality.coverage > max_coverage else 0.0
    image_oversize_penalty = (
        (quality.image_coverage - max_image_coverage) / max_image_coverage
        if quality.image_coverage > max_image_coverage
        else 0.0
    )
    parts = [
        min(1.0, quality.coverage / max(0.001, quality.target)) * 1.3,
        min(1.0, quality.width_span / 0.58),
        min(1.0, quality.height_span / 0.38),
        min(1.0, quality.left_tip_coverage / horizontal_tip_target),
        min(1.0, quality.right_tip_coverage / horizontal_tip_target),
        min(1.0, quality.top_tip_coverage / vertical_tip_target),
        min(1.0, quality.bottom_tip_coverage / vertical_tip_target),
        min(1.0, quality.min_horizontal_slice_coverage / max(0.035, quality.target * 0.34)) * 1.4,
        min(1.0, quality.min_vertical_slice_coverage / max(0.025, quality.target * 0.24)),
        max(0.0, 1.0 - quality.horizontal_weak_run / 0.18) * 1.6,
        max(0.0, 1.0 - quality.vertical_weak_run / 0.24),
        min(1.0, quality.main_component_ratio / 0.72),
    ]
    return float(sum(parts) - oversize_penalty * 2.5 - image_oversize_penalty * 3.5)


def connected_subject_area_score(mask, image_size: tuple[int, int]) -> float:
    width, height = image_size
    total = max(1, width * height)
    selected = int(np.count_nonzero(np.asarray(mask.convert("L"), dtype=np.uint8) >= 32))
    return min(3.0, selected / total * 12.0)


def process_image(
    path: Path,
    output_dir: Path,
    model_path: Path,
    confidence: float,
    class_id: int | None,
    iou: float,
    mask_threshold: float,
    refine_crop: bool,
    silhouette_grow: float,
    settings: BrightenSettings,
    save_mask: bool = False,
    save_proof: bool = False,
) -> ProcessResult:
    image = load_rgb(path)
    threshold_candidates = [
        mask_threshold,
        min(0.65, max(mask_threshold + 0.08, 0.40)),
        min(0.65, max(mask_threshold + 0.16, 0.48)),
        max(0.18, mask_threshold - 0.06),
    ]
    best_candidate = None
    best_score = -1.0
    last_error: Exception | None = None
    best_error: Exception | None = None

    for candidate_threshold in dict.fromkeys(threshold_candidates):
        detections = detect_airplanes(
            image,
            model_path,
            confidence=confidence,
            iou=iou,
            mask_threshold=candidate_threshold,
            refine_crop=refine_crop,
            class_id=class_id,
        )

        if not detections:
            last_error = RuntimeError("没有检测到飞机；可以尝试降低 --confidence。")
            continue

        boxes = [detection.box for detection in detections]
        candidate_error: Exception | None = None
        try:
            mask, quality = build_best_aircraft_mask(
                image=image,
                detections=detections,
                boxes=boxes,
                settings=settings,
                base_silhouette_grow=silhouette_grow,
            )
        except RuntimeError as exc:
            candidate_error = exc
            last_error = exc
            mask = None
            candidate_mask = combine_detection_masks(image.size, detections, feather=0)
            quality = measure_mask_quality(candidate_mask, detections) if candidate_mask is not None else None

        if quality is not None:
            score = mask_completeness_score(quality)
            if score > best_score:
                best_candidate = (mask, quality, candidate_threshold)
                best_score = score
                best_error = candidate_error

        if mask is not None and quality is not None:
            break

    if best_candidate is None:
        raise last_error or RuntimeError("飞机蒙版质量不足，不能保证完整飞机形状。")

    mask, quality, used_mask_threshold = best_candidate
    if mask is None:
        raise best_error or last_error or RuntimeError("飞机蒙版质量不足，不能保证完整飞机形状。")
    print(
        f"MASK {path.name}: coverage={quality.coverage * 100:.1f}% "
        f"image={quality.image_coverage * 100:.1f}% "
        f"mask_threshold={used_mask_threshold:.2f} "
        f"target={quality.target * 100:.1f}% "
        f"span={quality.width_span * 100:.1f}%x{quality.height_span * 100:.1f}% "
        f"tips=L{quality.left_tip_coverage * 100:.1f}%/R{quality.right_tip_coverage * 100:.1f}%/"
        f"T{quality.top_tip_coverage * 100:.1f}%/B{quality.bottom_tip_coverage * 100:.1f}% "
        f"slices=H{quality.min_horizontal_slice_coverage * 100:.1f}%/V{quality.min_vertical_slice_coverage * 100:.1f}% "
        f"weak=H{quality.horizontal_weak_run * 100:.1f}%/V{quality.vertical_weak_run * 100:.1f}% "
        f"connected={quality.main_component_ratio * 100:.1f}%"
    )
    result = brighten_with_mask(image, mask, settings)

    output_path = output_dir / f"{path.stem}_bright.png"
    save_image(result, output_path)

    if save_mask:
        mask_path = output_dir / f"{path.stem}_mask.png"
        save_image(mask.convert("RGB"), mask_path)
    if save_proof:
        proof_path = output_dir / f"{path.stem}_proof.png"
        save_image(make_proof_image(image, mask), proof_path)

    return ProcessResult(
        output_path=output_path,
        mask_image_coverage=quality.image_coverage,
        mask_box_image_coverage=quality.box_image_coverage,
        mask_image_to_box_ratio=quality.image_coverage / max(0.0001, quality.box_image_coverage),
        mask_coverage=quality.coverage,
        mask_target=quality.target,
        mask_width_span=quality.width_span,
        mask_height_span=quality.height_span,
        mask_left_tip=quality.left_tip_coverage,
        mask_right_tip=quality.right_tip_coverage,
        mask_top_tip=quality.top_tip_coverage,
        mask_bottom_tip=quality.bottom_tip_coverage,
        mask_horizontal_slice=quality.min_horizontal_slice_coverage,
        mask_vertical_slice=quality.min_vertical_slice_coverage,
        mask_horizontal_weak_run=quality.horizontal_weak_run,
        mask_vertical_weak_run=quality.vertical_weak_run,
        mask_main_component_ratio=quality.main_component_ratio,
    )


if __name__ == "__main__":
    raise SystemExit(main())
