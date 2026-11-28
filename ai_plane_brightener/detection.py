from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


AIRPLANE_CLASS_ID = 4


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    score: float
    class_id: int
    mask: Image.Image | None = None


@dataclass(frozen=True)
class MaskQuality:
    image_coverage: float
    box_image_coverage: float
    coverage: float
    target: float
    width_span: float
    height_span: float
    left_tip_coverage: float
    right_tip_coverage: float
    top_tip_coverage: float
    bottom_tip_coverage: float
    min_horizontal_slice_coverage: float
    min_vertical_slice_coverage: float
    horizontal_weak_run: float
    vertical_weak_run: float
    main_component_ratio: float


def detect_airplanes(
    image: Image.Image,
    model_path: Path,
    confidence: float = 0.25,
    iou: float = 0.45,
    image_size: int | None = None,
    mask_threshold: float = 0.32,
    refine_crop: bool = True,
    class_id: int | None = AIRPLANE_CLASS_ID,
) -> list[Detection]:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "缺少 onnxruntime。请先运行 `pip install -r requirements.txt`；"
            "如果当前 Python 是 3.14 且安装失败，建议换 Python 3.11/3.12。"
        ) from exc

    if not model_path.exists():
        raise FileNotFoundError(f"模型文件不存在: {model_path}")

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    actual_image_size = image_size or _session_input_size(session) or 1024
    rgb = image.convert("RGB")
    detections = _run_detection(
        image=rgb,
        session=session,
        image_size=actual_image_size,
        confidence=confidence,
        iou=iou,
        mask_threshold=mask_threshold,
        class_id=class_id,
        offset=(0.0, 0.0),
        source_scale=1.0,
        output_size=rgb.size,
    )
    if refine_crop:
        detections = _refine_detections_with_crop(
            image=rgb,
            detections=detections,
            session=session,
            image_size=actual_image_size,
            confidence=confidence,
            iou=iou,
            mask_threshold=mask_threshold,
            class_id=class_id,
        )
    return detections


def _refine_detections_with_crop(
    image: Image.Image,
    detections: list[Detection],
    session,
    image_size: int,
    confidence: float,
    iou: float,
    mask_threshold: float,
    class_id: int | None,
) -> list[Detection]:
    if not any(detection.mask is not None for detection in detections):
        return detections

    refined: list[Detection] = []
    for detection in detections:
        crop = _crop_around_detection(image, detection.box, padding=0.28, image_size=image_size)
        if crop is None:
            refined.append(detection)
            continue
        crop_image, left, top, scale = crop
        crop_detections = _run_detection(
            image=crop_image,
            session=session,
            image_size=image_size,
            confidence=confidence,
            iou=iou,
            mask_threshold=mask_threshold,
            class_id=class_id,
            offset=(left, top),
            source_scale=scale,
            output_size=image.size,
        )
        candidates = [
            candidate
            for candidate in crop_detections
            if candidate.mask is not None
            and (
                _box_iou_tuple(candidate.box, detection.box) > 0.2
                or _box_containment(candidate.box, detection.box) > 0.55
            )
        ]
        if candidates:
            best = max(
                candidates,
                key=lambda candidate: candidate.score + _box_iou_tuple(candidate.box, detection.box),
            )
            merged_mask = _merge_masks(detection.mask, best.mask)
            refined.append(
                Detection(
                    box=detection.box,
                    score=max(detection.score, best.score),
                    class_id=detection.class_id,
                    mask=merged_mask,
                )
            )
        else:
            refined.append(detection)
    return refined


def _crop_around_detection(
    image: Image.Image,
    box: tuple[float, float, float, float],
    padding: float,
    image_size: int,
) -> tuple[Image.Image, float, float, float] | None:
    width, height = image.size
    box_width = max(1.0, box[2] - box[0])
    box_height = max(1.0, box[3] - box[1])
    left = max(0, int(np.floor(box[0] - box_width * padding)))
    top = max(0, int(np.floor(box[1] - box_height * padding)))
    right = min(width, int(np.ceil(box[2] + box_width * padding)))
    bottom = min(height, int(np.ceil(box[3] + box_height * padding)))
    crop_width = right - left
    crop_height = bottom - top
    if crop_width <= 2 or crop_height <= 2:
        return None

    scale = min(2.2, max(1.0, image_size / max(crop_width, crop_height)))
    if max(crop_width * scale, crop_height * scale) < image_size * 0.72:
        return None

    crop = image.crop((left, top, right, bottom))
    resized = crop.resize(
        (int(round(crop_width * scale)), int(round(crop_height * scale))),
        Image.Resampling.BILINEAR,
    )
    return resized, float(left), float(top), float(scale)


def _paste_local_mask(
    local_mask: Image.Image,
    output_size: tuple[int, int],
    offset: tuple[float, float],
    source_scale: float,
) -> Image.Image:
    local_width, local_height = local_mask.size
    target_width = max(1, int(round(local_width / source_scale)))
    target_height = max(1, int(round(local_height / source_scale)))
    resized = local_mask.resize((target_width, target_height), Image.Resampling.BILINEAR)
    canvas = Image.new("L", output_size, 0)
    canvas.paste(resized, (int(round(offset[0])), int(round(offset[1]))))
    return canvas


def _merge_masks(first: Image.Image | None, second: Image.Image | None) -> Image.Image | None:
    if first is None:
        return second
    if second is None:
        return first
    a = np.asarray(first.convert("L"), dtype=np.uint8)
    b = np.asarray(second.convert("L"), dtype=np.uint8)
    if a.shape != b.shape:
        second = second.resize(first.size, Image.Resampling.BILINEAR)
        b = np.asarray(second.convert("L"), dtype=np.uint8)
    return Image.fromarray(np.maximum(a, b), mode="L")


def _run_detection(
    image: Image.Image,
    session,
    image_size: int,
    confidence: float,
    iou: float,
    mask_threshold: float,
    class_id: int | None,
    offset: tuple[float, float],
    source_scale: float,
    output_size: tuple[int, int],
) -> list[Detection]:
    input_name = session.get_inputs()[0].name
    local_width, local_height = image.size
    output_width, output_height = output_size
    input_tensor, scale, pad_x, pad_y = _letterbox(image, image_size)
    outputs = session.run(None, {input_name: input_tensor})
    proto = _find_segmentation_proto(outputs[1:])
    predictions = _normalize_yolo_output(outputs[0])

    proto_channels = 0 if proto is None else proto.shape[0]
    class_count = predictions.shape[1] - 4 - proto_channels
    if class_id is not None and class_count <= class_id:
        raise RuntimeError(
            "模型输出不像 COCO YOLO 检测模型。请使用包含 airplane 类别的 YOLO ONNX。"
        )

    boxes_xywh = predictions[:, :4]
    class_scores = predictions[:, 4 : 4 + class_count]
    if class_id is None:
        class_ids = np.argmax(class_scores, axis=1)
        scores = np.max(class_scores, axis=1)
    else:
        class_ids = np.full(class_scores.shape[0], class_id, dtype=np.int64)
        scores = class_scores[:, class_id]
    keep = scores >= confidence

    if not np.any(keep):
        return []

    kept_predictions = predictions[keep]
    kept_class_ids = class_ids[keep]
    boxes = _xywh_to_xyxy(boxes_xywh[keep])
    scores = scores[keep]
    model_boxes = boxes.copy()
    mask_coeffs = None
    if proto is not None:
        mask_start = 4 + class_count
        mask_end = mask_start + proto_channels
        if predictions.shape[1] >= mask_end:
            mask_coeffs = kept_predictions[:, mask_start:mask_end]

    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, local_width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, local_height)
    global_boxes = boxes.copy()
    global_boxes[:, [0, 2]] = offset[0] + global_boxes[:, [0, 2]] / source_scale
    global_boxes[:, [1, 3]] = offset[1] + global_boxes[:, [1, 3]] / source_scale
    global_boxes[:, [0, 2]] = np.clip(global_boxes[:, [0, 2]], 0, output_width)
    global_boxes[:, [1, 3]] = np.clip(global_boxes[:, [1, 3]], 0, output_height)

    selected = _nms(global_boxes, scores, iou)
    detections: list[Detection] = []
    for index in selected:
        mask = None
        if proto is not None and mask_coeffs is not None:
            mask = _make_segmentation_mask(
                proto=proto,
                coeffs=mask_coeffs[index],
                model_box=model_boxes[index],
                original_size=(local_width, local_height),
                scale=scale,
                pad_x=pad_x,
                pad_y=pad_y,
                image_size=image_size,
                threshold=mask_threshold,
            )
            if source_scale != 1.0 or offset != (0.0, 0.0) or output_size != image.size:
                mask = _paste_local_mask(mask, output_size, offset, source_scale)
        detections.append(
            Detection(
                box=tuple(float(v) for v in global_boxes[index]),
                score=float(scores[index]),
                class_id=int(kept_class_ids[index]),
                mask=mask,
            )
        )
    return detections


def combine_detection_masks(
    size: tuple[int, int],
    detections: list[Detection],
    feather: int = 0,
) -> Image.Image | None:
    masks = [detection.mask for detection in detections if detection.mask is not None]
    if not masks:
        return None

    width, height = size
    combined = np.zeros((height, width), dtype=np.uint8)
    for mask in masks:
        combined = np.maximum(combined, np.asarray(mask.convert("L"), dtype=np.uint8))

    image = Image.fromarray(combined, mode="L")
    if feather > 0:
        from .brighten import feather_inside_mask

        image = feather_inside_mask(image, min(feather, 8))
    return image


def cleanup_aircraft_mask_components(
    mask: Image.Image,
    detections: list[Detection],
    min_alpha: int = 56,
) -> Image.Image:
    boxes = [detection.box for detection in detections]
    if not boxes:
        return mask

    alpha = np.asarray(mask.convert("L"), dtype=np.uint8).copy()
    height, width = alpha.shape

    for box in boxes:
        x1, y1, x2, y2 = box
        box_width = max(1.0, x2 - x1)
        box_height = max(1.0, y2 - y1)
        left = max(0, int(np.floor(x1)))
        top = max(0, int(np.floor(y1)))
        right = min(width, int(np.ceil(x2)))
        bottom = min(height, int(np.ceil(y2)))
        if right <= left or bottom <= top:
            continue

        components = _mask_components(alpha, left, top, right, bottom, min_alpha)
        if not components:
            continue

        components.sort(key=lambda component: component["area"], reverse=True)
        main = components[0]
        box_area = max(1, (right - left) * (bottom - top))
        keep_pixels: set[tuple[int, int]] = set()

        for index, component in enumerate(components):
            keep = False
            if index == 0:
                keep = True
            else:
                area_ratio = float(component["area"]) / float(box_area)
                near_main = _ranges_overlap(
                    int(component["min_x"]),
                    int(component["max_x"]),
                    int(main["min_x"]),
                    int(main["max_x"]),
                    0.12 * box_width,
                ) or _ranges_overlap(
                    int(component["min_y"]),
                    int(component["max_y"]),
                    int(main["min_y"]),
                    int(main["max_y"]),
                    0.12 * box_height,
                )
                keep = area_ratio >= 0.00035 and int(component["area"]) >= 12 and near_main
            if keep:
                keep_pixels.update(component["pixels"])

        for component in components:
            for x, y in component["pixels"]:
                if (x, y) not in keep_pixels:
                    alpha[y, x] = 0

        kept_components = [component for component in components if any(pixel in keep_pixels for pixel in component["pixels"])]
        _bridge_nearby_aircraft_components(alpha, kept_components, box_width, box_height)

    return Image.fromarray(alpha, mode="L")


def keep_primary_aircraft_component(
    mask: Image.Image,
    detections: list[Detection],
    min_alpha: int = 32,
) -> Image.Image:
    boxes = [detection.box for detection in detections]
    if not boxes:
        return mask

    alpha = np.asarray(mask.convert("L"), dtype=np.uint8).copy()
    height, width = alpha.shape
    components = _mask_components(alpha, 0, 0, width, height, min_alpha)
    if len(components) <= 1:
        return mask

    union = _union_box(boxes)
    union_width = max(1.0, union[2] - union[0])
    union_height = max(1.0, union[3] - union[1])
    scored = [
        (
            _component_box_overlap(component, union) * 4.0 + int(component["area"]) / max(1.0, union_width * union_height),
            component,
        )
        for component in components
    ]
    scored.sort(key=lambda item: item[0], reverse=True)
    main = scored[0][1]
    keep_pixels: set[tuple[int, int]] = set(main["pixels"])

    for _, component in scored[1:]:
        area = int(component["area"])
        if area < 16:
            continue
        near_main = _component_distance(component, main) <= max(6.0, min(union_width, union_height) * 0.08)
        substantial = area >= max(24, int(int(main["area"]) * 0.015))
        if near_main and substantial:
            keep_pixels.update(component["pixels"])

    for component in components:
        for x, y in component["pixels"]:
            if (x, y) not in keep_pixels:
                alpha[y, x] = 0

    return Image.fromarray(alpha, mode="L")


def close_and_fill_aircraft_mask(mask: Image.Image, detections: list[Detection], passes: int = 1) -> Image.Image:
    if passes <= 0 or not detections:
        return mask
    alpha = np.asarray(mask.convert("L"), dtype=np.uint8).copy()
    boxes = [detection.box for detection in detections]
    for _ in range(passes):
        alpha = _dilate_mask_in_boxes(alpha, boxes)
    for _ in range(passes):
        alpha = _erode_mask_in_boxes(alpha, boxes)
    alpha = _fill_mask_holes_in_boxes(alpha, boxes)
    return Image.fromarray(alpha, mode="L")


def validate_mask_quality(
    mask: Image.Image,
    detections: list[Detection],
) -> MaskQuality:
    quality = measure_mask_quality(mask, detections)
    if quality.coverage <= 0.002:
        raise RuntimeError("飞机蒙版几乎为空，不能保证只增亮飞机完整形状。请降低 --mask-threshold 或更换更强的分割模型。")
    if quality.coverage < quality.target * 0.42:
        raise RuntimeError(
            f"飞机蒙版覆盖过小（{quality.coverage * 100:.1f}%），可能漏掉机翼或尾翼。"
            "请降低 --mask-threshold、提高 --silhouette-grow，或更换更强的分割模型。"
        )
    max_coverage = min(0.42, max(0.16, quality.target * 4.0))
    if quality.coverage > max_coverage:
        raise RuntimeError(
            f"飞机蒙版覆盖过大（{quality.coverage * 100:.1f}%，上限 {max_coverage * 100:.1f}%），"
            "可能把夜空、云层或背景也选进了飞机形状；请提高 --mask-threshold、降低 --silhouette-grow，或更换更精确的飞机分割模型。"
        )
    max_image_coverage = min(0.48, max(0.04, quality.box_image_coverage * 2.4))
    if quality.image_coverage > max_image_coverage:
        raise RuntimeError(
            f"飞机蒙版整图选区过大（{quality.image_coverage * 100:.1f}%，上限 {max_image_coverage * 100:.1f}%），"
            "可能把夜空、云层、地面或其他背景连进了飞机选区；请提高 --mask-threshold、降低 --silhouette-grow，或更换更精确的飞机分割模型。"
        )
    if quality.width_span < 0.58:
        raise RuntimeError(
            f"飞机蒙版横向跨度过小（{quality.width_span * 100:.1f}%），"
            "可能只选中机身而漏掉机翼；请降低 --mask-threshold、提高 --silhouette-grow，或更换更强的分割模型。"
        )
    if quality.height_span < 0.38:
        raise RuntimeError(
            f"飞机蒙版纵向跨度过小（{quality.height_span * 100:.1f}%），"
            "可能漏掉尾翼、起落架或机身上下轮廓；请降低阈值或更换更强的分割模型。"
        )
    horizontal_tip_target = max(0.04, quality.target * 0.45)
    vertical_tip_target = max(0.03, quality.target * 0.35)
    if min(quality.left_tip_coverage, quality.right_tip_coverage) < horizontal_tip_target:
        raise RuntimeError(
            f"飞机蒙版左右端部支撑不足（{quality.left_tip_coverage * 100:.1f}% / "
            f"{quality.right_tip_coverage * 100:.1f}%，要求至少 {horizontal_tip_target * 100:.1f}%），"
            "可能机翼尖端没有完整选中，或只是被零散噪点撑大了跨度；请降低阈值、提高暗部轮廓补全，或更换更强的飞机分割模型。"
        )
    if min(quality.top_tip_coverage, quality.bottom_tip_coverage) < vertical_tip_target:
        raise RuntimeError(
            f"飞机蒙版上下端部支撑不足（{quality.top_tip_coverage * 100:.1f}% / "
            f"{quality.bottom_tip_coverage * 100:.1f}%，要求至少 {vertical_tip_target * 100:.1f}%），"
            "可能尾翼、起落架或机身上下轮廓漏选；请降低阈值、提高暗部轮廓补全，或更换更强的飞机分割模型。"
        )
    horizontal_slice_target = max(0.035, quality.target * 0.34)
    vertical_slice_target = max(0.025, quality.target * 0.24)
    if quality.min_horizontal_slice_coverage < horizontal_slice_target:
        raise RuntimeError(
            f"飞机蒙版横向分段覆盖不足（最低 {quality.min_horizontal_slice_coverage * 100:.1f}%，"
            f"要求至少 {horizontal_slice_target * 100:.1f}%），可能只选中前半段或后半段，漏掉机身/尾翼。"
        )
    if quality.min_vertical_slice_coverage < vertical_slice_target:
        raise RuntimeError(
            f"飞机蒙版纵向分段覆盖不足（最低 {quality.min_vertical_slice_coverage * 100:.1f}%，"
            f"要求至少 {vertical_slice_target * 100:.1f}%），可能只靠细桥线撑开上下跨度，漏掉机翼或上下轮廓。"
        )
    if quality.horizontal_weak_run > 0.18:
        raise RuntimeError(
            f"飞机蒙版横向存在过长空白段（{quality.horizontal_weak_run * 100:.1f}%），"
            "可能只靠细线桥接跨度，漏掉机身、尾翼或机翼根部。"
        )
    if quality.vertical_weak_run > 0.24:
        raise RuntimeError(
            f"飞机蒙版纵向存在过长空白段（{quality.vertical_weak_run * 100:.1f}%），"
            "可能只靠细线桥接上下跨度，漏掉机翼或上下轮廓。"
        )
    if quality.main_component_ratio < 0.72:
        raise RuntimeError(
            f"飞机蒙版主体连通率过低（{quality.main_component_ratio * 100:.1f}%），"
            "可能混入背景碎片或飞机轮廓被切断；请提高分割阈值、降低暗部轮廓补全，或更换更强的分割模型。"
        )
    return quality


def measure_mask_quality(
    mask: Image.Image,
    detections: list[Detection],
) -> MaskQuality:
    boxes = [detection.box for detection in detections]
    if not boxes:
        raise RuntimeError("没有飞机检测框，不能验证蒙版质量。")

    array = np.where(np.asarray(mask.convert("L"), dtype=np.uint8) >= 32, 255, 0).astype(np.uint8)
    union_box = _quality_reference_box(array, boxes)
    coverage = _mask_coverage(array, union_box)
    width_span, height_span = _mask_span(array, union_box)
    left_tip, right_tip, top_tip, bottom_tip = _tip_coverages(array, union_box)
    horizontal_slice, vertical_slice = _slice_coverages(array, union_box)
    horizontal_weak_run, vertical_weak_run = _weak_run_ratios(array, union_box)
    main_component_ratio = _main_component_ratio(array, union_box)
    target = _target_coverage_for_boxes(boxes)
    box_image_coverage = _box_image_coverage(boxes, array.shape)
    return MaskQuality(
        image_coverage=float(np.count_nonzero(array)) / float(array.size) if array.size else 0.0,
        box_image_coverage=box_image_coverage,
        coverage=coverage,
        target=target,
        width_span=width_span,
        height_span=height_span,
        left_tip_coverage=left_tip,
        right_tip_coverage=right_tip,
        top_tip_coverage=top_tip,
        bottom_tip_coverage=bottom_tip,
        min_horizontal_slice_coverage=horizontal_slice,
        min_vertical_slice_coverage=vertical_slice,
        horizontal_weak_run=horizontal_weak_run,
        vertical_weak_run=vertical_weak_run,
        main_component_ratio=main_component_ratio,
    )


def _letterbox(image: Image.Image, image_size: int) -> tuple[np.ndarray, float, float, float]:
    width, height = image.size
    scale = min(image_size / width, image_size / height)
    resized_width = int(round(width * scale))
    resized_height = int(round(height * scale))

    resized = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (image_size, image_size), (114, 114, 114))
    pad_x = (image_size - resized_width) / 2
    pad_y = (image_size - resized_height) / 2
    canvas.paste(resized, (int(round(pad_x)), int(round(pad_y))))

    array = np.asarray(canvas, dtype=np.float32) / 255.0
    array = np.transpose(array, (2, 0, 1))[None, :, :, :]
    return array, scale, pad_x, pad_y


def _session_input_size(session) -> int | None:
    shape = session.get_inputs()[0].shape
    if len(shape) < 4:
        return None
    height = shape[-2]
    width = shape[-1]
    if isinstance(height, int) and isinstance(width, int) and height == width and height >= 320:
        return height
    return None


def _normalize_yolo_output(output: np.ndarray) -> np.ndarray:
    output = np.asarray(output)
    if output.ndim == 3:
        output = output[0]
    if output.shape[0] < output.shape[1] and output.shape[0] <= 200:
        output = output.T
    return output.astype(np.float32, copy=False)


def _find_segmentation_proto(outputs: list[np.ndarray]) -> np.ndarray | None:
    for output in outputs:
        array = np.asarray(output)
        if array.ndim != 4:
            continue
        if array.shape[0] == 1:
            array = array[0]
        if array.ndim != 3:
            continue
        if 0 < array.shape[0] <= 256:
            return array.astype(np.float32, copy=False)
        if 0 < array.shape[2] <= 256:
            return np.transpose(array, (2, 0, 1)).astype(np.float32, copy=False)
    return None


def _make_segmentation_mask(
    proto: np.ndarray,
    coeffs: np.ndarray,
    model_box: np.ndarray,
    original_size: tuple[int, int],
    scale: float,
    pad_x: float,
    pad_y: float,
    image_size: int,
    threshold: float,
) -> Image.Image:
    proto_height, proto_width = proto.shape[1:]
    logits = np.tensordot(coeffs.astype(np.float32), proto, axes=(0, 0))
    probabilities = 1.0 / (1.0 + np.exp(-logits))

    crop = np.zeros_like(probabilities, dtype=np.float32)
    x1, y1, x2, y2 = model_box
    px1 = max(0, int(np.floor(x1 / image_size * proto_width)))
    py1 = max(0, int(np.floor(y1 / image_size * proto_height)))
    px2 = min(proto_width, int(np.ceil(x2 / image_size * proto_width)))
    py2 = min(proto_height, int(np.ceil(y2 / image_size * proto_height)))
    if px2 > px1 and py2 > py1:
        crop[py1:py2, px1:px2] = probabilities[py1:py2, px1:px2]

    lowres = Image.fromarray(np.uint8(np.clip(crop * 255.0, 0, 255)), mode="L")
    model_mask = lowres.resize((image_size, image_size), Image.Resampling.BILINEAR)

    original_width, original_height = original_size
    source_left = int(round(pad_x))
    source_top = int(round(pad_y))
    source_right = int(round(pad_x + original_width * scale))
    source_bottom = int(round(pad_y + original_height * scale))
    unpadded = model_mask.crop((source_left, source_top, source_right, source_bottom))
    full_mask = unpadded.resize(original_size, Image.Resampling.BILINEAR)

    probabilities = np.asarray(full_mask, dtype=np.float32) / 255.0
    binary = _adaptive_hysteresis_mask(
        probabilities=probabilities,
        high_threshold=float(np.clip(threshold, 0.05, 0.95)),
        low_threshold=float(np.clip(threshold - 0.14, 0.08, 0.95)),
        box=(
            max(0.0, (float(model_box[0]) - pad_x) / scale),
            max(0.0, (float(model_box[1]) - pad_y) / scale),
            min(float(original_width), (float(model_box[2]) - pad_x) / scale),
            min(float(original_height), (float(model_box[3]) - pad_y) / scale),
        ),
    )
    return Image.fromarray(binary, mode="L")


def _adaptive_hysteresis_mask(
    probabilities: np.ndarray,
    high_threshold: float,
    low_threshold: float,
    box: tuple[float, float, float, float],
) -> np.ndarray:
    attempts = [
        (high_threshold, low_threshold),
        (max(0.12, high_threshold - 0.05), max(0.07, low_threshold - 0.04)),
        (max(0.10, high_threshold - 0.10), max(0.06, low_threshold - 0.08)),
    ]
    best_mask: np.ndarray | None = None
    best_coverage = -1.0

    for high, low in attempts:
        mask = _hysteresis_mask(probabilities, high_threshold=high, low_threshold=low)
        coverage = _mask_coverage(mask, box)
        if coverage > best_coverage:
            best_mask = mask
            best_coverage = coverage
        if coverage >= _target_coverage_for_box(box):
            return mask

    return best_mask if best_mask is not None else np.zeros(probabilities.shape, dtype=np.uint8)


def _mask_coverage(mask: np.ndarray, box: tuple[float, float, float, float]) -> float:
    height, width = mask.shape
    left = max(0, int(np.floor(box[0])))
    top = max(0, int(np.floor(box[1])))
    right = min(width, int(np.ceil(box[2])))
    bottom = min(height, int(np.ceil(box[3])))
    if right <= left or bottom <= top:
        return 0.0
    region = mask[top:bottom, left:right]
    return float(np.count_nonzero(region)) / float(region.size)


def _mask_span(mask: np.ndarray, box: tuple[float, float, float, float]) -> tuple[float, float]:
    height, width = mask.shape
    left = max(0, int(np.floor(box[0])))
    top = max(0, int(np.floor(box[1])))
    right = min(width, int(np.ceil(box[2])))
    bottom = min(height, int(np.ceil(box[3])))
    if right <= left or bottom <= top:
        return 0.0, 0.0

    region = mask[top:bottom, left:right] > 0
    ys, xs = np.nonzero(region)
    if len(xs) == 0 or len(ys) == 0:
        return 0.0, 0.0

    width_span = (float(xs.max() - xs.min() + 1)) / float(right - left)
    height_span = (float(ys.max() - ys.min() + 1)) / float(bottom - top)
    return width_span, height_span


def _tip_coverages(mask: np.ndarray, box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    height, width = mask.shape
    left = max(0, int(np.floor(box[0])))
    top = max(0, int(np.floor(box[1])))
    right = min(width, int(np.ceil(box[2])))
    bottom = min(height, int(np.ceil(box[3])))
    if right <= left or bottom <= top:
        return 0.0, 0.0, 0.0, 0.0

    region = mask[top:bottom, left:right] > 0
    ys, xs = np.nonzero(region)
    if len(xs) == 0 or len(ys) == 0:
        return 0.0, 0.0, 0.0, 0.0

    span_left = int(xs.min())
    span_right = int(xs.max()) + 1
    span_top = int(ys.min())
    span_bottom = int(ys.max()) + 1
    span_width = max(1, span_right - span_left)
    span_height = max(1, span_bottom - span_top)
    x_band = max(3, int(np.ceil(span_width * 0.12)))
    y_band = max(3, int(np.ceil(span_height * 0.12)))

    left_region = region[span_top:span_bottom, span_left : min(span_right, span_left + x_band)]
    right_region = region[span_top:span_bottom, max(span_left, span_right - x_band) : span_right]
    top_region = region[span_top : min(span_bottom, span_top + y_band), span_left:span_right]
    bottom_region = region[max(span_top, span_bottom - y_band) : span_bottom, span_left:span_right]
    return (
        _region_coverage(left_region),
        _region_coverage(right_region),
        _region_coverage(top_region),
        _region_coverage(bottom_region),
    )


def _slice_coverages(mask: np.ndarray, box: tuple[float, float, float, float]) -> tuple[float, float]:
    height, width = mask.shape
    left = max(0, int(np.floor(box[0])))
    top = max(0, int(np.floor(box[1])))
    right = min(width, int(np.ceil(box[2])))
    bottom = min(height, int(np.ceil(box[3])))
    if right <= left or bottom <= top:
        return 0.0, 0.0

    region = mask[top:bottom, left:right] > 0
    ys, xs = np.nonzero(region)
    if len(xs) == 0 or len(ys) == 0:
        return 0.0, 0.0

    span_left = int(xs.min())
    span_right = int(xs.max()) + 1
    span_top = int(ys.min())
    span_bottom = int(ys.max()) + 1
    active = region[span_top:span_bottom, span_left:span_right]
    if active.size == 0:
        return 0.0, 0.0

    horizontal = _min_slice_coverage(active, axis=1, slices=7, trim_ends=1)
    vertical = _min_slice_coverage(active, axis=0, slices=5, trim_ends=1)
    return horizontal, vertical


def _min_slice_coverage(region: np.ndarray, axis: int, slices: int, trim_ends: int) -> float:
    length = region.shape[1] if axis == 1 else region.shape[0]
    if length <= 0:
        return 0.0

    coverages: list[float] = []
    for index in range(slices):
        start = int(round(length * index / slices))
        end = int(round(length * (index + 1) / slices))
        if end <= start:
            continue
        if axis == 1:
            segment = region[:, start:end]
        else:
            segment = region[start:end, :]
        if segment.size > 0:
            coverages.append(_region_coverage(segment))

    if len(coverages) > trim_ends * 2:
        coverages = coverages[trim_ends:-trim_ends]
    return min(coverages) if coverages else 0.0


def _weak_run_ratios(mask: np.ndarray, box: tuple[float, float, float, float]) -> tuple[float, float]:
    height, width = mask.shape
    left = max(0, int(np.floor(box[0])))
    top = max(0, int(np.floor(box[1])))
    right = min(width, int(np.ceil(box[2])))
    bottom = min(height, int(np.ceil(box[3])))
    if right <= left or bottom <= top:
        return 1.0, 1.0

    region = mask[top:bottom, left:right] > 0
    ys, xs = np.nonzero(region)
    if len(xs) == 0 or len(ys) == 0:
        return 1.0, 1.0

    active = region[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    if active.size == 0:
        return 1.0, 1.0

    col_coverage = np.mean(active, axis=0)
    row_coverage = np.mean(active, axis=1)
    return (
        _max_weak_run_ratio(col_coverage, weak_threshold=0.03),
        _max_weak_run_ratio(row_coverage, weak_threshold=0.025),
    )


def _max_weak_run_ratio(values: np.ndarray, weak_threshold: float) -> float:
    if values.size == 0:
        return 1.0
    max_run = 0
    current = 0
    for value in values:
        if float(value) < weak_threshold:
            current += 1
            max_run = max(max_run, current)
        else:
            current = 0
    return float(max_run) / float(values.size)


def _region_coverage(region: np.ndarray) -> float:
    return float(np.count_nonzero(region)) / float(region.size) if region.size else 0.0


def _main_component_ratio(mask: np.ndarray, box: tuple[float, float, float, float]) -> float:
    height, width = mask.shape
    left = max(0, int(np.floor(box[0])))
    top = max(0, int(np.floor(box[1])))
    right = min(width, int(np.ceil(box[2])))
    bottom = min(height, int(np.ceil(box[3])))
    if right <= left or bottom <= top:
        return 0.0

    region = mask[top:bottom, left:right] > 0
    total = int(np.count_nonzero(region))
    if total == 0:
        return 0.0

    visited = np.zeros(region.shape, dtype=bool)
    region_height, region_width = region.shape
    largest = 0
    for start_y in range(region_height):
        for start_x in range(region_width):
            if visited[start_y, start_x] or not region[start_y, start_x]:
                continue
            count = 0
            stack = [(start_x, start_y)]
            visited[start_y, start_x] = True
            while stack:
                x, y = stack.pop()
                count += 1
                for next_y in range(max(0, y - 1), min(region_height, y + 2)):
                    for next_x in range(max(0, x - 1), min(region_width, x + 2)):
                        if visited[next_y, next_x] or not region[next_y, next_x]:
                            continue
                        visited[next_y, next_x] = True
                        stack.append((next_x, next_y))
            largest = max(largest, count)

    return float(largest) / float(total)


def _mask_components(
    mask: np.ndarray,
    left: int,
    top: int,
    right: int,
    bottom: int,
    min_alpha: int,
) -> list[dict[str, object]]:
    region = mask[top:bottom, left:right] >= min_alpha
    visited = np.zeros(region.shape, dtype=bool)
    region_height, region_width = region.shape
    components: list[dict[str, object]] = []

    for start_y in range(region_height):
        for start_x in range(region_width):
            if visited[start_y, start_x] or not region[start_y, start_x]:
                continue

            pixels: list[tuple[int, int]] = []
            min_x = max_x = left + start_x
            min_y = max_y = top + start_y
            stack = [(start_x, start_y)]
            visited[start_y, start_x] = True

            while stack:
                x, y = stack.pop()
                absolute_x = left + x
                absolute_y = top + y
                pixels.append((absolute_x, absolute_y))
                min_x = min(min_x, absolute_x)
                max_x = max(max_x, absolute_x)
                min_y = min(min_y, absolute_y)
                max_y = max(max_y, absolute_y)

                for next_y in range(max(0, y - 1), min(region_height, y + 2)):
                    for next_x in range(max(0, x - 1), min(region_width, x + 2)):
                        if visited[next_y, next_x] or not region[next_y, next_x]:
                            continue
                        visited[next_y, next_x] = True
                        stack.append((next_x, next_y))

            components.append(
                {
                    "pixels": pixels,
                    "area": len(pixels),
                    "min_x": min_x,
                    "min_y": min_y,
                    "max_x": max_x,
                    "max_y": max_y,
                    "center_x": sum(pixel[0] for pixel in pixels) / max(1, len(pixels)),
                    "center_y": sum(pixel[1] for pixel in pixels) / max(1, len(pixels)),
                }
            )

    return components


def _dilate_mask_in_boxes(mask: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> np.ndarray:
    alpha = mask.copy()
    height, width = alpha.shape
    source = alpha.copy()
    for box in boxes:
        left, top, right, bottom = _clamped_box_bounds(box, width, height, inset=1)
        for y in range(top, bottom):
            for x in range(left, right):
                if source[y, x] >= 32:
                    continue
                if (
                    source[y, x - 1] >= 32
                    or source[y, x + 1] >= 32
                    or source[y - 1, x] >= 32
                    or source[y + 1, x] >= 32
                ):
                    alpha[y, x] = 255
    return alpha


def _erode_mask_in_boxes(mask: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> np.ndarray:
    alpha = mask.copy()
    height, width = alpha.shape
    source = alpha.copy()
    for box in boxes:
        left, top, right, bottom = _clamped_box_bounds(box, width, height, inset=1)
        for y in range(top, bottom):
            for x in range(left, right):
                if source[y, x] < 32:
                    continue
                if not (
                    source[y, x - 1] >= 32
                    and source[y, x + 1] >= 32
                    and source[y - 1, x] >= 32
                    and source[y + 1, x] >= 32
                ):
                    alpha[y, x] = 0
    return alpha


def _fill_mask_holes_in_boxes(mask: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> np.ndarray:
    alpha = mask.copy()
    height, width = alpha.shape
    for box in boxes:
        left, top, right, bottom = _clamped_box_bounds(box, width, height, inset=0)
        if right <= left or bottom <= top:
            continue
        visited = np.zeros(alpha.shape, dtype=bool)
        stack: list[tuple[int, int]] = []
        for x in range(left, right):
            stack.append((x, top))
            stack.append((x, bottom - 1))
        for y in range(top, bottom):
            stack.append((left, y))
            stack.append((right - 1, y))

        while stack:
            x, y = stack.pop()
            if x < left or x >= right or y < top or y >= bottom:
                continue
            if visited[y, x] or alpha[y, x] >= 32:
                continue
            visited[y, x] = True
            stack.append((x + 1, y))
            stack.append((x - 1, y))
            stack.append((x, y + 1))
            stack.append((x, y - 1))

        region = alpha[top:bottom, left:right]
        enclosed = ~visited[top:bottom, left:right] & (region < 32)
        region[enclosed] = 255
    return alpha


def _clamped_box_bounds(
    box: tuple[float, float, float, float],
    width: int,
    height: int,
    inset: int = 0,
) -> tuple[int, int, int, int]:
    left = max(inset, int(np.floor(box[0])))
    top = max(inset, int(np.floor(box[1])))
    right = min(width - inset, int(np.ceil(box[2])))
    bottom = min(height - inset, int(np.ceil(box[3])))
    return left, top, right, bottom


def _ranges_overlap(a_min: int, a_max: int, b_min: int, b_max: int, tolerance: float) -> bool:
    return float(a_max) + tolerance >= float(b_min) and float(b_max) + tolerance >= float(a_min)


def _component_box_overlap(component: dict[str, object], box: tuple[float, float, float, float]) -> float:
    left = max(float(component["min_x"]), box[0])
    top = max(float(component["min_y"]), box[1])
    right = min(float(component["max_x"]) + 1.0, box[2])
    bottom = min(float(component["max_y"]) + 1.0, box[3])
    if right <= left or bottom <= top:
        return 0.0
    overlap = (right - left) * (bottom - top)
    return float(overlap) / float(max(1, int(component["area"])))


def _component_distance(first: dict[str, object], second: dict[str, object]) -> float:
    dx = max(
        0.0,
        float(first["min_x"]) - float(second["max_x"]) - 1.0,
        float(second["min_x"]) - float(first["max_x"]) - 1.0,
    )
    dy = max(
        0.0,
        float(first["min_y"]) - float(second["max_y"]) - 1.0,
        float(second["min_y"]) - float(first["max_y"]) - 1.0,
    )
    return float(np.hypot(dx, dy))


def _bridge_nearby_aircraft_components(
    alpha: np.ndarray,
    components: list[dict[str, object]],
    box_width: float,
    box_height: float,
) -> None:
    if len(components) < 2:
        return

    components = sorted(components, key=lambda component: int(component["area"]), reverse=True)
    main = components[0]
    min_area = max(24, int(box_width * box_height * 0.0025))
    max_gap = max(4, int(max(box_width, box_height) * 0.075))

    for component in components[1:]:
        if int(component["area"]) < min_area:
            continue

        horizontal_overlap = _ranges_overlap(
            int(component["min_y"]),
            int(component["max_y"]),
            int(main["min_y"]),
            int(main["max_y"]),
            0.08 * box_height,
        )
        vertical_overlap = _ranges_overlap(
            int(component["min_x"]),
            int(component["max_x"]),
            int(main["min_x"]),
            int(main["max_x"]),
            0.08 * box_width,
        )
        horizontal_gap = _range_gap(
            int(component["min_x"]),
            int(component["max_x"]),
            int(main["min_x"]),
            int(main["max_x"]),
        )
        vertical_gap = _range_gap(
            int(component["min_y"]),
            int(component["max_y"]),
            int(main["min_y"]),
            int(main["max_y"]),
        )

        if horizontal_overlap and horizontal_gap <= max_gap:
            _draw_bridge(
                alpha,
                int(round(float(main["center_x"]))),
                int(round(float(main["center_y"]))),
                int(round(float(component["center_x"]))),
                int(round(float(component["center_y"]))),
                radius=3,
            )
        elif vertical_overlap and vertical_gap <= max_gap:
            _draw_bridge(
                alpha,
                int(round(float(main["center_x"]))),
                int(round(float(main["center_y"]))),
                int(round(float(component["center_x"]))),
                int(round(float(component["center_y"]))),
                radius=3,
            )


def _draw_bridge(alpha: np.ndarray, x1: int, y1: int, x2: int, y2: int, radius: int = 2) -> None:
    height, width = alpha.shape
    steps = max(abs(x2 - x1), abs(y2 - y1), 1)
    for step in range(steps + 1):
        x = int(round(x1 + (x2 - x1) * step / steps))
        y = int(round(y1 + (y2 - y1) * step / steps))
        for yy in range(max(0, y - radius), min(height, y + radius + 1)):
            for xx in range(max(0, x - radius), min(width, x + radius + 1)):
                alpha[yy, xx] = max(alpha[yy, xx], 255)


def _range_gap(a_min: int, a_max: int, b_min: int, b_max: int) -> int:
    if a_max < b_min:
        return b_min - a_max - 1
    if b_max < a_min:
        return a_min - b_max - 1
    return 0


def _target_coverage_for_box(box: tuple[float, float, float, float]) -> float:
    width = max(1.0, box[2] - box[0])
    height = max(1.0, box[3] - box[1])
    aspect = max(width / height, height / width)
    return float(np.clip(0.18 - aspect * 0.018, 0.055, 0.12))


def _target_coverage_for_boxes(boxes: list[tuple[float, float, float, float]]) -> float:
    weighted = 0.0
    total_area = 0.0
    for box in boxes:
        width = max(1.0, box[2] - box[0])
        height = max(1.0, box[3] - box[1])
        area = width * height
        weighted += _target_coverage_for_box(box) * area
        total_area += area
    return weighted / total_area if total_area > 0 else 0.08


def _box_image_coverage(boxes: list[tuple[float, float, float, float]], shape: tuple[int, int]) -> float:
    height, width = shape
    if height <= 0 or width <= 0:
        return 0.0
    area = 0.0
    for box in boxes:
        left = max(0.0, min(float(width), float(box[0])))
        top = max(0.0, min(float(height), float(box[1])))
        right = max(0.0, min(float(width), float(box[2])))
        bottom = max(0.0, min(float(height), float(box[3])))
        if right > left and bottom > top:
            area += (right - left) * (bottom - top)
    return float(min(1.0, area / float(width * height)))


def _union_box(boxes: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def _quality_reference_box(mask: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    union = _union_box(boxes)
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return union
    height, width = mask.shape
    left = max(0.0, min(float(union[0]), float(xs.min())))
    top = max(0.0, min(float(union[1]), float(ys.min())))
    right = min(float(width), max(float(union[2]), float(xs.max() + 1)))
    bottom = min(float(height), max(float(union[3]), float(ys.max() + 1)))
    return left, top, right, bottom


def _hysteresis_mask(
    probabilities: np.ndarray,
    high_threshold: float,
    low_threshold: float,
) -> np.ndarray:
    height, width = probabilities.shape
    selected = np.zeros((height, width), dtype=np.uint8)
    visited = np.zeros((height, width), dtype=np.uint8)
    stack: list[tuple[int, int]] = []

    ys, xs = np.nonzero(probabilities >= high_threshold)
    for y, x in zip(ys.tolist(), xs.tolist()):
        selected[y, x] = 255
        visited[y, x] = 1
        stack.append((x, y))

    while stack:
        x, y = stack.pop()
        for ny in range(max(0, y - 1), min(height, y + 2)):
            for nx in range(max(0, x - 1), min(width, x + 2)):
                if visited[ny, nx] or probabilities[ny, nx] < low_threshold:
                    continue
                visited[ny, nx] = 1
                selected[ny, nx] = 255
                stack.append((nx, ny))

    return selected


def _xywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    converted = np.empty_like(boxes, dtype=np.float32)
    converted[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    converted[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    converted[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    converted[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return converted


def _box_iou_tuple(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    intersection = _intersection_area_tuple(a, b)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def _box_containment(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    intersection = _intersection_area_tuple(a, b)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return intersection / max(1.0, min(area_a, area_b))


def _intersection_area_tuple(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []

    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break

        xx1 = np.maximum(x1[current], x1[order[1:]])
        yy1 = np.maximum(y1[current], y1[order[1:]])
        xx2 = np.minimum(x2[current], x2[order[1:]])
        yy2 = np.minimum(y2[current], y2[order[1:]])

        width = np.maximum(0.0, xx2 - xx1)
        height = np.maximum(0.0, yy2 - yy1)
        intersection = width * height
        union = areas[current] + areas[order[1:]] - intersection
        overlap = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)

        order = order[1:][overlap <= iou_threshold]

    return keep
