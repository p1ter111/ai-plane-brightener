from __future__ import annotations

from pathlib import Path
import sys

from PIL import Image, ImageDraw
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_plane_brightener.brighten import BrightenSettings, brighten_with_mask, feather_inside_mask, grow_connected_subject_mask
from ai_plane_brightener.detection import Detection, close_and_fill_aircraft_mask, validate_mask_quality
import ai_plane_brightener.detection as detection


def assert_feather_stays_inside() -> None:
    mask = Image.new("L", (50, 50), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle((20, 20, 29, 29), fill=255)
    feathered = feather_inside_mask(mask, 6)
    alpha = np.asarray(feathered)
    outside = alpha.copy()
    outside[20:30, 20:30] = 0
    assert int(outside.max()) == 0, "feather leaked outside hard mask"
    assert int(alpha.max()) > 0, "feather removed the selected region"


def assert_brightening_does_not_change_outside_mask() -> None:
    image = Image.new("RGB", (48, 36), (10, 12, 18))
    image_draw = ImageDraw.Draw(image)
    image_draw.rectangle((18, 12, 30, 24), fill=(42, 42, 48))

    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).rectangle((18, 12, 30, 24), fill=255)
    output = brighten_with_mask(
        image,
        mask,
        BrightenSettings(strength=1.0, shadow_lift=0.65, contrast=0.08, feather=0),
    )

    original = np.asarray(image)
    result = np.asarray(output)
    outside = np.asarray(mask) == 0
    inside = np.asarray(mask) > 0
    assert np.array_equal(result[outside], original[outside]), "brightening changed pixels outside the aircraft mask"
    assert int(np.max(result[inside] - original[inside])) > 0, "brightening did not lift pixels inside the aircraft mask"


def assert_feathered_brightening_does_not_change_outside_hard_mask() -> None:
    image = Image.new("RGB", (72, 48), (6, 9, 14))
    image_draw = ImageDraw.Draw(image)
    image_draw.rectangle((0, 0, 71, 47), fill=(7, 10, 17))
    image_draw.ellipse((6, 6, 10, 10), fill=(210, 178, 118))
    image_draw.rectangle((24, 20, 52, 28), fill=(46, 50, 58))

    hard_mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(hard_mask).rectangle((24, 20, 52, 28), fill=255)
    feathered = feather_inside_mask(hard_mask, 8)
    output = brighten_with_mask(
        image,
        feathered,
        BrightenSettings(strength=1.2, shadow_lift=0.75, contrast=0.08, feather=8),
    )

    original = np.asarray(image)
    result = np.asarray(output)
    outside_hard_mask = np.asarray(hard_mask) == 0
    inside_feathered_mask = np.asarray(feathered) > 0
    assert np.array_equal(result[outside_hard_mask], original[outside_hard_mask]), (
        "feathered brightening changed pixels outside the hard aircraft outline"
    )
    assert int(np.max(result[inside_feathered_mask] - original[inside_feathered_mask])) > 0, (
        "feathered brightening did not lift pixels inside the aircraft outline"
    )


def assert_empty_mask_is_rejected() -> None:
    mask = Image.new("L", (100, 80), 0)
    detections = [Detection(box=(10, 10, 90, 70), score=0.9, class_id=4)]
    try:
        validate_mask_quality(mask, detections)
    except RuntimeError as exc:
        assert "几乎为空" in str(exc)
        return
    raise AssertionError("empty mask was accepted")


def assert_center_strip_mask_is_rejected() -> None:
    mask = Image.new("L", (120, 80), 0)
    ImageDraw.Draw(mask).rectangle((52, 24, 68, 56), fill=255)
    detections = [Detection(box=(10, 10, 110, 70), score=0.9, class_id=4)]
    try:
        validate_mask_quality(mask, detections)
    except RuntimeError as exc:
        assert "横向跨度过小" in str(exc)
        return
    raise AssertionError("center-only fuselage mask was accepted")


def assert_fragmented_mask_is_rejected() -> None:
    mask = Image.new("L", (140, 100), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle((15, 44, 90, 56), fill=255)
    for x in range(94, 130, 5):
        for y in range(14, 86, 10):
            draw.rectangle((x, y, x + 2, y + 2), fill=255)
    detections = [Detection(box=(10, 10, 130, 90), score=0.9, class_id=4)]
    try:
        validate_mask_quality(mask, detections)
    except RuntimeError as exc:
        assert "主体连通率过低" in str(exc)
        return
    raise AssertionError("fragmented background mask was accepted")


def assert_tip_noise_does_not_fake_complete_outline() -> None:
    mask = Image.new("L", (160, 100), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle((52, 25, 108, 75), fill=255)
    draw.rectangle((20, 49, 22, 51), fill=255)
    draw.rectangle((138, 49, 140, 51), fill=255)
    detections = [Detection(box=(10, 10, 150, 90), score=0.9, class_id=4)]

    try:
        validate_mask_quality(mask, detections)
    except RuntimeError as exc:
        assert "端部支撑不足" in str(exc)
        return
    raise AssertionError("tiny tip noise was accepted as complete aircraft outline")


def assert_weak_tip_support_is_rejected() -> None:
    mask = Image.new("L", (180, 120), 0)
    draw = ImageDraw.Draw(mask)
    draw.line((30, 60, 150, 60), fill=255, width=1)
    draw.rectangle((72, 35, 112, 85), fill=255)
    detections = [Detection(box=(20, 20, 160, 100), score=0.9, class_id=4)]

    try:
        validate_mask_quality(mask, detections)
    except RuntimeError as exc:
        assert "端部支撑不足" in str(exc)
        return
    raise AssertionError("weakly supported aircraft tips were accepted as complete outline")


def assert_oversized_mask_is_rejected() -> None:
    mask = Image.new("L", (180, 120), 0)
    ImageDraw.Draw(mask).rectangle((28, 28, 152, 92), fill=255)
    detections = [Detection(box=(20, 20, 160, 100), score=0.9, class_id=4)]

    try:
        validate_mask_quality(mask, detections)
    except RuntimeError as exc:
        assert "覆盖过大" in str(exc)
        return
    raise AssertionError("oversized background-like mask was accepted as aircraft outline")


def assert_whole_image_oversized_mask_is_rejected() -> None:
    mask = Image.new("L", (400, 260), 0)
    draw = ImageDraw.Draw(mask)
    for y in range(0, 260, 4):
        draw.line((0, y, 399, y), fill=255, width=1)
    detections = [Detection(box=(150, 92, 250, 168), score=0.9, class_id=4)]

    try:
        validate_mask_quality(mask, detections)
    except RuntimeError as exc:
        assert "整图选区过大" in str(exc)
        return
    raise AssertionError("whole-image background selection was accepted as aircraft outline")


def assert_close_and_fill_stays_inside_detection_box() -> None:
    mask = Image.new("L", (120, 80), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle((42, 26, 78, 54), fill=255)
    draw.rectangle((54, 36, 62, 44), fill=0)
    detections = [Detection(box=(36, 20, 84, 60), score=0.9, class_id=4)]

    closed = close_and_fill_aircraft_mask(mask, detections, passes=1)
    alpha = np.asarray(closed.convert("L"))
    assert int(alpha[40, 58]) > 0, "enclosed aircraft mask hole was not filled"
    assert int(alpha[18, 58]) == 0, "close/fill leaked above the detection box"
    assert int(alpha[62, 58]) == 0, "close/fill leaked below the detection box"
    assert int(alpha[40, 34]) == 0, "close/fill leaked left of the detection box"
    assert int(alpha[40, 86]) == 0, "close/fill leaked right of the detection box"


def assert_bridge_line_does_not_fake_full_fuselage() -> None:
    mask = Image.new("L", (220, 120), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle((120, 45, 185, 75), fill=255)
    draw.rectangle((92, 32, 130, 95), fill=255)
    draw.line((35, 60, 120, 60), fill=255, width=3)
    detections = [Detection(box=(25, 20, 195, 100), score=0.9, class_id=4)]

    try:
        validate_mask_quality(mask, detections)
    except RuntimeError as exc:
        assert "端部支撑不足" in str(exc) or "空白段" in str(exc) or "分段覆盖不足" in str(exc)
        return
    raise AssertionError("thin bridge line was accepted as complete fuselage coverage")


def assert_isolated_components_are_removed() -> None:
    mask = Image.new("L", (140, 100), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle((18, 44, 100, 56), fill=255)
    draw.rectangle((42, 28, 72, 72), fill=255)
    draw.rectangle((118, 18, 120, 20), fill=255)
    draw.rectangle((122, 78, 124, 80), fill=255)
    detections = [Detection(box=(10, 10, 130, 90), score=0.9, class_id=4)]

    cleaned = detection.cleanup_aircraft_mask_components(mask, detections)
    alpha = np.asarray(cleaned)
    assert int(alpha[19, 119]) == 0, "isolated background dot survived cleanup"
    assert int(alpha[79, 123]) == 0, "isolated lower dot survived cleanup"
    assert int(alpha[50, 50]) > 0, "main aircraft body was removed"


def assert_cleanup_prevents_feathered_dot_leak() -> None:
    mask = Image.new("L", (140, 100), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle((18, 44, 100, 56), fill=255)
    draw.rectangle((42, 28, 72, 72), fill=255)
    draw.rectangle((118, 18, 120, 20), fill=255)
    detections = [Detection(box=(10, 10, 130, 90), score=0.9, class_id=4)]

    cleaned = detection.cleanup_aircraft_mask_components(mask, detections)
    feathered = feather_inside_mask(cleaned, 6)
    alpha = np.asarray(feathered)
    assert int(alpha[19, 119]) == 0, "cleaned isolated dot leaked back after feathering"


def assert_close_plausible_part_is_kept() -> None:
    mask = Image.new("L", (140, 100), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle((18, 44, 100, 56), fill=255)
    draw.rectangle((42, 28, 72, 72), fill=255)
    draw.rectangle((104, 45, 112, 55), fill=255)
    detections = [Detection(box=(10, 10, 130, 90), score=0.9, class_id=4)]

    cleaned = detection.cleanup_aircraft_mask_components(mask, detections)
    alpha = np.asarray(cleaned)
    assert int(alpha[50, 108]) > 0, "close plausible aircraft part was removed"


def assert_nearby_large_parts_are_bridged() -> None:
    mask = Image.new("L", (180, 100), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle((30, 42, 88, 56), fill=255)
    draw.rectangle((98, 43, 150, 57), fill=255)
    detections = [Detection(box=(20, 20, 160, 80), score=0.9, class_id=4)]

    cleaned = detection.cleanup_aircraft_mask_components(mask, detections)
    alpha = np.asarray(cleaned)
    assert int(alpha[50, 94]) > 0, "nearby aircraft parts were not bridged"


def assert_distant_large_background_part_is_not_bridged() -> None:
    mask = Image.new("L", (220, 120), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle((30, 52, 80, 66), fill=255)
    draw.rectangle((170, 52, 205, 66), fill=255)
    detections = [Detection(box=(20, 20, 210, 100), score=0.9, class_id=4)]

    cleaned = detection.cleanup_aircraft_mask_components(mask, detections)
    alpha = np.asarray(cleaned)
    assert int(alpha[60, 150]) == 0, "distant background part was incorrectly bridged"


def assert_aspect_ratio_changes_target() -> None:
    long_box = (0.0, 0.0, 300.0, 40.0)
    square_box = (0.0, 0.0, 100.0, 100.0)
    long_target = detection._target_coverage_for_box(long_box)
    square_target = detection._target_coverage_for_box(square_box)
    assert long_target < square_target, "long aircraft target should be lower than square target"


def assert_mask_union_never_shrinks() -> None:
    first = Image.new("L", (40, 30), 0)
    second = Image.new("L", (40, 30), 0)
    ImageDraw.Draw(first).rectangle((5, 10, 18, 18), fill=255)
    ImageDraw.Draw(second).rectangle((14, 8, 30, 20), fill=255)
    merged = detection._merge_masks(first, second)
    assert merged is not None
    first_count = int(np.count_nonzero(np.asarray(first)))
    second_count = int(np.count_nonzero(np.asarray(second)))
    merged_count = int(np.count_nonzero(np.asarray(merged)))
    assert merged_count >= first_count, "merged mask lost pixels from full-image mask"
    assert merged_count >= second_count, "merged mask lost pixels from crop-refined mask"


def assert_connected_subject_growth_recovers_full_aircraft_shape() -> None:
    image = Image.new("RGB", (240, 140), (8, 11, 18))
    mask = Image.new("L", image.size, 0)
    image_draw = ImageDraw.Draw(image)
    mask_draw = ImageDraw.Draw(mask)
    aircraft = (72, 82, 92)

    image_draw.rectangle((40, 66, 198, 78), fill=aircraft)
    image_draw.polygon([(18, 60), (54, 72), (18, 92), (84, 78), (84, 66)], fill=aircraft)
    image_draw.polygon([(124, 66), (150, 18), (182, 22), (154, 66)], fill=aircraft)
    image_draw.polygon([(132, 78), (158, 120), (188, 112), (154, 78)], fill=aircraft)
    image_draw.ellipse((190, 58, 224, 84), fill=aircraft)

    mask_draw.rectangle((120, 58, 224, 86), fill=255)
    mask_draw.polygon([(124, 66), (150, 36), (170, 38), (154, 66)], fill=255)
    detections = [Detection(box=(116, 36, 224, 88), score=0.9, class_id=4)]

    grown = grow_connected_subject_mask(image, mask, [detections[0].box], strength=0.48)
    alpha = np.asarray(grown.convert("L"))
    tail_region = alpha[60:94, 18:86] >= 32
    vertical_tip_region = alpha[18:38, 150:183] >= 32
    assert float(np.mean(tail_region)) > 0.35, "tail was not recovered by connected subject growth"
    assert float(np.mean(vertical_tip_region)) > 0.35, "vertical tail tip was not recovered by connected subject growth"
    assert int(alpha[10, 10]) == 0, "background was incorrectly added to aircraft mask"
    validate_mask_quality(grown, detections)


def assert_primary_component_cleanup_removes_far_background() -> None:
    mask = Image.new("L", (220, 130), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle((30, 58, 176, 72), fill=255)
    draw.polygon([(92, 58), (132, 20), (156, 24), (122, 58)], fill=255)
    draw.polygon([(98, 72), (140, 112), (166, 106), (124, 72)], fill=255)
    draw.rectangle((194, 16, 212, 34), fill=255)
    detections = [Detection(box=(70, 24, 182, 98), score=0.9, class_id=4)]

    cleaned = detection.keep_primary_aircraft_component(mask, detections)
    alpha = np.asarray(cleaned.convert("L"))
    assert int(alpha[24, 202]) == 0, "far background component survived primary cleanup"
    assert int(alpha[65, 90]) > 0, "main fuselage was removed by primary cleanup"
    assert int(alpha[28, 145]) > 0, "main vertical tail was removed by primary cleanup"


def main() -> int:
    assert_feather_stays_inside()
    assert_brightening_does_not_change_outside_mask()
    assert_feathered_brightening_does_not_change_outside_hard_mask()
    assert_empty_mask_is_rejected()
    assert_center_strip_mask_is_rejected()
    assert_fragmented_mask_is_rejected()
    assert_tip_noise_does_not_fake_complete_outline()
    assert_weak_tip_support_is_rejected()
    assert_oversized_mask_is_rejected()
    assert_whole_image_oversized_mask_is_rejected()
    assert_close_and_fill_stays_inside_detection_box()
    assert_bridge_line_does_not_fake_full_fuselage()
    assert_isolated_components_are_removed()
    assert_cleanup_prevents_feathered_dot_leak()
    assert_close_plausible_part_is_kept()
    assert_nearby_large_parts_are_bridged()
    assert_distant_large_background_part_is_not_bridged()
    assert_aspect_ratio_changes_target()
    assert_mask_union_never_shrinks()
    assert_connected_subject_growth_recovers_full_aircraft_shape()
    assert_primary_component_cleanup_removes_far_background()
    print("mask-logic-ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
