from __future__ import annotations

import argparse
import html
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai_plane_brightener.brighten import BrightenSettings
from ai_plane_brightener.cli import (
    DEFAULT_MODEL_PATH,
    collect_images,
    parse_class_id,
    process_image,
    write_quality_report,
)
from ai_plane_brightener.detection import AIRPLANE_CLASS_ID


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Batch process real aircraft photos and build a proof-image review page.",
    )
    parser.add_argument("input", type=Path, help="Input image file or folder")
    parser.add_argument("-o", "--output", type=Path, default=Path("output/real_photo_review"))
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--class-id", default=str(AIRPLANE_CLASS_ID))
    parser.add_argument("--mask-threshold", type=float, default=0.32)
    parser.add_argument("--silhouette-grow", type=float, default=0.35)
    parser.add_argument("--strength", type=float, default=0.55)
    parser.add_argument("--shadow-lift", type=float, default=0.35)
    parser.add_argument("--max-items", type=int, default=0, help="Optional limit for quick review runs")
    args = parser.parse_args()

    paths = collect_images(args.input)
    if args.max_items > 0:
        paths = paths[: args.max_items]
    if not paths:
        print(f"No supported images found: {args.input}")
        return 2

    args.output.mkdir(parents=True, exist_ok=True)
    settings = BrightenSettings(
        strength=args.strength,
        shadow_lift=args.shadow_lift,
        contrast=0.08,
        feather=10,
    )
    rows: list[dict[str, str]] = []
    review_items: list[dict[str, str]] = []
    failures = 0

    for path in paths:
        try:
            result = process_image(
                path=path,
                output_dir=args.output,
                model_path=args.model,
                confidence=args.confidence,
                class_id=parse_class_id(args.class_id),
                iou=0.45,
                mask_threshold=args.mask_threshold,
                refine_crop=True,
                silhouette_grow=args.silhouette_grow,
                settings=settings,
                save_mask=True,
                save_proof=True,
            )
            row = _result_row(path, result)
            rows.append(row)
            review_items.append(_review_item(path, row))
            print(f"OK  {path.name} -> {result.output_path.name}")
        except Exception as exc:
            failures += 1
            row = _error_row(path, exc)
            rows.append(row)
            review_items.append(_review_item(path, row))
            print(f"ERR {path.name}: {exc}")

    report_path = args.output / "quality_report.csv"
    review_path = args.output / "review.html"
    write_quality_report(report_path, rows)
    review_path.write_text(_review_html(review_items), encoding="utf-8")
    print(f"report={report_path}")
    print(f"review={review_path}")
    return 1 if failures else 0


def _result_row(path: Path, result) -> dict[str, str]:
    return {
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


def _error_row(path: Path, exc: Exception) -> dict[str, str]:
    return {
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


def _review_item(path: Path, row: dict[str, str]) -> dict[str, str]:
    stem = path.stem
    return {
        **row,
        "proof": f"{stem}_proof.png",
        "mask": f"{stem}_mask.png",
        "bright": row.get("output", ""),
        "warning": _warning(row),
    }


def _warning(row: dict[str, str]) -> str:
    if row.get("status") != "ok":
        return "failed"
    warnings: list[str] = []
    ratio = _float(row.get("image_to_box_coverage_ratio"))
    main = _float(row.get("main_component_percent"))
    weak_h = _float(row.get("horizontal_weak_run_percent"))
    if ratio is not None and ratio > 2.0:
        warnings.append("possible background leak")
    if main is not None and main < 85:
        warnings.append("fragmented mask")
    if weak_h is not None and weak_h > 12:
        warnings.append("possible missing span")
    return ", ".join(warnings)


def _float(value: str | None) -> float | None:
    try:
        return float(value) if value else None
    except ValueError:
        return None


def _review_html(items: list[dict[str, str]]) -> str:
    cards = "\n".join(_card(item) for item in items)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Aircraft Mask Review</title>
  <style>
    body {{ margin: 0; font-family: Segoe UI, Arial, sans-serif; background: #101214; color: #eef2f1; }}
    header {{ position: sticky; top: 0; padding: 16px 20px; background: #101214; border-bottom: 1px solid #2a2f33; }}
    main {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 16px; padding: 16px; }}
    article {{ border: 1px solid #2a2f33; border-radius: 8px; overflow: hidden; background: #171a1d; }}
    img {{ width: 100%; display: block; background: #080a0c; }}
    .meta {{ padding: 12px; display: grid; gap: 6px; font-size: 13px; }}
    .name {{ font-weight: 700; font-size: 15px; }}
    .bad {{ color: #ffb4a8; }}
    .warn {{ color: #ffd37a; }}
    .links a {{ color: #79e2d3; margin-right: 12px; }}
  </style>
</head>
<body>
  <header>
    <strong>Aircraft Mask Review</strong>
    <div>Check proof images first: cyan overlay is the only region that will be brightened.</div>
  </header>
  <main>
{cards}
  </main>
</body>
</html>
"""


def _card(item: dict[str, str]) -> str:
    status_class = "bad" if item["status"] != "ok" else "warn" if item["warning"] else ""
    proof = html.escape(item["proof"])
    bright = html.escape(item["bright"])
    mask = html.escape(item["mask"])
    links = []
    if bright:
        links.append(f'<a href="{bright}">bright</a>')
    if mask:
        links.append(f'<a href="{mask}">mask</a>')
    return f"""    <article>
      {'<img src="' + proof + '" alt="proof" />' if item["status"] == "ok" else ''}
      <div class="meta">
        <div class="name">{html.escape(item["file"])}</div>
        <div class="{status_class}">status: {html.escape(item["status"])} {html.escape(item["warning"])}</div>
        <div>coverage: {html.escape(item["coverage_percent"])} / target: {html.escape(item["target_percent"])}</div>
        <div>span: {html.escape(item["width_span_percent"])} x {html.escape(item["height_span_percent"])}</div>
        <div>tips: L{html.escape(item["left_tip_percent"])} R{html.escape(item["right_tip_percent"])} T{html.escape(item["top_tip_percent"])} B{html.escape(item["bottom_tip_percent"])}</div>
        <div>connected: {html.escape(item["main_component_percent"])} / image-box ratio: {html.escape(item["image_to_box_coverage_ratio"])}</div>
        <div class="bad">{html.escape(item["error"])}</div>
        <div class="links">{' '.join(links)}</div>
      </div>
    </article>"""


if __name__ == "__main__":
    raise SystemExit(main())
