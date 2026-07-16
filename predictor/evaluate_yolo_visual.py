import argparse
import csv
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import yaml
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_YAML = (
    PROJECT_ROOT
    / "data_annotator"
    / "sam3_box_dataset"
    / "exports"
    / "yolo_detect"
    / "data.yaml"
)
DEFAULT_WEIGHTS = PROJECT_ROOT / "predictor" / "runs" / "house_yolo11n_full" / "weights" / "best.pt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "predictor" / "runs" / "eval_visualizations"
IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".webp"}
CLASS_COLORS = [
    (230, 25, 75),
    (60, 180, 75),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
]


@dataclass
class Box:
    class_id: int
    xyxy: tuple[float, float, float, float]
    score: float | None = None
    matched: bool = False


def load_data_yaml(data_yaml: Path) -> dict[str, Any]:
    data = yaml.safe_load(data_yaml.read_text()) or {}
    if "path" not in data:
        data["path"] = str(data_yaml.parent)
    return data


def resolve_dataset_path(data_yaml: Path, data: dict[str, Any], value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    root = Path(data.get("path", data_yaml.parent))
    if not root.is_absolute():
        root = data_yaml.parent / root
    return root / path


def parse_names(names: Any) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(key): str(value) for key, value in names.items()}
    if isinstance(names, list):
        return {idx: str(value) for idx, value in enumerate(names)}
    return {}


def find_images(image_dir: Path) -> list[Path]:
    return sorted(
        path for path in image_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def label_path_for_image(image_path: Path) -> Path:
    parts = list(image_path.parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image_path.parent.parent / "labels" / image_path.parent.name / f"{image_path.stem}.txt"


def yolo_xywh_to_xyxy(values: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    x_center, y_center, box_w, box_h = values
    x_center *= width
    y_center *= height
    box_w *= width
    box_h *= height
    return (
        x_center - box_w / 2.0,
        y_center - box_h / 2.0,
        x_center + box_w / 2.0,
        y_center + box_h / 2.0,
    )


def load_ground_truth(label_path: Path, width: int, height: int) -> list[Box]:
    if not label_path.exists():
        return []
    boxes: list[Box] = []
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        class_id = int(float(parts[0]))
        xyxy = yolo_xywh_to_xyxy([float(value) for value in parts[1:]], width, height)
        boxes.append(Box(class_id=class_id, xyxy=xyxy))
    return boxes


def box_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def predictions_from_result(result: Any) -> list[Box]:
    if result.boxes is None or len(result.boxes) == 0:
        return []
    xyxy_values = result.boxes.xyxy.detach().cpu().tolist()
    class_values = result.boxes.cls.detach().cpu().tolist()
    score_values = result.boxes.conf.detach().cpu().tolist()
    return [
        Box(class_id=int(class_id), xyxy=tuple(float(v) for v in xyxy), score=float(score))
        for xyxy, class_id, score in zip(xyxy_values, class_values, score_values)
    ]


def match_predictions(
    ground_truth: list[Box],
    predictions: list[Box],
    iou_threshold: float,
) -> tuple[int, int, int]:
    for box in ground_truth:
        box.matched = False
    for box in predictions:
        box.matched = False

    sorted_predictions = sorted(predictions, key=lambda box: box.score or 0.0, reverse=True)
    true_positives = 0
    for pred in sorted_predictions:
        best_iou = 0.0
        best_gt: Box | None = None
        for gt in ground_truth:
            if gt.matched or gt.class_id != pred.class_id:
                continue
            iou = box_iou(gt.xyxy, pred.xyxy)
            if iou > best_iou:
                best_iou = iou
                best_gt = gt
        if best_gt is not None and best_iou >= iou_threshold:
            best_gt.matched = True
            pred.matched = True
            true_positives += 1

    false_positives = sum(1 for pred in predictions if not pred.matched)
    false_negatives = sum(1 for gt in ground_truth if not gt.matched)
    return true_positives, false_positives, false_negatives


def color_for_class(class_id: int) -> tuple[int, int, int]:
    return CLASS_COLORS[class_id % len(CLASS_COLORS)]


def draw_label(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, color: tuple[int, int, int]) -> None:
    font = ImageFont.load_default()
    bbox = draw.textbbox((x, y), text, font=font)
    pad = 3
    draw.rectangle(
        (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad),
        fill=(0, 0, 0),
    )
    draw.text((x, y), text, fill=color, font=font)


def draw_boxes(
    image: Image.Image,
    boxes: list[Box],
    names: dict[int, str],
    title: str,
    show_status: bool,
) -> Image.Image:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, canvas.width, 26), fill=(0, 0, 0))
    draw.text((8, 7), title, fill=(255, 255, 255), font=ImageFont.load_default())

    for box in boxes:
        color = color_for_class(box.class_id)
        x0, y0, x1, y1 = [int(round(v)) for v in box.xyxy]
        width = 4 if box.matched else 2
        draw.rectangle((x0, y0, x1, y1), outline=color, width=width)
        class_name = names.get(box.class_id, str(box.class_id))
        label = class_name
        if box.score is not None:
            label = f"{label} {box.score:.2f}"
        if show_status:
            label = f"{label} {'TP' if box.matched else 'MISS'}"
        draw_label(draw, max(0, x0), max(28, y0 - 14), label, color)
    return canvas


def concatenate_side_by_side(left: Image.Image, right: Image.Image) -> Image.Image:
    height = max(left.height, right.height)
    width = left.width + right.width
    canvas = Image.new("RGB", (width, height), (32, 32, 32))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (left.width, 0))
    return canvas


def image_bucket(false_positives: int, false_negatives: int) -> str:
    if false_positives and false_negatives:
        return "FP_FN"
    if false_positives:
        return "FP"
    if false_negatives:
        return "FN"
    return "TP"


def evaluate_images(args: argparse.Namespace) -> None:
    data_yaml = args.data
    data = load_data_yaml(data_yaml)
    names = parse_names(data.get("names", {}))
    split_value = data.get(args.split, args.split)
    if not isinstance(split_value, str):
        raise ValueError(f"Split {args.split!r} must resolve to a string path in {data_yaml}")
    val_dir = resolve_dataset_path(data_yaml, data, split_value)
    image_paths = find_images(val_dir)
    if args.max_images is not None:
        image_paths = image_paths[: args.max_images]
    if not image_paths:
        raise RuntimeError(f"No images found for split path: {val_dir}")

    model = YOLO(str(args.weights))
    output_dir = args.output_dir
    for bucket in ["TP", "FP", "FN", "FP_FN"]:
        (output_dir / bucket).mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    totals = {"images": 0, "tp": 0, "fp": 0, "fn": 0}
    for index, image_path in enumerate(image_paths, start=1):
        image = Image.open(image_path).convert("RGB")
        gt_boxes = load_ground_truth(label_path_for_image(image_path), image.width, image.height)
        result = model.predict(
            source=str(image_path),
            imgsz=args.imgsz,
            conf=args.conf,
            device=args.device,
            verbose=False,
        )[0]
        pred_boxes = predictions_from_result(result)
        true_positives, false_positives, false_negatives = match_predictions(
            gt_boxes,
            pred_boxes,
            iou_threshold=args.iou_threshold,
        )
        bucket = image_bucket(false_positives, false_negatives)

        gt_vis = draw_boxes(image, gt_boxes, names, "Ground Truth", show_status=True)
        pred_vis = draw_boxes(image, pred_boxes, names, "Prediction", show_status=True)
        combined = concatenate_side_by_side(gt_vis, pred_vis)
        output_path = output_dir / bucket / f"{image_path.stem}.jpg"
        combined.save(output_path, quality=92)

        row = {
            "image": str(image_path),
            "visualization": str(output_path),
            "bucket": bucket,
            "gt": len(gt_boxes),
            "pred": len(pred_boxes),
            "tp": true_positives,
            "fp": false_positives,
            "fn": false_negatives,
        }
        rows.append(row)
        totals["images"] += 1
        totals["tp"] += true_positives
        totals["fp"] += false_positives
        totals["fn"] += false_negatives
        print(
            f"[{index}/{len(image_paths)}] {image_path.name}: "
            f"TP={true_positives} FP={false_positives} FN={false_negatives} -> {bucket}"
        )

    precision = totals["tp"] / max(1, totals["tp"] + totals["fp"])
    recall = totals["tp"] / max(1, totals["tp"] + totals["fn"])
    summary = {
        **totals,
        "precision": precision,
        "recall": recall,
        "iou_threshold": args.iou_threshold,
        "confidence_threshold": args.conf,
        "weights": str(args.weights),
        "data": str(args.data),
        "split": args.split,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (output_dir / "per_image_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"summary: {output_dir / 'summary.json'}")
    print(f"per_image_results: {output_dir / 'per_image_results.csv'}")
    print(f"visualizations: {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate YOLO detections and save GT-vs-prediction visualizations by TP/FP/FN bucket."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--split", default="val", help="Dataset YAML split key/path to evaluate.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-images", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(f"data.yaml not found: {args.data}")
    if not args.weights.exists():
        raise FileNotFoundError(f"weights not found: {args.weights}")
    evaluate_images(args)


if __name__ == "__main__":
    main()
