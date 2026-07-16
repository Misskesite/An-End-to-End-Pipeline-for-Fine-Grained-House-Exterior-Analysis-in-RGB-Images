import argparse
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from hashlib import sha1
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw


SAM3_ANNOTATOR_DIR = Path(__file__).resolve().parent
DATA_ANNOTATOR_DIR = SAM3_ANNOTATOR_DIR.parent
SAM3_REPO_DIR = SAM3_ANNOTATOR_DIR / "sam3"
DEFAULT_INPUT_DIR = DATA_ANNOTATOR_DIR.parent / "datasets" / "data" / "train_images"
DEFAULT_OUTPUT_DIR = DATA_ANNOTATOR_DIR / "sam3_box_dataset"
DEFAULT_CHECKPOINT = DATA_ANNOTATOR_DIR / "pretrained_models" / "sam3" / "sam3.pt"
DEFAULT_PROMPTS = ["door", "garage door", "window"]
DEFAULT_FILTER_PROMPTS = ["car", "truck", "vehicle"]
DEFAULT_VEHICLE_FILTER_TARGET_CLASSES = ["door", "garage door", "window"]
DEFAULT_IMAGE_EXTENSIONS = [".webp", ".jpg", ".jpeg"]
DEFAULT_SPLIT = "unassigned"
DEBUG_COLORS = [
    (230, 25, 75),
    (60, 180, 75),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
]

sys.path.insert(0, str(SAM3_REPO_DIR))

from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402
from sam3.model_builder import build_sam3_image_model  # noqa: E402


@dataclass
class ObjDetection:
    box: list[float]
    score: float
    obj_class: str
    class_id: int
    prompt: str
    source: str = "sam3"
    status: str = "accepted"
    mask: Any = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_name": self.obj_class,
            "class_id": self.class_id,
            "bbox_xyxy": [float(v) for v in self.box],
            "score": float(self.score),
            "prompt": self.prompt,
            "source": self.source,
            "status": self.status,
        }


def choose_device(requested_device: str | None) -> str:
    if requested_device:
        return requested_device
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def find_input_images(
    input_dir: Path,
    image_extensions: list[str] | None = None,
) -> list[Path]:
    extensions = {ext.lower() for ext in (image_extensions or DEFAULT_IMAGE_EXTENSIONS)}
    return sorted(
        path for path in input_dir.rglob("*") if path.is_file() and path.suffix.lower() in extensions
    )


def make_image_id(image_path: Path, root_dir: Path) -> str:
    rel_path = image_path.relative_to(root_dir).as_posix()
    digest = sha1(rel_path.encode("utf-8")).hexdigest()[:8]
    return f"{image_path.stem}_{digest}"


def box_iou_xyxy(box: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    x0 = torch.maximum(box[0], boxes[:, 0])
    y0 = torch.maximum(box[1], boxes[:, 1])
    x1 = torch.minimum(box[2], boxes[:, 2])
    y1 = torch.minimum(box[3], boxes[:, 3])

    inter = (x1 - x0).clamp(min=0) * (y1 - y0).clamp(min=0)
    box_area = (box[2] - box[0]).clamp(min=0) * (box[3] - box[1]).clamp(min=0)
    boxes_area = (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (
        boxes[:, 3] - boxes[:, 1]
    ).clamp(min=0)
    union = box_area + boxes_area - inter
    return inter / union.clamp(min=1e-9)


def box_area_xyxy(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def is_box_contained(inner: list[float], outer: list[float], tolerance: float = 0.0) -> bool:
    return (
        inner[0] >= outer[0] - tolerance
        and inner[1] >= outer[1] - tolerance
        and inner[2] <= outer[2] + tolerance
        and inner[3] <= outer[3] + tolerance
    )


def box_intersection_area_xyxy(box_a: list[float], box_b: list[float]) -> float:
    x0 = max(box_a[0], box_b[0])
    y0 = max(box_a[1], box_b[1])
    x1 = min(box_a[2], box_b[2])
    y1 = min(box_a[3], box_b[3])
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def box_containment_ratio(inner: list[float], outer: list[float]) -> float:
    inner_area = box_area_xyxy(inner)
    if inner_area <= 0:
        return 0.0
    return box_intersection_area_xyxy(inner, outer) / inner_area


def nms_detections(
    detections: list[ObjDetection],
    iou_threshold: float,
    class_agnostic: bool = True,
) -> list[ObjDetection]:
    if not detections:
        return []

    keep: list[ObjDetection] = []
    groups: dict[int, list[ObjDetection]] = {-1: detections}
    if not class_agnostic:
        groups = {}
        for det in detections:
            groups.setdefault(det.class_id, []).append(det)

    for group_detections in groups.values():
        boxes = torch.tensor([det.box for det in group_detections], dtype=torch.float32)
        scores = torch.tensor([det.score for det in group_detections], dtype=torch.float32)
        order = scores.argsort(descending=True)

        while len(order) > 0:
            current_idx = int(order[0])
            keep.append(group_detections[current_idx])
            if len(order) == 1:
                break
            ious = box_iou_xyxy(boxes[current_idx], boxes[order[1:]])
            order = order[1:][ious <= iou_threshold]

    return sorted(keep, key=lambda det: det.score, reverse=True)


def remove_contained_detections(
    detections: list[ObjDetection],
    containment_tolerance: float = 1.0,
) -> list[ObjDetection]:
    if len(detections) < 2:
        return detections

    areas = [box_area_xyxy(det.box) for det in detections]
    remove_indices: set[int] = set()

    for inner_idx, inner_det in enumerate(detections):
        inner_area = areas[inner_idx]
        if inner_area <= 0:
            remove_indices.add(inner_idx)
            continue
        for outer_idx, outer_det in enumerate(detections):
            if inner_idx == outer_idx:
                continue
            outer_area = areas[outer_idx]
            if outer_area <= inner_area:
                continue
            if is_box_contained(inner_det.box, outer_det.box, containment_tolerance):
                remove_indices.add(inner_idx)
                break

    return [det for idx, det in enumerate(detections) if idx not in remove_indices]


def remove_detections_inside_filter_boxes(
    detections: list[ObjDetection],
    filter_detections: list[ObjDetection],
    target_classes: list[str],
    containment_threshold: float,
) -> list[ObjDetection]:
    if not detections or not filter_detections:
        return detections

    target_class_set = set(target_classes)
    kept: list[ObjDetection] = []
    for detection in detections:
        if detection.obj_class not in target_class_set:
            kept.append(detection)
            continue

        contained_by_filter = any(
            box_containment_ratio(detection.box, filter_detection.box) >= containment_threshold
            for filter_detection in filter_detections
        )
        if not contained_by_filter:
            kept.append(detection)
    return kept


def debug_color_for_detection(detection: ObjDetection) -> tuple[int, int, int]:
    return DEBUG_COLORS[detection.class_id % len(DEBUG_COLORS)]


def mask_to_alpha_image(mask: Any, image_size: tuple[int, int], alpha: int = 75) -> Image.Image | None:
    if mask is None:
        return None
    mask_tensor = torch.as_tensor(mask).detach().cpu().squeeze()
    if mask_tensor.ndim != 2:
        return None

    mask_array = (mask_tensor.numpy() > 0).astype(np.uint8) * alpha
    mask_image = Image.fromarray(mask_array, mode="L")
    if mask_image.size != image_size:
        resampling = getattr(Image, "Resampling", Image).NEAREST
        mask_image = mask_image.resize(image_size, resampling)
    return mask_image


def draw_label(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    color: tuple[int, int, int],
) -> None:
    x, y = xy
    try:
        left, top, right, bottom = draw.textbbox((x, y), text)
    except AttributeError:
        width, height = draw.textsize(text)
        left, top, right, bottom = x, y, x + width, y + height
    pad = 3
    draw.rectangle(
        (left - pad, top - pad, right + pad, bottom + pad),
        fill=(0, 0, 0, 180),
    )
    draw.text((x, y), text, fill=(*color, 255))


def save_debug_visualization(
    image: Image.Image,
    detections: list[ObjDetection],
    output_dir: Path,
    image_id: str,
) -> Path:
    debug_dir = output_dir / "debug"
    debug_dir.mkdir(parents=True, exist_ok=True)

    canvas = image.convert("RGBA")
    for detection in detections:
        color = debug_color_for_detection(detection)
        alpha_mask = mask_to_alpha_image(detection.mask, image.size)
        if alpha_mask is None:
            continue
        overlay = Image.new("RGBA", image.size, (*color, 0))
        overlay.putalpha(alpha_mask)
        canvas = Image.alpha_composite(canvas, overlay)

    draw = ImageDraw.Draw(canvas, "RGBA")
    width, height = image.size
    for detection in detections:
        color = debug_color_for_detection(detection)
        x0, y0, x1, y1 = detection.box
        x0 = int(round(max(0, min(width, x0))))
        y0 = int(round(max(0, min(height, y0))))
        x1 = int(round(max(0, min(width, x1))))
        y1 = int(round(max(0, min(height, y1))))
        draw.rectangle((x0, y0, x1, y1), outline=(*color, 255), width=3)
        label = f"{detection.obj_class} {detection.score:.2f}"
        label_y = max(2, y0 - 16)
        draw_label(draw, (x0 + 3, label_y), label, color)

    debug_path = debug_dir / f"{image_id}.png"
    canvas.convert("RGB").save(debug_path)
    return debug_path


def run_sam3_for_prompt(
    processor: Sam3Processor,
    state: dict[str, Any],
    prompt: str,
    class_id: int,
    confidence_threshold: float,
) -> list[ObjDetection]:
    processor.set_confidence_threshold(confidence_threshold)
    output = processor.set_text_prompt(prompt=prompt, state=state)

    boxes = output["boxes"].detach().cpu().tolist()
    scores = output["scores"].detach().cpu().tolist()
    masks = output["masks"].detach().cpu()

    detections = [
        ObjDetection(
            mask=masks[idx],
            box=boxes[idx],
            score=float(scores[idx]),
            obj_class=prompt,
            class_id=class_id,
            prompt=prompt,
        )
        for idx in range(len(scores))
    ]
    processor.reset_all_prompts(state)
    return detections


def run_sam3_for_all_prompts(
    processor: Sam3Processor,
    image: Image.Image,
    prompts: list[str],
    filter_prompts: list[str],
    vehicle_filter_target_classes: list[str],
    vehicle_containment_threshold: float,
    confidence_threshold: float,
    nms_iou_threshold: float,
    class_agnostic_nms: bool = True,
) -> list[ObjDetection]:
    state = processor.set_image(image)
    detections: list[ObjDetection] = []
    for class_id, prompt in enumerate(prompts):
        detections.extend(
            run_sam3_for_prompt(
                processor=processor,
                state=state,
                prompt=prompt,
                class_id=class_id,
                confidence_threshold=confidence_threshold,
            )
        )
    filter_detections: list[ObjDetection] = []
    for filter_id, prompt in enumerate(filter_prompts, start=1):
        filter_detections.extend(
            run_sam3_for_prompt(
                processor=processor,
                state=state,
                prompt=prompt,
                class_id=-filter_id,
                confidence_threshold=confidence_threshold,
            )
        )
    detections = nms_detections(
        detections,
        iou_threshold=nms_iou_threshold,
        class_agnostic=class_agnostic_nms,
    )
    filter_detections = nms_detections(
        filter_detections,
        iou_threshold=nms_iou_threshold,
        class_agnostic=True,
    )
    detections = remove_contained_detections(detections)
    return remove_detections_inside_filter_boxes(
        detections=detections,
        filter_detections=filter_detections,
        target_classes=vehicle_filter_target_classes,
        containment_threshold=vehicle_containment_threshold,
    )


def dump_image_annotation(
    image_path: Path,
    input_root: Path,
    output_dir: Path,
    detections: list[ObjDetection],
    prompts: list[str],
    image: Image.Image,
    split: str = "unassigned",
) -> tuple[Path, Path]:
    image_id = make_image_id(image_path, input_root)
    raw_dir = output_dir / "raw"
    annotation_dir = output_dir / "annotations"
    raw_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)

    raw_image_path = raw_dir / f"{image_id}{image_path.suffix.lower()}"
    annotation_path = annotation_dir / f"{image_id}.json"
    shutil.copy2(image_path, raw_image_path)

    payload = {
        "image_id": image_id,
        "image_path": os.path.relpath(raw_image_path, annotation_dir),
        "original_image_path": str(image_path),
        "status": "accepted",
        "split": split,
        "width": image.width,
        "height": image.height,
        "prompts": prompts,
        "boxes": [det.to_dict() for det in detections],
        "review": {
            "reviewed": False,
            "notes": "",
        },
    }
    annotation_path.write_text(json.dumps(payload, indent=2) + "\n")
    return raw_image_path, annotation_path


def xyxy_to_yolo_xywh(box: list[float], width: int, height: int) -> list[float]:
    x0, y0, x1, y1 = box
    x0 = max(0.0, min(float(width), x0))
    x1 = max(0.0, min(float(width), x1))
    y0 = max(0.0, min(float(height), y0))
    y1 = max(0.0, min(float(height), y1))
    box_w = max(0.0, x1 - x0)
    box_h = max(0.0, y1 - y0)
    x_center = x0 + box_w / 2.0
    y_center = y0 + box_h / 2.0
    return [
        x_center / width,
        y_center / height,
        box_w / width,
        box_h / height,
    ]


def publish_yolo_detect(
    dataset_dir: Path,
    prompts: list[str],
    train_ratio: float = 0.8,
) -> Path:
    annotation_dir = dataset_dir / "annotations"
    raw_dir = dataset_dir / "raw"
    export_dir = dataset_dir / "exports" / "yolo_detect"

    for split in ["train", "val"]:
        (export_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (export_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    annotation_paths = sorted(annotation_dir.glob("*.json"))
    accepted_index = 0
    for annotation_path in annotation_paths:
        record = json.loads(annotation_path.read_text())
        if record.get("status") != "accepted":
            continue

        split = record.get("split")
        if split not in {"train", "val"}:
            split = "train" if accepted_index / max(1, len(annotation_paths)) < train_ratio else "val"
        accepted_index += 1

        source_image_path = (annotation_dir / record["image_path"]).resolve()
        if not source_image_path.exists():
            source_image_path = raw_dir / f"{record['image_id']}{Path(record['image_path']).suffix}"
        target_image_path = export_dir / "images" / split / source_image_path.name
        target_label_path = export_dir / "labels" / split / f"{source_image_path.stem}.txt"

        shutil.copy2(source_image_path, target_image_path)
        label_lines = []
        for box in record.get("boxes", []):
            if box.get("status") != "accepted":
                continue
            class_id = int(box["class_id"])
            x_center, y_center, box_w, box_h = xyxy_to_yolo_xywh(
                box["bbox_xyxy"], record["width"], record["height"]
            )
            if box_w <= 0 or box_h <= 0:
                continue
            label_lines.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}"
            )
        target_label_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""))

    data_yaml = export_dir / "data.yaml"
    names = {idx: prompt for idx, prompt in enumerate(prompts)}
    data_yaml.write_text(
        "\n".join(
            [
                f"path: {export_dir}",
                "train: images/train",
                "val: images/val",
                f"names: {names}",
                "",
            ]
        )
    )
    return export_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run SAM-3 over webp images and create editable box annotations."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--split",
        choices=["train", "val", "unassigned"],
        default=DEFAULT_SPLIT,
        help="Split label to write into generated annotation JSON files.",
    )
    parser.add_argument("--prompts", nargs="+", default=DEFAULT_PROMPTS)
    parser.add_argument(
        "--filter-prompts",
        nargs="+",
        default=DEFAULT_FILTER_PROMPTS,
        help="Extra SAM-3 prompts used only to filter false positives; they are not saved as classes.",
    )
    parser.add_argument(
        "--vehicle-filter-target-classes",
        nargs="+",
        default=DEFAULT_VEHICLE_FILTER_TARGET_CLASSES,
        help="Target classes to remove when mostly contained by a filter-prompt box.",
    )
    parser.add_argument(
        "--vehicle-containment-threshold",
        type=float,
        default=0.9,
        help="Remove a target box when this fraction of its area is inside a filter-prompt box.",
    )
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--nms-iou-threshold", type=float, default=0.5)
    parser.add_argument("--class-aware-nms", action="store_true")
    parser.add_argument("--max-images", type=int)
    parser.add_argument(
        "--debug-max-images",
        type=int,
        default=0,
        help="Save box/mask debug overlays for up to this many processed images.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-yolo-export", action="store_true")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    image_paths = find_input_images(args.input_dir)
    if args.max_images is not None:
        image_paths = image_paths[: args.max_images]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"images: {len(image_paths)}")
    print(f"prompts: {args.prompts}")
    print(f"filter_prompts: {args.filter_prompts}")
    print(f"split: {args.split}")
    print(f"device: {device}")
    print(f"output: {args.output_dir}")

    model_start = time.perf_counter()
    model = build_sam3_image_model(
        checkpoint_path=str(args.checkpoint),
        load_from_HF=False,
        device=device,
    )
    processor = Sam3Processor(model, device=device)
    print(f"model_load_s: {time.perf_counter() - model_start:.3f}")

    debug_saved = 0
    for index, image_path in enumerate(image_paths, start=1):
        image_id = make_image_id(image_path, args.input_dir)
        annotation_path = args.output_dir / "annotations" / f"{image_id}.json"
        if annotation_path.exists() and not args.overwrite:
            print(f"[{index}/{len(image_paths)}] skip existing {image_path.name}")
            continue

        start = time.perf_counter()
        try:
            image = Image.open(image_path).convert("RGB")
            detections = run_sam3_for_all_prompts(
                processor=processor,
                image=image,
                prompts=args.prompts,
                filter_prompts=args.filter_prompts,
                vehicle_filter_target_classes=args.vehicle_filter_target_classes,
                vehicle_containment_threshold=args.vehicle_containment_threshold,
                confidence_threshold=args.confidence_threshold,
                nms_iou_threshold=args.nms_iou_threshold,
                class_agnostic_nms=not args.class_aware_nms,
            )
            _, saved_annotation_path = dump_image_annotation(
                image_path=image_path,
                input_root=args.input_dir,
                output_dir=args.output_dir,
                detections=detections,
                prompts=args.prompts,
                image=image,
                split=args.split,
            )
            debug_path = None
            if args.debug_max_images > 0 and debug_saved < args.debug_max_images:
                debug_path = save_debug_visualization(
                    image=image,
                    detections=detections,
                    output_dir=args.output_dir,
                    image_id=image_id,
                )
                debug_saved += 1
            elapsed = time.perf_counter() - start
            debug_msg = f", debug -> {debug_path.name}" if debug_path is not None else ""
            print(
                f"[{index}/{len(image_paths)}] {image_path.name}: "
                f"{len(detections)} boxes -> {saved_annotation_path.name}{debug_msg} "
                f"({elapsed:.2f}s)"
            )
        except Exception as exc:
            error_dir = args.output_dir / "errors"
            error_dir.mkdir(parents=True, exist_ok=True)
            error_path = error_dir / f"{image_id}.json"
            error_path.write_text(
                json.dumps(
                    {
                        "image_id": image_id,
                        "image_path": str(image_path),
                        "error": repr(exc),
                    },
                    indent=2,
                )
                + "\n"
            )
            print(f"[{index}/{len(image_paths)}] ERROR {image_path.name}: {exc!r}")

    if not args.skip_yolo_export:
        export_dir = publish_yolo_detect(
            dataset_dir=args.output_dir,
            prompts=args.prompts,
            train_ratio=args.train_ratio,
        )
        print(f"yolo_export: {export_dir}")


if __name__ == "__main__":
    main()
