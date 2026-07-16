import argparse
import os
import random
import shutil
import tempfile
from pathlib import Path

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import yaml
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
DEFAULT_RUNS_DIR = PROJECT_ROOT / "predictor" / "runs"
IMAGE_EXTENSIONS = {".bmp", ".jpg", ".jpeg", ".png", ".webp"}


def resolve_dataset_path(data_yaml: Path, value: str) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path

    data = yaml.safe_load(data_yaml.read_text()) or {}
    dataset_root = Path(data.get("path", data_yaml.parent))
    if not dataset_root.is_absolute():
        dataset_root = data_yaml.parent / dataset_root
    return dataset_root / path


def label_path_for_image(image_path: Path) -> Path:
    parts = list(image_path.parts)
    if "images" in parts:
        parts[parts.index("images")] = "labels"
        return Path(*parts).with_suffix(".txt")
    return image_path.parent.parent / "labels" / image_path.parent.name / f"{image_path.stem}.txt"


def link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    try:
        target.symlink_to(source)
    except OSError:
        shutil.copy2(source, target)


def prepare_train_subset_data_yaml(args: argparse.Namespace, temp_root: Path) -> Path:
    data = yaml.safe_load(args.data.read_text()) or {}
    train_value = data.get("train")
    val_value = data.get("val")
    if not isinstance(train_value, str):
        raise ValueError("Only string train paths are supported for --max-train-images.")

    train_dir = resolve_dataset_path(args.data, train_value)
    if not train_dir.exists():
        raise FileNotFoundError(f"YOLO train image directory not found: {train_dir}")

    train_images = sorted(
        path for path in train_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if args.max_train_images >= len(train_images):
        print(
            f"max_train_images: requested {args.max_train_images}, "
            f"using all {len(train_images)} train images"
        )
        return args.data

    rng = random.Random(args.seed)
    sampled_images = sorted(rng.sample(train_images, args.max_train_images))
    subset_train_dir = temp_root / "images" / "train"
    subset_label_dir = temp_root / "labels" / "train"

    missing_labels = 0
    for image_path in sampled_images:
        target_image = subset_train_dir / image_path.name
        link_or_copy(image_path, target_image)

        label_path = label_path_for_image(image_path)
        target_label = subset_label_dir / f"{image_path.stem}.txt"
        if label_path.exists():
            link_or_copy(label_path, target_label)
        else:
            target_label.parent.mkdir(parents=True, exist_ok=True)
            target_label.write_text("")
            missing_labels += 1

    subset_data = dict(data)
    subset_data["path"] = str(temp_root)
    subset_data["train"] = "images/train"
    if isinstance(val_value, str):
        subset_data["val"] = str(resolve_dataset_path(args.data, val_value))

    subset_data_yaml = temp_root / "data.yaml"
    subset_data_yaml.write_text(yaml.safe_dump(subset_data, sort_keys=False))
    print(
        f"train_subset: sampled {len(sampled_images)} / {len(train_images)} train images "
        f"-> {subset_data_yaml}"
    )
    if missing_labels:
        print(f"train_subset_warning: created {missing_labels} empty label files for missing labels")
    return subset_data_yaml


def train_model(args: argparse.Namespace) -> Path:
    model = YOLO(args.model)
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.runs_dir),
        name=args.name,
        patience=args.patience,
        seed=args.seed,
        exist_ok=args.exist_ok,
    )
    save_dir = Path(results.save_dir)
    print(f"training_run: {save_dir}")
    print(f"best_weights: {save_dir / 'weights' / 'best.pt'}")
    print(f"last_weights: {save_dir / 'weights' / 'last.pt'}")
    return save_dir


def evaluate_model(args: argparse.Namespace, weights: Path | None = None) -> None:
    model_path = weights or args.weights or args.model
    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(args.data),
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(args.runs_dir),
        name=f"{args.name}_val",
        exist_ok=args.exist_ok,
    )
    print(f"eval_model: {model_path}")
    print(f"metrics: {metrics.results_dict}")


def predict_model(args: argparse.Namespace, weights: Path | None = None) -> None:
    if args.predict_source is None:
        return
    model_path = weights or args.weights or args.model
    model = YOLO(str(model_path))
    results = model.predict(
        source=str(args.predict_source),
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
        project=str(args.runs_dir),
        name=f"{args.name}_predict",
        save=True,
        exist_ok=args.exist_ok,
    )
    print(f"predict_model: {model_path}")
    print(f"prediction_batches: {len(results)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a YOLO object detector for house annotations."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--weights", type=Path, help="Existing weights for eval/predict.")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--name", default="house_yolo11n")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument(
        "--max-train-images",
        type=int,
        help="Randomly sample up to this many training images before training.",
    )
    parser.add_argument("--predict-source", type=Path)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--exist-ok", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        raise FileNotFoundError(f"YOLO data.yaml not found: {args.data}")
    if args.max_train_images is not None and args.max_train_images <= 0:
        raise ValueError("--max-train-images must be positive when specified.")

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    best_weights = args.weights

    with tempfile.TemporaryDirectory(prefix="house_yolo_subset_") as temp_dir:
        original_data = args.data
        if args.max_train_images is not None:
            args.data = prepare_train_subset_data_yaml(args, Path(temp_dir))

        if not args.skip_train:
            save_dir = train_model(args)
            best_weights = save_dir / "weights" / "best.pt"

        if not args.skip_eval:
            evaluate_model(args, weights=best_weights)

        predict_model(args, weights=best_weights)
        args.data = original_data


if __name__ == "__main__":
    main()
