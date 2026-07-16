# House Exterior Object Detection Pipeline

## Installation

From the repository root, install the Python dependencies:

```bash
pip install -r requirements.txt
```

The SAM-3 auto-annotation stage also expects the SAM-3 source package to be available under `data_annotator/sam3_annotator/sam3`. The SAM-3 codebase and pretrained checkpoint are not included in this repository. Download SAM-3 from the official repository and place it at:

```text
data_annotator/sam3_annotator/sam3
```

Download the SAM-3 image checkpoint and place it at:

```text
data_annotator/pretrained_models/sam3/sam3.pt
```

After downloading SAM-3, install it from the repository root:

```bash
pip install -e data_annotator/sam3_annotator/sam3
```

The project was usually run inside a conda environment named `sam3`, but any Python environment with the dependencies above should work.

This project builds an end-to-end computer vision pipeline for detecting fine-grained house exterior elements in RGB images. The target classes are doors, garage doors, and windows. Instead of assuming that object-level annotations are already available, the pipeline combines foundation-model auto-annotation, manual cleanup, dataset querying, YOLO detector training, and evaluation visualization.

The goal is to demonstrate a practical machine learning workflow for a domain-specific detection task: collect public house images, bootstrap labels with SAM-3, correct labels with an interactive annotation tool, manage annotation metadata, train a lightweight detector, and inspect quantitative and qualitative results.

## 1. SAM-3 Auto-Annotation

Code:

- [`data_annotator/sam3_annotator`](data_annotator/sam3_annotator)
- [`data_annotator/sam3_annotator/sam3_box_annotate_webp.py`](data_annotator/sam3_annotator/sam3_box_annotate_webp.py)

The auto-annotation stage uses SAM-3 text prompts to propose boxes for target house exterior objects. Prompts such as `door`, `garage door`, and `window` generate candidate detections. The pipeline then applies post-processing, including non-maximum suppression and filtering rules, to reduce duplicated detections and common false positives.

Example command:

```bash
python data_annotator/sam3_annotator/sam3_box_annotate_webp.py \
  --max-images 4000 \
  --input-dir datasets/data/train_images \
  --output-dir data_annotator/sam3_box_dataset \
  --split train
```

Example SAM-3 auto-annotation output:

![SAM-3 auto-annotation example](assets/sam3_auto_annotation_example.png)

## 2. Manual Annotation Cleanup

Code:

- [`data_annotator/manual_annotator/cleanup_annotations.py`](data_annotator/manual_annotator/cleanup_annotations.py)

The manual cleanup tool provides an interactive interface for reviewing and correcting SAM-3 annotations. It supports visual inspection, box movement and resizing, adding missed boxes, deleting incorrect boxes, changing object classes, discarding or restoring images, and undo/redo for annotation edits.

Example command:

```bash
python data_annotator/manual_annotator/cleanup_annotations.py \
  --dataset-dir data_annotator/sam3_box_dataset
```

Example manual annotation cleanup view:

![Manual annotation example](assets/manual_annotation_example.png)

## 3. LangChain Dataset Management

Code:

- [`langchain/annotation_agent.py`](langchain/annotation_agent.py)

The dataset management interface uses LangChain as a natural-language query layer over the annotation metadata. It can answer questions about manual cleanup progress, annotation status, edited images, discarded images, and class distributions.

Example commands:

```bash
conda run -n sam3 python langchain/annotation_agent.py \
  "show me the statistics of manual cleanup"
```

```bash
conda run -n sam3 python langchain/annotation_agent.py \
  "show me the 10 image with most manual edits, and compare the original and updated annotations"
```

```bash
conda run -n sam3 python langchain/annotation_agent.py \
  "show me the image with most recent annotation edits"
```

## 4. YOLO Model Training

Code:

- [`predictor/train_yolo_detector.py`](predictor/train_yolo_detector.py)

After annotation cleanup, the dataset is exported to YOLO detection format and used to train a YOLO11 detector. The training script supports full-dataset training as well as subset-based experiments through `--max-train-images`.

Full trained model:

- [`predictor/runs/house_yolo11n_full/weights/best.pt`](predictor/runs/house_yolo11n_full/weights/best.pt)

Example command:

```bash
python predictor/train_yolo_detector.py \
  --epochs 40 \
  --imgsz 640 \
  --batch 32 \
  --name house_yolo11n_1500 \
  --max-train-images 1500
```

Example prediction visualization:

![YOLO prediction example](assets/yolo_prediction_example.jpg)

Training loss curve:

![Training loss curve](assets/training_loss_curve.png)

Validation mAP curve:

![Validation mAP curve](assets/validation_map_curve.png)

## 5. Sanity-Check Evaluation Dataset

This publish package includes a tiny three-image YOLO-format validation set for smoke testing:

- [`datasets/sanity_yolo/data.yaml`](datasets/sanity_yolo/data.yaml)
- [`datasets/sanity_yolo/images/val`](datasets/sanity_yolo/images/val)
- [`datasets/sanity_yolo/labels/val`](datasets/sanity_yolo/labels/val)

The full training image collection and generated annotation/debug outputs are intentionally not included.

Run a quick visual evaluation with the included checkpoint:

```bash
python predictor/evaluate_yolo_visual.py \
  --weights predictor/runs/house_yolo11n_full/weights/best.pt \
  --data datasets/sanity_yolo/data.yaml \
  --output-dir predictor/runs/sanity_eval_visual \
  --device cpu
```

## 6. Typical Workflow

Run the project from the repository root:

```bash
# 1. Generate SAM-3 annotations
python data_annotator/sam3_annotator/sam3_box_annotate_webp.py \
  --max-images 4000 \
  --input-dir datasets/data/train_images \
  --output-dir data_annotator/sam3_box_dataset \
  --split train

# 2. Manually clean up annotations
python data_annotator/manual_annotator/cleanup_annotations.py \
  --dataset-dir data_annotator/sam3_box_dataset

# 3. Query dataset status
conda run -n sam3 python langchain/annotation_agent.py \
  "show me the statistics of manual cleanup"

# 4. Train a detector
python predictor/train_yolo_detector.py \
  --epochs 40 \
  --imgsz 640 \
  --batch 32 \
  --name house_yolo11n_1500 \
  --max-train-images 1500
```

## License

This project note and the project-specific source code are released under the Apache License 2.0. Third-party datasets, pretrained models, model weights, and dependencies remain subject to their own licenses and terms of use.

See [`LICENSE`](LICENSE) for details.
