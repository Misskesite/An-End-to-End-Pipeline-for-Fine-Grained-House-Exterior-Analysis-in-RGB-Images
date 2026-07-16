import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ANNOTATION_DIR = PROJECT_DIR / "data_annotator" / "sam3_box_dataset" / "annotations"
DEFAULT_RAW_DIR = PROJECT_DIR / "data_annotator" / "sam3_box_dataset" / "raw"


@dataclass
class BoxChangeSummary:
    original_boxes: int
    current_boxes: int
    accepted_boxes: int
    rejected_boxes: int
    manual_boxes: int
    sam3_boxes: int
    manual_classes: list[str]
    rejected_classes: list[str]


@dataclass
class AnnotationRecord:
    path: Path
    payload: dict[str, Any]
    modified_time: float

    @property
    def image_id(self) -> str:
        return str(self.payload.get("image_id", self.path.stem))

    @property
    def image_path(self) -> str:
        return str(self.payload.get("image_path", ""))

    @property
    def status(self) -> str:
        return str(self.payload.get("status", "accepted"))

    @property
    def review(self) -> dict[str, Any]:
        review = self.payload.get("review")
        return review if isinstance(review, dict) else {}

    @property
    def boxes(self) -> list[dict[str, Any]]:
        boxes = self.payload.get("boxes")
        return boxes if isinstance(boxes, list) else []

    @property
    def is_discarded(self) -> bool:
        return self.status == "rejected"

    @property
    def is_reviewed(self) -> bool:
        return bool(self.review.get("reviewed"))

    @property
    def is_manual_edited(self) -> bool:
        if self.review.get("manual_edited"):
            return True
        if self.payload.get("annotation_source") == "manual":
            return True
        if self.payload.get("status_source") == "manual":
            return True
        return any(box.get("source") == "manual" for box in self.boxes)

    @property
    def last_edit_action(self) -> str:
        return str(self.review.get("last_edit_action") or "unknown")

    def change_summary(self) -> BoxChangeSummary:
        accepted = [box for box in self.boxes if box.get("status", "accepted") == "accepted"]
        rejected = [box for box in self.boxes if box.get("status") == "rejected"]
        manual = [box for box in self.boxes if box.get("source") == "manual"]
        sam3 = [box for box in self.boxes if box.get("source") == "sam3"]
        original_boxes = len(sam3) + len(rejected)
        return BoxChangeSummary(
            original_boxes=original_boxes,
            current_boxes=len(self.boxes),
            accepted_boxes=len(accepted),
            rejected_boxes=len(rejected),
            manual_boxes=len(manual),
            sam3_boxes=len(sam3),
            manual_classes=sorted({str(box.get("class_name", "unknown")) for box in manual}),
            rejected_classes=sorted({str(box.get("class_name", "unknown")) for box in rejected}),
        )

    def manual_edit_score(self) -> int:
        summary = self.change_summary()
        score = summary.manual_boxes + summary.rejected_boxes
        if self.payload.get("status_source") == "manual":
            score += 1
        if self.review.get("last_edit_action") not in {None, "", "unknown"}:
            score += 1
        return score


def load_annotation_records(annotation_dir: Path) -> list[AnnotationRecord]:
    records: list[AnnotationRecord] = []
    for annotation_path in sorted(annotation_dir.glob("*.json")):
        try:
            payload = json.loads(annotation_path.read_text())
        except json.JSONDecodeError:
            continue
        records.append(
            AnnotationRecord(
                path=annotation_path,
                payload=payload,
                modified_time=annotation_path.stat().st_mtime,
            )
        )
    return records


def percent(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0
    return 100.0 * numerator / denominator


def format_percent(numerator: int, denominator: int) -> str:
    return f"{percent(numerator, denominator):.1f}% ({numerator}/{denominator})"


def class_counts(records: list[AnnotationRecord], accepted_only: bool = True) -> Counter[str]:
    counts: Counter[str] = Counter()
    for record in records:
        for box in record.boxes:
            if accepted_only and box.get("status", "accepted") != "accepted":
                continue
            counts[str(box.get("class_name", "unknown"))] += 1
    return counts


def manual_cleanup_statistics(records: list[AnnotationRecord]) -> str:
    total = len(records)
    discarded = [record for record in records if record.is_discarded]
    reviewed = [record for record in records if record.is_reviewed]
    manual_edited = [record for record in records if record.is_manual_edited]
    manual_box_updated = [
        record for record in records if any(box.get("source") == "manual" for box in record.boxes)
    ]
    rejected_box_images = [
        record for record in records if any(box.get("status") == "rejected" for box in record.boxes)
    ]
    accepted_counts = class_counts(records, accepted_only=True)
    all_counts = class_counts(records, accepted_only=False)

    lines = [
        "Manual cleanup statistics",
        f"- Total annotation files: {total}",
        f"- Images discarded: {format_percent(len(discarded), total)}",
        f"- Images reviewed: {format_percent(len(reviewed), total)}",
        f"- Images with any manual edit: {format_percent(len(manual_edited), total)}",
        f"- Images with manual box/class edits: {format_percent(len(manual_box_updated), total)}",
        f"- Images with rejected boxes: {format_percent(len(rejected_box_images), total)}",
        f"- Accepted box class counts: {dict(sorted(accepted_counts.items()))}",
        f"- All box class counts, including rejected: {dict(sorted(all_counts.items()))}",
    ]
    return "\n".join(lines)


def summarize_original_vs_updated(record: AnnotationRecord) -> list[str]:
    summary = record.change_summary()
    lines = [
        f"- {record.image_id}",
        f"  annotation: {record.path}",
        f"  image: {record.image_path}",
        f"  status: {record.status}, last_edit_action: {record.last_edit_action}",
        f"  inferred original boxes: {summary.original_boxes}; accepted now: {summary.accepted_boxes}; rejected now: {summary.rejected_boxes}; manual boxes: {summary.manual_boxes}",
    ]
    if summary.manual_classes:
        lines.append(f"  manual classes touched: {summary.manual_classes}")
    if summary.rejected_classes:
        lines.append(f"  rejected classes: {summary.rejected_classes}")
    if not record.payload.get("original_boxes"):
        lines.append("  note: exact pre-edit box coordinates/classes are unavailable unless future annotations store an original snapshot.")
    return lines


def top_manual_edit_images(records: list[AnnotationRecord], limit: int = 10) -> str:
    ranked = sorted(
        [record for record in records if record.manual_edit_score() > 0],
        key=lambda record: (record.manual_edit_score(), record.modified_time),
        reverse=True,
    )[:limit]
    if not ranked:
        return "No manually edited images were found."

    lines = [f"Top {len(ranked)} images with most manual edits"]
    for record in ranked:
        lines.extend(summarize_original_vs_updated(record))
    return "\n".join(lines)


def most_recent_annotation_edits(records: list[AnnotationRecord], limit: int = 10) -> str:
    edited = [record for record in records if record.is_manual_edited]
    ranked = sorted(edited, key=lambda record: record.modified_time, reverse=True)[:limit]
    if not ranked:
        return "No manually edited images were found."

    lines = [f"Most recent {len(ranked)} annotation edits"]
    for record in ranked:
        lines.append(
            f"- {record.image_id}: status={record.status}, action={record.last_edit_action}, annotation={record.path}"
        )
    return "\n".join(lines)


def answer_question(question: str, annotation_dir: Path) -> str:
    records = load_annotation_records(annotation_dir)
    normalized = question.lower()
    if any(word in normalized for word in ["recent", "latest", "last edited"]):
        return most_recent_annotation_edits(records)
    if any(phrase in normalized for phrase in ["most manual", "top", "10 image", "compare"]):
        return top_manual_edit_images(records)
    if any(word in normalized for word in ["stat", "percentage", "discard", "cleaned", "updated"]):
        return manual_cleanup_statistics(records)
    return "\n\n".join(
        [
            "I can answer these annotation questions:",
            "1. manual cleanup statistics and percentages",
            "2. top images with the most manual edits, with original-vs-updated comparison where available",
            "3. most recent annotation edits",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask annotation-cleanup questions over SAM-3 JSON files.")
    parser.add_argument("question", nargs="*", help="Question to answer.")
    parser.add_argument("--annotation-dir", type=Path, default=DEFAULT_ANNOTATION_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    question = " ".join(args.question).strip()
    if not question:
        question = "show me the statistics of manual cleanup"
    print(answer_question(question, args.annotation_dir))


if __name__ == "__main__":
    main()
