import argparse
import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


DATA_ANNOTATOR_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = DATA_ANNOTATOR_DIR / "sam3_box_dataset"

WINDOW_NAME = "SAM-3 Annotation Cleanup"
MANUAL_SOURCE = "manual"
PANEL_HEIGHT = 118
MIN_BOX_SIZE = 4
HANDLE_SIZE = 7
SCREEN_WIDTH_RATIO = 0.8
SCREEN_HEIGHT_RATIO = 0.8
FALLBACK_SCREEN_SIZE = (1600, 1075)
CLASS_ABBREVIATIONS = {
    "door": "dr",
    "window": "wd",
    "garage window": "gwd",
    "garage door": "gd",
}
CLASS_COLORS = [
    (0, 180, 255),
    (80, 220, 90),
    (255, 120, 70),
    (220, 110, 255),
    (80, 220, 220),
    (230, 210, 80),
    (255, 100, 160),
    (170, 170, 255),
]


def get_screen_size() -> tuple[int, int]:
    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        width = root.winfo_screenwidth()
        height = root.winfo_screenheight()
        root.destroy()
        return width, height
    except Exception:
        return FALLBACK_SCREEN_SIZE


def abbreviate_class_name(class_name: str) -> str:
    normalized = class_name.strip().lower()
    if normalized in CLASS_ABBREVIATIONS:
        return CLASS_ABBREVIATIONS[normalized]
    parts = [part for part in normalized.replace("_", " ").split(" ") if part]
    if not parts:
        return class_name
    return "".join(part[0] for part in parts)


def brighten_color(color: tuple[int, int, int], amount: int = 55) -> tuple[int, int, int]:
    return tuple(min(255, channel + amount) for channel in color)


@dataclass
class Button:
    label: str
    rect: tuple[int, int, int, int]
    action: str
    value: Any = None

    def contains(self, x: int, y: int) -> bool:
        x0, y0, x1, y1 = self.rect
        return x0 <= x <= x1 and y0 <= y <= y1


@dataclass
class AnnotationPair:
    image_path: Path
    annotation_path: Path


@dataclass
class DragState:
    box_index: int
    mode: str
    start_mouse: tuple[int, int]
    start_box: list[float]


class AnnotationCleanupApp:
    def __init__(self, dataset_dir: Path):
        self.dataset_dir = dataset_dir
        self.raw_dir = dataset_dir / "raw"
        self.annotation_dir = dataset_dir / "annotations"
        self.pairs = self.find_pairs()
        if not self.pairs:
            raise RuntimeError(f"No image/json pairs found under {dataset_dir}")

        self.index = 0
        self.record: dict[str, Any] = {}
        self.image_bgr: np.ndarray | None = None
        self.scale = 1.0
        self.offset = (0, 0)
        self.screen_width, self.screen_height = get_screen_size()
        self.max_canvas_width = max(640, int(self.screen_width * SCREEN_WIDTH_RATIO))
        self.max_canvas_height = max(480, int(self.screen_height * SCREEN_HEIGHT_RATIO))
        self.canvas_shape = (self.max_canvas_height, self.max_canvas_width)
        self.selected_box: int | None = None
        self.drag: DragState | None = None
        self.buttons: list[Button] = []
        self.dirty = False
        self.running = True
        self.classes: list[str] = []
        self.class_to_id: dict[str, int] = {}
        self.history: list[dict[str, Any]] = []
        self.history_index = 0

        self.load_current()

    def find_pairs(self) -> list[AnnotationPair]:
        pairs: list[AnnotationPair] = []
        for annotation_path in sorted(self.annotation_dir.glob("*.json")):
            try:
                record = json.loads(annotation_path.read_text())
            except json.JSONDecodeError:
                continue
            image_path = (self.annotation_dir / record.get("image_path", "")).resolve()
            if "frontal" not in str(image_path):
                continue
            if not image_path.exists():
                image_id = record.get("image_id", annotation_path.stem)
                candidates = list(self.raw_dir.glob(f"{image_id}.*"))
                if candidates:
                    image_path = candidates[0]
            if image_path.exists():
                pairs.append(AnnotationPair(image_path=image_path, annotation_path=annotation_path))
        return pairs

    def load_current(self) -> None:
        pair = self.pairs[self.index]
        self.record = json.loads(pair.annotation_path.read_text())
        self.ensure_schema()
        image = cv2.imread(str(pair.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not read image: {pair.image_path}")
        self.image_bgr = image
        self.selected_box = None
        self.drag = None
        self.dirty = False
        self.update_classes()
        self.reset_history()

    def ensure_schema(self) -> None:
        self.record.setdefault("status", "accepted")
        self.record.setdefault("split", "unassigned")
        self.record.setdefault("boxes", [])
        self.record.setdefault("review", {"reviewed": False, "notes": ""})
        self.record["review"].setdefault("reviewed", False)
        self.record["review"].setdefault("notes", "")
        self.record["review"].setdefault("manual_edited", False)
        self.record["review"].setdefault("last_edit_source", None)
        self.record["review"].setdefault("last_edit_action", None)
        for idx, box in enumerate(self.record["boxes"]):
            box.setdefault("id", f"box_{idx:04d}")
            box.setdefault("status", "accepted")
            box.setdefault("source", "manual")
            box.setdefault("score", None)

    def update_classes(self) -> None:
        prompts = self.record.get("prompts") or []
        classes = list(prompts)
        for box in self.record.get("boxes", []):
            name = box.get("class_name")
            if name and name not in classes:
                classes.append(name)
        if not classes:
            classes = ["object"]
        self.classes = classes
        self.class_to_id = {name: idx for idx, name in enumerate(classes)}

    def save_current(self) -> None:
        if not self.dirty:
            return
        pair = self.pairs[self.index]
        self.record["review"]["reviewed"] = True
        pair.annotation_path.write_text(json.dumps(self.record, indent=2) + "\n")
        self.dirty = False

    def mark_manual_edit(self, action: str) -> None:
        self.record.setdefault("review", {})
        self.record["review"]["reviewed"] = True
        self.record["review"]["manual_edited"] = True   
        self.record["review"]["last_edit_source"] = MANUAL_SOURCE
        self.record["review"]["last_edit_action"] = action
        self.record["annotation_source"] = MANUAL_SOURCE

    def reset_history(self) -> None:
        self.history = [deepcopy(self.record)]
        self.history_index = 0

    def commit_history(self, action: str) -> None:
        self.mark_manual_edit(action)
        if self.history_index < len(self.history) - 1:
            self.history = self.history[: self.history_index + 1]
        self.history.append(deepcopy(self.record))
        self.history_index = len(self.history) - 1
        self.dirty = True
        self.save_current()

    def restore_history(self, history_index: int, action: str) -> None:
        if not 0 <= history_index < len(self.history):
            return
        self.history_index = history_index
        self.record = deepcopy(self.history[self.history_index])
        self.ensure_schema()
        self.mark_manual_edit(action)
        self.history[self.history_index] = deepcopy(self.record)
        self.update_classes()
        if self.selected_box is not None and self.selected_box >= len(self.active_boxes()):
            self.selected_box = None
        self.drag = None
        self.dirty = True
        self.save_current()

    def undo(self) -> None:
        if self.history_index > 0:
            self.restore_history(self.history_index - 1, "undo")

    def redo(self) -> None:
        if self.history_index < len(self.history) - 1:
            self.restore_history(self.history_index + 1, "redo")

    def active_boxes(self) -> list[dict[str, Any]]:
        return self.record.get("boxes", [])

    def color_for_class(self, class_name: str) -> tuple[int, int, int]:
        class_id = self.class_to_id.get(class_name)
        if class_id is None:
            class_id = abs(hash(class_name))
        return CLASS_COLORS[class_id % len(CLASS_COLORS)]

    def image_to_screen(self, x: float, y: float) -> tuple[int, int]:
        ox, oy = self.offset
        return int(round(x * self.scale + ox)), int(round(y * self.scale + oy))

    def screen_to_image(self, x: int, y: int) -> tuple[float, float]:
        ox, oy = self.offset
        return (x - ox) / self.scale, (y - oy) / self.scale

    def clamp_box(self, box: list[float]) -> list[float]:
        assert self.image_bgr is not None
        h, w = self.image_bgr.shape[:2]
        x0, y0, x1, y1 = box
        x0 = max(0.0, min(float(w), x0))
        x1 = max(0.0, min(float(w), x1))
        y0 = max(0.0, min(float(h), y0))
        y1 = max(0.0, min(float(h), y1))
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        if x1 - x0 < MIN_BOX_SIZE:
            x1 = min(float(w), x0 + MIN_BOX_SIZE)
        if y1 - y0 < MIN_BOX_SIZE:
            y1 = min(float(h), y0 + MIN_BOX_SIZE)
        return [x0, y0, x1, y1]

    def draw_button(
        self,
        canvas: np.ndarray,
        label: str,
        rect: tuple[int, int, int, int],
        action: str,
        value: Any = None,
        active: bool = False,
    ) -> None:
        button = Button(label=label, rect=rect, action=action, value=value)
        self.buttons.append(button)
        x0, y0, x1, y1 = rect
        bg = (70, 120, 70) if active else (58, 58, 58)
        border = (70, 220, 70) if active else (150, 150, 150)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), bg, -1)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), border, 1)
        cv2.putText(
            canvas,
            label,
            (x0 + 10, y0 + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (245, 245, 245),
            1,
            cv2.LINE_AA,
        )

    def render(self) -> np.ndarray:
        assert self.image_bgr is not None
        image_h, image_w = self.image_bgr.shape[:2]
        max_w = self.max_canvas_width
        max_h = self.max_canvas_height - PANEL_HEIGHT
        self.scale = min(max_w / image_w, max_h / image_h)
        view_w = int(round(image_w * self.scale))
        view_h = int(round(image_h * self.scale))
        self.offset = ((max_w - view_w) // 2, 0)
        self.canvas_shape = (view_h + PANEL_HEIGHT, max_w)

        canvas = np.full((view_h + PANEL_HEIGHT, max_w, 3), 32, dtype=np.uint8)
        resized = cv2.resize(self.image_bgr, (view_w, view_h), interpolation=cv2.INTER_AREA)
        ox, oy = self.offset
        canvas[oy : oy + view_h, ox : ox + view_w] = resized

        if self.record.get("status") == "rejected":
            overlay = canvas[:view_h].copy()
            overlay[:] = (20, 20, 120)
            canvas[:view_h] = cv2.addWeighted(canvas[:view_h], 0.55, overlay, 0.45, 0)
            cv2.putText(
                canvas,
                "IMAGE DISCARDED",
                (ox + 20, oy + 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (255, 255, 255),
                3,
                cv2.LINE_AA,
            )

        self.draw_boxes(canvas)
        self.draw_panel(canvas, view_h)
        return canvas

    def draw_boxes(self, canvas: np.ndarray) -> None:
        for idx, box in enumerate(self.active_boxes()):
            if box.get("status") != "accepted":
                continue
            x0, y0, x1, y1 = box["bbox_xyxy"]
            sx0, sy0 = self.image_to_screen(x0, y0)
            sx1, sy1 = self.image_to_screen(x1, y1)
            selected = idx == self.selected_box
            color = self.color_for_class(box.get("class_name", "object"))
            if selected:
                color = brighten_color(color)
            thickness = 3 if selected else 2
            cv2.rectangle(canvas, (sx0, sy0), (sx1, sy1), color, thickness)

            label = abbreviate_class_name(box.get("class_name", "object"))
            cv2.putText(
                canvas,
                label,
                (sx0, max(18, sy0 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

            for hx, hy in self.handle_points_for_box(box):
                cv2.rectangle(
                    canvas,
                    (hx - HANDLE_SIZE, hy - HANDLE_SIZE),
                    (hx + HANDLE_SIZE, hy + HANDLE_SIZE),
                    color,
                    1,
                )

    def draw_panel(self, canvas: np.ndarray, view_h: int) -> None:
        self.buttons = []
        panel_y = view_h
        cv2.rectangle(canvas, (0, panel_y), (canvas.shape[1], canvas.shape[0]), (42, 42, 42), -1)

        pair = self.pairs[self.index]
        status = self.record.get("status", "accepted")
        title = f"{self.index + 1}/{len(self.pairs)}  {pair.image_path.name}  [{status}]"
        cv2.putText(
            canvas,
            title,
            (18, panel_y + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

        discard_label = "Restore" if status == "rejected" else "Discard"
        self.draw_button(canvas, discard_label, (18, panel_y + 42, 126, panel_y + 82), "toggle_discard")
        self.draw_button(canvas, "Add Box", (142, panel_y + 42, 250, panel_y + 82), "add_box")
        self.draw_button(canvas, "Undo", (266, panel_y + 42, 344, panel_y + 82), "undo", active=self.history_index > 0)
        self.draw_button(
            canvas,
            "Redo",
            (360, panel_y + 42, 438, panel_y + 82),
            "redo",
            active=self.history_index < len(self.history) - 1,
        )
        self.draw_button(canvas, "Prev", (454, panel_y + 42, 532, panel_y + 82), "prev")
        self.draw_button(canvas, "Next", (548, panel_y + 42, 626, panel_y + 82), "next")

        x = 656
        selected_class = None
        if self.selected_box is not None and self.selected_box < len(self.active_boxes()):
            selected_class = self.active_boxes()[self.selected_box].get("class_name")
        for class_name in self.classes:
            width = max(90, 18 + 10 * len(class_name))
            if x + width > canvas.shape[1] - 10:
                break
            self.draw_button(
                canvas,
                class_name,
                (x, panel_y + 42, x + width, panel_y + 82),
                "set_class",
                class_name,
                active=class_name == selected_class,
            )
            x += width + 10

        hint = "Keys: n/right next, p/left prev, u/Ctrl+Z undo, r/Shift+Z redo, delete remove, q quit"
        cv2.putText(
            canvas,
            hint,
            (18, panel_y + 106),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (190, 190, 190),
            1,
            cv2.LINE_AA,
        )

    def handle_points_for_box(self, box: dict[str, Any]) -> list[tuple[int, int]]:
        x0, y0, x1, y1 = box["bbox_xyxy"]
        corners = [
            self.image_to_screen(x0, y0),
            self.image_to_screen(x1, y0),
            self.image_to_screen(x0, y1),
            self.image_to_screen(x1, y1),
        ]
        center = self.image_to_screen((x0 + x1) / 2, (y0 + y1) / 2)
        return corners + [center]

    def hit_test_handle(self, x: int, y: int) -> tuple[int | None, str | None]:
        names = ["tl", "tr", "bl", "br", "move"]
        for idx in reversed(range(len(self.active_boxes()))):
            box = self.active_boxes()[idx]
            if box.get("status") != "accepted":
                continue
            for handle_name, (hx, hy) in zip(names, self.handle_points_for_box(box)):
                if abs(x - hx) <= HANDLE_SIZE + 2 and abs(y - hy) <= HANDLE_SIZE + 2:
                    return idx, handle_name
        return None, None

    def hit_test_box(self, x: int, y: int) -> int | None:
        ix, iy = self.screen_to_image(x, y)
        for idx in reversed(range(len(self.active_boxes()))):
            box = self.active_boxes()[idx]
            if box.get("status") != "accepted":
                continue
            x0, y0, x1, y1 = box["bbox_xyxy"]
            if x0 <= ix <= x1 and y0 <= iy <= y1:
                return idx
        return None

    def on_mouse(self, event: int, x: int, y: int, flags: int, param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            for button in self.buttons:
                if button.contains(x, y):
                    self.handle_button(button)
                    return

            box_idx, mode = self.hit_test_handle(x, y)
            if box_idx is not None and mode is not None:
                self.selected_box = box_idx
                self.drag = DragState(
                    box_index=box_idx,
                    mode=mode,
                    start_mouse=(x, y),
                    start_box=list(self.active_boxes()[box_idx]["bbox_xyxy"]),
                )
                return

            self.selected_box = self.hit_test_box(x, y)

        elif event == cv2.EVENT_MOUSEMOVE and self.drag is not None:
            self.update_drag(x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            if self.drag is not None:
                self.update_drag(x, y)
                self.drag = None
                if self.dirty:
                    self.commit_history("modify_box")

    def update_drag(self, x: int, y: int) -> None:
        if self.drag is None:
            return
        boxes = self.active_boxes()
        if self.drag.box_index >= len(boxes):
            return

        start_x, start_y = self.drag.start_mouse
        dx = (x - start_x) / self.scale
        dy = (y - start_y) / self.scale
        x0, y0, x1, y1 = self.drag.start_box
        mode = self.drag.mode

        if mode == "move":
            new_box = [x0 + dx, y0 + dy, x1 + dx, y1 + dy]
            width = x1 - x0
            height = y1 - y0
            new_box = self.clamp_box(new_box)
            if new_box[2] - new_box[0] < width:
                new_box[2] = min(float(self.image_bgr.shape[1]), new_box[0] + width)
            if new_box[3] - new_box[1] < height:
                new_box[3] = min(float(self.image_bgr.shape[0]), new_box[1] + height)
        elif mode == "tl":
            new_box = [x0 + dx, y0 + dy, x1, y1]
        elif mode == "tr":
            new_box = [x0, y0 + dy, x1 + dx, y1]
        elif mode == "bl":
            new_box = [x0 + dx, y0, x1, y1 + dy]
        else:
            new_box = [x0, y0, x1 + dx, y1 + dy]

        clamped_box = self.clamp_box(new_box)
        if boxes[self.drag.box_index]["bbox_xyxy"] != clamped_box:
            boxes[self.drag.box_index]["bbox_xyxy"] = clamped_box
            boxes[self.drag.box_index]["source"] = MANUAL_SOURCE
            self.dirty = True

    def handle_button(self, button: Button) -> None:
        if button.action == "toggle_discard":
            self.toggle_discard()
        elif button.action == "add_box":
            self.add_box()
        elif button.action == "undo":
            self.undo()
        elif button.action == "redo":
            self.redo()
        elif button.action == "prev":
            self.goto(self.index - 1)
        elif button.action == "next":
            self.goto(self.index + 1)
        elif button.action == "set_class":
            self.set_selected_class(button.value)

    def toggle_discard(self) -> None:
        if self.record.get("status") == "rejected":
            self.record["status"] = "accepted"
            action = "restore_image"
        else:
            self.record["status"] = "rejected"
            action = "discard_image"
        self.record["status_source"] = MANUAL_SOURCE
        self.dirty = True
        self.commit_history(action)

    def add_box(self) -> None:
        assert self.image_bgr is not None
        h, w = self.image_bgr.shape[:2]
        box_w = max(40, int(w * 0.18))
        box_h = max(40, int(h * 0.18))
        x0 = (w - box_w) / 2
        y0 = (h - box_h) / 2
        class_name = self.classes[0]
        new_box = {
            "id": f"box_{len(self.active_boxes()):04d}",
            "class_name": class_name,
            "class_id": self.class_to_id.get(class_name, 0),
            "bbox_xyxy": [x0, y0, x0 + box_w, y0 + box_h],
            "score": None,
            "prompt": class_name,
            "source": MANUAL_SOURCE,
            "status": "accepted",
        }
        self.active_boxes().append(new_box)
        self.selected_box = len(self.active_boxes()) - 1
        self.dirty = True
        self.commit_history("add_box")

    def set_selected_class(self, class_name: str) -> None:
        if self.selected_box is None:
            return
        boxes = self.active_boxes()
        if self.selected_box >= len(boxes):
            return
        if boxes[self.selected_box].get("class_name") == class_name:
            return
        boxes[self.selected_box]["class_name"] = class_name
        boxes[self.selected_box]["class_id"] = self.class_to_id.get(class_name, 0)
        boxes[self.selected_box]["prompt"] = class_name
        boxes[self.selected_box]["source"] = MANUAL_SOURCE
        self.dirty = True
        self.commit_history("change_class")

    def delete_selected_box(self) -> None:
        if self.selected_box is None:
            return
        boxes = self.active_boxes()
        if self.selected_box >= len(boxes):
            return
        boxes[self.selected_box]["status"] = "rejected"
        boxes[self.selected_box]["source"] = MANUAL_SOURCE
        self.selected_box = None
        self.dirty = True
        self.commit_history("delete_box")

    def goto(self, next_index: int) -> None:
        next_index = max(0, min(len(self.pairs) - 1, next_index))
        if next_index == self.index:
            return
        self.save_current()
        self.index = next_index
        self.load_current()

    def handle_key(self, key: int) -> None:
        if key in (ord("q"), 27):
            self.save_current()
            self.running = False
        elif key in (ord("n"), 83, 2555904):
            self.goto(self.index + 1)
        elif key in (ord("p"), 81, 2424832):
            self.goto(self.index - 1)
        elif key == ord("d"):
            self.toggle_discard()
        elif key == ord("a"):
            self.add_box()
        elif key in (8, 127, 3014656):
            self.delete_selected_box()
        elif key in (ord("u"), 26):
            self.undo()
        elif key in (ord("r"), ord("Z"), 25):
            self.redo()

    def run(self) -> None:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW_NAME, self.on_mouse)
        while self.running:
            canvas = self.render()
            cv2.imshow(WINDOW_NAME, canvas)
            key = cv2.waitKey(20) & 0xFFFFFFFF
            if key != 0xFFFFFFFF:
                self.handle_key(key)
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactively clean SAM-3 box annotations.")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help="Dataset directory containing raw/ and annotations/.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    app = AnnotationCleanupApp(args.dataset_dir)
    app.run()


if __name__ == "__main__":
    main()
