"""YOLOv8 detection wrapper for Hailo NMS-on-chip output."""
from __future__ import annotations
import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Optional
from .hailo_inference import HailoModel

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float
    class_id: int
    class_name: str


def letterbox(img: np.ndarray, target_hw: tuple) -> tuple:
    """Resize keeping aspect ratio, pad with 114."""
    h, w = img.shape[:2]
    th, tw = target_hw
    s = min(tw / w, th / h)
    nw, nh = int(round(w * s)), int(round(h * s))
    resized = cv2.resize(img, (nw, nh))
    out = np.full((th, tw, 3), 114, dtype=np.uint8)
    px, py = (tw - nw) // 2, (th - nh) // 2
    out[py:py + nh, px:px + nw] = resized
    return out, s, px, py


class YOLOv8Detector:
    def __init__(self, hef_path: str, score_thresh: float = 0.5,
                 iou_thresh: float = 0.45):
        self.model = HailoModel(hef_path)
        self.score_thresh = score_thresh
        self.iou_thresh = iou_thresh
        self.in_h, self.in_w = self.model.input_shape[0], self.model.input_shape[1]

    def detect(self, frame_bgr: np.ndarray,
               score_thresh: Optional[float] = None,
               iou_thresh: Optional[float] = None) -> List[Detection]:
        thresh = score_thresh if score_thresh is not None else self.score_thresh
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inp, s, px, py = letterbox(rgb, (self.in_h, self.in_w))
        out = self.model.infer(inp)

        raw = next(iter(out.values()))
        H, W = frame_bgr.shape[:2]
        detections: List[Detection] = []

        if isinstance(raw, list):
            # NMS-on-chip: list[batch][class] -> ndarray(N, 5)
            batch0 = raw[0]
            for cls_id, cls_arr in enumerate(batch0):
                arr = np.asarray(cls_arr)
                if arr.size == 0:
                    continue
                for row in arr:
                    score = float(row[4])
                    if score < thresh:
                        continue
                    y1, x1, y2, x2 = row[:4]
                    x1 = (x1 * self.in_w - px) / s
                    x2 = (x2 * self.in_w - px) / s
                    y1 = (y1 * self.in_h - py) / s
                    y2 = (y2 * self.in_h - py) / s
                    detections.append(Detection(
                        x1=int(max(0, x1)), y1=int(max(0, y1)),
                        x2=int(min(W - 1, x2)), y2=int(min(H - 1, y2)),
                        score=score, class_id=cls_id,
                        class_name=COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id),
                    ))
        else:
            arr = np.asarray(raw)
            if arr.ndim == 4:
                arr = arr[0]
            for cls_id in range(arr.shape[0]):
                cls_rows = arr[cls_id]
                if cls_rows.size == 0:
                    continue
                for row in cls_rows:
                    score = float(row[4])
                    if score < thresh:
                        continue
                    y1, x1, y2, x2 = row[:4]
                    x1 = (x1 * self.in_w - px) / s
                    x2 = (x2 * self.in_w - px) / s
                    y1 = (y1 * self.in_h - py) / s
                    y2 = (y2 * self.in_h - py) / s
                    detections.append(Detection(
                        x1=int(max(0, x1)), y1=int(max(0, y1)),
                        x2=int(min(W - 1, x2)), y2=int(min(H - 1, y2)),
                        score=score, class_id=cls_id,
                        class_name=COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else str(cls_id),
                    ))

        return detections


def draw_detections(frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
    """Draw bounding boxes and labels on frame."""
    out = frame.copy()
    for det in detections:
        color = _class_color(det.class_id)
        cv2.rectangle(out, (det.x1, det.y1), (det.x2, det.y2), color, 2)
        label = f"{det.class_name} {det.score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (det.x1, det.y1 - th - 4), (det.x1 + tw, det.y1), color, -1)
        cv2.putText(out, label, (det.x1, det.y1 - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return out


def _class_color(class_id: int) -> tuple:
    np.random.seed(class_id)
    return tuple(int(c) for c in np.random.randint(80, 255, 3))
