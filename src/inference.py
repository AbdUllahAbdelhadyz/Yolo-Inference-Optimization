"""Shared preprocessing/postprocessing contract and GPU inference backends.

Shared Tensor Contract (PyTorch, ONNX Runtime, and TensorRT):
    - Input tensor:
        * Shape  : (1, 3, 640, 640)  [NCHW: batch=1, RGB channels=3, height=640, width=640]
        * Dtype  : numpy.float32 normalized to [0.0, 1.0] (uint8 / 255.0)
        * Layout : C-contiguous in memory
        * Resize : Aspect-ratio-preserving centered letterbox (cv2.INTER_LINEAR) with
                   constant (114, 114, 114) padding
    - Raw output tensor (YOLOv8n COCO-80 detection head):
        * Shape  : (1, 84, 8400)  [batch=1, 4 box coords (cx, cy, w, h) in 640x640
                   letterbox pixels + 80 post-sigmoid class probabilities, 8400 anchors]
        * Dtype  : numpy.float32 with finite values
    - Decoded output (`Detection`):
        * bbox_xyxy  : [x1, y1, x2, y2] in original image pixel coordinates, clipped to
                       [0, orig_width] x [0, orig_height]
        * confidence : float in [0.0, 1.0]
        * class_id   : int in [0, 79]
        * class_name : str from official 80-class COCO mapping

IMPORTANT: Top-level imports intentionally exclude `torch` and `ultralytics` so
ONNX Runtime and TensorRT worker processes can import and run shared preprocessing and
postprocessing with zero PyTorch memory or dependency coupling.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import copy
import ctypes
import gc
import json
import logging
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src import utils

OFFICIAL_YOLOV8N_URL = "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt"
OFFICIAL_YOLOV8N_RELEASE = "v8.2.0"
OFFICIAL_YOLOV8N_LICENSE = "GNU AGPL-3.0 (https://github.com/ultralytics/ultralytics/blob/main/LICENSE)"

OFFICIAL_COCO128_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
OFFICIAL_COCO128_LICENSE = (
    "COCO Consortium Terms of Use / CC BY 4.0 annotations & individual Flickr image licenses; "
    "COCO128 subset packaged by Ultralytics (https://www.kaggle.com/ultralytics/coco128)"
)

SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")

DEFAULT_INPUT_SIZE: tuple[int, int] = (640, 640)  # (height, width)
DEFAULT_CONF_THRESHOLD: float = 0.25
DEFAULT_IOU_THRESHOLD: float = 0.45
DEFAULT_MAX_DETECTIONS: int = 300
NMS_CLASS_OFFSET_PX: float = 7680.0
MAX_NMS_CANDIDATES: int = 30000

COCO_CLASSES: tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)


@dataclass(frozen=True)
class LetterboxMetadata:
    """Geometric transformation parameters required to restore letterboxed boxes."""

    orig_height: int
    orig_width: int
    target_height: int
    target_width: int
    scale_ratio: float
    unpad_width: int
    unpad_height: int
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int


@dataclass(frozen=True)
class Detection:
    """Standardized single-object detection output shared across all backends."""

    bbox_xyxy: list[float]
    confidence: float
    class_id: int
    class_name: str


# ============================================================================
# 1. Shared Preprocessing (OpenCV + NumPy, PyTorch-independent)
# ============================================================================


def collect_image_paths(source: Path) -> list[Path]:
    """Resolve and validate an input image file or directory of images."""
    resolved = source.expanduser().resolve()
    if not resolved.exists():
        raise FileNotFoundError(
            f"Input source `{resolved}` does not exist. "
            "Why: The specified file or directory path is missing or misspelled. "
            "Next: Provide a valid image file or directory path via `--source`."
        )

    if resolved.is_file():
        if resolved.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ValueError(
                f"Unsupported image extension `{resolved.suffix}` for `{resolved}`. "
                f"Why: Supported formats are {', '.join(SUPPORTED_IMAGE_EXTENSIONS)}. "
                "Next: Convert or select an image in a supported format."
            )
        return [resolved]

    if resolved.is_dir():
        images = sorted(
            p for p in resolved.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        if not images:
            raise ValueError(
                f"No supported images found in directory `{resolved}`. "
                f"Why: Directory contains no files ending in {', '.join(SUPPORTED_IMAGE_EXTENSIONS)}. "
                "Next: Point `--source` to a directory containing valid image files."
            )
        return images

    raise ValueError(f"Input source `{resolved}` is neither a regular file nor a directory.")


def load_image_bgr(image_path: Path) -> np.ndarray:
    """Load and validate a 3-channel BGR uint8 image using OpenCV.

    Uses `np.fromfile` + `cv2.imdecode` so Windows paths containing spaces or
    non-ASCII characters decode reliably.
    """
    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image file `{image_path}` was not found. "
            "Why: File does not exist at the specified location. "
            "Next: Verify the file path and permissions."
        )

    file_size = image_path.stat().st_size
    if file_size == 0:
        raise ValueError(
            f"Image file `{image_path}` is empty (0 bytes). "
            "Why: File is corrupt or incomplete. "
            "Next: Replace or re-download the image file."
        )

    raw_bytes = np.fromfile(str(image_path), dtype=np.uint8)
    image_bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(
            f"OpenCV failed to decode `{image_path}` as a 3-channel color image. "
            "Why: File content is corrupt or not a valid encoded image. "
            "Next: Inspect or replace the image file."
        )
    if image_bgr.shape[0] <= 0 or image_bgr.shape[1] <= 0:
        raise ValueError(f"Decoded image `{image_path}` has invalid dimensions {image_bgr.shape}.")
    return image_bgr


def validate_image_array(image_bgr: np.ndarray) -> None:
    """Validate an in-memory BGR image array before preprocessing."""
    if not isinstance(image_bgr, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray for image, got {type(image_bgr).__name__}.")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"Expected 3-channel HWC image (H, W, 3), got shape {image_bgr.shape}.")
    if image_bgr.shape[0] <= 0 or image_bgr.shape[1] <= 0:
        raise ValueError(f"Image height and width must be positive, got shape {image_bgr.shape}.")
    if image_bgr.dtype != np.uint8:
        raise ValueError(f"Expected uint8 image array, got dtype {image_bgr.dtype}.")


def letterbox_image(
    image_bgr: np.ndarray,
    target_size: tuple[int, int] = DEFAULT_INPUT_SIZE,
    pad_color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, LetterboxMetadata]:
    """Resize and pad an image to fixed `(target_h, target_w)` preserving aspect ratio.

    Matches Ultralytics `LetterBox(new_shape=target_size, auto=False, scaleup=True, center=True)`
    border rounding (`round(d - 0.1)` / `round(d + 0.1)`) so fixed-shape tensor inputs across
    PyTorch, ONNX Runtime, and TensorRT are geometrically identical.
    """
    validate_image_array(image_bgr)
    target_h, target_w = int(target_size[0]), int(target_size[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"Target input size must be positive, got {target_size}.")

    orig_h, orig_w = int(image_bgr.shape[0]), int(image_bgr.shape[1])
    scale_ratio = min(target_h / orig_h, target_w / orig_w)

    unpad_w = int(round(orig_w * scale_ratio))
    unpad_h = int(round(orig_h * scale_ratio))

    dw = (target_w - unpad_w) / 2.0
    dh = (target_h - unpad_h) / 2.0

    if (orig_w, orig_h) != (unpad_w, unpad_h):
        resized = cv2.resize(image_bgr, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image_bgr

    pad_top = int(round(dh - 0.1))
    pad_bottom = int(round(dh + 0.1))
    pad_left = int(round(dw - 0.1))
    pad_right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        cv2.BORDER_CONSTANT,
        value=pad_color,
    )

    metadata = LetterboxMetadata(
        orig_height=orig_h,
        orig_width=orig_w,
        target_height=target_h,
        target_width=target_w,
        scale_ratio=scale_ratio,
        unpad_width=unpad_w,
        unpad_height=unpad_h,
        pad_left=pad_left,
        pad_top=pad_top,
        pad_right=pad_right,
        pad_bottom=pad_bottom,
    )
    return padded, metadata


def preprocess_array(
    image_bgr: np.ndarray,
    target_size: tuple[int, int] = DEFAULT_INPUT_SIZE,
) -> tuple[np.ndarray, LetterboxMetadata]:
    """Convert a BGR uint8 image into a contiguous `(1, 3, H, W)` RGB FP32 `[0, 1]` tensor."""
    letterboxed_bgr, metadata = letterbox_image(image_bgr, target_size=target_size)
    rgb_chw = letterboxed_bgr[..., ::-1].transpose(2, 0, 1)
    nchw_fp32 = np.ascontiguousarray(rgb_chw[np.newaxis, ...], dtype=np.float32)
    nchw_fp32 /= np.float32(255.0)
    return nchw_fp32, metadata


def preprocess_image(
    image_path: Path,
    target_size: tuple[int, int] = DEFAULT_INPUT_SIZE,
) -> tuple[np.ndarray, np.ndarray, LetterboxMetadata]:
    """Load an image from disk and return `(orig_bgr, input_tensor_nchw_fp32, metadata)`."""
    orig_bgr = load_image_bgr(image_path)
    input_tensor, metadata = preprocess_array(orig_bgr, target_size=target_size)
    return orig_bgr, input_tensor, metadata


# ============================================================================
# 2. Shared Postprocessing (Pure NumPy, PyTorch-independent)
# ============================================================================


def validate_raw_output(
    raw_output: np.ndarray,
    expected_batch: int = 1,
    num_classes: int = len(COCO_CLASSES),
    expected_anchors: int | None = 8400,
) -> np.ndarray:
    """Validate raw YOLOv8 detection head output tensor `(1, 84, 8400)` FP32."""
    if not isinstance(raw_output, np.ndarray):
        raise TypeError(f"Expected numpy.ndarray for raw model output, got {type(raw_output).__name__}.")
    if raw_output.ndim != 3:
        raise ValueError(f"Expected 3D raw output tensor (B, 4+C, N), got shape {raw_output.shape}.")
    if raw_output.shape[0] != expected_batch:
        raise ValueError(f"Expected batch dimension {expected_batch}, got shape {raw_output.shape}.")
    expected_channels = 4 + num_classes
    if raw_output.shape[1] != expected_channels:
        raise ValueError(
            f"Expected {expected_channels} channels (4 box + {num_classes} classes), got {raw_output.shape[1]}."
        )
    if expected_anchors is not None and raw_output.shape[2] != expected_anchors:
        raise ValueError(f"Expected {expected_anchors} anchor predictions, got {raw_output.shape[2]}.")
    if raw_output.shape[2] <= 0:
        raise ValueError(f"Anchor dimension must be positive, got {raw_output.shape[2]}.")
    if not np.isfinite(raw_output).all():
        raise ValueError("Raw model output contains NaN or Inf values.")

    if raw_output.dtype != np.float32:
        return raw_output.astype(np.float32, copy=False)
    return raw_output


def xywh_to_xyxy(boxes_xywh: np.ndarray) -> np.ndarray:
    """Convert `[cx, cy, w, h]` boxes `(N, 4)` into `[x1, y1, x2, y2]` `(N, 4)`."""
    boxes_xyxy = np.empty_like(boxes_xywh, dtype=np.float32)
    half_w = boxes_xywh[:, 2] * np.float32(0.5)
    half_h = boxes_xywh[:, 3] * np.float32(0.5)
    boxes_xyxy[:, 0] = boxes_xywh[:, 0] - half_w
    boxes_xyxy[:, 1] = boxes_xywh[:, 1] - half_h
    boxes_xyxy[:, 2] = boxes_xywh[:, 0] + half_w
    boxes_xyxy[:, 3] = boxes_xywh[:, 1] + half_h
    return boxes_xyxy


def compute_box_iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Compute IoU between a single `[x1, y1, x2, y2]` box and an `(M, 4)` box array."""
    inter_x1 = np.maximum(box[0], boxes[:, 0])
    inter_y1 = np.maximum(box[1], boxes[:, 1])
    inter_x2 = np.minimum(box[2], boxes[:, 2])
    inter_y2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.maximum(np.float32(0.0), inter_x2 - inter_x1)
    inter_h = np.maximum(np.float32(0.0), inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_box = np.maximum(np.float32(0.0), box[2] - box[0]) * np.maximum(np.float32(0.0), box[3] - box[1])
    area_boxes = np.maximum(np.float32(0.0), boxes[:, 2] - boxes[:, 0]) * np.maximum(
        np.float32(0.0), boxes[:, 3] - boxes[:, 1]
    )
    union_area = area_box + area_boxes - inter_area
    return np.where(union_area > np.float32(0.0), inter_area / np.maximum(union_area, np.float32(1e-12)), np.float32(0.0))


def greedy_nms_numpy(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    max_detections: int = DEFAULT_MAX_DETECTIONS,
) -> np.ndarray:
    """Pure-NumPy greedy NMS matching `torchvision.ops.nms` suppression (`IoU > iou_threshold`)."""
    if boxes_xyxy.shape[0] == 0:
        return np.empty((0,), dtype=np.int64)

    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []

    while order.size > 0 and len(keep) < max_detections:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        remaining = order[1:]
        ious = compute_box_iou_one_to_many(boxes_xyxy[current], boxes_xyxy[remaining])
        order = remaining[ious <= iou_threshold]

    return np.asarray(keep, dtype=np.int64)


def restore_and_clip_boxes(boxes_xyxy: np.ndarray, metadata: LetterboxMetadata) -> np.ndarray:
    """Unpad, rescale, and clip letterboxed `xyxy` boxes back to original image dimensions.

    Matches Ultralytics `ops.scale_boxes` + `ops.clip_boxes`.
    """
    if boxes_xyxy.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float32)

    restored = boxes_xyxy.astype(np.float32, copy=True)
    gain = float(metadata.scale_ratio)
    pad_x = round((metadata.target_width - metadata.orig_width * gain) / 2.0 - 0.1)
    pad_y = round((metadata.target_height - metadata.orig_height * gain) / 2.0 - 0.1)

    restored[:, 0] = (restored[:, 0] - pad_x) / gain
    restored[:, 1] = (restored[:, 1] - pad_y) / gain
    restored[:, 2] = (restored[:, 2] - pad_x) / gain
    restored[:, 3] = (restored[:, 3] - pad_y) / gain

    np.clip(restored[:, 0], 0.0, float(metadata.orig_width), out=restored[:, 0])
    np.clip(restored[:, 2], 0.0, float(metadata.orig_width), out=restored[:, 2])
    np.clip(restored[:, 1], 0.0, float(metadata.orig_height), out=restored[:, 1])
    np.clip(restored[:, 3], 0.0, float(metadata.orig_height), out=restored[:, 3])
    return restored


def postprocess_predictions(
    raw_output: np.ndarray,
    metadata: LetterboxMetadata,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    max_detections: int = DEFAULT_MAX_DETECTIONS,
    class_names: tuple[str, ...] = COCO_CLASSES,
    expected_anchors: int | None = 8400,
) -> list[Detection]:
    """Decode raw `(1, 84, N)` YOLOv8 predictions into restored, clipped `Detection` objects."""
    if not (0.0 < conf_threshold <= 1.0):
        raise ValueError(f"conf_threshold must be in (0.0, 1.0], got {conf_threshold}.")
    if not (0.0 <= iou_threshold <= 1.0):
        raise ValueError(f"iou_threshold must be in [0.0, 1.0], got {iou_threshold}.")
    if max_detections < 1:
        raise ValueError(f"max_detections must be >= 1, got {max_detections}.")

    validated = validate_raw_output(
        raw_output,
        expected_batch=1,
        num_classes=len(class_names),
        expected_anchors=expected_anchors,
    )
    pred = validated[0]  # (84, N)
    class_probs = pred[4:, :]  # (80, N)
    max_probs = class_probs.max(axis=0)
    candidate_mask = max_probs > conf_threshold

    if not np.any(candidate_mask):
        return []

    cand_boxes_xywh = pred[:4, candidate_mask].T  # (K, 4)
    cand_cls_probs = class_probs[:, candidate_mask].T  # (K, 80)

    class_ids = np.argmax(cand_cls_probs, axis=1)
    confidences = cand_cls_probs[np.arange(class_ids.shape[0]), class_ids]

    # Secondary guard for floating-point edge cases
    keep_conf = confidences > conf_threshold
    if not np.any(keep_conf):
        return []
    cand_boxes_xywh = cand_boxes_xywh[keep_conf]
    class_ids = class_ids[keep_conf]
    confidences = confidences[keep_conf]

    boxes_xyxy = xywh_to_xyxy(cand_boxes_xywh)

    if confidences.shape[0] > MAX_NMS_CANDIDATES:
        top_idx = np.argsort(-confidences, kind="stable")[:MAX_NMS_CANDIDATES]
        boxes_xyxy = boxes_xyxy[top_idx]
        confidences = confidences[top_idx]
        class_ids = class_ids[top_idx]

    class_offsets = class_ids.astype(np.float32) * np.float32(NMS_CLASS_OFFSET_PX)
    offset_boxes = boxes_xyxy + class_offsets[:, np.newaxis]

    kept_idx = greedy_nms_numpy(
        offset_boxes,
        confidences,
        iou_threshold=iou_threshold,
        max_detections=max_detections,
    )

    restored_boxes = restore_and_clip_boxes(boxes_xyxy[kept_idx], metadata)

    detections: list[Detection] = []
    for box, idx in zip(restored_boxes, kept_idx):
        cls_id = int(class_ids[idx])
        detections.append(
            Detection(
                bbox_xyxy=[round(float(box[0]), 3), round(float(box[1]), 3), round(float(box[2]), 3), round(float(box[3]), 3)],
                confidence=round(float(confidences[idx]), 6),
                class_id=cls_id,
                class_name=class_names[cls_id],
            )
        )
    return detections


# ============================================================================
# 3. Visualization & Structured Prediction Output (OpenCV, PyTorch-independent)
# ============================================================================


def _class_color_bgr(class_id: int) -> tuple[int, int, int]:
    """Generate a deterministic, high-contrast BGR color for a class index."""
    palette: tuple[tuple[int, int, int], ...] = (
        (56, 56, 255),
        (151, 157, 255),
        (31, 112, 255),
        (29, 178, 255),
        (49, 210, 207),
        (10, 249, 72),
        (23, 204, 146),
        (134, 219, 61),
        (52, 147, 26),
        (187, 212, 0),
        (168, 153, 44),
        (255, 194, 0),
        (147, 69, 52),
        (255, 115, 100),
        (236, 24, 0),
        (255, 56, 132),
    )
    return palette[class_id % len(palette)]


def annotate_image(image_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Render bounding boxes, class labels, and confidence scores onto a copy of `image_bgr`."""
    validate_image_array(image_bgr)
    canvas = image_bgr.copy()
    line_thickness = max(2, int(round(min(canvas.shape[:2]) / 320)))
    font_scale = max(0.45, line_thickness * 0.28)

    for det in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in det.bbox_xyxy)
        color = _class_color_bgr(det.class_id)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness=line_thickness, lineType=cv2.LINE_AA)

        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, line_thickness - 1))
        label_x1 = max(0, min(x1, canvas.shape[1] - tw - 8))
        label_x2 = min(canvas.shape[1], label_x1 + tw + 8)
        label_y1 = max(0, y1 - th - baseline - 6)
        label_y2 = label_y1 + th + baseline + 6

        cv2.rectangle(canvas, (label_x1, label_y1), (label_x2, label_y2), color, thickness=-1)
        cv2.putText(
            canvas,
            label,
            (label_x1 + 4, label_y2 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness=max(1, line_thickness - 1),
            lineType=cv2.LINE_AA,
        )
    return canvas


def save_image_bgr(image_bgr: np.ndarray, output_path: Path) -> None:
    """Encode and save a BGR image reliably across Windows paths containing spaces/Unicode."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ext = output_path.suffix.lower() or ".jpg"
    ok, encoded = cv2.imencode(ext, image_bgr)
    if not ok:
        raise RuntimeError(f"OpenCV failed to encode annotated image `{output_path}`.")
    encoded.tofile(str(output_path))


# ============================================================================
# 4. Official Pretrained Model & Public Test Dataset Acquisition
# ============================================================================


def _verify_pytorch_checkpoint(weights_path: Path) -> dict[str, Any]:
    """Verify `yolov8n.pt` is a readable PyTorch checkpoint without modifying it."""
    utils.configure_local_runtime_dirs()
    import torch

    if not weights_path.is_file() or weights_path.stat().st_size < 1_000_000:
        raise ValueError(f"Model file `{weights_path}` is missing or truncated (< 1 MB).")

    ckpt = torch.load(str(weights_path), map_location="cpu")
    if not isinstance(ckpt, dict) or "model" not in ckpt:
        raise ValueError(f"Checkpoint `{weights_path}` does not contain an Ultralytics `model` entry.")

    model_obj = ckpt["model"]
    names = getattr(model_obj, "names", None)
    num_classes = len(names) if names is not None else None
    del ckpt, model_obj
    return {"num_classes": num_classes}


def ensure_yolov8n_weights(
    models_dir: Path | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Acquire or reuse official pretrained `models/yolov8n.pt` and record provenance."""
    log = logger or utils.configure_logging()
    target_dir = (models_dir or (utils.get_repo_root() / "models")).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    weights_path = target_dir / "yolov8n.pt"
    metadata_path = target_dir / "yolov8n_metadata.json"

    reused_existing = False
    if weights_path.is_file():
        try:
            ckpt_info = _verify_pytorch_checkpoint(weights_path)
            sha256_hex = utils.compute_sha256(weights_path)
            reused_existing = True
            log.info("Reusing verified existing model checkpoint: %s (SHA-256: %s)", weights_path, sha256_hex[:16])
        except Exception as exc:
            log.warning("Existing `%s` failed validation (%s); re-downloading clean copy...", weights_path, exc)
            weights_path.unlink(missing_ok=True)

    if not reused_existing:
        log.info("Downloading official pretrained YOLOv8n weights from `%s`...", OFFICIAL_YOLOV8N_URL)
        sha256_hex = utils.download_file_atomic(
            url=OFFICIAL_YOLOV8N_URL,
            destination=weights_path,
            min_bytes=5_000_000,
            timeout_sec=180,
            required_disk_mb=50.0,
        )
        ckpt_info = _verify_pytorch_checkpoint(weights_path)
        post_verify_sha = utils.compute_sha256(weights_path)
        if post_verify_sha != sha256_hex:
            raise RuntimeError("Model checkpoint SHA-256 changed unexpectedly during verification.")
        log.info("Downloaded and verified `%s` (SHA-256: %s).", weights_path, sha256_hex)

    size_bytes = weights_path.stat().st_size
    provenance = {
        "model_name": "yolov8n",
        "task": "detect",
        "weights_path": str(weights_path),
        "source_url": OFFICIAL_YOLOV8N_URL,
        "release_tag": OFFICIAL_YOLOV8N_RELEASE,
        "ultralytics_package_version": utils.get_installed_package_versions().get("ultralytics"),
        "file_size_bytes": size_bytes,
        "file_size_mb": round(size_bytes / (1024 * 1024), 3),
        "sha256": sha256_hex,
        "num_classes": ckpt_info.get("num_classes", 80),
        "license": OFFICIAL_YOLOV8N_LICENSE,
        "reused_existing": reused_existing,
    }
    prev_meta: dict[str, Any] = {}
    if metadata_path.is_file():
        try:
            prev_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            prev_meta = {}
    if provenance != prev_meta:
        metadata_path.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return provenance


def ensure_coco128_dataset(
    data_dir: Path | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Acquire or reuse official COCO128 test images + Ultralytics public visual samples."""
    log = logger or utils.configure_logging()
    target_data_dir = (data_dir or (utils.get_repo_root() / "data")).resolve()
    target_data_dir.mkdir(parents=True, exist_ok=True)

    coco128_root = target_data_dir / "coco128"
    coco128_images_dir = coco128_root / "images" / "train2017"
    samples_dir = target_data_dir / "samples"
    metadata_path = target_data_dir / "dataset_metadata.json"

    reused_existing = False
    archive_sha256: str | None = None
    prev_meta = {}
    if metadata_path.is_file():
        try:
            prev_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            archive_sha256 = prev_meta.get("coco128_zip_sha256")
        except (OSError, json.JSONDecodeError):
            archive_sha256 = None

    existing_imgs = (
        sorted(p for p in coco128_images_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS)
        if coco128_images_dir.is_dir()
        else []
    )

    if len(existing_imgs) >= 128:
        # Spot-check first and last image decode cleanly
        load_image_bgr(existing_imgs[0])
        load_image_bgr(existing_imgs[-1])
        reused_existing = True
        log.info("Reusing verified existing COCO128 dataset (%d images at `%s`).", len(existing_imgs), coco128_images_dir)
    else:
        temp_zip = target_data_dir / "coco128.zip"
        log.info("Downloading official COCO128 test dataset from `%s`...", OFFICIAL_COCO128_URL)
        archive_sha256 = utils.download_file_atomic(
            url=OFFICIAL_COCO128_URL,
            destination=temp_zip,
            min_bytes=5_000_000,
            timeout_sec=180,
            required_disk_mb=80.0,
        )
        try:
            if not zipfile.is_zipfile(temp_zip):
                raise RuntimeError(f"Downloaded file `{temp_zip}` is not a valid ZIP archive.")
            with zipfile.ZipFile(temp_zip, "r") as zf:
                bad_member = zf.testzip()
                if bad_member is not None:
                    raise RuntimeError(f"Corrupt ZIP entry `{bad_member}` detected in `{temp_zip}`.")
                zf.extractall(path=target_data_dir)
        finally:
            temp_zip.unlink(missing_ok=True)

        existing_imgs = sorted(
            p for p in coco128_images_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        if len(existing_imgs) < 128:
            raise RuntimeError(
                f"Expected 128 images in `{coco128_images_dir}`, found {len(existing_imgs)} after extraction."
            )
        log.info("Extracted and verified COCO128 (%d images).", len(existing_imgs))

    # Copy official Ultralytics public sample images (bus.jpg, zidane.jpg) preserving original names
    samples_dir.mkdir(parents=True, exist_ok=True)
    ultralytics_assets_dir = utils.get_site_packages_dir() / "ultralytics" / "assets"
    copied_samples: list[str] = []
    if ultralytics_assets_dir.is_dir():
        for asset_file in sorted(ultralytics_assets_dir.iterdir()):
            if asset_file.is_file() and asset_file.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS:
                dest_sample = samples_dir / asset_file.name
                if not dest_sample.is_file():
                    shutil.copy2(asset_file, dest_sample)
                copied_samples.append(dest_sample.name)

    total_bytes = sum(p.stat().st_size for p in existing_imgs)
    dataset_info = {
        "dataset_name": "COCO128",
        "source_url": OFFICIAL_COCO128_URL,
        "coco128_zip_sha256": archive_sha256,
        "images_dir": str(coco128_images_dir),
        "labels_dir": str(coco128_root / "labels" / "train2017"),
        "samples_dir": str(samples_dir),
        "public_sample_images": copied_samples,
        "image_count": len(existing_imgs),
        "total_images_size_mb": round(total_bytes / (1024 * 1024), 3),
        "license": OFFICIAL_COCO128_LICENSE,
        "usage_scope": "Functional smoke testing and baseline latency/consistency verification only.",
        "reused_existing": reused_existing,
    }
    if reused_existing and prev_meta.get("usage_scope"):
        dataset_info["usage_scope"] = prev_meta["usage_scope"]
    if dataset_info != prev_meta:
        metadata_path.write_text(json.dumps(dataset_info, indent=2), encoding="utf-8")
    return dataset_info


# ============================================================================
# 5. PyTorch FP32 GPU Inference Backend
# ============================================================================


class PyTorchBackend:
    """PyTorch FP32 GPU inference backend for YOLOv8 detection models.

    Enforces:
        - Explicit CUDA GPU execution (never silently falls back to CPU)
        - FP32 precision (`torch.float32`)
        - Batch size 1 and fixed `(1, 3, H, W)` input shape
        - `.eval()` mode with fused Conv+BN layers and `torch.inference_mode()`
        - Immutable on-disk `.pt` checkpoint verification (SHA-256 checked before/after load)
    """

    backend_name: str = "pytorch"

    def __init__(
        self,
        weights_path: Path,
        device: str = "cuda:0",
        input_size: tuple[int, int] = DEFAULT_INPUT_SIZE,
        precision: str = "fp32",
    ) -> None:
        if precision.lower() != "fp32":
            raise ValueError(
                f"PyTorch baseline requires `fp32` precision, got `{precision}`. "
                "Why: Pascal GP107 (SM 6.1) has a 1:64 FP16 throughput ratio and requires FP32 baseline. "
                "Next: Use `--precision fp32`."
            )

        self.weights_path = weights_path.expanduser().resolve()
        if not self.weights_path.is_file():
            raise FileNotFoundError(
                f"PyTorch weights file `{self.weights_path}` not found. "
                "Why: Checkpoint has not been downloaded or path is invalid. "
                "Next: Run `run_pipeline.bat --stage baseline` or verify `--weights`."
            )

        self.requested_device = device.strip().lower()
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.precision = "fp32"
        self.model: Any = None
        self.device: Any = None
        self._torch: Any = None
        self.load_time_ms: float = 0.0
        self.checkpoint_sha256: str = ""
        self.class_names: tuple[str, ...] = COCO_CLASSES

    def load(self) -> float:
        """Initialize CUDA device, load fused FP32 YOLOv8n model in eval mode, and return load_ms."""
        if self.model is not None:
            raise RuntimeError("PyTorchBackend is already loaded. Call close() before reloading.")
        utils.configure_local_runtime_dirs()
        import torch
        from ultralytics import YOLO

        self._torch = torch

        if self.requested_device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"Requested GPU device `{self.requested_device}`, but `torch.cuda.is_available()` is False. "
                    "Why: NVIDIA driver or CUDA 11.8 PyTorch runtime is unavailable. "
                    "Next: Check `nvidia-smi` and run `setup.bat` (silent CPU fallback is disabled)."
                )
            device_idx = 0
            if ":" in self.requested_device:
                try:
                    device_idx = int(self.requested_device.split(":", 1)[1])
                except ValueError as exc:
                    raise ValueError(f"Invalid CUDA device specification `{self.requested_device}`.") from exc
            if device_idx < 0 or device_idx >= torch.cuda.device_count():
                raise RuntimeError(
                    f"Requested CUDA device index {device_idx}, but only {torch.cuda.device_count()} GPU(s) detected."
                )
            free_bytes, _ = torch.cuda.mem_get_info(device_idx)
            free_mb = free_bytes / (1024 * 1024)
            if free_mb < 256.0:
                raise RuntimeError(
                    f"Insufficient free GPU VRAM on cuda:{device_idx} ({free_mb:.1f} MiB free < 256 MiB minimum). "
                    "Why: Other applications are consuming GPU memory on the 4 GB Quadro P1000. "
                    "Next: Close GPU-intensive applications and retry."
                )
            self.device = torch.device(f"cuda:{device_idx}")
        elif self.requested_device == "cpu":
            self.device = torch.device("cpu")
        else:
            raise ValueError(f"Unsupported device `{self.requested_device}`. Use `cuda:0` (or explicit `cpu` in CPU tests).")

        sha_before = utils.compute_sha256(self.weights_path)
        t0 = time.perf_counter()

        yolo_wrapper = YOLO(str(self.weights_path), task="detect")
        if yolo_wrapper.model is None:
            raise RuntimeError(f"Ultralytics failed to construct model from `{self.weights_path}`.")

        net = copy.deepcopy(yolo_wrapper.model)
        del yolo_wrapper

        net.fuse(verbose=False)
        net.to(device=self.device, dtype=torch.float32)
        net.eval()
        for param in net.parameters():
            param.requires_grad_(False)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        self.load_time_ms = (time.perf_counter() - t0) * 1000.0

        sha_after = utils.compute_sha256(self.weights_path)
        if sha_after != sha_before:
            raise RuntimeError("Integrity error: on-disk pretrained checkpoint was modified during model loading.")
        self.checkpoint_sha256 = sha_before

        raw_names = getattr(net, "names", None)
        if isinstance(raw_names, dict) and len(raw_names) == len(COCO_CLASSES):
            self.class_names = tuple(str(raw_names[i]) for i in range(len(raw_names)))

        self.model = net
        return self.load_time_ms

    def synchronize(self) -> None:
        """Synchronize the active CUDA device if running on GPU."""
        if self._torch is not None and self.device is not None and self.device.type == "cuda":
            self._torch.cuda.synchronize(self.device)

    def host_to_device(self, input_nchw_fp32: np.ndarray) -> Any:
        """Validate `(1, 3, H, W)` FP32 NumPy input and transfer it to the target device."""
        if self.model is None or self._torch is None:
            raise RuntimeError("PyTorchBackend.load() must be called before inference.")
        expected_shape = (1, 3, self.input_size[0], self.input_size[1])
        if input_nchw_fp32.shape != expected_shape:
            raise ValueError(f"Expected input tensor shape {expected_shape}, got {input_nchw_fp32.shape}.")
        if input_nchw_fp32.dtype != np.float32:
            raise ValueError(f"Expected float32 input tensor, got {input_nchw_fp32.dtype}.")
        if not input_nchw_fp32.flags["C_CONTIGUOUS"]:
            input_nchw_fp32 = np.ascontiguousarray(input_nchw_fp32, dtype=np.float32)

        host_tensor = self._torch.from_numpy(input_nchw_fp32)
        device_tensor = host_tensor.to(device=self.device, dtype=self._torch.float32, non_blocking=False)
        return device_tensor

    def forward_raw(self, device_tensor: Any) -> Any:
        """Execute raw FP32 forward pass under `torch.inference_mode()` and return device tensor."""
        if self.model is None or self._torch is None:
            raise RuntimeError("PyTorchBackend.load() must be called before forward_raw().")
        with self._torch.inference_mode():
            outputs = self.model(device_tensor)
            raw_pred = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
        return raw_pred

    def device_to_host(self, raw_device_output: Any) -> np.ndarray:
        """Copy raw `(1, 84, 8400)` prediction tensor from GPU device memory to host NumPy."""
        return np.ascontiguousarray(raw_device_output.detach().cpu().numpy(), dtype=np.float32)

    def infer_raw(self, input_nchw_fp32: np.ndarray) -> np.ndarray:
        """Run full H2D -> forward -> D2H pass and return raw `(1, 84, 8400)` FP32 NumPy array."""
        device_input = self.host_to_device(input_nchw_fp32)
        raw_dev = self.forward_raw(device_input)
        raw_host = self.device_to_host(raw_dev)
        return raw_host

    def predict_image(
        self,
        image_path: Path,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        max_detections: int = DEFAULT_MAX_DETECTIONS,
    ) -> tuple[np.ndarray, list[Detection], np.ndarray]:
        """Run shared preprocess -> PyTorch GPU forward -> shared postprocess on a single image."""
        orig_bgr, input_tensor, metadata = preprocess_image(image_path, target_size=self.input_size)
        raw_output = self.infer_raw(input_tensor)
        detections = postprocess_predictions(
            raw_output,
            metadata,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
            class_names=self.class_names,
        )
        return orig_bgr, detections, raw_output

    def reset_peak_memory(self) -> None:
        """Reset PyTorch CUDA peak allocator statistics on the target GPU."""
        if self._torch is not None and self.device is not None and self.device.type == "cuda":
            self._torch.cuda.reset_peak_memory_stats(self.device)

    def get_allocator_memory_mb(self) -> dict[str, float]:
        """Return PyTorch CUDA caching allocator statistics in MiB (distinct from nvidia-smi VRAM)."""
        if self._torch is None or self.device is None or self.device.type != "cuda":
            return {
                "allocated_mb": 0.0,
                "reserved_mb": 0.0,
                "peak_allocated_mb": 0.0,
                "peak_reserved_mb": 0.0,
            }
        mib = 1024.0 * 1024.0
        return {
            "allocated_mb": round(self._torch.cuda.memory_allocated(self.device) / mib, 2),
            "reserved_mb": round(self._torch.cuda.memory_reserved(self.device) / mib, 2),
            "peak_allocated_mb": round(self._torch.cuda.max_memory_allocated(self.device) / mib, 2),
            "peak_reserved_mb": round(self._torch.cuda.max_memory_reserved(self.device) / mib, 2),
        }

    def close(self) -> None:
        """Release model references and flush PyTorch CUDA caching allocator."""
        self.model = None
        gc.collect()
        if self._torch is not None and self.device is not None and self.device.type == "cuda":
            self._torch.cuda.synchronize(self.device)
            self._torch.cuda.empty_cache()


# ============================================================================
# 5B. Native ONNX Runtime GPU Backend (CUDAExecutionProvider + IOBinding)
# ============================================================================

HEAVY_COMPUTE_ONNX_OPS: frozenset[str] = frozenset(
    {
        "Conv",
        "FusedConv",
        "ConvTranspose",
        "Gemm",
        "MatMul",
        "MaxPool",
        "AveragePool",
        "GlobalAveragePool",
        "BatchNormalization",
        "Resize",
        "Softmax",
        "Sigmoid",
    }
)


def _check_cudart_status(err: Any, call_name: str) -> None:
    """Raise RuntimeError if a `cuda.bindings.runtime` status code is non-zero."""
    code = int(err)
    if code != 0:
        raise RuntimeError(f"CUDA Runtime API `{call_name}` failed with error code {code}.")


class OnnxRuntimeBackend:
    """Direct ONNX Runtime GPU (`CUDAExecutionProvider`) inference backend.

    Key engineering guarantees:
        - Uses `onnxruntime-gpu` directly without Ultralytics wrappers.
        - Never imports `torch` or `torchvision`; resolves CUDA 11.8 & cuDNN 8 DLLs
          process-locally via `src.utils.register_process_dll_directories()`.
        - Supports two explicit execution modes:
            * `"iobinding"` (default): Preallocates and reuses fixed-shape GPU buffers
              (`cudaMalloc`) and page-locked pinned host staging buffers (`cudaMallocHost`)
              via `cuda.bindings.runtime`, isolating H2D DMA transfer, CUDA-event-timed
              GPU kernel execution (`run_with_iobinding`), and D2H DMA transfer.
            * `"standard"`: Uses `session.run()` on host NumPy inputs to isolate ONNX
              Runtime graph/kernel optimization without custom buffer management.
        - Caps CUDA arena growth (`kSameAsRequested`, `1 GiB` limit) for the 4 GB Quadro P1000.
        - Rejects silent CPU fallback of computational operators via ORT profiler inspection.
    """

    backend_name: str = "onnxruntime"

    def __init__(
        self,
        onnx_path: Path,
        device: str = "cuda:0",
        input_size: tuple[int, int] = DEFAULT_INPUT_SIZE,
        precision: str = "fp32",
        execution_mode: str = "iobinding",
        gpu_mem_limit_mb: int = 1024,
    ) -> None:
        if precision.lower() != "fp32":
            raise ValueError(f"ONNX Runtime baseline requires `fp32` precision, got `{precision}`.")
        mode_norm = execution_mode.strip().lower()
        if mode_norm not in ("iobinding", "standard"):
            raise ValueError(f"execution_mode must be `'iobinding'` or `'standard'`, got `{execution_mode}`.")

        self.onnx_path = onnx_path.expanduser().resolve()
        if not self.onnx_path.is_file():
            raise FileNotFoundError(
                f"ONNX model file `{self.onnx_path}` was not found. "
                "Why: Model has not been exported to ONNX yet or path is invalid. "
                "Next: Run `run_pipeline.bat --stage export` first."
            )

        req_dev = device.strip().lower()
        if not req_dev.startswith("cuda"):
            raise ValueError(
                f"OnnxRuntimeBackend requires a CUDA GPU device (e.g. `cuda:0`), got `{device}`. "
                "Why: GPU inference is mandatory and silent CPU fallback is disabled."
            )
        self.device_id = 0
        if ":" in req_dev:
            try:
                self.device_id = int(req_dev.split(":", 1)[1])
            except ValueError as exc:
                raise ValueError(f"Invalid CUDA device specification `{device}`.") from exc

        self.device = f"cuda:{self.device_id}"
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.precision = "fp32"
        self.execution_mode = mode_norm
        self.gpu_mem_limit_bytes = int(gpu_mem_limit_mb) * 1024 * 1024

        self.session: Any = None
        self._ort: Any = None
        self._cudart: Any = None
        self.input_name: str = "images"
        self.output_name: str = "output0"
        self.input_shape: tuple[int, int, int, int] = (1, 3, self.input_size[0], self.input_size[1])
        self.output_shape: tuple[int, int, int] = (
            1,
            len(COCO_CLASSES) + 4,
            (self.input_size[0] // 8) ** 2 + (self.input_size[0] // 16) ** 2 + (self.input_size[0] // 32) ** 2,
        )
        self.load_time_ms: float = 0.0
        self.onnx_sha256: str = ""
        self.class_names: tuple[str, ...] = COCO_CLASSES

        # Reusable fixed-shape IOBinding GPU & pinned host resources
        self._iobinding: Any = None
        self._d_input: int | None = None
        self._d_output: int | None = None
        self._h_input_ptr: int | None = None
        self._h_output_ptr: int | None = None
        self._pinned_input: np.ndarray | None = None
        self._pinned_output: np.ndarray | None = None
        self._input_nbytes: int = 0
        self._output_nbytes: int = 0

    @staticmethod
    def is_pytorch_absent() -> bool:
        """Return True if neither `torch` nor `torchvision` is loaded in `sys.modules`."""
        return ("torch" not in sys.modules) and ("torchvision" not in sys.modules)

    def _build_cuda_provider_config(self) -> list[tuple[str, dict[str, str]]]:
        """Return explicit CUDAExecutionProvider options tailored for the 4 GB Quadro P1000."""
        return [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": str(self.device_id),
                    "cudnn_conv_algo_search": "HEURISTIC",
                    "cudnn_conv_use_max_workspace": "1",
                    "arena_extend_strategy": "kSameAsRequested",
                    "gpu_mem_limit": str(self.gpu_mem_limit_bytes),
                    "do_copy_in_default_stream": "1",
                },
            )
        ]

    def load(self) -> float:
        """Validate ONNX model, initialize CUDAExecutionProvider session, and allocate reusable buffers."""
        if self.session is not None:
            raise RuntimeError("OnnxRuntimeBackend is already loaded. Call close() before reloading.")
        utils.register_process_dll_directories(include_cuda=True, include_tensorrt=False)
        cuda_dirs = utils.find_cuda_dll_directories()
        _, missing_dlls, dll_errors = utils.check_dll_loading(utils.REQUIRED_CUDA11_DLLS, cuda_dirs)
        if missing_dlls:
            raise RuntimeError(
                f"Cannot initialize ONNX Runtime GPU: missing CUDA 11.8 / cuDNN 8 DLLs ({', '.join(missing_dlls)}). "
                f"Details: {dll_errors}. Next: Run `setup.bat` to verify `.venv` CUDA runtime libraries."
            )

        from src import export_onnx

        structural = export_onnx.validate_onnx_model(
            self.onnx_path,
            expected_input_shape=list(self.input_shape),
            expected_output_shape=list(self.output_shape),
            expected_opset=export_onnx.DEFAULT_ONNX_OPSET,
        )
        self.onnx_sha256 = utils.compute_sha256(self.onnx_path)

        try:
            from cuda.bindings import runtime as cudart
        except ImportError:
            from cuda import cudart
        import onnxruntime as ort

        self._cudart = cudart
        self._ort = ort

        available = ort.get_available_providers()
        if "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                f"`CUDAExecutionProvider` is unavailable in `onnxruntime` (found {available}). "
                "Why: CPU-only `onnxruntime` is installed or CUDA 11.8 / cuDNN 8 DLLs failed to load. "
                "Next: Run `setup.bat` to verify `onnxruntime-gpu==1.16.3`."
            )

        err, dev_count = cudart.cudaGetDeviceCount()
        _check_cudart_status(err, "cudaGetDeviceCount")
        if self.device_id < 0 or self.device_id >= int(dev_count):
            raise RuntimeError(f"Requested CUDA device {self.device_id}, but only {dev_count} GPU(s) detected.")

        (err,) = cudart.cudaSetDevice(self.device_id)
        _check_cudart_status(err, f"cudaSetDevice({self.device_id})")

        err, free_bytes, _ = cudart.cudaMemGetInfo()
        _check_cudart_status(err, "cudaMemGetInfo")
        if (free_bytes / (1024 * 1024)) < 256.0:
            raise RuntimeError(
                f"Insufficient free GPU VRAM on cuda:{self.device_id} ({free_bytes / (1024 * 1024):.1f} MiB < 256 MiB)."
            )

        t0 = time.perf_counter()
        try:
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_options.enable_mem_pattern = True
            sess_options.enable_cpu_mem_arena = True
            sess_options.log_severity_level = 3

            session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=sess_options,
                providers=self._build_cuda_provider_config(),
            )
            active_providers = session.get_providers()
            if not active_providers or active_providers[0] != "CUDAExecutionProvider":
                raise RuntimeError(
                    f"ONNX Runtime failed to activate `CUDAExecutionProvider` as primary provider (active: {active_providers}). "
                    "Silent CPU fallback is rejected."
                )

            self.input_name = structural["input"]["name"]
            self.output_name = structural["output"]["name"]
            self.session = session

            if self.execution_mode == "iobinding":
                self._allocate_reusable_io_buffers()

            self.synchronize()
            self.load_time_ms = (time.perf_counter() - t0) * 1000.0
            return self.load_time_ms
        except BaseException:
            self.close()
            raise

    def _allocate_reusable_io_buffers(self) -> None:
        """Preallocate fixed-shape GPU device buffers and pinned host buffers for zero-alloc reuse."""
        cudart = self._cudart
        in_elems = int(np.prod(self.input_shape))
        out_elems = int(np.prod(self.output_shape))
        self._input_nbytes = in_elems * 4
        self._output_nbytes = out_elems * 4

        err, d_in = cudart.cudaMalloc(self._input_nbytes)
        _check_cudart_status(err, "cudaMalloc(input)")
        self._d_input = int(d_in)

        err, d_out = cudart.cudaMalloc(self._output_nbytes)
        _check_cudart_status(err, "cudaMalloc(output)")
        self._d_output = int(d_out)

        err, h_in = cudart.cudaMallocHost(self._input_nbytes)
        _check_cudart_status(err, "cudaMallocHost(input)")
        self._h_input_ptr = int(h_in)

        err, h_out = cudart.cudaMallocHost(self._output_nbytes)
        _check_cudart_status(err, "cudaMallocHost(output)")
        self._h_output_ptr = int(h_out)

        in_c_ptr = ctypes.cast(self._h_input_ptr, ctypes.POINTER(ctypes.c_float))
        out_c_ptr = ctypes.cast(self._h_output_ptr, ctypes.POINTER(ctypes.c_float))
        self._pinned_input = np.ctypeslib.as_array(in_c_ptr, shape=self.input_shape)
        self._pinned_output = np.ctypeslib.as_array(out_c_ptr, shape=self.output_shape)

        iob = self.session.io_binding()
        iob.bind_input(
            name=self.input_name,
            device_type="cuda",
            device_id=self.device_id,
            element_type=np.float32,
            shape=list(self.input_shape),
            buffer_ptr=self._d_input,
        )
        iob.bind_output(
            name=self.output_name,
            device_type="cuda",
            device_id=self.device_id,
            element_type=np.float32,
            shape=list(self.output_shape),
            buffer_ptr=self._d_output,
        )
        self._iobinding = iob

    def synchronize(self) -> None:
        """Synchronize all active CUDA streams on the device (including ORT's non-blocking compute stream)."""
        if self._cudart is not None:
            (err,) = self._cudart.cudaDeviceSynchronize()
            _check_cudart_status(err, "cudaDeviceSynchronize")

    def _validate_host_input(self, input_nchw_fp32: np.ndarray) -> np.ndarray:
        """Verify input tensor matches `(1, 3, H, W)` C-contiguous `float32` contract."""
        if self.session is None:
            raise RuntimeError("OnnxRuntimeBackend.load() must be called before inference.")
        if input_nchw_fp32.shape != self.input_shape:
            raise ValueError(f"Expected input shape {self.input_shape}, got {input_nchw_fp32.shape}.")
        if input_nchw_fp32.dtype != np.float32:
            raise ValueError(f"Expected float32 input tensor, got {input_nchw_fp32.dtype}.")
        if not input_nchw_fp32.flags["C_CONTIGUOUS"]:
            return np.ascontiguousarray(input_nchw_fp32, dtype=np.float32)
        return input_nchw_fp32

    def host_to_device(self, input_nchw_fp32: np.ndarray) -> int:
        """Copy host `(1, 3, 640, 640)` input to reusable GPU buffer via pinned DMA (`iobinding` mode).

        Synchronizes stream `0` before returning because ORT's `CUDAExecutionProvider` executes
        compute kernels on a private `cudaStreamNonBlocking` stream that does not implicitly wait
        on stream `0` transfers.
        """
        if self.execution_mode != "iobinding":
            raise RuntimeError("Separate host_to_device() is only available in `iobinding` execution mode.")
        valid = self._validate_host_input(input_nchw_fp32)
        assert self._pinned_input is not None and self._d_input is not None and self._h_input_ptr is not None
        np.copyto(self._pinned_input, valid)
        (err,) = self._cudart.cudaMemcpyAsync(
            self._d_input,
            self._h_input_ptr,
            self._input_nbytes,
            self._cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
            0,
        )
        _check_cudart_status(err, "cudaMemcpyAsync(H2D)")
        (err,) = self._cudart.cudaStreamSynchronize(0)
        _check_cudart_status(err, "cudaStreamSynchronize(0)")
        self._iobinding.synchronize_inputs()
        return self._d_input

    def forward_iobinding_timed(self) -> float:
        """Execute bound GPU-resident ONNX graph and measure synchronized ORT compute stream latency."""
        if self.execution_mode != "iobinding" or self._iobinding is None:
            raise RuntimeError("forward_iobinding_timed() requires `iobinding` execution mode.")
        t0 = time.perf_counter()
        self.session.run_with_iobinding(self._iobinding)
        self._iobinding.synchronize_outputs()
        t1 = time.perf_counter()
        return (t1 - t0) * 1000.0

    def forward_raw(self) -> int:
        """Execute bound GPU-resident ONNX graph and synchronize ORT's non-blocking compute stream."""
        if self.execution_mode != "iobinding" or self._iobinding is None or self._d_output is None:
            raise RuntimeError("forward_raw() requires `iobinding` execution mode.")
        self.session.run_with_iobinding(self._iobinding)
        self._iobinding.synchronize_outputs()
        return self._d_output

    def device_to_host(self, copy_output: bool = False) -> np.ndarray:
        """Transfer GPU output buffer into reusable pinned host array (`iobinding` mode)."""
        if self.execution_mode != "iobinding":
            raise RuntimeError("Separate device_to_host() is only available in `iobinding` execution mode.")
        assert self._d_output is not None and self._h_output_ptr is not None and self._pinned_output is not None
        (err,) = self._cudart.cudaMemcpyAsync(
            self._h_output_ptr,
            self._d_output,
            self._output_nbytes,
            self._cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost,
            0,
        )
        _check_cudart_status(err, "cudaMemcpyAsync(D2H)")
        (err,) = self._cudart.cudaStreamSynchronize(0)
        _check_cudart_status(err, "cudaStreamSynchronize(0)")
        return self._pinned_output.copy() if copy_output else self._pinned_output

    def infer_raw(self, input_nchw_fp32: np.ndarray, copy_output: bool = True) -> np.ndarray:
        """Run full ONNX Runtime inference in either `iobinding` or `standard` mode."""
        valid = self._validate_host_input(input_nchw_fp32)
        if self.execution_mode == "iobinding":
            self.host_to_device(valid)
            self.forward_raw()
            return self.device_to_host(copy_output=copy_output)

        outputs = self.session.run([self.output_name], {self.input_name: valid})
        self.synchronize()
        return np.ascontiguousarray(outputs[0], dtype=np.float32)

    def predict_image(
        self,
        image_path: Path,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        max_detections: int = DEFAULT_MAX_DETECTIONS,
    ) -> tuple[np.ndarray, list[Detection], np.ndarray]:
        """Run shared preprocess -> ONNX Runtime GPU -> shared postprocess on a single image."""
        orig_bgr, input_tensor, metadata = preprocess_image(image_path, target_size=self.input_size)
        raw_output = self.infer_raw(input_tensor, copy_output=True)
        detections = postprocess_predictions(
            raw_output,
            metadata,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
            class_names=self.class_names,
        )
        return orig_bgr, detections, raw_output

    def profile_gpu_execution(self, sample_input: np.ndarray | None = None) -> dict[str, Any]:
        """Profile actual node-level execution providers and reject computational CPU fallback."""
        if self._ort is None:
            raise RuntimeError("OnnxRuntimeBackend.load() must be called before profile_gpu_execution().")

        ort = self._ort
        test_input = (
            self._validate_host_input(sample_input)
            if sample_input is not None
            else np.zeros(self.input_shape, dtype=np.float32)
        )

        prof_dir = Path(sys.prefix) / "cache"
        prof_dir.mkdir(parents=True, exist_ok=True)
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.enable_profiling = True
        sess_options.profile_file_prefix = str(prof_dir / "ort_inference_profile")
        sess_options.log_severity_level = 3

        profile_path: Path | None = None
        prof_session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_options,
            providers=self._build_cuda_provider_config(),
        )
        try:
            # 1 warm-up + 1 profiled execution; inspect the final execution pass
            _ = prof_session.run([self.output_name], {self.input_name: test_input})
            self.synchronize()
            profile_file_str = prof_session.end_profiling()
            profile_path = Path(profile_file_str)

            with profile_path.open("r", encoding="utf-8") as handle:
                events = json.load(handle)
        finally:
            del prof_session
            if profile_path is not None and profile_path.is_file():
                try:
                    profile_path.unlink()
                except OSError:
                    pass

        # Collect unique node assignments across the graph execution
        node_records: dict[str, dict[str, str]] = {}
        for ev in events:
            if not isinstance(ev, dict) or ev.get("cat") != "Node":
                continue
            args = ev.get("args", {})
            provider = args.get("provider")
            op_name = args.get("op_name", "")
            node_name = ev.get("name", "")
            if provider and node_name:
                node_records[node_name] = {"op_name": op_name, "provider": provider}

        cuda_op_counts: Counter[str] = Counter()
        cpu_shape_metadata_nodes: list[dict[str, str]] = []
        cpu_unintended_compute_nodes: list[dict[str, str]] = []

        for node_name, info in sorted(node_records.items()):
            op_name = info["op_name"]
            provider = info["provider"]
            if provider == "CUDAExecutionProvider":
                cuda_op_counts[op_name] += 1
            else:
                entry = {"node": node_name, "op_name": op_name, "provider": provider}
                if op_name in HEAVY_COMPUTE_ONNX_OPS:
                    cpu_unintended_compute_nodes.append(entry)
                else:
                    cpu_shape_metadata_nodes.append(entry)

        total_cuda_nodes = sum(cuda_op_counts.values())
        if total_cuda_nodes == 0:
            raise RuntimeError("ONNX Runtime profiler recorded 0 CUDAExecutionProvider nodes!")
        if cpu_unintended_compute_nodes:
            raise RuntimeError(
                f"Unintended computational CPU fallback detected in ONNX Runtime: {cpu_unintended_compute_nodes}"
            )

        return {
            "passed": True,
            "total_unique_executed_nodes": len(node_records),
            "cuda_executed_nodes_count": total_cuda_nodes,
            "cuda_operator_histogram": dict(sorted(cuda_op_counts.items())),
            "cpu_assigned_nodes_count": len(cpu_shape_metadata_nodes) + len(cpu_unintended_compute_nodes),
            "intentional_cpu_shape_or_metadata_nodes": cpu_shape_metadata_nodes,
            "unintended_cpu_compute_fallback_nodes": cpu_unintended_compute_nodes,
            "pytorch_imported_in_worker": not self.is_pytorch_absent(),
        }

    def get_reusable_buffer_bytes(self) -> dict[str, int]:
        """Return sizes in bytes of preallocated reusable device and pinned host buffers."""
        if self.execution_mode != "iobinding":
            return {"gpu_device_bytes": 0, "pinned_host_bytes": 0}
        return {
            "gpu_device_bytes": self._input_nbytes + self._output_nbytes,
            "pinned_host_bytes": self._input_nbytes + self._output_nbytes,
        }

    def close(self) -> None:
        """Release IOBinding, ORT session, CUDA events, device buffers, and pinned host memory."""
        if self._iobinding is not None:
            try:
                self._iobinding.clear_binding_inputs()
                self._iobinding.clear_binding_outputs()
            except Exception:
                pass
            self._iobinding = None

        self._pinned_input = None
        self._pinned_output = None
        self.session = None

        if self._cudart is not None:
            try:
                self.synchronize()
            except Exception:
                pass
            if self._d_input is not None:
                self._cudart.cudaFree(self._d_input)
                self._d_input = None
            if self._d_output is not None:
                self._cudart.cudaFree(self._d_output)
                self._d_output = None
            if self._h_input_ptr is not None:
                self._cudart.cudaFreeHost(self._h_input_ptr)
                self._h_input_ptr = None
            if self._h_output_ptr is not None:
                self._cudart.cudaFreeHost(self._h_output_ptr)
                self._h_output_ptr = None

        gc.collect()


def match_detections_class_aware(
    reference_dets: list[Detection],
    candidate_dets: list[Detection],
    iou_match_threshold: float = 0.50,
) -> dict[str, Any]:
    """Match candidate detections to reference detections greedily by IoU within each class.

    Does NOT rely on list ordering, properly handling minor confidence tie-breaking shifts
    while explicitly exposing any unmatched near-threshold detections.
    """
    ref_by_cls: dict[int, list[tuple[int, Detection]]] = {}
    cand_by_cls: dict[int, list[tuple[int, Detection]]] = {}

    for idx, det in enumerate(reference_dets):
        ref_by_cls.setdefault(det.class_id, []).append((idx, det))
    for idx, det in enumerate(candidate_dets):
        cand_by_cls.setdefault(det.class_id, []).append((idx, det))

    all_classes = sorted(set(ref_by_cls.keys()) | set(cand_by_cls.keys()))
    matched_pairs: list[dict[str, Any]] = []
    unmatched_ref: list[dict[str, Any]] = []
    unmatched_cand: list[dict[str, Any]] = []

    for cls_id in all_classes:
        refs = ref_by_cls.get(cls_id, [])
        cands = cand_by_cls.get(cls_id, [])
        if not refs:
            for _, c_det in cands:
                unmatched_cand.append(asdict(c_det))
            continue
        if not cands:
            for _, r_det in refs:
                unmatched_ref.append(asdict(r_det))
            continue

        ref_boxes = np.asarray([r.bbox_xyxy for _, r in refs], dtype=np.float32)
        cand_boxes = np.asarray([c.bbox_xyxy for _, c in cands], dtype=np.float32)

        iou_matrix = np.zeros((len(refs), len(cands)), dtype=np.float32)
        for r_i in range(len(refs)):
            iou_matrix[r_i, :] = compute_box_iou_one_to_many(ref_boxes[r_i], cand_boxes)

        used_ref: set[int] = set()
        used_cand: set[int] = set()

        # Greedy best-IoU pairing within this class
        flat_order = np.argsort(-iou_matrix, axis=None)
        for flat_idx in flat_order:
            r_i = int(flat_idx // len(cands))
            c_j = int(flat_idx % len(cands))
            if r_i in used_ref or c_j in used_cand:
                continue
            iou_val = float(iou_matrix[r_i, c_j])
            if iou_val < iou_match_threshold:
                break
            used_ref.add(r_i)
            used_cand.add(c_j)
            r_det = refs[r_i][1]
            c_det = cands[c_j][1]
            coord_diff = float(np.max(np.abs(ref_boxes[r_i] - cand_boxes[c_j])))
            conf_diff = abs(float(r_det.confidence) - float(c_det.confidence))
            matched_pairs.append(
                {
                    "class_id": cls_id,
                    "class_name": r_det.class_name,
                    "iou": round(iou_val, 6),
                    "ref_confidence": r_det.confidence,
                    "cand_confidence": c_det.confidence,
                    "conf_abs_diff": round(conf_diff, 6),
                    "max_coord_abs_diff_px": round(coord_diff, 4),
                }
            )

        for r_i, (_, r_det) in enumerate(refs):
            if r_i not in used_ref:
                unmatched_ref.append(asdict(r_det))
        for c_j, (_, c_det) in enumerate(cands):
            if c_j not in used_cand:
                unmatched_cand.append(asdict(c_det))

    ref_cls_hist = Counter(d.class_name for d in reference_dets)
    cand_cls_hist = Counter(d.class_name for d in candidate_dets)

    return {
        "ref_count": len(reference_dets),
        "cand_count": len(candidate_dets),
        "count_equal": len(reference_dets) == len(candidate_dets),
        "class_multiset_equal": ref_cls_hist == cand_cls_hist,
        "matched_count": len(matched_pairs),
        "matched_pairs": matched_pairs,
        "unmatched_reference": unmatched_ref,
        "unmatched_candidate": unmatched_cand,
    }


# ============================================================================
# 6. Consistency Validation Against Official Ultralytics Pipeline
# ============================================================================


def validate_against_ultralytics(
    backend: PyTorchBackend,
    image_paths: list[Path],
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    max_detections: int = DEFAULT_MAX_DETECTIONS,
) -> dict[str, Any]:
    """Compare shared preprocess + PyTorchBackend + shared postprocess against Ultralytics.

    Uses Ultralytics' official `LetterBox(new_shape=backend.input_size, auto=False)`,
    `YOLO(weights).predict(...)` / `ops.non_max_suppression`, and `ops.scale_boxes`
    on the exact same images, fixed `640x640` letterbox geometry, and thresholds.
    """
    utils.configure_local_runtime_dirs()
    import torch
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import ops

    official_yolo = YOLO(str(backend.weights_path), task="detect")
    official_letterbox = LetterBox(new_shape=backend.input_size, auto=False, scaleFill=False, scaleup=True, stride=32)

    total_detections = 0
    exact_count_matches = 0
    exact_class_matches = 0
    max_conf_abs_diff = 0.0
    max_box_coord_abs_diff = 0.0
    min_matched_iou = 1.0
    per_image_reports: list[dict[str, Any]] = []

    try:
        for img_path in image_paths:
            orig_bgr = load_image_bgr(img_path)

            # 1. Custom shared pipeline
            input_tensor, meta = preprocess_array(orig_bgr, target_size=backend.input_size)
            raw_out = backend.infer_raw(input_tensor)
            our_dets = postprocess_predictions(
                raw_out,
                meta,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
                max_detections=max_detections,
                class_names=backend.class_names,
            )

            # 2. Official Ultralytics prediction pipeline on fixed 640x640 letterboxed input
            lb_bgr = official_letterbox(image=orig_bgr)
            ult_results = official_yolo.predict(
                source=lb_bgr,
                imgsz=list(backend.input_size),
                conf=conf_threshold,
                iou=iou_threshold,
                max_det=max_detections,
                device=str(backend.device),
                half=False,
                verbose=False,
            )
            boxes_obj = ult_results[0].boxes
            if boxes_obj is not None and len(boxes_obj) > 0:
                ult_xyxy_lb = boxes_obj.xyxy.detach().cpu().clone()
                ult_xyxy = ops.scale_boxes(backend.input_size, ult_xyxy_lb, orig_bgr.shape).numpy()
                ult_conf = boxes_obj.conf.detach().cpu().numpy()
                ult_cls = boxes_obj.cls.detach().cpu().numpy().astype(int)
            else:
                ult_xyxy = np.empty((0, 4), dtype=np.float32)
                ult_conf = np.empty((0,), dtype=np.float32)
                ult_cls = np.empty((0,), dtype=int)

            count_match = len(our_dets) == len(ult_cls)
            if count_match:
                exact_count_matches += 1

            our_cls = [d.class_id for d in our_dets]
            cls_match = count_match and (our_cls == ult_cls.tolist())
            if cls_match:
                exact_class_matches += 1

            img_max_conf_diff = 0.0
            img_max_coord_diff = 0.0
            img_min_iou = 1.0
            paired_count = min(len(our_dets), len(ult_cls))

            for idx in range(paired_count):
                det = our_dets[idx]
                our_box = np.asarray(det.bbox_xyxy, dtype=np.float32)
                ref_box = ult_xyxy[idx].astype(np.float32)

                conf_diff = abs(det.confidence - float(ult_conf[idx]))
                coord_diff = float(np.max(np.abs(our_box - ref_box)))
                iou_val = float(compute_box_iou_one_to_many(our_box, ref_box[np.newaxis, :])[0])

                img_max_conf_diff = max(img_max_conf_diff, conf_diff)
                img_max_coord_diff = max(img_max_coord_diff, coord_diff)
                img_min_iou = min(img_min_iou, iou_val)

            total_detections += len(our_dets)
            max_conf_abs_diff = max(max_conf_abs_diff, img_max_conf_diff)
            max_box_coord_abs_diff = max(max_box_coord_abs_diff, img_max_coord_diff)
            if paired_count > 0:
                min_matched_iou = min(min_matched_iou, img_min_iou)

            per_image_reports.append(
                {
                    "image": img_path.name,
                    "custom_detections": len(our_dets),
                    "ultralytics_detections": int(len(ult_cls)),
                    "count_match": count_match,
                    "class_sequence_match": cls_match,
                    "max_conf_abs_diff": round(img_max_conf_diff, 6),
                    "max_box_coord_abs_diff_px": round(img_max_coord_diff, 4),
                    "min_box_iou": round(img_min_iou, 6) if paired_count > 0 else 1.0,
                }
            )
    finally:
        del official_yolo
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_passed = (
        exact_count_matches == len(image_paths)
        and exact_class_matches == len(image_paths)
        and max_conf_abs_diff <= 1e-4
        and (total_detections == 0 or min_matched_iou >= 0.999)
    )
    return {
        "passed": all_passed,
        "images_evaluated": len(image_paths),
        "total_detections": total_detections,
        "exact_count_matches": exact_count_matches,
        "exact_class_matches": exact_class_matches,
        "max_conf_abs_diff": round(max_conf_abs_diff, 6),
        "max_box_coord_abs_diff_px": round(max_box_coord_abs_diff, 4),
        "min_matched_box_iou": round(min_matched_iou, 6),
        "per_image": per_image_reports,
    }


class TensorRTBackend:
    """Native FP32 YOLOv8n execution on GPU 0 with one stream and reusable buffers."""

    input_shape = (1, 3, 640, 640)
    output_shape = (1, 84, 8400)
    class_names = COCO_CLASSES

    def __init__(self, device: str = "cuda:0", input_size: tuple[int, int] = DEFAULT_INPUT_SIZE,
                 precision: str = "fp32") -> None:
        if device != "cuda:0" or input_size != (640, 640) or precision != "fp32":
            raise ValueError("TensorRT requires cuda:0, 640x640 and fp32. Use the default settings.")
        self.device = device
        self.input_size = input_size
        self._resources = ExitStack()
        self.context = self.engine = self.runtime = self._logger = None
        self._stream = self._cuda = None
        self._device: dict[str, int] = {}
        self._host: dict[str, np.ndarray] = {}
        self.metadata: dict[str, Any] = {}

    def load(self) -> float:
        """Check local provenance and the engine I/O contract before binding memory."""
        from src import build_tensorrt as builder

        if self.context is not None:
            raise RuntimeError("TensorRT backend already loaded. Call close() before reloading.")
        start = time.perf_counter()
        trt, cuda, env = builder.runtime_environment()
        plan, self.metadata = builder.verified_engine(builder.engine_spec(env))
        self._cuda = cuda
        try:
            self._logger = trt.Logger(trt.Logger.WARNING)
            self.runtime = trt.Runtime(self._logger)
            self.engine = self.runtime.deserialize_cuda_engine(plan)
            if self.engine is None or self.engine.num_io_tensors != 2:
                raise RuntimeError(f"Invalid YOLOv8n TensorRT engine. {builder.REBUILD}")
            io = (
                ("images", self.input_shape, trt.TensorIOMode.INPUT),
                ("output0", self.output_shape, trt.TensorIOMode.OUTPUT),
            )
            for name, shape, mode in io:
                if (self.engine.get_tensor_mode(name) != mode
                        or tuple(self.engine.get_tensor_shape(name)) != shape
                        or self.engine.get_tensor_dtype(name) != trt.float32
                        or self.engine.get_tensor_format(name) != trt.TensorFormat.LINEAR):
                    raise RuntimeError(f"Unexpected TensorRT tensor {name}. {builder.REBUILD}")

            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError("TensorRT context allocation failed. Free VRAM and retry.")
            call = builder.cuda_call
            self._stream = call(cuda.cudaStreamCreate)
            self._resources.callback(call, cuda.cudaStreamDestroy, self._stream)
            for name, shape, _ in io:
                size = int(np.prod(shape)) * np.dtype(np.float32).itemsize
                device_ptr = call(cuda.cudaMalloc, size)
                self._resources.callback(call, cuda.cudaFree, device_ptr)
                host_ptr = call(cuda.cudaMallocHost, size)
                self._resources.callback(call, cuda.cudaFreeHost, host_ptr)
                ptr = ctypes.cast(int(host_ptr), ctypes.POINTER(ctypes.c_float))
                self._host[name] = np.ctypeslib.as_array(ptr, shape=shape)
                self._device[name] = int(device_ptr)
                if not self.context.set_tensor_address(name, int(device_ptr)):
                    raise RuntimeError(f"Failed to bind {name}. {builder.REBUILD}")
            return (time.perf_counter() - start) * 1000
        except BaseException:
            self.close()
            raise

    def synchronize(self) -> None:
        """Wait for the TensorRT CUDA stream without affecting unrelated streams."""
        from src.build_tensorrt import cuda_call

        if self._stream is None:
            raise RuntimeError("Load the TensorRT engine before synchronizing.")
        cuda_call(self._cuda.cudaStreamSynchronize, self._stream)

    def host_to_device(self, input_tensor: np.ndarray) -> None:
        """Stage input in pinned memory and enqueue its transfer."""
        from src.build_tensorrt import cuda_call

        if self.context is None:
            raise RuntimeError("Call TensorRTBackend.load() before inference.")
        if (input_tensor.shape != self.input_shape or input_tensor.dtype != np.float32
                or not input_tensor.flags.c_contiguous or not np.isfinite(input_tensor).all()):
            raise ValueError("Use contiguous finite FP32 input shaped (1, 3, 640, 640).")
        cuda = self._cuda
        src = self._host["images"]
        np.copyto(src, input_tensor)
        cuda_call(cuda.cudaMemcpyAsync, self._device["images"], src.ctypes.data,
                  src.nbytes, cuda.cudaMemcpyKind.cudaMemcpyHostToDevice, self._stream)

    def forward_raw(self) -> None:
        """Enqueue inference with pre-bound GPU tensors."""
        if self.context is None or self._stream is None:
            raise RuntimeError("Call TensorRTBackend.load() before inference.")
        if not self.context.execute_async_v3(int(self._stream)):
            raise RuntimeError("TensorRT execution failed. Check GPU memory and rebuild the engine.")

    def device_to_host(self, copy_output: bool = False) -> np.ndarray:
        """Wait for the output copy. Borrowed memory expires at the next call or close."""
        from src.build_tensorrt import cuda_call

        if self.context is None or self._stream is None:
            raise RuntimeError("Call TensorRTBackend.load() before inference.")
        cuda = self._cuda
        dst = self._host["output0"]
        cuda_call(cuda.cudaMemcpyAsync, dst.ctypes.data, self._device["output0"],
                  dst.nbytes, cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost, self._stream)
        self.synchronize()
        return dst.copy() if copy_output else dst

    def infer_raw(self, input_tensor: np.ndarray, copy_output: bool = True) -> np.ndarray:
        """Execute on one stream. A borrowed output expires on the next call or close()."""
        self.host_to_device(input_tensor)
        self.forward_raw()
        return validate_raw_output(self.device_to_host(copy_output))

    def predict_image(
        self, image_path: Path, conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD, max_detections: int = DEFAULT_MAX_DETECTIONS,
    ) -> tuple[np.ndarray, list[Detection], np.ndarray]:
        """Run the shared letterbox, detection and coordinate restoration pipeline."""
        image, tensor, meta = preprocess_image(image_path, target_size=self.input_size)
        raw = self.infer_raw(tensor)
        dets = postprocess_predictions(raw, meta, conf_threshold=conf_threshold,
                                       iou_threshold=iou_threshold, max_detections=max_detections)
        return image, dets, raw

    def close(self) -> None:
        """Drain pending work before releasing context, buffers, stream and runtime."""
        try:
            if self._stream is not None:
                from src.build_tensorrt import cuda_call

                cuda_call(self._cuda.cudaStreamSynchronize, self._stream)
        finally:
            self.context = None
            self._host.clear()
            self._device.clear()
            self._stream = None
            self.engine = None
            self.runtime = None
            self._logger = None
            self._resources.close()


# ============================================================================
# 7. Standalone Inference CLI (`python -m src.inference`)
# ============================================================================


BACKENDS = ("pytorch", "onnx_standard", "onnx_iobinding", "tensorrt")


def create_backend(
    kind: str, model: Path | None = None, device: str = "cuda:0", imgsz: int = 640,
) -> PyTorchBackend | OnnxRuntimeBackend | TensorRTBackend:
    """Construct one FP32 backend without loading any other runtime."""
    base = utils.get_repo_root() / "models" / "yolov8n"
    size = (imgsz, imgsz)
    if kind == "pytorch":
        return PyTorchBackend(model or base.with_suffix(".pt"), device=device, input_size=size)
    if kind in ("onnx_standard", "onnx_iobinding"):
        return OnnxRuntimeBackend(model or base.with_suffix(".onnx"), device=device, input_size=size,
                                  execution_mode=kind.removeprefix("onnx_"))
    if kind == "tensorrt" and (model is None or model.resolve() == base.with_suffix(".engine")):
        return TensorRTBackend(device=device, input_size=size)
    raise ValueError(f"Unknown backend or incompatible artifact for {kind}. Use the project models.")


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the standalone FP32 GPU inference parser."""
    parser = argparse.ArgumentParser(
        prog="python -m src.inference",
        description="Run YOLOv8n FP32 GPU inference using the shared contract.",
    )
    parser.add_argument(
        "--backend",
        choices=("pytorch", "onnx", "tensorrt"),
        default="pytorch",
        help="Inference backend (default: pytorch). TensorRT uses the verified local engine.",
    )
    parser.add_argument(
        "--onnx-mode",
        choices=("iobinding", "standard"),
        default="iobinding",
        help="ONNX Runtime execution mode when `--backend onnx` is selected (default: iobinding).",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help="Path to an input image or directory of images (defaults to data/samples or data/coco128).",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Path to `.pt` (for pytorch) or `.onnx` (for onnx) model artifact.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Target inference device (default: cuda:0; silent CPU fallback is disabled).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Square letterbox input height/width in pixels (default: 640).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF_THRESHOLD,
        help=f"Confidence threshold in (0, 1] (default: {DEFAULT_CONF_THRESHOLD}).",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=DEFAULT_IOU_THRESHOLD,
        help=f"NMS IoU threshold in [0, 1] (default: {DEFAULT_IOU_THRESHOLD}).",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=DEFAULT_MAX_DETECTIONS,
        help=f"Maximum detections per image (default: {DEFAULT_MAX_DETECTIONS}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to save annotated images and predictions.json.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=16,
        help="Maximum number of images to process from a directory (default: 16).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for standalone FP32 inference."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    logger = utils.configure_logging()

    if args.imgsz <= 0 or args.imgsz % 32 != 0:
        logger.error("Invalid --imgsz %d. Why: YOLOv8 requires a positive multiple of stride 32 (e.g. 640).", args.imgsz)
        return 2
    if not (0.0 < args.conf <= 1.0):
        logger.error("Invalid --conf %.4f. Why: Confidence threshold must be in (0.0, 1.0].", args.conf)
        return 2
    if not (0.0 <= args.iou <= 1.0):
        logger.error("Invalid --iou %.4f. Why: NMS IoU threshold must be in [0.0, 1.0].", args.iou)
        return 2
    if args.max_det < 1 or args.max_images < 1:
        logger.error("--max-det and --max-images must be >= 1.")
        return 2

    if args.backend == "tensorrt" and (args.weights is not None or args.device != "cuda:0" or args.imgsz != 640):
        logger.error("TensorRT requires the local verified engine. Omit --weights and use cuda:0 and --imgsz 640.")
        return 2

    try:
        if args.source is None:
            ds_info = ensure_coco128_dataset(logger=logger)
            samples_path = Path(ds_info["samples_dir"])
            has_sample_imgs = samples_path.is_dir() and any(
                p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS for p in samples_path.iterdir()
            )
            source_path = samples_path if has_sample_imgs else Path(ds_info["images_dir"])
        else:
            source_path = args.source

        image_paths = collect_image_paths(source_path)[: args.max_images]

        backend: PyTorchBackend | OnnxRuntimeBackend | TensorRTBackend
        if args.backend == "tensorrt":
            backend = TensorRTBackend(device=args.device, input_size=(args.imgsz, args.imgsz))
        elif args.backend == "pytorch":
            if args.weights is not None:
                pt_weights = args.weights.expanduser().resolve()
                if not pt_weights.is_file():
                    raise FileNotFoundError(
                        f"PyTorch weights file `{pt_weights}` not found. "
                        "Why: The specified `--weights` path does not exist. "
                        "Next: Verify `--weights` or omit it to use `models/yolov8n.pt`."
                    )
            else:
                pt_weights = utils.get_repo_root() / "models" / "yolov8n.pt"
                if not pt_weights.is_file():
                    ensure_yolov8n_weights(pt_weights.parent, logger=logger)
            backend = PyTorchBackend(
                weights_path=pt_weights,
                device=args.device,
                input_size=(args.imgsz, args.imgsz),
                precision="fp32",
            )
        else:
            if args.weights is not None:
                onnx_weights = args.weights.expanduser().resolve()
                if not onnx_weights.is_file():
                    raise FileNotFoundError(
                        f"ONNX model file `{onnx_weights}` was not found. "
                        "Why: The specified `--weights` path does not exist. "
                        "Next: Verify `--weights` or omit it to use `models/yolov8n.onnx`."
                    )
            else:
                onnx_weights = utils.get_repo_root() / "models" / "yolov8n.onnx"
                if not onnx_weights.is_file():
                    proc = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "src.export_onnx",
                            "--output",
                            str(onnx_weights),
                            "--imgsz",
                            str(args.imgsz),
                            "--device",
                            args.device,
                        ],
                        cwd=str(utils.get_repo_root()),
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    if proc.returncode != 0:
                        details = (proc.stderr or proc.stdout).strip()
                        raise RuntimeError(f"Isolated ONNX export failed: {details}")
            backend = OnnxRuntimeBackend(
                onnx_path=onnx_weights,
                device=args.device,
                input_size=(args.imgsz, args.imgsz),
                precision="fp32",
                execution_mode=args.onnx_mode,
            )

        load_ms = backend.load()
        logger.info("Loaded %s FP32 YOLOv8n on %s in %.1f ms.", args.backend.upper(), backend.device, load_ms)

        records: list[dict[str, Any]] = []
        try:
            for img_path in image_paths:
                orig_bgr, dets, _ = backend.predict_image(
                    img_path,
                    conf_threshold=args.conf,
                    iou_threshold=args.iou,
                    max_detections=args.max_det,
                )
                logger.info("  %s -> %d detection(s)", img_path.name, len(dets))
                records.append(
                    {
                        "image_name": img_path.name,
                        "image_path": str(img_path),
                        "orig_height": int(orig_bgr.shape[0]),
                        "orig_width": int(orig_bgr.shape[1]),
                        "num_detections": len(dets),
                        "detections": [asdict(d) for d in dets],
                    }
                )
                if args.output_dir is not None:
                    annotated = annotate_image(orig_bgr, dets)
                    save_image_bgr(annotated, args.output_dir / "inference_samples" / img_path.name)

            if args.output_dir is not None:
                args.output_dir.mkdir(parents=True, exist_ok=True)
                pred_file = args.output_dir / "predictions.json"
                pred_file.write_text(json.dumps(records, indent=2), encoding="utf-8")
                logger.info("Saved predictions and annotated samples to `%s`.", args.output_dir)
        finally:
            backend.close()
        return 0
    except (ValueError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        return 2
    except Exception as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
