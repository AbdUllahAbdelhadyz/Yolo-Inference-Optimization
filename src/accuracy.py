"""Evaluate YOLOv8n detections with COCOeval on the official 2017 validation split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time
from zipfile import ZipFile

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from src import inference, utils

ROOT = utils.get_repo_root() / "data" / "coco2017"
BASE_URL = "https://s3.amazonaws.com/images.cocodataset.org/"
# TensorFlow Datasets, tensorflow_datasets/url_checksums/coco.txt
ARCHIVES = {
    "annotations/annotations_trainval2017.zip": "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268",
    "zips/val2017.zip": "4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05",
}
SEED = 42
CONFIDENCE = 0.001
NMS_IOU = 0.70
MAX_DET = 100
OPERATING_SCORE = 0.25


def prepare_dataset() -> None:
    """Download missing archives and reject any altered local data without overwriting it."""
    for key, digest in ARCHIVES.items():
        path = ROOT / Path(key).name
        if path.is_file():
            if utils.compute_sha256(path) != digest:
                raise ValueError(f"COCO checksum mismatch for {path}. Move it aside before retrying.")
        else:
            utils.configure_logging().info("Downloading official COCO archive %s", path.name)
            utils.download_file_atomic(BASE_URL + key, path, expected_sha256=digest,
                                       timeout_sec=300, required_disk_mb=1200)


def select_ids(ids: list[int], size: int, seed: int = SEED) -> list[int]:
    """Sample without replacement from sorted image IDs, including background images."""
    population = sorted(ids)
    if len(set(population)) != len(population) or not 1 <= size <= len(population):
        raise ValueError("Use distinct COCO image IDs and a sample size within the dataset.")
    if size == len(population):
        return population
    return sorted(random.Random(seed).sample(population, size))


def category_mapping(categories: list[dict]) -> list[int]:
    """Map contiguous YOLO labels by name to the 80 non-contiguous COCO category IDs."""
    by_name = {c["name"]: c["id"] for c in categories}
    if len(categories) != 80 or set(by_name) != set(inference.COCO_CLASSES) or len(set(by_name.values())) != 80:
        raise ValueError("Expected the official 80 COCO instance categories. Check instances_val2017.json.")
    return [by_name[name] for name in inference.COCO_CLASSES]


def evaluate_coco(gt: COCO, predictions: list[dict], ids: list[int]) -> dict:
    """Return COCO bbox AP and micro precision/recall at IoU 0.50 with crowd ignores."""
    if predictions:
        dt = gt.loadRes(predictions)
    else:
        dt = COCO()
        dt.dataset = {**gt.dataset, "annotations": []}
        dt.createIndex()
    evaluator = COCOeval(gt, dt, "bbox")
    evaluator.params.imgIds = ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    tp = fp = positives = 0
    for match in evaluator.evalImgs:
        if match is None or match["aRng"] != evaluator.params.areaRng[0]:
            continue
        valid = (np.asarray(match["dtScores"]) >= OPERATING_SCORE) & ~match["dtIgnore"][0]
        matched = match["dtMatches"][0] > 0
        tp += int(np.count_nonzero(matched & valid))
        fp += int(np.count_nonzero(~matched & valid))
        positives += int(np.count_nonzero(match["gtIgnore"] == 0))
    return {
        "map50": float(evaluator.stats[1]), "map50_95": float(evaluator.stats[0]),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / positives if positives else None,
        "tp": tp, "fp": fp, "fn": positives - tp,
    }


def evaluate_backend(kind: str, size: int) -> dict:
    """Run one backend on the same ordered images and evaluate outside timing loops."""
    logger = utils.configure_logging()
    with ZipFile(ROOT / "annotations_trainval2017.zip") as archive:
        gt = COCO()
        gt.dataset = json.loads(archive.read("annotations/instances_val2017.json"))
        gt.createIndex()
    if len(gt.imgs) != 5000:
        raise ValueError("Expected 5,000 images in the official COCO 2017 validation split.")
    ids = select_ids(gt.getImgIds(), size)
    selected = set(ids)
    mapping = category_mapping(gt.dataset["categories"])
    predictions = []
    backend = inference.create_backend(kind)
    start = time.perf_counter()
    try:
        backend.load()
        with ZipFile(ROOT / "val2017.zip") as images:
            for number, image_id in enumerate(ids, 1):
                entry = gt.imgs[image_id]
                data = images.read("val2017/" + entry["file_name"])
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                if image is None or image.shape[:2] != (entry["height"], entry["width"]):
                    raise ValueError(f"Image {image_id} differs from the COCO annotation dimensions.")
                tensor, meta = inference.preprocess_array(image)
                raw = backend.infer_raw(tensor)
                boxes = inference.postprocess_predictions(
                    raw, meta, conf_threshold=CONFIDENCE, iou_threshold=NMS_IOU, max_detections=MAX_DET,
                )
                for box in boxes:
                    x1, y1, x2, y2 = box.bbox_xyxy
                    predictions.append({
                        "image_id": image_id, "category_id": mapping[box.class_id],
                        "score": box.confidence, "bbox": [x1, y1, x2 - x1, y2 - y1],
                    })
                if number % 250 == 0:
                    eta = (time.perf_counter() - start) * (size - number) / number
                    logger.info("%s COCO %d/%d, ~%.0f s until scoring", kind, number, size, eta)
    finally:
        backend.close()
    logger.info("Scoring %d detections with COCOeval", len(predictions))
    metrics = evaluate_coco(gt, predictions, ids)
    present = {ann["category_id"] for ann in gt.anns.values() if ann["image_id"] in selected and not ann["iscrowd"]}
    return {"image_ids": ids, "category_ids": mapping, "categories_with_ground_truth": len(present),
            "detections": len(predictions), **metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=inference.BACKENDS)
    parser.add_argument("output", type=Path, help="New metrics JSON path")
    parser.add_argument("--images", type=int, choices=(500, 5000), default=5000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path to preserve previous results.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prepare_dataset()
    metrics = evaluate_backend(args.backend, args.images)
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
