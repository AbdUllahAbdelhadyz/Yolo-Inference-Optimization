"""COCO selection, category mapping and official evaluator checks on tiny fixtures."""

from __future__ import annotations

import pytest
from pycocotools.coco import COCO

from src import accuracy, inference

pytestmark = pytest.mark.cpu


def test_subset_is_reproducible_and_order_independent() -> None:
    population = list(range(5000))
    ids = accuracy.select_ids(population, 500)
    assert ids == accuracy.select_ids(population[::-1], 500)
    assert ids != accuracy.select_ids(population, 500, seed=7)
    assert ids == sorted(set(ids))
    assert len(ids) == 500
    assert accuracy.select_ids(population, 5000) == population
    with pytest.raises(ValueError):
        accuracy.select_ids([1, 1], 2)
    with pytest.raises(ValueError):
        accuracy.select_ids(population, 5001)


def test_non_contiguous_coco_category_mapping() -> None:
    excluded = {12, 26, 29, 30, 45, 66, 68, 69, 71, 83}
    ids = [i for i in range(1, 91) if i not in excluded]
    cats = [{"name": name, "id": i} for name, i in zip(inference.COCO_CLASSES, ids)]
    mapping = accuracy.category_mapping(cats[::-1])
    assert mapping == ids
    assert mapping[11] == 13 and mapping[79] == 90
    with pytest.raises(ValueError):
        accuracy.category_mapping(cats[:-1])


def ground_truth() -> COCO:
    """Build one regular instance and one crowd in a separate image."""
    gt = COCO()
    gt.dataset = {
        "info": {},
        "images": [{"id": 1}, {"id": 2}],
        "categories": [{"id": 13, "name": "stop sign"}],
        "annotations": [
            {"id": i, "category_id": 13, "image_id": i, "bbox": [0, 0, 10, 10],
             "area": 100, "iscrowd": i - 1}
            for i in (1, 2)
        ],
    }
    gt.createIndex()
    return gt


def test_perfect_ap_and_crowd_ignore() -> None:
    predictions = [
        {"category_id": 13, "image_id": i, "bbox": [0, 0, 10, 10], "score": 0.9}
        for i in (1, 2)
    ]
    scores = accuracy.evaluate_coco(ground_truth(), predictions, [1, 2])
    assert scores["map50"] == pytest.approx(1)
    assert scores["map50_95"] == pytest.approx(1)
    assert scores["precision"] == scores["recall"] == 1
    assert scores["tp"] == 1 and scores["fp"] == 0


def test_operating_threshold_separate_from_average_precision() -> None:
    predictions = [{"category_id": 13, "image_id": 1, "bbox": [0, 0, 10, 10], "score": 0.05}]
    scores = accuracy.evaluate_coco(ground_truth(), predictions, [1, 2])
    assert scores["map50"] == pytest.approx(1)
    assert scores["precision"] is None
    assert scores["recall"] == 0 and scores["fn"] == 1


def test_empty_predictions() -> None:
    scores = accuracy.evaluate_coco(ground_truth(), [], [1, 2])
    assert scores["map50"] == scores["map50_95"] == scores["recall"] == 0
    assert scores["precision"] is None
