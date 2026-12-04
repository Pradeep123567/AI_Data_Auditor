"""
Phase 3 — Step 3: Custom Python Auditor Tools (`auditor_tools.py`).

Provides exact, deterministic inspection and numerical analysis functions over
Phase 1 COCO annotations (`data/annotations/instances.json`) and Phase 2 training
metrics (`models/training_history.json`) for use by `agent.py`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_COCO_JSON = BASE_DIR / "data" / "annotations" / "instances.json"
DEFAULT_HISTORY_JSON = BASE_DIR / "models" / "training_history.json"


def _load_coco(coco_path: Path | str = DEFAULT_COCO_JSON) -> dict[str, Any]:
    path = Path(coco_path)
    if not path.exists():
        raise FileNotFoundError(f"COCO JSON file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_history(history_path: Path | str = DEFAULT_HISTORY_JSON) -> dict[str, Any]:
    path = Path(history_path)
    if not path.exists():
        raise FileNotFoundError(f"Training history JSON not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Tool 1: Dataset Statistics
# ---------------------------------------------------------------------------
def get_dataset_statistics(coco_path: Path | str = DEFAULT_COCO_JSON) -> dict[str, Any]:
    """Compute exact dataset-level counts from `data/annotations/instances.json`."""
    coco = _load_coco(coco_path)
    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    categories = {int(c["id"]): c["name"] for c in coco.get("categories", [])}

    counts_by_img: dict[int, int] = {int(im["id"]): 0 for im in images}
    objects_per_category: dict[str, int] = {name: 0 for name in categories.values()}

    for ann in annotations:
        img_id = int(ann["image_id"])
        cat_id = int(ann["category_id"])
        counts_by_img[img_id] = counts_by_img.get(img_id, 0) + 1
        cat_name = categories.get(cat_id, f"category_{cat_id}")
        objects_per_category[cat_name] = objects_per_category.get(cat_name, 0) + 1

    img_lookup = {int(im["id"]): im["file_name"] for im in images}
    multi_object_images = [
        {
            "image_id": img_id,
            "file_name": img_lookup.get(img_id, "unknown"),
            "num_objects": cnt,
        }
        for img_id, cnt in sorted(counts_by_img.items())
        if cnt > 1
    ]
    images_without_annotations = [
        {
            "image_id": img_id,
            "file_name": img_lookup.get(img_id, "unknown"),
        }
        for img_id, cnt in sorted(counts_by_img.items())
        if cnt == 0
    ]

    total_images = len(images)
    total_annotations = len(annotations)
    avg_objects = (total_annotations / total_images) if total_images > 0 else 0.0

    return {
        "source_file": str(coco_path),
        "total_images": total_images,
        "total_annotations": total_annotations,
        "objects_per_category": objects_per_category,
        "multi_object_image_count": len(multi_object_images),
        "multi_object_images": multi_object_images,
        "images_without_annotations_count": len(images_without_annotations),
        "images_without_annotations": images_without_annotations,
        "average_objects_per_image": round(avg_objects, 4),
    }


# ---------------------------------------------------------------------------
# Tool 2: Bounding Box Analysis
# ---------------------------------------------------------------------------
def analyze_bounding_boxes(coco_path: Path | str = DEFAULT_COCO_JSON) -> dict[str, Any]:
    """
    Analyze bounding-box areas and relative image coverage (%) for every annotation
    in `data/annotations/instances.json`.
    """
    coco = _load_coco(coco_path)
    images_by_id = {int(im["id"]): im for im in coco.get("images", [])}
    annotations = coco.get("annotations", [])

    box_areas: list[float] = []
    area_pcts: list[float] = []
    small_boxes_under_5pct: list[dict[str, Any]] = []
    very_small_boxes_under_2pct: list[dict[str, Any]] = []

    for ann in annotations:
        ann_id = int(ann["id"])
        img_id = int(ann["image_id"])
        im = images_by_id[img_id]
        img_w = float(im["width"])
        img_h = float(im["height"])
        img_area = max(img_w * img_h, 1.0)

        bx, by, bw, bh = [float(v) for v in ann["bbox"]]
        box_area = bw * bh
        pct = (box_area / img_area) * 100.0

        box_areas.append(box_area)
        area_pcts.append(pct)

        entry = {
            "annotation_id": ann_id,
            "image_id": img_id,
            "file_name": im["file_name"],
            "bbox": [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)],
            "box_area_px": round(box_area, 2),
            "image_area_px": int(img_area),
            "area_percentage": round(pct, 3),
        }
        if pct < 5.0:
            small_boxes_under_5pct.append(entry)
        if pct < 2.0:
            very_small_boxes_under_2pct.append(entry)

    small_img_ids = sorted({int(x["image_id"]) for x in small_boxes_under_5pct})
    very_small_img_ids = sorted({int(x["image_id"]) for x in very_small_boxes_under_2pct})

    return {
        "source_file": str(coco_path),
        "total_boxes_analyzed": len(box_areas),
        "min_box_area_px": round(min(box_areas), 2) if box_areas else 0.0,
        "max_box_area_px": round(max(box_areas), 2) if box_areas else 0.0,
        "avg_box_area_px": round(sum(box_areas) / len(box_areas), 2) if box_areas else 0.0,
        "min_area_percentage": round(min(area_pcts), 3) if area_pcts else 0.0,
        "max_area_percentage": round(max(area_pcts), 3) if area_pcts else 0.0,
        "avg_area_percentage": round(sum(area_pcts) / len(area_pcts), 3) if area_pcts else 0.0,
        "small_boxes_below_5pct_count": len(small_boxes_under_5pct),
        "small_boxes_below_5pct_image_ids": small_img_ids,
        "small_boxes_below_5pct": small_boxes_under_5pct,
        "very_small_boxes_below_2pct_count": len(very_small_boxes_under_2pct),
        "very_small_boxes_below_2pct_image_ids": very_small_img_ids,
        "very_small_boxes_below_2pct": very_small_boxes_under_2pct,
    }


# ---------------------------------------------------------------------------
# Tool 3: Class Distribution
# ---------------------------------------------------------------------------
def analyze_class_distribution(coco_path: Path | str = DEFAULT_COCO_JSON) -> dict[str, Any]:
    """Return per-category object counts, percentages, and imbalance analysis."""
    coco = _load_coco(coco_path)
    categories = {int(c["id"]): c for c in coco.get("categories", [])}
    annotations = coco.get("annotations", [])
    images = coco.get("images", [])

    counts: dict[str, int] = {c["name"]: 0 for c in categories.values()}
    for ann in annotations:
        cat_name = categories.get(int(ann["category_id"]), {}).get(
            "name", f"category_{ann['category_id']}"
        )
        counts[cat_name] = counts.get(cat_name, 0) + 1

    total = len(annotations)
    percentages = {
        name: round((cnt / total) * 100.0, 2) if total > 0 else 0.0
        for name, cnt in counts.items()
    }

    nonzero_counts = [cnt for cnt in counts.values() if cnt > 0]
    if len(counts) <= 1:
        imbalance_ratio = 1.0
        imbalance_note = (
            "Single-class object detection dataset (1 category: 'circuit_board'). "
            "No inter-class foreground imbalance exists; however, at the detector grid level "
            "(13x13 = 169 cells/image), foreground-to-background cell imbalance is high "
            f"({total} foreground objects across {len(images) * 169} total grid cells)."
        )
    else:
        imbalance_ratio = round(max(nonzero_counts) / max(min(nonzero_counts), 1), 2)
        imbalance_note = f"Multi-class max-to-min object ratio is {imbalance_ratio}:1."

    return {
        "source_file": str(coco_path),
        "num_categories": len(counts),
        "total_annotations": total,
        "counts_per_category": counts,
        "percentage_distribution": percentages,
        "imbalance_ratio": imbalance_ratio,
        "imbalance_summary": imbalance_note,
    }


# ---------------------------------------------------------------------------
# Tool 4: Training Performance Analysis
# ---------------------------------------------------------------------------
def analyze_training_metrics(
    history_path: Path | str = DEFAULT_HISTORY_JSON,
) -> dict[str, Any]:
    """Read `models/training_history.json` and summarize exact training & best-epoch metrics."""
    data = _load_history(history_path)
    history = data.get("history", [])
    cfg = data.get("training_config", {})
    final_m = data.get("final_val_metrics", {})

    if not history:
        raise RuntimeError(f"No epoch records found in {history_path}")

    best_val_rec = min(history, key=lambda r: float(r["val_loss"]))
    highest_prec_rec = max(history, key=lambda r: float(r["precision"]))
    highest_rec_rec = max(history, key=lambda r: float(r["recall"]))
    highest_f1_rec = max(history, key=lambda r: float(r["f1"]))
    highest_map_rec = max(history, key=lambda r: float(r["map50"]))
    final_rec = history[-1]

    configured_epochs = int(cfg.get("epochs", len(history)))
    stopped_epoch = int(final_rec["epoch"])
    early_stopped = stopped_epoch < configured_epochs

    return {
        "source_file": str(history_path),
        "experiment_name": data.get("experiment_name", "unknown"),
        "total_epochs_run": len(history),
        "configured_epochs": configured_epochs,
        "best_epoch": int(data.get("best_epoch", best_val_rec["epoch"])),
        "lowest_val_loss": float(best_val_rec["val_loss"]),
        "best_epoch_metrics": {
            "epoch": int(best_val_rec["epoch"]),
            "train_loss": float(best_val_rec["train_loss"]),
            "val_loss": float(best_val_rec["val_loss"]),
            "precision": float(best_val_rec["precision"]),
            "recall": float(best_val_rec["recall"]),
            "f1": float(best_val_rec["f1"]),
            "map50": float(best_val_rec["map50"]),
            "mean_iou": float(best_val_rec["mean_iou"]),
            "lr": float(best_val_rec["lr"]),
        },
        "restored_checkpoint_eval_metrics": final_m,
        "highest_precision": {
            "epoch": int(highest_prec_rec["epoch"]),
            "value": float(highest_prec_rec["precision"]),
        },
        "highest_recall": {
            "epoch": int(highest_rec_rec["epoch"]),
            "value": float(highest_rec_rec["recall"]),
        },
        "highest_f1": {
            "epoch": int(highest_f1_rec["epoch"]),
            "value": float(highest_f1_rec["f1"]),
        },
        "highest_map50": {
            "epoch": int(highest_map_rec["epoch"]),
            "value": float(highest_map_rec["map50"]),
        },
        "initial_learning_rate": float(history[0]["lr"]),
        "final_learning_rate": float(final_rec["lr"]),
        "scheduler": cfg.get("scheduler", "unknown"),
        "early_stopping": {
            "triggered": early_stopped,
            "patience": cfg.get("patience", "unknown"),
            "stopped_at_epoch": stopped_epoch,
            "best_epoch_restored": int(data.get("best_epoch", best_val_rec["epoch"])),
        },
    }


# ---------------------------------------------------------------------------
# Tool 5: Image Annotation Lookup
# ---------------------------------------------------------------------------
def get_image_annotations(
    image_id: int,
    coco_path: Path | str = DEFAULT_COCO_JSON,
) -> dict[str, Any]:
    """Look up an exact image record, its bounding boxes, areas, and metadata by `image_id`."""
    try:
        target_id = int(image_id)
    except (TypeError, ValueError):
        return {
            "found": False,
            "image_id": image_id,
            "error": f"Invalid image_id '{image_id}': must be an integer.",
        }

    coco = _load_coco(coco_path)
    images = coco.get("images", [])
    images_by_id = {int(im["id"]): im for im in images}

    if target_id not in images_by_id:
        valid_ids = sorted(images_by_id.keys())
        id_range = f"{valid_ids[0]}..{valid_ids[-1]}" if valid_ids else "none"
        return {
            "found": False,
            "image_id": target_id,
            "error": f"Image ID {target_id} not found in {coco_path} (valid IDs: {id_range}).",
        }

    im = images_by_id[target_id]
    categories = {int(c["id"]): c["name"] for c in coco.get("categories", [])}
    licenses = {int(lic["id"]): lic for lic in coco.get("licenses", [])}
    img_w = int(im["width"])
    img_h = int(im["height"])
    img_area = float(max(img_w * img_h, 1))

    img_anns = []
    for ann in coco.get("annotations", []):
        if int(ann["image_id"]) != target_id:
            continue
        bx, by, bw, bh = [float(v) for v in ann["bbox"]]
        area = float(ann.get("area", bw * bh))
        img_anns.append(
            {
                "annotation_id": int(ann["id"]),
                "category_id": int(ann["category_id"]),
                "category_name": categories.get(int(ann["category_id"]), "unknown"),
                "bbox": [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)],
                "area_px": round(area, 2),
                "area_percentage": round((area / img_area) * 100.0, 2),
            }
        )

    lic_id = int(im.get("license", 1))
    lic_rec = licenses.get(lic_id, {})
    return {
        "found": True,
        "source_file": str(coco_path),
        "image_id": target_id,
        "file_name": im["file_name"],
        "width": img_w,
        "height": img_h,
        "num_objects": len(img_anns),
        "annotations": img_anns,
        "metadata": {
            "source_url": im.get("source_url", "unknown"),
            "landing_url": im.get("landing_url", "unknown"),
            "source_website": im.get("source_website", "unknown"),
            "license_id": lic_id,
            "license_name": im.get("license_name", lic_rec.get("name", "unknown")),
            "license_url": im.get("license_url", lic_rec.get("url", "unknown")),
            "creator": im.get("creator", "unknown"),
        },
    }


# ---------------------------------------------------------------------------
# Tool Registry for Agent Dispatch
# ---------------------------------------------------------------------------
TOOL_REGISTRY: dict[str, dict[str, Any]] = {
    "get_dataset_statistics": {
        "fn": get_dataset_statistics,
        "description": (
            "Compute exact COCO dataset totals: total images, total annotations, objects per "
            "category, multi-object image count/list, unannotated images, and average objects/image."
        ),
        "parameters": {},
    },
    "analyze_bounding_boxes": {
        "fn": analyze_bounding_boxes,
        "description": (
            "Calculate min/max/average bounding-box areas, area percentages of image size, "
            "count and image IDs for small boxes (<5% of image area) and very small boxes (<2%)."
        ),
        "parameters": {},
    },
    "analyze_class_distribution": {
        "fn": analyze_class_distribution,
        "description": (
            "Return category counts, percentage distribution, and class imbalance analysis."
        ),
        "parameters": {},
    },
    "analyze_training_metrics": {
        "fn": analyze_training_metrics,
        "description": (
            "Read training_history.json and return best validation epoch, lowest validation loss, "
            "precision, recall, F1, mAP@0.50, highest metrics per epoch, final LR, and early stopping."
        ),
        "parameters": {},
    },
    "get_image_annotations": {
        "fn": get_image_annotations,
        "description": (
            "Look up a specific image by integer image_id, returning filename, dimensions, "
            "object count, bounding boxes, areas, and source/license metadata."
        ),
        "parameters": {"image_id": "int (required COCO image ID)"},
    },
}


def execute_tool(tool_name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute a registered auditor tool safely by name with validated arguments."""
    if tool_name not in TOOL_REGISTRY:
        raise ValueError(
            f"Unknown tool '{tool_name}'. Available tools: {list(TOOL_REGISTRY.keys())}"
        )
    fn: Callable[..., dict[str, Any]] = TOOL_REGISTRY[tool_name]["fn"]
    args = arguments or {}
    if tool_name == "get_image_annotations":
        if "image_id" not in args:
            return {"found": False, "error": "Missing required argument 'image_id'."}
        return fn(image_id=args["image_id"])
    return fn()


# ---------------------------------------------------------------------------
# Independent Tool Tests
# ---------------------------------------------------------------------------
def run_tool_tests() -> None:
    """Verify all 5 custom Python tools and invalid image_id handling."""
    print("=" * 72)
    print("PHASE 3 — STEP 3: AUDITOR TOOLS VERIFICATION")
    print("=" * 72)

    current_coco = _load_coco()
    annotation_count = len(current_coco.get("annotations", []))
    stats = get_dataset_statistics()
    assert stats["total_images"] == 155
    assert stats["total_annotations"] == annotation_count
    assert stats["objects_per_category"]["circuit_board"] == annotation_count
    assert stats["multi_object_image_count"] == 10
    assert stats["images_without_annotations_count"] == 0
    print(
        f"[Tool 1] get_dataset_statistics: images={stats['total_images']}, "
        f"anns={stats['total_annotations']}, multi={stats['multi_object_image_count']}, "
        f"avg={stats['average_objects_per_image']}"
    )

    bbox_stats = analyze_bounding_boxes()
    assert bbox_stats["total_boxes_analyzed"] == annotation_count
    assert bbox_stats["small_boxes_below_5pct_count"] == 5
    assert bbox_stats["very_small_boxes_below_2pct_count"] == 1
    print(
        f"[Tool 2] analyze_bounding_boxes: boxes={bbox_stats['total_boxes_analyzed']}, "
        f"<5%={bbox_stats['small_boxes_below_5pct_count']} (imgs={bbox_stats['small_boxes_below_5pct_image_ids']}), "
        f"<2%={bbox_stats['very_small_boxes_below_2pct_count']} (imgs={bbox_stats['very_small_boxes_below_2pct_image_ids']}), "
        f"avg_area={bbox_stats['avg_box_area_px']:.2f} px^2"
    )

    cls_dist = analyze_class_distribution()
    assert cls_dist["counts_per_category"]["circuit_board"] == annotation_count
    assert cls_dist["percentage_distribution"]["circuit_board"] == 100.0
    print(
        f"[Tool 3] analyze_class_distribution: {cls_dist['counts_per_category']} "
        f"({cls_dist['percentage_distribution']})"
    )

    train_stats = analyze_training_metrics()
    history = _load_history()
    best_record = min(history["history"], key=lambda row: float(row["val_loss"]))
    assert train_stats["best_epoch"] == int(best_record["epoch"])
    assert abs(train_stats["lowest_val_loss"] - float(best_record["val_loss"])) < 1e-6
    assert train_stats["final_learning_rate"] == float(history["history"][-1]["lr"])
    assert train_stats["early_stopping"]["triggered"] == (
        len(history["history"]) < int(history["training_config"]["epochs"])
    )
    assert train_stats["early_stopping"]["stopped_at_epoch"] == int(history["history"][-1]["epoch"])
    print(
        f"[Tool 4] analyze_training_metrics: best_epoch={train_stats['best_epoch']}, "
        f"lowest_val_loss={train_stats['lowest_val_loss']:.4f}, "
        f"highest_map50={train_stats['highest_map50']}, final_lr={train_stats['final_learning_rate']}"
    )

    img_143 = get_image_annotations(143)
    assert img_143["found"] is True and img_143["num_objects"] == 5
    img_bad = get_image_annotations(9999)
    assert img_bad["found"] is False and "not found" in img_bad["error"].lower()
    print(
        f"[Tool 5] get_image_annotations: id=143 -> {img_143['file_name']} ({img_143['num_objects']} objs) | "
        f"invalid id=9999 -> '{img_bad['error']}'"
    )
    print("=" * 72)
    print("ALL 5 AUDITOR TOOLS PASSED.")
    print("=" * 72)


if __name__ == "__main__":
    run_tool_tests()
