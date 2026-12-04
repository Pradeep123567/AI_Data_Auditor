"""
Phase 1: COCO Dataset & Image Integrity Validation (`validate_dataset.py`).

Performs strict structural, geometric, uniqueness, and disk-consistency validation on
the collected raw images and COCO JSON annotations (`data/annotations/instances.json`).
Exits with status code 1 if any validation check fails.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_IMAGES_DIR = DATA_DIR / "raw_images"
COCO_JSON_PATH = DATA_DIR / "annotations" / "instances.json"
MIN_REQUIRED_IMAGES = 150
BBOX_BOUNDARY_TOL = 1e-2


def compute_dhash(image: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) to detect near-duplicate images."""
    import numpy as np

    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bool(bit))
    return val


def validate_coco_dataset(
    coco_path: Path = COCO_JSON_PATH,
    raw_dir: Path = RAW_IMAGES_DIR,
    min_images: int = MIN_REQUIRED_IMAGES,
    require_known_licenses: bool = False,
) -> dict[str, Any]:
    """
    Validate COCO JSON structure, image existence, dimensions, uniqueness,
    and annotation coordinate invariants.

    Returns:
        A summary report dictionary including `passed: bool` and `errors: list[str]`.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not coco_path.exists():
        errors.append(f"COCO JSON file missing: {coco_path}")
        return {
            "total_images": 0,
            "total_annotations": 0,
            "total_categories": 0,
            "images_with_annotations": 0,
            "images_without_detections": 0,
            "invalid_or_missing_images": 0,
            "duplicate_images": 0,
            "passed": False,
            "errors": errors,
            "warnings": warnings,
        }

    try:
        with open(coco_path, "r", encoding="utf-8") as f:
            coco = json.load(f)
    except json.JSONDecodeError as exc:
        errors.append(f"Invalid JSON syntax in {coco_path}: {exc}")
        return {
            "total_images": 0,
            "total_annotations": 0,
            "total_categories": 0,
            "images_with_annotations": 0,
            "images_without_detections": 0,
            "invalid_or_missing_images": 0,
            "duplicate_images": 0,
            "passed": False,
            "errors": errors,
            "warnings": warnings,
        }

    if not isinstance(coco, dict):
        errors.append("Top-level COCO JSON must be a JSON object.")
        return {
            "total_images": 0,
            "total_annotations": 0,
            "total_categories": 0,
            "images_with_annotations": 0,
            "images_without_detections": 0,
            "invalid_or_missing_images": 0,
            "duplicate_images": 0,
            "passed": False,
            "errors": errors,
            "warnings": warnings,
        }

    for section in ("images", "annotations", "categories"):
        if section not in coco or not isinstance(coco[section], list):
            errors.append(f"Missing or invalid required COCO section '{section}' (must be a list).")

    if errors:
        return {
            "total_images": 0,
            "total_annotations": 0,
            "total_categories": 0,
            "images_with_annotations": 0,
            "images_without_detections": 0,
            "invalid_or_missing_images": 0,
            "duplicate_images": 0,
            "passed": False,
            "errors": errors,
            "warnings": warnings,
        }

    # 1. Validate Categories
    categories_by_id: dict[int, dict[str, Any]] = {}
    for idx, cat in enumerate(coco["categories"]):
        if not isinstance(cat, dict):
            errors.append(f"Category at index {idx} is not an object.")
            continue
        for key in ("id", "name", "supercategory"):
            if key not in cat:
                errors.append(f"Category at index {idx} missing required key '{key}'.")
        cat_id = cat.get("id")
        if not isinstance(cat_id, int) or cat_id < 1:
            errors.append(f"Invalid category id '{cat_id}' at index {idx}.")
            continue
        if cat_id in categories_by_id:
            errors.append(f"Duplicate category id {cat_id}.")
        else:
            categories_by_id[cat_id] = cat

    if not categories_by_id:
        errors.append("COCO categories section cannot be empty.")

    # 1b. Validate Licenses
    licenses_by_id: dict[int, dict[str, Any]] = {}
    if "licenses" not in coco or not isinstance(coco["licenses"], list) or not coco["licenses"]:
        errors.append("Missing or empty COCO 'licenses' section.")
    else:
        for idx, lic in enumerate(coco["licenses"]):
            if not isinstance(lic, dict):
                errors.append(f"License at index {idx} is not an object.")
                continue
            for key in ("id", "name", "url"):
                if key not in lic:
                    errors.append(f"License at index {idx} missing required key '{key}'.")
            lic_id = lic.get("id")
            if not isinstance(lic_id, int) or lic_id < 1:
                errors.append(f"Invalid license id '{lic_id}' at index {idx}.")
            elif lic_id in licenses_by_id:
                errors.append(f"Duplicate license id {lic_id}.")
            else:
                licenses_by_id[lic_id] = lic

    # 2. Validate Images & Disk Consistency + Deduplication + Source/License Metadata
    images_by_id: dict[int, dict[str, Any]] = {}
    seen_filenames: set[str] = set()
    seen_sha256: set[str] = set()
    seen_dhashes: list[tuple[str, int]] = []
    invalid_or_missing = 0
    duplicate_images = 0
    images_with_known_license = 0
    images_with_unknown_license = 0
    images_with_known_source = 0
    images_with_unknown_source = 0
    images_with_known_creator = 0
    images_with_unknown_creator = 0

    for idx, img_rec in enumerate(coco["images"]):
        if not isinstance(img_rec, dict):
            errors.append(f"Image record at index {idx} is not an object.")
            invalid_or_missing += 1
            continue

        for key in ("id", "file_name", "width", "height"):
            if key not in img_rec:
                errors.append(f"Image record at index {idx} missing required key '{key}'.")

        for meta_key in ("source_url", "source_website", "license_name", "license_url", "creator"):
            val = img_rec.get(meta_key)
            if not isinstance(val, str) or not val.strip():
                errors.append(
                    f"Image record at index {idx} missing or empty metadata field '{meta_key}' (use 'unknown' if unavailable)."
                )

        has_source = any(
            isinstance(img_rec.get(key), str)
            and img_rec[key].strip().lower() not in {"", "unknown"}
            for key in ("source_url", "landing_url")
        )
        if has_source:
            images_with_known_source += 1
        else:
            images_with_unknown_source += 1

        creator_value = img_rec.get("creator")
        if not isinstance(creator_value, str) or creator_value.strip().lower() in {"", "unknown"}:
            images_with_unknown_creator += 1
        else:
            images_with_known_creator += 1

        lic_ref = img_rec.get("license")
        if not isinstance(lic_ref, int) or lic_ref not in licenses_by_id:
            errors.append(f"Image record at index {idx} references unknown license id '{lic_ref}'.")
        else:
            lic_name = str(img_rec.get("license_name", "unknown")).strip().lower()
            if lic_name == "unknown":
                images_with_unknown_license += 1
            else:
                images_with_known_license += 1

        img_id = img_rec.get("id")
        file_name = img_rec.get("file_name")
        rec_w = img_rec.get("width")
        rec_h = img_rec.get("height")

        if not isinstance(img_id, int) or img_id < 1:
            errors.append(f"Invalid image id '{img_id}' at index {idx}.")
        elif img_id in images_by_id:
            errors.append(f"Duplicate image id {img_id}.")
        else:
            images_by_id[img_id] = img_rec

        if not isinstance(file_name, str) or not file_name:
            errors.append(f"Invalid image file_name at index {idx}.")
            invalid_or_missing += 1
            continue

        if file_name in seen_filenames:
            errors.append(f"Duplicate file_name '{file_name}' in COCO images.")
            duplicate_images += 1
        seen_filenames.add(file_name)

        img_path = raw_dir / file_name
        if not img_path.exists():
            errors.append(f"Referenced image file missing on disk: {img_path}")
            invalid_or_missing += 1
            continue

        try:
            with Image.open(img_path) as probe:
                probe.verify()
            with Image.open(img_path) as loaded:
                rgb = ImageOps.exif_transpose(loaded).convert("RGB")
                actual_w, actual_h = rgb.size
                sha = hashlib.sha256(rgb.tobytes()).hexdigest()
                dh = compute_dhash(rgb)
        except Exception as exc:
            errors.append(f"Corrupted/unreadable image file '{file_name}': {exc}")
            invalid_or_missing += 1
            continue

        if not isinstance(rec_w, int) or not isinstance(rec_h, int) or rec_w <= 0 or rec_h <= 0:
            errors.append(f"Invalid width/height ({rec_w}x{rec_h}) for '{file_name}'.")
        elif rec_w != actual_w or rec_h != actual_h:
            errors.append(
                f"Dimension mismatch for '{file_name}': JSON={rec_w}x{rec_h}, disk={actual_w}x{actual_h}."
            )

        if sha in seen_sha256:
            errors.append(f"Exact duplicate image pixel content detected: '{file_name}'.")
            duplicate_images += 1
        else:
            seen_sha256.add(sha)

        for prev_name, prev_dh in seen_dhashes:
            if (dh ^ prev_dh).bit_count() <= 3:
                warnings.append(
                    f"Near-duplicate visual similarity (dHash <= 3 bits) between '{prev_name}' and '{file_name}'."
                )
        seen_dhashes.append((file_name, dh))

    valid_image_count = len(coco["images"]) - invalid_or_missing - duplicate_images
    if len(coco["images"]) < min_images or valid_image_count < min_images:
        errors.append(
            f"Minimum dataset size not met: {valid_image_count} valid unique images < {min_images} required."
        )

    # 3. Validate Annotations
    seen_ann_ids: set[int] = set()
    annotated_image_ids: set[int] = set()

    for idx, ann in enumerate(coco["annotations"]):
        if not isinstance(ann, dict):
            errors.append(f"Annotation at index {idx} is not an object.")
            continue

        for key in ("id", "image_id", "category_id", "bbox", "area", "iscrowd"):
            if key not in ann:
                errors.append(f"Annotation at index {idx} missing required key '{key}'.")

        ann_id = ann.get("id")
        if not isinstance(ann_id, int) or ann_id < 1:
            errors.append(f"Invalid annotation id '{ann_id}' at index {idx}.")
        elif ann_id in seen_ann_ids:
            errors.append(f"Duplicate annotation id {ann_id}.")
        else:
            seen_ann_ids.add(ann_id)

        image_id = ann.get("image_id")
        if not isinstance(image_id, int) or image_id not in images_by_id:
            errors.append(f"Annotation {ann_id} references unknown image_id '{image_id}'.")
            continue

        cat_id = ann.get("category_id")
        if not isinstance(cat_id, int) or cat_id not in categories_by_id:
            errors.append(f"Annotation {ann_id} references unknown category_id '{cat_id}'.")

        iscrowd = ann.get("iscrowd")
        if iscrowd not in (0, 1):
            errors.append(f"Annotation {ann_id} has invalid iscrowd value '{iscrowd}' (must be 0 or 1).")

        bbox = ann.get("bbox")
        img_info = images_by_id[image_id]
        img_w = float(img_info.get("width", 0))
        img_h = float(img_info.get("height", 0))

        if not isinstance(bbox, list) or len(bbox) != 4 or not all(isinstance(v, (int, float)) for v in bbox):
            errors.append(f"Annotation {ann_id} has invalid bbox format: {bbox}.")
        else:
            x, y, w, h = [float(v) for v in bbox]
            if w <= 0.0 or h <= 0.0:
                errors.append(f"Annotation {ann_id} has non-positive bbox dimensions: {bbox}.")
            if x < -BBOX_BOUNDARY_TOL or y < -BBOX_BOUNDARY_TOL:
                errors.append(f"Annotation {ann_id} has negative bbox origin: {bbox}.")
            if x + w > img_w + BBOX_BOUNDARY_TOL or y + h > img_h + BBOX_BOUNDARY_TOL:
                errors.append(
                    f"Annotation {ann_id} bbox {bbox} exceeds image bounds ({img_w}x{img_h})."
                )

            area = ann.get("area")
            if not isinstance(area, (int, float)) or area <= 0.0:
                errors.append(f"Annotation {ann_id} has non-positive area: {area}.")
            elif "segmentation" not in ann:
                expected_area = w * h
                if abs(float(area) - expected_area) > max(1.0, 0.02 * expected_area):
                    errors.append(
                        f"Annotation {ann_id} area {area} does not match bbox area {expected_area:.2f}."
                    )

        if "segmentation" in ann and ann["segmentation"] is not None:
            seg = ann["segmentation"]
            if not isinstance(seg, list) or not seg:
                errors.append(f"Annotation {ann_id} has empty/invalid segmentation field.")
            else:
                for p_idx, poly in enumerate(seg):
                    if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 != 0:
                        errors.append(
                            f"Annotation {ann_id} polygon {p_idx} has invalid coordinate count ({len(poly) if isinstance(poly, list) else 'N/A'})."
                        )

        annotated_image_ids.add(image_id)

    total_images = len(coco["images"])
    images_with_annotations = len(annotated_image_ids)
    images_without_detections = total_images - images_with_annotations

    if images_with_unknown_source:
        warnings.append(
            f"Source attribution is incomplete: {images_with_unknown_source}/{total_images} "
            "images have no verified source URL or landing page."
        )

    if images_with_unknown_creator:
        warnings.append(
            f"Creator attribution is incomplete: {images_with_unknown_creator}/{total_images} "
            "images have no verified creator credit."
        )

    if images_with_unknown_license:
        message = (
            f"License provenance is incomplete: {images_with_unknown_license}/{total_images} "
            "images have an unknown license; structural COCO checks cannot establish reuse rights."
        )
        if require_known_licenses:
            errors.append(message)
        else:
            warnings.append(message)

    if len(coco["annotations"]) == 0:
        errors.append("Dataset contains zero annotations across all images.")

    passed = len(errors) == 0
    return {
        "total_images": total_images,
        "total_annotations": len(coco["annotations"]),
        "total_categories": len(coco["categories"]),
        "images_with_annotations": images_with_annotations,
        "images_without_detections": images_without_detections,
        "invalid_or_missing_images": invalid_or_missing,
        "duplicate_images": duplicate_images,
        "images_with_known_license": images_with_known_license,
        "images_with_unknown_license": images_with_unknown_license,
        "images_with_known_source": images_with_known_source,
        "images_with_unknown_source": images_with_unknown_source,
        "images_with_known_creator": images_with_known_creator,
        "images_with_unknown_creator": images_with_unknown_creator,
        "passed": passed,
        "errors": errors,
        "warnings": warnings,
    }


def print_validation_report(report: dict[str, Any]) -> None:
    """Print a clean, structured COCO dataset validation report."""
    status_label = (
        "FAILED"
        if not report["passed"]
        else "PASSED WITH WARNINGS"
        if report["warnings"]
        else "PASSED"
    )
    print("=" * 64)
    print("COCO DATASET VALIDATION REPORT")
    print("=" * 64)
    print(f"Total number of images           : {report['total_images']}")
    print(f"Total number of annotations      : {report['total_annotations']}")
    print(f"Total number of categories       : {report['total_categories']}")
    print(f"Images with annotations          : {report['images_with_annotations']}")
    print(f"Images without detections        : {report['images_without_detections']}")
    print(f"Invalid or missing image files   : {report['invalid_or_missing_images']}")
    print(f"Duplicate images detected        : {report['duplicate_images']}")
    if "images_with_known_license" in report:
        print(f"Images with verified license     : {report['images_with_known_license']}")
        print(f"Images with 'unknown' license    : {report['images_with_unknown_license']}")
        print(f"Images with a verified source    : {report['images_with_known_source']}")
        print(f"Images with unknown source       : {report['images_with_unknown_source']}")
        print(f"Images with verified creator     : {report['images_with_known_creator']}")
        print(f"Images with unknown creator      : {report['images_with_unknown_creator']}")
    print(f"COCO validation status           : {status_label}")
    print("-" * 64)

    if report["warnings"]:
        print(f"Warnings ({len(report['warnings'])}):")
        for w in report["warnings"][:10]:
            print(f"  [WARN] {w}")
        if len(report["warnings"]) > 10:
            print(f"  ... and {len(report['warnings']) - 10} more warnings.")

    if report["errors"]:
        print(f"Errors ({len(report['errors'])}):")
        for err in report["errors"][:25]:
            print(f"  [FAIL] {err}")
        if len(report["errors"]) > 25:
            print(f"  ... and {len(report['errors']) - 25} more errors.")
    else:
        print("All structural, uniqueness, dimension, and bounding-box checks passed.")
    print("=" * 64)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Phase 1 COCO dataset.")
    parser.add_argument(
        "--coco-json",
        type=Path,
        default=COCO_JSON_PATH,
        help="Path to COCO instances.json file.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_IMAGES_DIR,
        help="Path to raw_images directory.",
    )
    parser.add_argument(
        "--min-images",
        type=int,
        default=MIN_REQUIRED_IMAGES,
        help="Minimum number of valid unique images required.",
    )
    parser.add_argument(
        "--require-known-licenses",
        action="store_true",
        help="Fail validation when any image has an unknown license.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = validate_coco_dataset(
        coco_path=args.coco_json,
        raw_dir=args.raw_dir,
        min_images=args.min_images,
        require_known_licenses=args.require_known_licenses,
    )
    print_validation_report(report)
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
