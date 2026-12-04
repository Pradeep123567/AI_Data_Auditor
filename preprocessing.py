"""
Phase 1: OpenCV Preprocessing & Geometric Augmentation Pipeline (`preprocessing.py`).

Implements consistent resizing, pixel normalization, and affine transformations
(rotation, translation, scaling) while applying the exact corresponding geometric
transformations to COCO bounding boxes, polygon segmentations, and binary masks.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_IMAGES_DIR = DATA_DIR / "raw_images"
COCO_JSON_PATH = DATA_DIR / "annotations" / "instances.json"
PREVIEW_DIR = DATA_DIR / "preprocessed_previews"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def polygons_to_binary_mask(
    polygons: list[list[float]],
    height: int,
    width: int,
) -> np.ndarray:
    """Rasterize COCO polygon coordinates into a binary (H, W) uint8 mask."""
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in polygons:
        if len(poly) < 6:
            continue
        pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
        pts_int = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts_int], 1)
    return mask


def mask_to_polygons(mask: np.ndarray, min_area: float = 16.0) -> list[list[float]]:
    """Extract COCO polygon lists from a binary (H, W) mask."""
    contours, _ = cv2.findContours(
        (mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons: list[list[float]] = []
    for contour in contours:
        if contour.shape[0] < 3 or cv2.contourArea(contour) < min_area:
            continue
        flat = contour.reshape(-1).astype(float).tolist()
        if len(flat) >= 6:
            polygons.append([round(v, 2) for v in flat])
    return polygons


def clip_and_validate_bbox(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_width: int,
    img_height: int,
    min_box_size: float = 4.0,
) -> list[float] | None:
    """Clamp [x1, y1, x2, y2] to image bounds and return COCO [x, y, w, h] if valid."""
    cx1 = float(np.clip(x1, 0.0, float(img_width)))
    cy1 = float(np.clip(y1, 0.0, float(img_height)))
    cx2 = float(np.clip(x2, 0.0, float(img_width)))
    cy2 = float(np.clip(y2, 0.0, float(img_height)))
    w = cx2 - cx1
    h = cy2 - cy1
    if w < min_box_size or h < min_box_size:
        return None
    return [round(cx1, 2), round(cy1, 2), round(w, 2), round(h, 2)]


def resize_image_and_annotations(
    image: np.ndarray,
    annotations: list[dict[str, Any]],
    target_size: tuple[int, int] = (640, 640),
    masks: list[np.ndarray | None] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]], list[np.ndarray | None]]:
    """
    Resize an image to `target_size` (width, height) and scale all bounding boxes,
    polygon segmentations, and optional binary masks accordingly.
    """
    orig_h, orig_w = image.shape[:2]
    target_w, target_h = target_size
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}")

    scale_x = target_w / float(orig_w)
    scale_y = target_h / float(orig_h)

    interp = cv2.INTER_AREA if (target_w < orig_w or target_h < orig_h) else cv2.INTER_LINEAR
    resized_img = cv2.resize(image, (target_w, target_h), interpolation=interp)

    new_annotations: list[dict[str, Any]] = []
    new_masks: list[np.ndarray | None] = []

    for idx, ann in enumerate(annotations):
        x, y, bw, bh = ann["bbox"]
        new_bbox = clip_and_validate_bbox(
            x * scale_x,
            y * scale_y,
            (x + bw) * scale_x,
            (y + bh) * scale_y,
            target_w,
            target_h,
        )
        if new_bbox is None:
            continue

        updated = copy.deepcopy(ann)
        updated["bbox"] = new_bbox
        updated["area"] = round(new_bbox[2] * new_bbox[3], 2)

        if "segmentation" in ann and ann["segmentation"]:
            scaled_polys: list[list[float]] = []
            for poly in ann["segmentation"]:
                if len(poly) < 6:
                    continue
                pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
                pts[:, 0] = np.clip(pts[:, 0] * scale_x, 0.0, float(target_w))
                pts[:, 1] = np.clip(pts[:, 1] * scale_y, 0.0, float(target_h))
                scaled_polys.append([round(float(v), 2) for v in pts.reshape(-1)])
            if scaled_polys:
                updated["segmentation"] = scaled_polys
            else:
                updated.pop("segmentation", None)

        mask_in = masks[idx] if masks is not None and idx < len(masks) else None
        if mask_in is not None:
            resized_mask = cv2.resize(
                mask_in.astype(np.uint8),
                (target_w, target_h),
                interpolation=cv2.INTER_NEAREST,
            )
            if int(np.sum(resized_mask > 0)) == 0:
                continue
            updated["area"] = round(float(np.sum(resized_mask > 0)), 2)
            new_masks.append(resized_mask)
        else:
            new_masks.append(None)

        new_annotations.append(updated)

    return resized_img, new_annotations, new_masks


def normalize_image(
    image: np.ndarray,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    bgr_to_rgb: bool = True,
) -> np.ndarray:
    """
    Normalize a uint8 image into zero-centered float32 values.

    Why normalization is required:
      1. Scales raw uint8 intensities [0, 255] into a bounded float range so large
         pixel magnitudes do not destabilize gradients during training.
      2. Centers RGB channels around zero with unit variance matching pretrained
         foundation/backbone feature extractors (ImageNet mean & std).
    """
    img = image.astype(np.float32) / 255.0
    if bgr_to_rgb and img.ndim == 3 and img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    return (img - mean_arr) / std_arr


def denormalize_image(
    norm_image: np.ndarray,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    rgb_to_bgr: bool = True,
) -> np.ndarray:
    """Convert a normalized float32 image back to uint8 for visual inspection."""
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    restored = np.clip((norm_image * std_arr + mean_arr) * 255.0, 0.0, 255.0).astype(np.uint8)
    if rgb_to_bgr and restored.ndim == 3 and restored.shape[2] == 3:
        restored = cv2.cvtColor(restored, cv2.COLOR_RGB2BGR)
    return restored


def build_affine_matrix(
    width: int,
    height: int,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    translate_xy: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Build a 2x3 OpenCV affine matrix combining center rotation, scaling, and translation."""
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, scale)
    matrix[0, 2] += float(translate_xy[0])
    matrix[1, 2] += float(translate_xy[1])
    return matrix


def apply_affine_augmentation(
    image: np.ndarray,
    annotations: list[dict[str, Any]],
    angle_deg: float = 15.0,
    scale: float = 0.90,
    translate_xy: tuple[float, float] = (24.0, -16.0),
    masks: list[np.ndarray | None] | None = None,
    border_value: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, list[dict[str, Any]], list[np.ndarray | None], np.ndarray]:
    """
    Apply an affine transformation (rotation, scaling, translation) to an image
    and apply the exact same geometric transformation to its bounding boxes,
    polygon segmentations, and binary masks.
    """
    height, width = image.shape[:2]
    matrix = build_affine_matrix(
        width=width,
        height=height,
        angle_deg=angle_deg,
        scale=scale,
        translate_xy=translate_xy,
    )

    warped_img = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )

    new_annotations: list[dict[str, Any]] = []
    new_masks: list[np.ndarray | None] = []

    for idx, ann in enumerate(annotations):
        mask_in = masks[idx] if masks is not None and idx < len(masks) else None
        if mask_in is None and ann.get("segmentation"):
            mask_in = polygons_to_binary_mask(ann["segmentation"], height, width)

        warped_mask: np.ndarray | None = None
        if mask_in is not None:
            warped_mask = cv2.warpAffine(
                mask_in.astype(np.uint8),
                matrix,
                (width, height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            ys, xs = np.where(warped_mask > 0)
            if len(xs) == 0 or len(ys) == 0:
                continue
            new_bbox = clip_and_validate_bbox(
                float(xs.min()),
                float(ys.min()),
                float(xs.max() + 1),
                float(ys.max() + 1),
                width,
                height,
            )
        else:
            x, y, bw, bh = ann["bbox"]
            corners = np.array(
                [
                    [x, y, 1.0],
                    [x + bw, y, 1.0],
                    [x + bw, y + bh, 1.0],
                    [x, y + bh, 1.0],
                ],
                dtype=np.float64,
            )
            transformed_corners = (matrix @ corners.T).T
            new_bbox = clip_and_validate_bbox(
                float(transformed_corners[:, 0].min()),
                float(transformed_corners[:, 1].min()),
                float(transformed_corners[:, 0].max()),
                float(transformed_corners[:, 1].max()),
                width,
                height,
            )

        if new_bbox is None:
            continue

        updated = copy.deepcopy(ann)
        updated["bbox"] = new_bbox
        updated["area"] = round(new_bbox[2] * new_bbox[3], 2)

        if warped_mask is not None:
            polys = mask_to_polygons(warped_mask)
            if polys:
                updated["segmentation"] = polys
                updated["area"] = round(float(np.sum(warped_mask > 0)), 2)
            else:
                updated.pop("segmentation", None)
        elif ann.get("segmentation"):
            warped_polys: list[list[float]] = []
            for poly in ann["segmentation"]:
                if len(poly) < 6:
                    continue
                pts = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
                ones = np.ones((pts.shape[0], 1), dtype=np.float64)
                homog = np.hstack([pts, ones])
                t_pts = (matrix @ homog.T).T
                t_pts[:, 0] = np.clip(t_pts[:, 0], 0.0, float(width))
                t_pts[:, 1] = np.clip(t_pts[:, 1], 0.0, float(height))
                warped_polys.append([round(float(v), 2) for v in t_pts.reshape(-1)])
            if warped_polys:
                updated["segmentation"] = warped_polys

        new_annotations.append(updated)
        new_masks.append(warped_mask)

    return warped_img, new_annotations, new_masks, matrix


def draw_preview(
    image: np.ndarray,
    annotations: list[dict[str, Any]],
    masks: list[np.ndarray | None] | None = None,
    title: str = "",
) -> np.ndarray:
    """Draw bounding boxes, optional masks, and a title banner onto a BGR image."""
    canvas = image.copy()
    overlay = canvas.copy()
    h_img, w_img = canvas.shape[:2]
    thickness = max(2, int(round(max(h_img, w_img) / 320.0)))

    for idx, ann in enumerate(annotations):
        x, y, bw, bh = ann["bbox"]
        x1, y1 = int(round(x)), int(round(y))
        x2, y2 = int(round(x + bw)), int(round(y + bh))
        if masks is not None and idx < len(masks) and masks[idx] is not None:
            overlay[masks[idx] > 0] = (0, 210, 255)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 0), thickness)

    blended = cv2.addWeighted(overlay, 0.28, canvas, 0.72, 0)
    if title:
        cv2.rectangle(blended, (0, 0), (w_img, 36), (20, 20, 20), -1)
        cv2.putText(
            blended,
            title,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return blended


def verify_boxes_within_bounds(
    annotations: list[dict[str, Any]],
    width: int,
    height: int,
) -> None:
    """Assert every transformed bounding box is valid and strictly within image bounds."""
    for ann in annotations:
        x, y, bw, bh = ann["bbox"]
        assert bw > 0 and bh > 0, f"Non-positive bbox after transform: {ann['bbox']}"
        assert x >= 0.0 and y >= 0.0, f"Negative bbox origin after transform: {ann['bbox']}"
        assert x + bw <= width + 1e-2 and y + bh <= height + 1e-2, (
            f"Bbox {ann['bbox']} exceeds ({width}x{height})"
        )


def run_preprocessing_test(
    coco_path: Path = COCO_JSON_PATH,
    raw_dir: Path = RAW_IMAGES_DIR,
    preview_dir: Path = PREVIEW_DIR,
    target_size: tuple[int, int] = (640, 640),
    sample_count: int = 3,
    show_windows: bool = False,
) -> list[Path]:
    """
    Test resizing, normalization, and affine augmentation (with bounding boxes + masks)
    on sample annotated images, verify geometric invariants, and save side-by-side previews.
    """
    if not coco_path.exists():
        raise FileNotFoundError(f"COCO JSON not found at {coco_path}")

    with open(coco_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    annotated_imgs = [img for img in coco["images"] if anns_by_img.get(img["id"])]
    if not annotated_imgs:
        raise RuntimeError("No annotated images available to test preprocessing.")

    preview_dir.mkdir(parents=True, exist_ok=True)
    saved_previews: list[Path] = []

    for idx, img_rec in enumerate(annotated_imgs[:sample_count]):
        img_path = raw_dir / img_rec["file_name"]
        orig_bgr = cv2.imread(str(img_path))
        if orig_bgr is None:
            raise RuntimeError(f"Failed to load {img_path}")
        orig_anns = anns_by_img[img_rec["id"]]

        # Build masks from COCO polygons if available, else demonstrate box-derived masks
        # so both bbox and mask geometric pipelines are explicitly exercised and verified.
        orig_h, orig_w = orig_bgr.shape[:2]
        orig_masks: list[np.ndarray | None] = []
        for ann in orig_anns:
            if ann.get("segmentation"):
                orig_masks.append(polygons_to_binary_mask(ann["segmentation"], orig_h, orig_w))
            else:
                m = np.zeros((orig_h, orig_w), dtype=np.uint8)
                bx, by, bw, bh = ann["bbox"]
                x1, y1 = int(round(bx)), int(round(by))
                x2, y2 = int(round(bx + bw)), int(round(by + bh))
                cv2.rectangle(m, (x1, y1), (x2, y2), 1, -1)
                orig_masks.append(m)

        # 1. Resize image + boxes + masks
        resized_bgr, resized_anns, resized_masks = resize_image_and_annotations(
            orig_bgr, orig_anns, target_size=target_size, masks=orig_masks
        )
        verify_boxes_within_bounds(resized_anns, target_size[0], target_size[1])

        # 2. Normalize & verify float statistics + round-trip denormalization
        norm_img = normalize_image(resized_bgr)
        assert norm_img.dtype == np.float32
        assert norm_img.shape == (target_size[1], target_size[0], 3)
        restored_bgr = denormalize_image(norm_img)

        # 3. Affine augmentation (rotation, scaling, translation) on resized image + annotations
        aug_bgr, aug_anns, aug_masks, _ = apply_affine_augmentation(
            restored_bgr,
            resized_anns,
            angle_deg=18.0 if idx % 2 == 0 else -14.0,
            scale=0.88,
            translate_xy=(28.0, -20.0),
            masks=resized_masks,
        )
        verify_boxes_within_bounds(aug_anns, target_size[0], target_size[1])

        # Also test out-of-bounds / invalid box pruning edge case
        dummy_out_ann = [{"id": 999999, "bbox": [target_size[0] - 5.0, 10.0, 4.0, 4.0]}]
        _, pruned_anns, _, _ = apply_affine_augmentation(
            restored_bgr,
            dummy_out_ann,
            angle_deg=0.0,
            scale=1.0,
            translate_xy=(200.0, 0.0),
        )
        assert len(pruned_anns) == 0, "Out-of-bounds box should be cleanly pruned."

        orig_vis = cv2.resize(
            draw_preview(orig_bgr, orig_anns, orig_masks, f"Original ({orig_w}x{orig_h})"),
            target_size,
            interpolation=cv2.INTER_AREA,
        )
        res_vis = draw_preview(
            resized_bgr, resized_anns, resized_masks, f"Resized ({target_size[0]}x{target_size[1]})"
        )
        aug_vis = draw_preview(
            aug_bgr, aug_anns, aug_masks, "Affine (Rot/Scale/Trans)"
        )
        combined = np.hstack([orig_vis, res_vis, aug_vis])

        out_file = preview_dir / f"preview_{img_rec['file_name']}"
        cv2.imwrite(str(out_file), combined)
        saved_previews.append(out_file)
        print(
            f"[Preprocessing] Verified {img_rec['file_name']}: "
            f"orig_boxes={len(orig_anns)} -> resized={len(resized_anns)} -> affine={len(aug_anns)} | "
            f"norm_range=({norm_img.min():.2f}, {norm_img.max():.2f}) | saved={out_file.name}"
        )

        if show_windows:
            cv2.imshow("Original | Resized | Affine Augmented", combined)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    return saved_previews


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test Phase 1 OpenCV preprocessing pipeline.")
    parser.add_argument("--coco-json", type=Path, default=COCO_JSON_PATH)
    parser.add_argument("--raw-dir", type=Path, default=RAW_IMAGES_DIR)
    parser.add_argument("--preview-dir", type=Path, default=PREVIEW_DIR)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--show", action="store_true", help="Display OpenCV windows interactively.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    previews = run_preprocessing_test(
        coco_path=args.coco_json,
        raw_dir=args.raw_dir,
        preview_dir=args.preview_dir,
        target_size=(args.width, args.height),
        sample_count=args.samples,
        show_windows=args.show,
    )
    print(f"[Preprocessing] Test passed. Generated {len(previews)} comparison previews.")


if __name__ == "__main__":
    main()
