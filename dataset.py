"""
Phase 2 — Step 1: Custom PyTorch Dataset & DataLoader for PCB Object Detection (`dataset.py`).

Reads the validated Phase 1 COCO dataset (`data/annotations/instances.json`) and raw images
(`data/raw_images/`), applies geometry-preserving OpenCV preprocessing from `preprocessing.py`,
converts BGR images to normalized RGB PyTorch tensors, and provides reproducible train/validation
DataLoaders with a custom collate function supporting variable numbers of bounding boxes.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    apply_affine_augmentation,
    normalize_image,
    resize_image_and_annotations,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_COCO_JSON = BASE_DIR / "data" / "annotations" / "instances.json"
DEFAULT_RAW_IMAGES_DIR = BASE_DIR / "data" / "raw_images"
DEFAULT_TARGET_SIZE = (416, 416)  # (width, height) balanced for CPU-only PyTorch training
DEFAULT_BATCH_SIZE = 4
DEFAULT_VAL_RATIO = 0.2
DEFAULT_SEED = 42


class PCBDetectionDataset(Dataset):
    """
    Custom PyTorch Dataset for Circuit Board (PCB) object detection from COCO JSON.

    Each item returns:
        image_tensor: torch.FloatTensor of shape (3, H, W), RGB, ImageNet-normalized.
        target: dict containing:
            - "boxes": FloatTensor of shape (N, 4) in resized pixel [x1, y1, x2, y2] format
            - "boxes_norm": FloatTensor of shape (N, 4) in normalized [cx, cy, w, h] in [0, 1]
            - "labels": Int64Tensor of shape (N,) with COCO category IDs (1 = circuit_board)
            - "image_id": Int64Tensor scalar (COCO image id)
            - "orig_size": Int64Tensor [orig_height, orig_width]
            - "target_size": Int64Tensor [target_height, target_width]
            - "area": FloatTensor of shape (N,)
            - "iscrowd": Int64Tensor of shape (N,)
    """

    def __init__(
        self,
        coco_json_path: Path | str = DEFAULT_COCO_JSON,
        raw_images_dir: Path | str = DEFAULT_RAW_IMAGES_DIR,
        target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
        indices: Sequence[int] | None = None,
        augment: bool = False,
        augment_prob: float = 0.5,
        skip_invalid: bool = False,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        self.coco_json_path = Path(coco_json_path)
        self.raw_images_dir = Path(raw_images_dir)
        self.target_size = (int(target_size[0]), int(target_size[1]))  # (width, height)
        self.augment = bool(augment)
        self.augment_prob = float(augment_prob)
        self.skip_invalid = bool(skip_invalid)
        self.mean = mean
        self.std = std
        self._rng = random.Random(seed)

        if self.target_size[0] <= 0 or self.target_size[1] <= 0:
            raise ValueError(f"target_size must be positive (W, H), got {self.target_size}")
        if not self.coco_json_path.exists():
            raise FileNotFoundError(f"COCO JSON file not found: {self.coco_json_path}")
        if not self.raw_images_dir.exists():
            raise FileNotFoundError(f"Raw images directory not found: {self.raw_images_dir}")

        with open(self.coco_json_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        self.categories: dict[int, dict[str, Any]] = {
            int(cat["id"]): cat for cat in coco.get("categories", [])
        }

        # Group annotations by image_id so multi-object images retain all boxes
        anns_by_image: dict[int, list[dict[str, Any]]] = {}
        for ann in coco.get("annotations", []):
            img_id = int(ann["image_id"])
            anns_by_image.setdefault(img_id, []).append(ann)

        all_records: list[dict[str, Any]] = []
        for img_rec in sorted(coco.get("images", []), key=lambda x: int(x["id"])):
            img_id = int(img_rec["id"])
            file_name = str(img_rec["file_name"])
            img_path = self.raw_images_dir / file_name

            if not img_path.exists():
                msg = f"Missing image file for image_id={img_id}: {img_path}"
                if self.skip_invalid:
                    print(f"[Dataset Warning] {msg} — skipping.")
                    continue
                raise FileNotFoundError(msg)

            all_records.append(
                {
                    "id": img_id,
                    "file_name": file_name,
                    "path": img_path,
                    "width": int(img_rec["width"]),
                    "height": int(img_rec["height"]),
                    "annotations": anns_by_image.get(img_id, []),
                }
            )

        if indices is not None:
            self.records = [all_records[i] for i in indices]
        else:
            self.records = all_records

        if not self.records:
            raise RuntimeError("Dataset contains 0 valid image records.")

    def __len__(self) -> int:
        return len(self.records)

    def _load_bgr_image(self, img_path: Path, image_id: int) -> np.ndarray:
        """Load an image via OpenCV and validate non-empty 3-channel BGR output."""
        if not img_path.exists():
            raise FileNotFoundError(f"Image missing for image_id={image_id}: {img_path}")
        image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError(f"Corrupted or unreadable image for image_id={image_id}: {img_path}")
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(
                f"Expected 3-channel BGR image for image_id={image_id}, got shape {image_bgr.shape}"
            )
        return image_bgr

    def _annotations_to_target(
        self,
        annotations: list[dict[str, Any]],
        image_id: int,
        orig_h: int,
        orig_w: int,
        target_w: int,
        target_h: int,
    ) -> dict[str, torch.Tensor]:
        """Convert resized COCO [x, y, w, h] annotations into PyTorch detection tensors."""
        boxes_xyxy: list[list[float]] = []
        boxes_cxcywh_norm: list[list[float]] = []
        labels: list[int] = []
        areas: list[float] = []
        iscrowds: list[int] = []

        for ann in annotations:
            x, y, bw, bh = [float(v) for v in ann["bbox"]]
            x1 = float(np.clip(x, 0.0, float(target_w)))
            y1 = float(np.clip(y, 0.0, float(target_h)))
            x2 = float(np.clip(x + bw, 0.0, float(target_w)))
            y2 = float(np.clip(y + bh, 0.0, float(target_h)))

            w_clamped = x2 - x1
            h_clamped = y2 - y1
            if w_clamped <= 0.0 or h_clamped <= 0.0:
                continue

            cx_norm = (x1 + w_clamped / 2.0) / float(target_w)
            cy_norm = (y1 + h_clamped / 2.0) / float(target_h)
            w_norm = w_clamped / float(target_w)
            h_norm = h_clamped / float(target_h)

            boxes_xyxy.append([x1, y1, x2, y2])
            boxes_cxcywh_norm.append([cx_norm, cy_norm, w_norm, h_norm])
            labels.append(int(ann["category_id"]))
            areas.append(float(w_clamped * h_clamped))
            iscrowds.append(int(ann.get("iscrowd", 0)))

        if boxes_xyxy:
            boxes_tensor = torch.tensor(boxes_xyxy, dtype=torch.float32)
            boxes_norm_tensor = torch.tensor(boxes_cxcywh_norm, dtype=torch.float32)
            labels_tensor = torch.tensor(labels, dtype=torch.int64)
            area_tensor = torch.tensor(areas, dtype=torch.float32)
            iscrowd_tensor = torch.tensor(iscrowds, dtype=torch.int64)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            boxes_norm_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)
            area_tensor = torch.zeros((0,), dtype=torch.float32)
            iscrowd_tensor = torch.zeros((0,), dtype=torch.int64)

        return {
            "boxes": boxes_tensor,
            "boxes_norm": boxes_norm_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor(image_id, dtype=torch.int64),
            "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.int64),
            "target_size": torch.tensor([target_h, target_w], dtype=torch.int64),
            "area": area_tensor,
            "iscrowd": iscrowd_tensor,
        }

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        record = self.records[idx]
        image_id = int(record["id"])
        img_path: Path = record["path"]

        try:
            image_bgr = self._load_bgr_image(img_path, image_id)
        except Exception as exc:
            if self.skip_invalid and len(self.records) > 1:
                print(f"[Dataset Warning] {exc} — falling back to next valid sample.")
                return self.__getitem__((idx + 1) % len(self.records))
            raise

        orig_h, orig_w = image_bgr.shape[:2]
        target_w, target_h = self.target_size

        # 1. Resize image and scale bounding boxes together using Phase 1 helper
        resized_bgr, resized_anns, _ = resize_image_and_annotations(
            image_bgr,
            record["annotations"],
            target_size=(target_w, target_h),
        )

        # 2. Optional training affine augmentation keeping boxes geometrically synchronized
        if self.augment and resized_anns and self._rng.random() < self.augment_prob:
            angle = self._rng.uniform(-10.0, 10.0)
            scale = self._rng.uniform(0.90, 1.05)
            max_tx = 0.05 * target_w
            max_ty = 0.05 * target_h
            tx = self._rng.uniform(-max_tx, max_tx)
            ty = self._rng.uniform(-max_ty, max_ty)
            aug_bgr, aug_anns, _, _ = apply_affine_augmentation(
                resized_bgr,
                resized_anns,
                angle_deg=angle,
                scale=scale,
                translate_xy=(tx, ty),
            )
            if aug_anns:
                resized_bgr = aug_bgr
                resized_anns = aug_anns

        # 3. Convert BGR -> RGB, scale to [0, 1], and normalize channels -> float32 (H, W, 3)
        norm_rgb = normalize_image(
            resized_bgr,
            mean=self.mean,
            std=self.std,
            bgr_to_rgb=True,
        )

        # 4. Transpose HWC -> CHW and convert to contiguous float32 PyTorch tensor
        chw_rgb = np.transpose(norm_rgb, (2, 0, 1))
        image_tensor = torch.from_numpy(np.ascontiguousarray(chw_rgb)).to(torch.float32)

        # 5. Build target dictionary with bounding boxes and category labels
        target = self._annotations_to_target(
            annotations=resized_anns,
            image_id=image_id,
            orig_h=orig_h,
            orig_w=orig_w,
            target_w=target_w,
            target_h=target_h,
        )
        return image_tensor, target


def detection_collate_fn(
    batch: list[tuple[torch.Tensor, dict[str, torch.Tensor]]],
) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
    """
    Custom collate function for object detection batches.

    Stacks uniform-sized image tensors into (B, 3, H, W) while keeping targets as a list
    of per-image dictionaries so images with different object counts (N_i) batch cleanly.
    """
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    return images, targets


def create_train_val_splits(
    total_size: int,
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = DEFAULT_SEED,
) -> tuple[list[int], list[int]]:
    """Create deterministic, non-overlapping train and validation index splits."""
    if total_size < 2:
        raise ValueError(f"Need at least 2 samples to split, got {total_size}")
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(total_size, generator=generator).tolist()
    val_count = max(1, int(round(total_size * val_ratio)))
    val_indices = sorted(perm[:val_count])
    train_indices = sorted(perm[val_count:])
    return train_indices, val_indices


def create_dataloaders(
    coco_json_path: Path | str = DEFAULT_COCO_JSON,
    raw_images_dir: Path | str = DEFAULT_RAW_IMAGES_DIR,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    val_ratio: float = DEFAULT_VAL_RATIO,
    seed: int = DEFAULT_SEED,
    train_augment: bool = True,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, PCBDetectionDataset, PCBDetectionDataset]:
    """
    Build reproducible train and validation PCBDetectionDatasets and DataLoaders.

    Note: `num_workers=0` avoids Windows multiprocessing spawn overhead on CPU-only training.
    """
    base_dataset = PCBDetectionDataset(
        coco_json_path=coco_json_path,
        raw_images_dir=raw_images_dir,
        target_size=target_size,
    )
    train_indices, val_indices = create_train_val_splits(
        total_size=len(base_dataset),
        val_ratio=val_ratio,
        seed=seed,
    )

    train_dataset = PCBDetectionDataset(
        coco_json_path=coco_json_path,
        raw_images_dir=raw_images_dir,
        target_size=target_size,
        indices=train_indices,
        augment=train_augment,
        seed=seed,
    )
    val_dataset = PCBDetectionDataset(
        coco_json_path=coco_json_path,
        raw_images_dir=raw_images_dir,
        target_size=target_size,
        indices=val_indices,
        augment=False,
        seed=seed,
    )

    train_loader_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
        generator=train_loader_gen,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=detection_collate_fn,
    )
    return train_loader, val_loader, train_dataset, val_dataset


# ---------------------------------------------------------------------------
# Step 1 Verification Tests (Task 5)
# ---------------------------------------------------------------------------
def run_dataset_tests(
    coco_json_path: Path = DEFAULT_COCO_JSON,
    raw_images_dir: Path = DEFAULT_RAW_IMAGES_DIR,
    target_size: tuple[int, int] = DEFAULT_TARGET_SIZE,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> None:
    """Verify Dataset indexing, tensor shapes/dtypes, boxes, multi-object handling, splits, and DataLoader."""
    print("=" * 68)
    print("PHASE 2 — STEP 1: PYTORCH DATASET & DATALOADER VERIFICATION")
    print("=" * 68)

    full_ds = PCBDetectionDataset(
        coco_json_path=coco_json_path,
        raw_images_dir=raw_images_dir,
        target_size=target_size,
        augment=False,
    )
    print(f"Full dataset length              : {len(full_ds)}")
    assert len(full_ds) == 155, f"Expected 155 images, got {len(full_ds)}"

    # 1. Single-sample inspection
    img0, tgt0 = full_ds[0]
    expected_shape = (3, target_size[1], target_size[0])
    assert img0.shape == expected_shape, f"Unexpected shape {img0.shape} != {expected_shape}"
    assert img0.dtype == torch.float32, f"Unexpected dtype {img0.dtype}"
    assert tgt0["boxes"].ndim == 2 and tgt0["boxes"].shape[1] == 4
    assert tgt0["labels"].dtype == torch.int64
    print(f"Sample[0] image tensor shape     : {tuple(img0.shape)}")
    print(f"Sample[0] image tensor dtype     : {img0.dtype}")
    print(f"Sample[0] image value range      : ({img0.min():.3f}, {img0.max():.3f})")
    print(f"Sample[0] boxes [x1,y1,x2,y2]    : {tgt0['boxes'].tolist()}")
    print(f"Sample[0] boxes_norm [cx,cy,w,h] : {tgt0['boxes_norm'].tolist()}")
    print(f"Sample[0] category labels        : {tgt0['labels'].tolist()}")

    # 2. Verify BGR -> RGB channel order consistency against OpenCV RGB
    rec0 = full_ds.records[0]
    raw_bgr = cv2.imread(str(rec0["path"]))
    raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
    resized_rgb = cv2.resize(raw_rgb, target_size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    expected_r = (resized_rgb[:, :, 0] - IMAGENET_MEAN[0]) / IMAGENET_STD[0]
    max_channel_diff = float(np.max(np.abs(img0[0].numpy() - expected_r)))
    assert max_channel_diff < 1e-5, f"BGR->RGB channel mismatch: max_diff={max_channel_diff}"
    print(f"BGR->RGB channel max diff        : {max_channel_diff:.2e} (verified)")

    # 3. Verify multi-object image handling
    multi_idx = next(i for i, r in enumerate(full_ds.records) if len(r["annotations"]) > 1)
    multi_img, multi_tgt = full_ds[multi_idx]
    assert multi_tgt["boxes"].shape[0] > 1
    assert multi_tgt["boxes"].shape[0] == multi_tgt["labels"].shape[0]
    for box in multi_tgt["boxes"]:
        x1, y1, x2, y2 = box.tolist()
        assert 0.0 <= x1 < x2 <= target_size[0]
        assert 0.0 <= y1 < y2 <= target_size[1]
    print(
        f"Multi-object sample idx={multi_idx} ({full_ds.records[multi_idx]['file_name']}): "
        f"boxes={tuple(multi_tgt['boxes'].shape)}, labels={multi_tgt['labels'].tolist()}"
    )

    # 4. Verify train/validation split & zero overlap
    train_loader, val_loader, train_ds, val_ds = create_dataloaders(
        coco_json_path=coco_json_path,
        raw_images_dir=raw_images_dir,
        target_size=target_size,
        batch_size=batch_size,
        val_ratio=DEFAULT_VAL_RATIO,
        seed=DEFAULT_SEED,
        train_augment=True,
        num_workers=0,
    )
    train_ids = {int(r["id"]) for r in train_ds.records}
    val_ids = {int(r["id"]) for r in val_ds.records}
    assert len(train_ids & val_ids) == 0, "Train/val overlap detected!"
    assert len(train_ds) + len(val_ds) == len(full_ds)
    print(f"Train/Val split sizes            : {len(train_ds)} train / {len(val_ds)} val (overlap=0)")

    # 5. Verify DataLoader batch output with variable object counts
    train_batch_imgs, train_batch_tgts = next(iter(train_loader))
    val_batch_imgs, val_batch_tgts = next(iter(val_loader))
    assert train_batch_imgs.shape == (batch_size, 3, target_size[1], target_size[0])
    assert train_batch_imgs.dtype == torch.float32
    assert len(train_batch_tgts) == batch_size
    print(f"Train batch images tensor shape  : {tuple(train_batch_imgs.shape)} ({train_batch_imgs.dtype})")
    print(f"Train batch box counts per item  : {[int(t['boxes'].shape[0]) for t in train_batch_tgts]}")
    print(f"Val batch images tensor shape    : {tuple(val_batch_imgs.shape)} ({val_batch_imgs.dtype})")
    print(f"Val batch box counts per item    : {[int(t['boxes'].shape[0]) for t in val_batch_tgts]}")

    # 6. Verify error reporting on missing image path
    missing_error_caught = False
    try:
        full_ds._load_bgr_image(raw_images_dir / "__nonexistent_pcb__.jpg", image_id=9999)
    except FileNotFoundError as exc:
        missing_error_caught = True
        print(f"Missing image error handling     : caught FileNotFoundError ({exc})")
    assert missing_error_caught, "Expected FileNotFoundError on missing image"

    # 7. Verify full iteration across all 155 images via DataLoader without crashes
    total_train_boxes = sum(int(t["boxes"].shape[0]) for _, tgts in train_loader for t in tgts)
    total_val_boxes = sum(int(t["boxes"].shape[0]) for _, tgts in val_loader for t in tgts)
    print(f"Full pass boxes (train / val)    : {total_train_boxes} / {total_val_boxes}")
    print("=" * 68)
    print("ALL DATASET & DATALOADER TESTS PASSED.")
    print("=" * 68)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2 Step 1: PCB PyTorch Dataset & DataLoader")
    parser.add_argument("--coco-json", type=Path, default=DEFAULT_COCO_JSON)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_IMAGES_DIR)
    parser.add_argument("--width", type=int, default=DEFAULT_TARGET_SIZE[0])
    parser.add_argument("--height", type=int, default=DEFAULT_TARGET_SIZE[1])
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_dataset_tests(
        coco_json_path=args.coco_json,
        raw_images_dir=args.raw_dir,
        target_size=(args.width, args.height),
        batch_size=args.batch_size,
    )
