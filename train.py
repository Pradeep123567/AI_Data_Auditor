"""
Phase 2 — Step 4: Manual PyTorch Training, Evaluation & Experiment Tracking (`train.py`).

Trains `PCBCNNDetector` (`model.py`) from scratch on CPU using `PCBDetectionDataset`
(`dataset.py`) and `PCBDetectionLoss` (`loss.py`), with:
  - Manual PyTorch training & validation loops (no Trainer wrappers)
  - AdamW optimizer + ReduceLROnPlateau LR scheduler
  - Early stopping & best-checkpoint restoration (`models/best_pcb_detector.pt`)
  - Detection evaluation (IoU, Precision, Recall, F1, AP@0.50 / mAP@0.50)
  - TensorBoard scalar & detection-visualization logging (`runs/`)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

# Keep TensorBoard's optional TensorFlow probe quiet and sandbox-safe if TF is installed
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(BASE_DIR / ".keras_cache"))

from torch.utils.tensorboard import SummaryWriter

from dataset import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_COCO_JSON,
    DEFAULT_RAW_IMAGES_DIR,
    DEFAULT_SEED,
    DEFAULT_TARGET_SIZE,
    DEFAULT_VAL_RATIO,
    create_dataloaders,
)
from loss import PCBDetectionLoss, cxcywh_to_xyxy
from model import PCBCNNDetector, count_parameters
from preprocessing import IMAGENET_MEAN, IMAGENET_STD

MODELS_DIR = BASE_DIR / "models"
RUNS_DIR = BASE_DIR / "runs"


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    """Set reproducible seeds across Python, NumPy, and PyTorch (CPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))


# ---------------------------------------------------------------------------
# Detection Decoding, NMS & Evaluation Metrics (IoU, Precision, Recall, F1, AP@0.50)
# ---------------------------------------------------------------------------
def compute_box_iou_matrix(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise IoU matrix between two sets of [x1, y1, x2, y2] boxes.
    Returns shape (len(boxes_a), len(boxes_b)).
    """
    if boxes_a.numel() == 0 or boxes_b.numel() == 0:
        return torch.zeros((boxes_a.shape[0], boxes_b.shape[0]), dtype=torch.float32)

    a = boxes_a.unsqueeze(1)  # (Na, 1, 4)
    b = boxes_b.unsqueeze(0)  # (1, Nb, 4)
    inter_x1 = torch.maximum(a[..., 0], b[..., 0])
    inter_y1 = torch.maximum(a[..., 1], b[..., 1])
    inter_x2 = torch.minimum(a[..., 2], b[..., 2])
    inter_y2 = torch.minimum(a[..., 3], b[..., 3])

    inter_w = (inter_x2 - inter_x1).clamp(min=0.0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0.0)
    inter_area = inter_w * inter_h

    area_a = ((a[..., 2] - a[..., 0]).clamp(min=0.0) * (a[..., 3] - a[..., 1]).clamp(min=0.0))
    area_b = ((b[..., 2] - b[..., 0]).clamp(min=0.0) * (b[..., 3] - b[..., 1]).clamp(min=0.0))
    union = area_a + area_b - inter_area + 1e-7
    return inter_area / union


def nms_xyxy(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_threshold: float = 0.45,
) -> torch.Tensor:
    """Pure-PyTorch Non-Maximum Suppression returning kept indices sorted by score."""
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long)

    order = torch.argsort(scores, descending=True)
    keep: list[int] = []
    while order.numel() > 0:
        top_idx = int(order[0].item())
        keep.append(top_idx)
        if order.numel() == 1:
            break
        ious = compute_box_iou_matrix(boxes[top_idx : top_idx + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_threshold]
    return torch.tensor(keep, dtype=torch.long)


def decode_batch_predictions(
    outputs: dict[str, torch.Tensor],
    conf_threshold: float = 0.25,
    nms_iou_threshold: float = 0.45,
) -> list[dict[str, torch.Tensor]]:
    """
    Decode model grid predictions into per-image NMS-filtered normalized [x1, y1, x2, y2] boxes.
    """
    flat_conf = outputs["flat_conf"].detach().cpu()            # (B, 169)
    flat_boxes_norm = outputs["flat_boxes_norm"].detach().cpu()  # (B, 169, 4)

    decoded: list[dict[str, torch.Tensor]] = []
    for b_idx in range(flat_conf.shape[0]):
        scores = flat_conf[b_idx]
        keep_mask = scores >= conf_threshold
        if not keep_mask.any():
            decoded.append(
                {
                    "boxes_xyxy_norm": torch.zeros((0, 4), dtype=torch.float32),
                    "scores": torch.zeros((0,), dtype=torch.float32),
                }
            )
            continue

        filt_scores = scores[keep_mask]
        filt_xyxy = cxcywh_to_xyxy(flat_boxes_norm[b_idx][keep_mask]).clamp(0.0, 1.0)
        nms_idx = nms_xyxy(filt_xyxy, filt_scores, iou_threshold=nms_iou_threshold)
        decoded.append(
            {
                "boxes_xyxy_norm": filt_xyxy[nms_idx],
                "scores": filt_scores[nms_idx],
            }
        )
    return decoded


def compute_ap_from_pr(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute area under monotonic interpolated Precision-Recall curve (all-point AP)."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap


def evaluate_predictions(
    all_preds_map: list[dict[str, torch.Tensor]],
    all_targets: list[dict[str, torch.Tensor]],
    eval_conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
) -> dict[str, float | int]:
    """
    Evaluate single-class PCB detection using strict one-to-one prediction-to-GT matching.

    - Precision, Recall, F1, and Mean IoU are computed on predictions >= `eval_conf_threshold`.
    - AP@0.50 (`map50`) is computed across all candidate predictions in `all_preds_map`
      sorted globally by descending confidence score.
    """
    total_gt = 0
    tp_at_thresh = 0
    fp_at_thresh = 0
    matched_ious: list[float] = []

    ap_records: list[tuple[float, int]] = []  # (score, is_tp)

    for pred, tgt in zip(all_preds_map, all_targets):
        gt_xyxy_norm = cxcywh_to_xyxy(tgt["boxes_norm"].detach().cpu()).clamp(0.0, 1.0)
        n_gt = int(gt_xyxy_norm.shape[0])
        total_gt += n_gt

        pred_boxes = pred["boxes_xyxy_norm"]
        pred_scores = pred["scores"]
        n_pred = int(pred_boxes.shape[0])
        if n_pred == 0:
            continue

        order = torch.argsort(pred_scores, descending=True)
        pred_boxes = pred_boxes[order]
        pred_scores = pred_scores[order]

        iou_matrix = compute_box_iou_matrix(pred_boxes, gt_xyxy_norm)  # (Np, Ng)

        # 1) Global AP@0.50 one-to-one greedy matching across all predictions in pred
        matched_gt_ap: set[int] = set()
        for p_idx in range(n_pred):
            score = float(pred_scores[p_idx].item())
            if n_gt == 0:
                ap_records.append((score, 0))
                continue
            row = iou_matrix[p_idx].clone()
            for g_done in matched_gt_ap:
                row[g_done] = -1.0
            best_gt = int(torch.argmax(row).item())
            best_iou = float(row[best_gt].item())
            if best_iou >= iou_threshold:
                matched_gt_ap.add(best_gt)
                ap_records.append((score, 1))
            else:
                ap_records.append((score, 0))

        # 2) Operating-point Precision / Recall / F1 at `eval_conf_threshold`
        matched_gt_op: set[int] = set()
        for p_idx in range(n_pred):
            score = float(pred_scores[p_idx].item())
            if score < eval_conf_threshold:
                continue
            if n_gt == 0:
                fp_at_thresh += 1
                continue
            row = iou_matrix[p_idx].clone()
            for g_done in matched_gt_op:
                row[g_done] = -1.0
            best_gt = int(torch.argmax(row).item())
            best_iou = float(row[best_gt].item())
            if best_iou >= iou_threshold:
                matched_gt_op.add(best_gt)
                tp_at_thresh += 1
                matched_ious.append(best_iou)
            else:
                fp_at_thresh += 1

    fn_at_thresh = max(0, total_gt - tp_at_thresh)
    precision = tp_at_thresh / max(tp_at_thresh + fp_at_thresh, 1)
    recall = tp_at_thresh / max(total_gt, 1)
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0

    if ap_records and total_gt > 0:
        ap_records.sort(key=lambda x: x[0], reverse=True)
        tps = np.array([r[1] for r in ap_records], dtype=np.float64)
        fps = 1.0 - tps
        cum_tp = np.cumsum(tps)
        cum_fp = np.cumsum(fps)
        recalls = cum_tp / float(total_gt)
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
        map50 = compute_ap_from_pr(recalls, precisions)
    else:
        map50 = 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "map50": float(map50),
        "mean_iou": float(mean_iou),
        "tp": tp_at_thresh,
        "fp": fp_at_thresh,
        "fn": fn_at_thresh,
        "total_gt": total_gt,
    }


# ---------------------------------------------------------------------------
# TensorBoard Visualization Helper
# ---------------------------------------------------------------------------
def render_detection_preview_tensor(
    image_tensor: torch.Tensor,
    target: dict[str, torch.Tensor],
    pred: dict[str, torch.Tensor],
) -> torch.Tensor:
    """
    Convert a normalized (3, H, W) tensor + GT (green) & predicted (red) boxes
    into a uint8 RGB (3, H, W) tensor for TensorBoard `add_image`.
    """
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    img_hwc = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    rgb_uint8 = np.clip((img_hwc * std + mean) * 255.0, 0.0, 255.0).astype(np.uint8)
    bgr = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]

    # Ground-truth boxes in green
    for box in target["boxes"].detach().cpu():
        x1, y1, x2, y2 = [int(round(v)) for v in box.tolist()]
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(bgr, "GT", (x1 + 2, max(y1 + 14, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 220, 0), 1)

    # Predicted boxes in orange/red
    for box_norm, score in zip(pred["boxes_xyxy_norm"][:5], pred["scores"][:5]):
        nx1, ny1, nx2, ny2 = box_norm.tolist()
        x1, y1 = int(round(nx1 * w)), int(round(ny1 * h))
        x2, y2 = int(round(nx2 * w)), int(round(ny2 * h))
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 100, 255), 2)
        cv2.putText(
            bgr,
            f"Pred {float(score):.2f}",
            (x1 + 2, max(y1 - 4, 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 100, 255),
            1,
        )

    vis_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(vis_rgb.transpose(2, 0, 1)).to(torch.uint8)


def render_augmented_training_tensor(image_tensor: torch.Tensor, target: dict[str, torch.Tensor]) -> torch.Tensor:
    """Render an augmented training image with its transformed ground-truth boxes."""
    mean = np.asarray(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    img_hwc = image_tensor.detach().cpu().permute(1, 2, 0).numpy()
    rgb = np.clip((img_hwc * std + mean) * 255.0, 0.0, 255.0).astype(np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for box in target["boxes"].detach().cpu():
        x1, y1, x2, y2 = (int(round(v)) for v in box.tolist())
        cv2.rectangle(bgr, (x1, y1), (x2, y2), (0, 220, 0), 2)
    cv2.putText(bgr, "Augmented training sample", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (0, 220, 255), 2, cv2.LINE_AA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb.transpose(2, 0, 1)).to(torch.uint8)


# ---------------------------------------------------------------------------
# Early Stopping & Checkpointing
# ---------------------------------------------------------------------------
class EarlyStopping:
    """Stop training when validation loss fails to improve for `patience` epochs."""

    def __init__(self, patience: int = 7, min_delta: float = 1e-4) -> None:
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_loss = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        """Update early stopping state; returns True if a new best val_loss was achieved."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = float(val_loss)
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


def save_checkpoint(
    path: Path,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    best_val_loss: float,
    val_metrics: dict[str, Any],
    training_config: dict[str, Any],
) -> None:
    """Save model weights, optimizer/scheduler state, and metadata to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": int(epoch),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": float(best_val_loss),
            "val_metrics": val_metrics,
            "model_config": {
                "architecture": model.__class__.__name__,
                "input_size": int(getattr(model, "input_size", 416)),
                "grid_size": int(getattr(model, "grid_size", 13)),
                "center_encoding": "global_sigmoid_v2",
            },
            "training_config": training_config,
        },
        path,
    )


# ---------------------------------------------------------------------------
# Train & Validation Epoch Functions
# ---------------------------------------------------------------------------
def train_one_epoch(
    model: PCBCNNDetector,
    loader: Any,
    criterion: PCBDetectionLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, float]:
    """Run one manual PyTorch training epoch over `loader`."""
    model.train()
    totals = {"total": 0.0, "box": 0.0, "obj_conf": 0.0, "noobj_conf": 0.0}
    batches_run = 0

    for batch_idx, (images, targets) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = images.to(device)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss_dict = criterion(outputs, targets)
        loss = loss_dict["total_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        totals["total"] += float(loss.item())
        totals["box"] += float(loss_dict["box_loss"].item())
        totals["obj_conf"] += float(loss_dict["obj_conf_loss"].item())
        totals["noobj_conf"] += float(loss_dict["noobj_conf_loss"].item())
        batches_run += 1

    denom = float(max(batches_run, 1))
    return {k: v / denom for k, v in totals.items()}


def validate_one_epoch(
    model: PCBCNNDetector,
    loader: Any,
    criterion: PCBDetectionLoss,
    device: torch.device,
    eval_conf_threshold: float = 0.25,
    nms_iou_threshold: float = 0.45,
    iou_threshold: float = 0.50,
    max_batches: int | None = None,
) -> tuple[dict[str, float], dict[str, float | int], list[torch.Tensor]]:
    """Run validation with `model.eval()` and `torch.no_grad()`, returning losses, metrics & previews."""
    model.eval()
    totals = {"total": 0.0, "box": 0.0, "obj_conf": 0.0, "noobj_conf": 0.0}
    batches_run = 0

    all_preds_ap: list[dict[str, torch.Tensor]] = []
    all_targets: list[dict[str, torch.Tensor]] = []
    preview_tensors: list[torch.Tensor] = []

    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            images = images.to(device)
            outputs = model(images)
            loss_dict = criterion(outputs, targets)

            totals["total"] += float(loss_dict["total_loss"].item())
            totals["box"] += float(loss_dict["box_loss"].item())
            totals["obj_conf"] += float(loss_dict["obj_conf_loss"].item())
            totals["noobj_conf"] += float(loss_dict["noobj_conf_loss"].item())
            batches_run += 1

            # Decode with low floor (0.05) for AP@0.50; evaluate_predictions applies eval_conf_threshold
            decoded_ap = decode_batch_predictions(
                outputs, conf_threshold=0.05, nms_iou_threshold=nms_iou_threshold
            )
            all_preds_ap.extend(decoded_ap)
            all_targets.extend(targets)

            if batch_idx == 0:
                decoded_op = decode_batch_predictions(
                    outputs,
                    conf_threshold=eval_conf_threshold,
                    nms_iou_threshold=nms_iou_threshold,
                )
                for i in range(min(2, images.shape[0])):
                    preview_tensors.append(
                        render_detection_preview_tensor(images[i], targets[i], decoded_op[i])
                    )

    denom = float(max(batches_run, 1))
    avg_losses = {k: v / denom for k, v in totals.items()}
    metrics = evaluate_predictions(
        all_preds_ap,
        all_targets,
        eval_conf_threshold=eval_conf_threshold,
        iou_threshold=iou_threshold,
    )
    return avg_losses, metrics, preview_tensors


# ---------------------------------------------------------------------------
# Pre-Training Tests (Task 8)
# ---------------------------------------------------------------------------
def run_pretraining_tests(
    coco_json: Path = DEFAULT_COCO_JSON,
    raw_dir: Path = DEFAULT_RAW_IMAGES_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = DEFAULT_SEED,
) -> None:
    """
    Verify one-batch training update, one-batch validation, and TensorBoard logging
    before running multi-epoch training.
    """
    print("=" * 68)
    print("PHASE 2 — STEP 4: PRE-TRAINING PIPELINE TESTS")
    print("=" * 68)
    seed_everything(seed)
    device = torch.device("cpu")

    train_loader, val_loader, train_ds, val_ds = create_dataloaders(
        coco_json_path=coco_json,
        raw_images_dir=raw_dir,
        batch_size=batch_size,
        train_augment=True,
        seed=seed,
        num_workers=0,
    )
    model = PCBCNNDetector(input_size=DEFAULT_TARGET_SIZE[0], grid_size=13).to(device)
    criterion = PCBDetectionLoss(grid_size=13)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # 1-3. One-batch training + weight update verification
    w_before = model.head[-1].weight.detach().clone()
    train_stats = train_one_epoch(model, train_loader, criterion, optimizer, device, max_batches=1)
    w_after = model.head[-1].weight.detach().clone()
    param_delta = float((w_after - w_before).abs().max().item())
    assert param_delta > 0.0, "Optimizer did not update model parameters!"
    print(f"1-batch train loss           : {train_stats['total']:.4f}")
    print(f"Head weight max |delta|      : {param_delta:.6f} (optimizer update verified)")

    # 4. One-batch validation check
    val_stats, val_metrics, previews = validate_one_epoch(
        model, val_loader, criterion, device, max_batches=1
    )
    print(
        f"1-batch val loss / metrics   : loss={val_stats['total']:.4f} | "
        f"P={val_metrics['precision']:.3f} R={val_metrics['recall']:.3f} "
        f"mAP@0.50={val_metrics['map50']:.3f}"
    )

    # 5. TensorBoard SummaryWriter check
    tb_test_dir = RUNS_DIR / "_test_probe"
    writer = SummaryWriter(log_dir=str(tb_test_dir))
    writer.add_scalar("Test/train_loss", train_stats["total"], 0)
    writer.add_scalar("Test/val_loss", val_stats["total"], 0)
    if previews:
        writer.add_image("Test/val_preview", previews[0], 0)
    writer.flush()
    writer.close()
    event_files = list(tb_test_dir.glob("events.out.tfevents.*"))
    assert len(event_files) >= 1, "TensorBoard failed to write event file!"
    print(f"TensorBoard event file       : {event_files[0].name} (verified)")
    print("=" * 68)
    print("PRE-TRAINING ONE-BATCH & TENSORBOARD TESTS PASSED.")
    print("=" * 68)


# ---------------------------------------------------------------------------
# Full Training Orchestration
# ---------------------------------------------------------------------------
def run_training(
    epochs: int = 20,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 7,
    scheduler_patience: int = 3,
    eval_conf_threshold: float = 0.25,
    iou_threshold: float = 0.50,
    seed: int = DEFAULT_SEED,
    coco_json: Path = DEFAULT_COCO_JSON,
    raw_dir: Path = DEFAULT_RAW_IMAGES_DIR,
    models_dir: Path = MODELS_DIR,
    runs_dir: Path = RUNS_DIR,
    run_name: str | None = None,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Execute complete reproducible training, validation, scheduling, early stopping & checkpointing."""
    seed_everything(seed)
    device = torch.device("cpu")

    train_loader, val_loader, train_ds, val_ds = create_dataloaders(
        coco_json_path=coco_json,
        raw_images_dir=raw_dir,
        target_size=DEFAULT_TARGET_SIZE,
        batch_size=batch_size,
        val_ratio=DEFAULT_VAL_RATIO,
        seed=seed,
        train_augment=True,
        num_workers=0,
    )

    model = PCBCNNDetector(input_size=DEFAULT_TARGET_SIZE[0], grid_size=13).to(device)
    total_params, trainable_params = count_parameters(model)
    criterion = PCBDetectionLoss(grid_size=13)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=scheduler_patience, min_lr=1e-5
    )
    early_stopping = EarlyStopping(patience=patience, min_delta=1e-4)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = run_name or f"pcb_detector_{timestamp}"
    tb_dir = runs_dir / exp_name
    writer = SummaryWriter(log_dir=str(tb_dir))

    training_config = {
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "patience": patience,
        "scheduler": "ReduceLROnPlateau(factor=0.5, patience=" + str(scheduler_patience) + ")",
        "optimizer": "AdamW",
        "eval_conf_threshold": eval_conf_threshold,
        "iou_threshold": iou_threshold,
        "seed": seed,
        "device": str(device),
        "train_images": len(train_ds),
        "val_images": len(val_ds),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "max_batches": max_batches,
    }

    best_ckpt_path = models_dir / "best_pcb_detector.pt"
    last_ckpt_path = models_dir / "last_pcb_detector.pt"

    print("=" * 72)
    print(f"STARTING TRAINING: {exp_name}")
    print(
        f"Device: {device} | Train: {len(train_ds)} imgs | Val: {len(val_ds)} imgs | "
        f"Batch: {batch_size} | Epochs: {epochs} | Params: {total_params:,}"
    )
    print("=" * 72)

    history: list[dict[str, Any]] = []
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_stats = train_one_epoch(
            model, train_loader, criterion, optimizer, device, max_batches=max_batches
        )
        val_stats, val_metrics, previews = validate_one_epoch(
            model,
            val_loader,
            criterion,
            device,
            eval_conf_threshold=eval_conf_threshold,
            iou_threshold=iou_threshold,
            max_batches=max_batches,
        )

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(val_stats["total"])
        is_best = early_stopping.step(val_stats["total"])
        epoch_sec = time.time() - t0

        # TensorBoard logging
        writer.add_scalar("Loss/train_total", train_stats["total"], epoch)
        writer.add_scalar("Loss/val_total", val_stats["total"], epoch)
        writer.add_scalar("Loss/train_box", train_stats["box"], epoch)
        writer.add_scalar("Loss/val_box", val_stats["box"], epoch)
        writer.add_scalar("Loss/train_obj_conf", train_stats["obj_conf"], epoch)
        writer.add_scalar("Loss/val_obj_conf", val_stats["obj_conf"], epoch)
        writer.add_scalar("Loss/train_noobj_conf", train_stats["noobj_conf"], epoch)
        writer.add_scalar("Loss/val_noobj_conf", val_stats["noobj_conf"], epoch)
        writer.add_scalar("LR/learning_rate", current_lr, epoch)
        writer.add_scalar("Metrics/val_precision", val_metrics["precision"], epoch)
        writer.add_scalar("Metrics/val_recall", val_metrics["recall"], epoch)
        writer.add_scalar("Metrics/val_f1", val_metrics["f1"], epoch)
        writer.add_scalar("Metrics/val_mAP50", val_metrics["map50"], epoch)
        writer.add_scalar("Metrics/val_mean_iou", val_metrics["mean_iou"], epoch)
        for p_idx, img_vis in enumerate(previews):
            writer.add_image(f"Visuals/val_sample_{p_idx}", img_vis, epoch)

        # Capture two guaranteed augmented samples with their transformed boxes.
        # Use the training dataset's seeded augmentation RNG so the previews remain
        # reproducible across runs without changing the training batches.
        original_prob = train_ds.augment_prob
        train_ds.augment_prob = 1.0
        try:
            for p_idx in range(min(2, len(train_ds))):
                aug_image, aug_target = train_ds[p_idx]
                writer.add_image(
                    f"Visuals/augmented_train_sample_{p_idx}",
                    render_augmented_training_tensor(aug_image, aug_target),
                    epoch,
                )
        finally:
            train_ds.augment_prob = original_prob

        if is_best:
            best_epoch = epoch
            save_checkpoint(
                best_ckpt_path,
                epoch,
                model,
                optimizer,
                scheduler,
                early_stopping.best_loss,
                val_metrics,
                training_config,
            )

        save_checkpoint(
            last_ckpt_path,
            epoch,
            model,
            optimizer,
            scheduler,
            early_stopping.best_loss,
            val_metrics,
            training_config,
        )

        record = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": round(train_stats["total"], 4),
            "val_loss": round(val_stats["total"], 4),
            "val_box_loss": round(val_stats["box"], 4),
            "val_obj_conf_loss": round(val_stats["obj_conf"], 4),
            "precision": round(float(val_metrics["precision"]), 4),
            "recall": round(float(val_metrics["recall"]), 4),
            "f1": round(float(val_metrics["f1"]), 4),
            "map50": round(float(val_metrics["map50"]), 4),
            "mean_iou": round(float(val_metrics["mean_iou"]), 4),
            "is_best": is_best,
            "elapsed_sec": round(epoch_sec, 2),
        }
        history.append(record)

        star = " *BEST*" if is_best else ""
        print(
            f"Epoch {epoch:02d}/{epochs:02d} ({epoch_sec:.1f}s) | lr={current_lr:.1e} | "
            f"train_loss={train_stats['total']:.4f} | val_loss={val_stats['total']:.4f} | "
            f"P={val_metrics['precision']:.3f} R={val_metrics['recall']:.3f} "
            f"F1={val_metrics['f1']:.3f} mAP@0.50={val_metrics['map50']:.3f} "
            f"IoU={val_metrics['mean_iou']:.3f}{star}"
        )

        if early_stopping.should_stop:
            print(f"[EarlyStopping] Stopping at epoch {epoch} (no improvement for {patience} epochs).")
            break

    writer.flush()
    writer.close()

    # Restore best checkpoint for final evaluation
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    final_val_stats, final_metrics, _ = validate_one_epoch(
        model,
        val_loader,
        criterion,
        device,
        eval_conf_threshold=eval_conf_threshold,
        iou_threshold=iou_threshold,
        max_batches=max_batches,
    )

    summary = {
        "experiment_name": exp_name,
        "best_epoch": int(best_ckpt["epoch"]),
        "best_val_loss": float(final_val_stats["total"]),
        "final_val_metrics": final_metrics,
        "tensorboard_dir": str(tb_dir),
        "best_checkpoint": str(best_ckpt_path),
        "training_config": training_config,
        "history": history,
    }
    models_dir.mkdir(parents=True, exist_ok=True)
    with open(models_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 72)
    print(f"FINAL EVALUATION (RESTORED BEST EPOCH {best_ckpt['epoch']}):")
    print(
        f"val_loss={final_val_stats['total']:.4f} | "
        f"Precision={final_metrics['precision']:.4f} | Recall={final_metrics['recall']:.4f} | "
        f"F1={final_metrics['f1']:.4f} | mAP@0.50={final_metrics['map50']:.4f} | "
        f"MeanIoU={final_metrics['mean_iou']:.4f} | "
        f"TP={final_metrics['tp']} FP={final_metrics['fp']} FN={final_metrics['fn']}"
    )
    print(f"Saved best checkpoint : {best_ckpt_path}")
    print(f"TensorBoard logs      : {tb_dir}")
    print("=" * 72)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2 Step 4: Train PCBCNNDetector")
    parser.add_argument("--test-only", action="store_true", help="Run 1-batch & TensorBoard tests only.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a short 2-epoch smoke test.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--scheduler-patience", type=int, default=3)
    parser.add_argument("--conf-threshold", type=float, default=0.25)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.test_only:
        run_pretraining_tests(batch_size=args.batch_size, seed=args.seed)
        return

    if args.smoke_test:
        run_pretraining_tests(batch_size=args.batch_size, seed=args.seed)
        run_training(
            epochs=2,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            scheduler_patience=args.scheduler_patience,
            eval_conf_threshold=args.conf_threshold,
            iou_threshold=args.iou_threshold,
            seed=args.seed,
            max_batches=args.max_batches or 4,
            run_name=args.run_name or "smoke_test",
        )
        return

    run_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        scheduler_patience=args.scheduler_patience,
        eval_conf_threshold=args.conf_threshold,
        iou_threshold=args.iou_threshold,
        seed=args.seed,
        max_batches=args.max_batches,
        run_name=args.run_name,
    )


if __name__ == "__main__":
    main()
