"""
Phase 2 — Step 5: Model Inference & Visual Evaluation (`inference.py`).

Loads the trained `PCBCNNDetector` checkpoint (`models/best_pcb_detector.pt`),
applies the exact training OpenCV preprocessing (`resize` + BGR->RGB + ImageNet
normalization), runs inference on CPU, decodes normalized bounding boxes, applies
confidence filtering and Non-Maximum Suppression (NMS), draws predicted bounding
boxes onto the original image, and generates validation comparison grids
(`Original | Ground Truth | Predicted`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from dataset import (
    DEFAULT_COCO_JSON,
    DEFAULT_RAW_IMAGES_DIR,
    DEFAULT_SEED,
    DEFAULT_VAL_RATIO,
    PCBDetectionDataset,
    create_train_val_splits,
)
from loss import cxcywh_to_xyxy
from model import PCBCNNDetector
from preprocessing import IMAGENET_MEAN, IMAGENET_STD, normalize_image
from train import nms_xyxy

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = BASE_DIR / "models" / "best_pcb_detector.pt"
DEFAULT_OUTPUT_DIR = BASE_DIR / "data" / "inference_outputs"
DEFAULT_COMPARISON_DIR = BASE_DIR / "data" / "inference_comparisons"


def load_trained_model(
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT,
    device: torch.device | None = None,
) -> tuple[PCBCNNDetector, dict[str, Any]]:
    """Load `PCBCNNDetector` weights and metadata from a saved training checkpoint."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    if device is None:
        device = torch.device("cpu")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = ckpt.get("model_config", {})
    if model_cfg.get("center_encoding") != "global_sigmoid_v2":
        raise ValueError(
            f"Checkpoint {ckpt_path} uses an incompatible or unversioned box-center decoder. "
            "Retrain with the current model.py/train.py before inference."
        )
    input_size = int(model_cfg.get("input_size", 416))
    grid_size = int(model_cfg.get("grid_size", 13))

    model = PCBCNNDetector(input_size=input_size, grid_size=grid_size).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def preprocess_bgr_image(
    image_bgr: np.ndarray,
    input_size: int = 416,
) -> torch.Tensor:
    """
    Apply the exact training preprocessing pipeline to a BGR OpenCV image:
      1. Resize to (input_size, input_size)
      2. Convert BGR -> RGB and normalize with ImageNet mean/std
      3. Transpose HWC -> CHW and add batch dimension -> (1, 3, H, W) float32 tensor
    """
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input BGR image is empty or invalid.")
    orig_h, orig_w = image_bgr.shape[:2]
    interp = cv2.INTER_AREA if (input_size < orig_w or input_size < orig_h) else cv2.INTER_LINEAR
    resized_bgr = cv2.resize(image_bgr, (input_size, input_size), interpolation=interp)

    norm_rgb = normalize_image(
        resized_bgr,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
        bgr_to_rgb=True,
    )
    chw_rgb = np.transpose(norm_rgb, (2, 0, 1))
    tensor = torch.from_numpy(np.ascontiguousarray(chw_rgb)).to(torch.float32)
    return tensor.unsqueeze(0)


def predict_image(
    model: PCBCNNDetector,
    image_bgr: np.ndarray,
    conf_threshold: float = 0.75,
    nms_iou_threshold: float = 0.45,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """
    Run inference on one BGR image and return NMS-filtered boxes in both normalized
    [x1, y1, x2, y2] and original pixel [x1, y1, x2, y2] coordinates.
    """
    if device is None:
        device = next(model.parameters()).device

    orig_h, orig_w = image_bgr.shape[:2]
    input_tensor = preprocess_bgr_image(image_bgr, input_size=model.input_size).to(device)

    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor)

    scores = outputs["flat_conf"][0].detach().cpu()            # (169,)
    boxes_cxcywh = outputs["flat_boxes_norm"][0].detach().cpu()  # (169, 4)

    keep_mask = scores >= conf_threshold
    if not keep_mask.any():
        return {
            "boxes_xyxy_norm": np.zeros((0, 4), dtype=np.float32),
            "boxes_xyxy_px": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
        }

    filt_scores = scores[keep_mask]
    filt_xyxy_norm = cxcywh_to_xyxy(boxes_cxcywh[keep_mask]).clamp(0.0, 1.0)
    nms_idx = nms_xyxy(filt_xyxy_norm, filt_scores, iou_threshold=nms_iou_threshold)

    kept_norm = filt_xyxy_norm[nms_idx].numpy()
    kept_scores = filt_scores[nms_idx].numpy()

    kept_px = kept_norm.copy()
    kept_px[:, [0, 2]] *= float(orig_w)
    kept_px[:, [1, 3]] *= float(orig_h)

    return {
        "boxes_xyxy_norm": kept_norm,
        "boxes_xyxy_px": kept_px,
        "scores": kept_scores,
    }


def draw_boxes_on_bgr(
    image_bgr: np.ndarray,
    boxes_xyxy_px: np.ndarray,
    scores: np.ndarray | None = None,
    color: tuple[int, int, int] = (0, 120, 255),
    label_prefix: str = "circuit_board",
    banner_title: str = "",
) -> np.ndarray:
    """Draw bounding boxes, optional scores, and an optional header banner onto a BGR image."""
    canvas = image_bgr.copy()
    h_img, w_img = canvas.shape[:2]
    max_dim = max(h_img, w_img)
    thickness = max(2, int(round(max_dim / 350.0)))
    font_scale = max(0.55, max_dim / 1200.0)
    font_thickness = max(1, int(round(max_dim / 600.0)))

    for idx, box in enumerate(boxes_xyxy_px):
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        x1 = max(0, min(x1, w_img - 1))
        y1 = max(0, min(y1, h_img - 1))
        x2 = max(0, min(x2, w_img - 1))
        y2 = max(0, min(y2, h_img - 1))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        if scores is not None and idx < len(scores):
            text = f"{label_prefix} {float(scores[idx]):.2f}"
        else:
            text = label_prefix

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
        pad = max(4, thickness * 2)
        ty = max(y1 - pad, th + pad * 2)
        cv2.rectangle(canvas, (x1, ty - th - pad * 2), (x1 + tw + pad * 2, ty + pad), color, -1)
        cv2.putText(
            canvas,
            text,
            (x1 + pad, ty - pad),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA,
        )

    if banner_title:
        banner_h = max(36, int(round(h_img * 0.08)))
        cv2.rectangle(canvas, (0, 0), (w_img, banner_h), (25, 25, 25), -1)
        cv2.putText(
            canvas,
            banner_title,
            (12, int(banner_h * 0.7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.6, banner_h / 45.0),
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return canvas


def run_single_image_inference(
    image_path: Path | str,
    output_path: Path | str,
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT,
    conf_threshold: float = 0.75,
    nms_iou_threshold: float = 0.45,
) -> dict[str, Any]:
    """Load an image from disk, run PCB detector inference, and save the annotated output."""
    img_path = Path(image_path)
    if not img_path.exists():
        raise FileNotFoundError(f"Input image not found: {img_path}")
    image_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError(f"Failed to read valid image: {img_path}")

    model, ckpt = load_trained_model(checkpoint_path)
    result = predict_image(
        model,
        image_bgr,
        conf_threshold=conf_threshold,
        nms_iou_threshold=nms_iou_threshold,
    )

    annotated_bgr = draw_boxes_on_bgr(
        image_bgr,
        result["boxes_xyxy_px"],
        result["scores"],
        color=(0, 120, 255),
        label_prefix="circuit_board",
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), annotated_bgr)

    print(
        f"[Inference] {img_path.name} -> {len(result['scores'])} detections "
        f"(conf>={conf_threshold:.2f}, epoch={ckpt.get('epoch')}) | saved={out_path}"
    )
    return result


def evaluate_validation_samples(
    checkpoint_path: Path | str = DEFAULT_CHECKPOINT,
    coco_json_path: Path | str = DEFAULT_COCO_JSON,
    raw_images_dir: Path | str = DEFAULT_RAW_IMAGES_DIR,
    comparison_dir: Path | str = DEFAULT_COMPARISON_DIR,
    num_samples: int = 8,
    conf_threshold: float = 0.75,
    nms_iou_threshold: float = 0.45,
    tile_size: tuple[int, int] = (480, 480),
) -> list[Path]:
    """
    Run inference on actual validation split images and save 3-panel visual
    comparisons: Original | Ground Truth | Predicted.
    """
    model, ckpt = load_trained_model(checkpoint_path)
    base_ds = PCBDetectionDataset(
        coco_json_path=coco_json_path,
        raw_images_dir=raw_images_dir,
        augment=False,
    )
    _, val_indices = create_train_val_splits(
        total_size=len(base_ds),
        val_ratio=DEFAULT_VAL_RATIO,
        seed=DEFAULT_SEED,
    )
    val_ds = PCBDetectionDataset(
        coco_json_path=coco_json_path,
        raw_images_dir=raw_images_dir,
        indices=val_indices,
        augment=False,
    )

    # Prioritize including any multi-object validation images first, then spread samples
    ordered_indices = sorted(
        range(len(val_ds)),
        key=lambda i: (-len(val_ds.records[i]["annotations"]), i),
    )[:num_samples]

    comparison_dir = Path(comparison_dir)
    comparison_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    print(
        f"[Inference] Generating {len(ordered_indices)} validation comparisons "
        f"(epoch={ckpt.get('epoch')}, conf>={conf_threshold:.2f}, nms<={nms_iou_threshold:.2f})"
    )

    for idx in ordered_indices:
        rec = val_ds.records[idx]
        image_bgr = cv2.imread(str(rec["path"]), cv2.IMREAD_COLOR)
        if image_bgr is None:
            continue

        orig_h, orig_w = image_bgr.shape[:2]
        gt_boxes_px = np.array(
            [
                [
                    ann["bbox"][0],
                    ann["bbox"][1],
                    ann["bbox"][0] + ann["bbox"][2],
                    ann["bbox"][1] + ann["bbox"][3],
                ]
                for ann in rec["annotations"]
            ],
            dtype=np.float32,
        )
        if gt_boxes_px.size == 0:
            gt_boxes_px = np.zeros((0, 4), dtype=np.float32)

        pred = predict_image(
            model,
            image_bgr,
            conf_threshold=conf_threshold,
            nms_iou_threshold=nms_iou_threshold,
        )

        # Resize panels uniformly after drawing so boxes/text stay crisp
        panel_orig = cv2.resize(
            draw_boxes_on_bgr(
                image_bgr,
                np.zeros((0, 4), dtype=np.float32),
                banner_title=f"Original ({orig_w}x{orig_h})",
            ),
            tile_size,
            interpolation=cv2.INTER_AREA,
        )
        panel_gt = cv2.resize(
            draw_boxes_on_bgr(
                image_bgr,
                gt_boxes_px,
                color=(0, 200, 0),
                label_prefix="GT pcb",
                banner_title=f"Ground Truth ({len(gt_boxes_px)})",
            ),
            tile_size,
            interpolation=cv2.INTER_AREA,
        )
        panel_pred = cv2.resize(
            draw_boxes_on_bgr(
                image_bgr,
                pred["boxes_xyxy_px"],
                pred["scores"],
                color=(0, 120, 255),
                label_prefix="pred",
                banner_title=f"Predicted ({len(pred['scores'])})",
            ),
            tile_size,
            interpolation=cv2.INTER_AREA,
        )

        grid = np.hstack([panel_orig, panel_gt, panel_pred])
        out_file = comparison_dir / f"compare_{rec['file_name']}"
        cv2.imwrite(str(out_file), grid)
        saved_paths.append(out_file)

        scores_str = [round(float(s), 3) for s in pred["scores"]]
        print(
            f"  {rec['file_name']} | GT={len(gt_boxes_px)} | Pred={len(pred['scores'])} "
            f"| scores={scores_str} -> {out_file.name}"
        )

    return saved_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2 Step 5: PCB Detector Inference")
    parser.add_argument("--image", type=Path, default=None, help="Path to a single input image.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "predicted.jpg",
        help="Path to save annotated single-image prediction.",
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--conf-threshold", type=float, default=0.75)
    parser.add_argument("--nms-threshold", type=float, default=0.45)
    parser.add_argument(
        "--eval-val-samples",
        type=int,
        default=8,
        help="Number of validation images to evaluate and save as comparison grids.",
    )
    parser.add_argument("--comparison-dir", type=Path, default=DEFAULT_COMPARISON_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.image is not None:
        run_single_image_inference(
            image_path=args.image,
            output_path=args.output,
            checkpoint_path=args.checkpoint,
            conf_threshold=args.conf_threshold,
            nms_iou_threshold=args.nms_threshold,
        )
    else:
        saved = evaluate_validation_samples(
            checkpoint_path=args.checkpoint,
            comparison_dir=args.comparison_dir,
            num_samples=args.eval_val_samples,
            conf_threshold=args.conf_threshold,
            nms_iou_threshold=args.nms_threshold,
        )
        print(f"[Inference] Saved {len(saved)} validation comparison images to {args.comparison_dir}")


if __name__ == "__main__":
    main()
