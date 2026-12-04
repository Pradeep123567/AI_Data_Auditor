"""
Phase 2 — Step 3: Custom Target Assignment & Object Detection Loss (`loss.py`).

Converts variable-length ground-truth COCO bounding boxes from `dataset.py` into the
13x13 grid representation predicted by `PCBCNNDetector` (`model.py`), detects and
resolves grid-cell collisions without silently discarding objects, and computes a
differentiable multi-component object detection loss:
  1. Objectness / Confidence Loss (weighted BCEWithLogits for object vs. background cells)
  2. Bounding-Box Regression Loss (Smooth L1 on [cx, cy, sqrt(w), sqrt(h)] + GIoU loss)
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert normalized [cx, cy, w, h] boxes of shape (..., 4) to [x1, y1, x2, y2]."""
    cx, cy, w, h = boxes.unbind(dim=-1)
    half_w = 0.5 * w
    half_h = 0.5 * h
    return torch.stack([cx - half_w, cy - half_h, cx + half_w, cy + half_h], dim=-1)


def compute_giou(pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
    """
    Compute Generalized IoU (GIoU) between aligned normalized [cx, cy, w, h] boxes.

    Args:
        pred_boxes:   FloatTensor (M, 4)
        target_boxes: FloatTensor (M, 4)
    Returns:
        giou: FloatTensor (M,) in [-1.0, 1.0]
    """
    p_xyxy = cxcywh_to_xyxy(pred_boxes)
    t_xyxy = cxcywh_to_xyxy(target_boxes)

    inter_x1 = torch.maximum(p_xyxy[:, 0], t_xyxy[:, 0])
    inter_y1 = torch.maximum(p_xyxy[:, 1], t_xyxy[:, 1])
    inter_x2 = torch.minimum(p_xyxy[:, 2], t_xyxy[:, 2])
    inter_y2 = torch.minimum(p_xyxy[:, 3], t_xyxy[:, 3])

    inter_w = (inter_x2 - inter_x1).clamp(min=0.0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0.0)
    inter_area = inter_w * inter_h

    area_p = (p_xyxy[:, 2] - p_xyxy[:, 0]).clamp(min=0.0) * (
        p_xyxy[:, 3] - p_xyxy[:, 1]
    ).clamp(min=0.0)
    area_t = (t_xyxy[:, 2] - t_xyxy[:, 0]).clamp(min=0.0) * (
        t_xyxy[:, 3] - t_xyxy[:, 1]
    ).clamp(min=0.0)
    union = area_p + area_t - inter_area + 1e-7
    iou = inter_area / union

    enc_x1 = torch.minimum(p_xyxy[:, 0], t_xyxy[:, 0])
    enc_y1 = torch.minimum(p_xyxy[:, 1], t_xyxy[:, 1])
    enc_x2 = torch.maximum(p_xyxy[:, 2], t_xyxy[:, 2])
    enc_y2 = torch.maximum(p_xyxy[:, 3], t_xyxy[:, 3])
    enc_area = (enc_x2 - enc_x1).clamp(min=0.0) * (enc_y2 - enc_y1).clamp(min=0.0) + 1e-7

    return iou - (enc_area - union) / enc_area


def _find_closest_free_cell(
    occupied: torch.Tensor,
    target_gx_float: float,
    target_gy_float: float,
    grid_size: int,
) -> tuple[int, int] | None:
    """Find the unoccupied (gy, gx) cell closest in Euclidean distance to the object center."""
    free_coords = torch.nonzero(~occupied, as_tuple=False)  # (K, 2) -> (gy, gx)
    if free_coords.numel() == 0:
        return None
    dy = free_coords[:, 0].float() + 0.5 - target_gy_float
    dx = free_coords[:, 1].float() + 0.5 - target_gx_float
    dist_sq = dx * dx + dy * dy
    best_idx = int(torch.argmin(dist_sq).item())
    return int(free_coords[best_idx, 0].item()), int(free_coords[best_idx, 1].item())


def assign_targets_to_grid(
    targets: list[dict[str, torch.Tensor]],
    grid_size: int = 13,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """
    Assign ground-truth normalized [cx, cy, w, h] boxes onto a (B, G, G) detection grid.

    Collision policy:
      - Objects in an image are sorted by descending area so larger boards claim their
        exact center cell first.
      - If another object already occupies cell (gy, gx), a collision is explicitly
        recorded and the additional object is reassigned to the nearest unoccupied
        grid cell rather than silently overwriting or discarding either object.

    Returns dict with:
      - "obj_mask":       BoolTensor  (B, G, G)
      - "target_conf":    FloatTensor (B, G, G, 1)
      - "target_boxes":   FloatTensor (B, G, G, 4) normalized [cx, cy, w, h]
      - "num_collisions": int
      - "collision_details": list[dict[str, Any]]
      - "assigned_count": int
    """
    batch_size = len(targets)
    if device is None:
        device = targets[0]["boxes_norm"].device if batch_size > 0 else torch.device("cpu")

    obj_mask = torch.zeros((batch_size, grid_size, grid_size), dtype=torch.bool, device=device)
    target_boxes = torch.zeros(
        (batch_size, grid_size, grid_size, 4), dtype=torch.float32, device=device
    )

    num_collisions = 0
    collision_details: list[dict[str, Any]] = []
    assigned_count = 0

    for b_idx, tgt in enumerate(targets):
        boxes_norm = tgt["boxes_norm"].to(device=device, dtype=torch.float32)
        if boxes_norm.numel() == 0:
            continue

        # Sort descending by box area so primary boards claim their exact center cell first.
        # Box centers remain global normalized coordinates even when a collision forces
        # a box onto another object's free cell.
        areas = boxes_norm[:, 2] * boxes_norm[:, 3]
        order = torch.argsort(areas, descending=True)

        for obj_i in order.tolist():
            box = boxes_norm[obj_i]
            cx = float(box[0].clamp(0.0, 1.0 - 1e-6).item())
            cy = float(box[1].clamp(0.0, 1.0 - 1e-6).item())
            bw = float(box[2].clamp(min=1e-4, max=1.0).item())
            bh = float(box[3].clamp(min=1e-4, max=1.0).item())

            gx_float = cx * float(grid_size)
            gy_float = cy * float(grid_size)
            gx = min(max(int(gx_float), 0), grid_size - 1)
            gy = min(max(int(gy_float), 0), grid_size - 1)

            if obj_mask[b_idx, gy, gx]:
                num_collisions += 1
                free_cell = _find_closest_free_cell(obj_mask[b_idx], gx_float, gy_float, grid_size)
                if free_cell is None:
                    raise RuntimeError(
                        f"Grid capacity exceeded ({grid_size * grid_size} cells) for batch item {b_idx}."
                    )
                new_gy, new_gx = free_cell
                collision_details.append(
                    {
                        "batch_index": b_idx,
                        "original_cell": (gy, gx),
                        "reassigned_cell": (new_gy, new_gx),
                        "box": [cx, cy, bw, bh],
                    }
                )
                gy, gx = new_gy, new_gx

            obj_mask[b_idx, gy, gx] = True
            target_boxes[b_idx, gy, gx] = torch.tensor(
                [cx, cy, bw, bh], dtype=torch.float32, device=device
            )
            assigned_count += 1

    target_conf = obj_mask.unsqueeze(-1).to(dtype=torch.float32)
    return {
        "obj_mask": obj_mask,
        "target_conf": target_conf,
        "target_boxes": target_boxes,
        "num_collisions": num_collisions,
        "collision_details": collision_details,
        "assigned_count": assigned_count,
    }


class PCBDetectionLoss(nn.Module):
    """
    Custom multi-component object detection loss for `PCBCNNDetector`.

    Components:
      1. Positive Confidence Loss: BCEWithLogits averaged over object cells (weight `lambda_obj`).
      2. Negative Confidence Loss: BCEWithLogits averaged over no-object cells (weight `lambda_noobj`).
      3. Coordinate Smooth-L1 Loss: Smooth L1 on [cx, cy, sqrt(w), sqrt(h)] at object cells (`lambda_coord`).
      4. GIoU Loss: (1 - GIoU) at object cells (`lambda_giou`).
    """

    def __init__(
        self,
        grid_size: int = 13,
        lambda_coord: float = 5.0,
        lambda_giou: float = 2.0,
        lambda_obj: float = 1.0,
        lambda_noobj: float = 0.5,
        smooth_l1_beta: float = 0.05,
    ) -> None:
        super().__init__()
        self.grid_size = int(grid_size)
        self.lambda_coord = float(lambda_coord)
        self.lambda_giou = float(lambda_giou)
        self.lambda_obj = float(lambda_obj)
        self.lambda_noobj = float(lambda_noobj)
        self.smooth_l1_beta = float(smooth_l1_beta)

    def forward(
        self,
        predictions: dict[str, torch.Tensor],
        targets: list[dict[str, torch.Tensor]],
    ) -> dict[str, Any]:
        conf_logits = predictions["conf_logits"]  # (B, G, G, 1)
        pred_boxes = predictions["boxes_norm"]    # (B, G, G, 4)
        device = conf_logits.device

        assigned = assign_targets_to_grid(targets, grid_size=self.grid_size, device=device)
        obj_mask: torch.Tensor = assigned["obj_mask"]          # (B, G, G)
        target_conf: torch.Tensor = assigned["target_conf"]    # (B, G, G, 1)
        target_boxes: torch.Tensor = assigned["target_boxes"]  # (B, G, G, 4)

        # 1. Objectness / Confidence Loss (normalized separately on pos & neg cells)
        bce_all = F.binary_cross_entropy_with_logits(conf_logits, target_conf, reduction="none")
        pos_mask_exp = obj_mask.unsqueeze(-1)
        neg_mask_exp = ~pos_mask_exp

        num_pos = int(obj_mask.sum().item())
        num_neg = int((~obj_mask).sum().item())

        if num_pos > 0:
            obj_conf_loss = (bce_all * pos_mask_exp.float()).sum() / float(num_pos)
        else:
            obj_conf_loss = conf_logits.sum() * 0.0

        if num_neg > 0:
            noobj_conf_loss = (bce_all * neg_mask_exp.float()).sum() / float(num_neg)
        else:
            noobj_conf_loss = conf_logits.sum() * 0.0

        # 2. Bounding-box Regression Loss (computed only on positive object cells)
        if num_pos > 0:
            p_pos = pred_boxes[obj_mask]    # (M, 4)
            t_pos = target_boxes[obj_mask]  # (M, 4)

            p_encoded = torch.stack(
                [
                    p_pos[:, 0],
                    p_pos[:, 1],
                    torch.sqrt(p_pos[:, 2].clamp(min=1e-4)),
                    torch.sqrt(p_pos[:, 3].clamp(min=1e-4)),
                ],
                dim=-1,
            )
            t_encoded = torch.stack(
                [
                    t_pos[:, 0],
                    t_pos[:, 1],
                    torch.sqrt(t_pos[:, 2].clamp(min=1e-4)),
                    torch.sqrt(t_pos[:, 3].clamp(min=1e-4)),
                ],
                dim=-1,
            )
            coord_loss = F.smooth_l1_loss(
                p_encoded, t_encoded, beta=self.smooth_l1_beta, reduction="mean"
            )
            giou = compute_giou(p_pos, t_pos)
            giou_loss = (1.0 - giou).mean()
            box_loss = self.lambda_coord * coord_loss + self.lambda_giou * giou_loss
        else:
            coord_loss = pred_boxes.sum() * 0.0
            giou_loss = pred_boxes.sum() * 0.0
            box_loss = pred_boxes.sum() * 0.0

        total_loss = (
            box_loss
            + self.lambda_obj * obj_conf_loss
            + self.lambda_noobj * noobj_conf_loss
        )

        return {
            "total_loss": total_loss,
            "box_loss": box_loss.detach(),
            "coord_loss": coord_loss.detach(),
            "giou_loss": giou_loss.detach(),
            "obj_conf_loss": obj_conf_loss.detach(),
            "noobj_conf_loss": noobj_conf_loss.detach(),
            "num_pos": num_pos,
            "num_neg": num_neg,
            "num_collisions": assigned["num_collisions"],
        }


# ---------------------------------------------------------------------------
# Step 3 Verification Tests
# ---------------------------------------------------------------------------
def run_loss_tests() -> None:
    """Verify target assignment, collision handling, loss components, gradients, and decrease."""
    from dataset import PCBDetectionDataset, create_dataloaders
    from model import PCBCNNDetector

    print("=" * 68)
    print("PHASE 2 — STEP 3: TARGET ASSIGNMENT & DETECTION LOSS TESTS")
    print("=" * 68)

    ds = PCBDetectionDataset(augment=False)

    # 1. Single-object target assignment
    _, single_tgt = ds[0]
    assign_single = assign_targets_to_grid([single_tgt], grid_size=13)
    assert assign_single["obj_mask"].shape == (1, 13, 13)
    assert assign_single["target_conf"].shape == (1, 13, 13, 1)
    assert assign_single["target_boxes"].shape == (1, 13, 13, 4)
    assert int(assign_single["obj_mask"].sum().item()) == int(single_tgt["boxes_norm"].shape[0])
    print(
        f"Single-object assignment     : pos_cells={int(assign_single['obj_mask'].sum().item())}, "
        f"target_boxes shape={tuple(assign_single['target_boxes'].shape)}, "
        f"collisions={assign_single['num_collisions']}"
    )

    # 2. Multi-object target assignment (e.g. image_143.jpg with 5 boards)
    multi_idx = max(range(len(ds)), key=lambda i: len(ds.records[i]["annotations"]))
    _, multi_tgt = ds[multi_idx]
    n_multi = int(multi_tgt["boxes_norm"].shape[0])
    assign_multi = assign_targets_to_grid([multi_tgt], grid_size=13)
    assert int(assign_multi["obj_mask"].sum().item()) == n_multi
    print(
        f"Multi-object assignment      : file={ds.records[multi_idx]['file_name']}, "
        f"gt_boxes={n_multi}, assigned_cells={int(assign_multi['obj_mask'].sum().item())}, "
        f"collisions={assign_multi['num_collisions']}"
    )

    # 3. Synthetic grid-cell collision test (2 boxes intentionally in same cell (6, 6))
    collision_tgt = {
        "boxes_norm": torch.tensor(
            [
                [0.51, 0.51, 0.40, 0.35],
                [0.52, 0.50, 0.20, 0.18],
            ],
            dtype=torch.float32,
        )
    }
    assign_col = assign_targets_to_grid([collision_tgt], grid_size=13)
    assert assign_col["num_collisions"] == 1
    assert int(assign_col["obj_mask"].sum().item()) == 2, "Colliding object must NOT be discarded!"
    assigned_boxes = assign_col["target_boxes"][assign_col["obj_mask"]]
    assert all(
        any(torch.allclose(box, expected) for expected in collision_tgt["boxes_norm"])
        for box in assigned_boxes
    ), "Collision reassignment must retain the original global box centers."
    # The decoder's sigmoid centers are global, so every retained target is reachable
    # regardless of which positive objectness cell was assigned.
    assert torch.all((assigned_boxes[:, :2] > 0.0) & (assigned_boxes[:, :2] < 1.0))
    print(
        f"Collision handling test      : collisions={assign_col['num_collisions']}, "
        f"assigned={assign_col['assigned_count']}/2, detail={assign_col['collision_details'][0]}"
    )

    # 4. Real batch loss calculation & gradient check
    torch.manual_seed(42)
    model = PCBCNNDetector(input_size=416, grid_size=13)
    criterion = PCBDetectionLoss(grid_size=13)
    train_loader, _, _, _ = create_dataloaders(batch_size=4, train_augment=False, num_workers=0)
    real_imgs, real_tgts = next(iter(train_loader))

    model.train()
    model.zero_grad(set_to_none=True)
    preds = model(real_imgs)
    loss_dict = criterion(preds, real_tgts)
    total_loss = loss_dict["total_loss"]
    assert torch.isfinite(total_loss)
    total_loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Bad grad: {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero grad: {name}"

    print(
        f"Real batch initial loss      : total={total_loss.item():.4f} | "
        f"box={loss_dict['box_loss'].item():.4f} (coord={loss_dict['coord_loss'].item():.4f}, "
        f"giou={loss_dict['giou_loss'].item():.4f}) | "
        f"obj_conf={loss_dict['obj_conf_loss'].item():.4f} | "
        f"noobj_conf={loss_dict['noobj_conf_loss'].item():.4f}"
    )
    print(f"Real batch grid cells        : pos={loss_dict['num_pos']}, neg={loss_dict['num_neg']}")
    print("Gradient flow check          : all 38 parameter tensors have finite non-zero gradients.")

    # 5. Controlled single-batch optimization sanity test (confirm loss decreases)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses: list[float] = []
    for step in range(8):
        optimizer.zero_grad(set_to_none=True)
        out = model(real_imgs)
        ld = criterion(out, real_tgts)
        ld["total_loss"].backward()
        optimizer.step()
        losses.append(float(ld["total_loss"].item()))

    print(f"Controlled 8-step losses     : {[round(v, 4) for v in losses]}")
    assert losses[-1] < losses[0], f"Expected loss decrease, got {losses[0]:.4f} -> {losses[-1]:.4f}"
    print(f"Loss decreased cleanly       : {losses[0]:.4f} -> {losses[-1]:.4f}")
    print("=" * 68)
    print("ALL TARGET ASSIGNMENT & LOSS TESTS PASSED.")
    print("=" * 68)


if __name__ == "__main__":
    run_loss_tests()
