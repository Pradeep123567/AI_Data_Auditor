"""
Phase 2 — Step 2: Custom CNN Object Detector from Scratch (`model.py`).

Implements a lightweight, CPU-friendly multi-scale single-stage CNN object detector
(`PCBCNNDetector`) using pure `torch.nn` layers initialized from scratch (no pretrained
backbones or external detection frameworks).

Input:
    x: torch.FloatTensor of shape (B, 3, 416, 416) — RGB ImageNet-normalized images.

Output (dict):
    - "raw_grid":        FloatTensor (B, 13, 13, 5)  raw logits [t_o, t_x, t_y, t_w, t_h]
    - "conf_logits":     FloatTensor (B, 13, 13, 1)  objectness logits per grid cell
    - "conf":            FloatTensor (B, 13, 13, 1)  object confidence in (0, 1)
    - "boxes_norm":      FloatTensor (B, 13, 13, 4)  decoded normalized [cx, cy, w, h] in (0, 1)
    - "flat_conf":       FloatTensor (B, 169)        flattened cell confidences
    - "flat_boxes_norm": FloatTensor (B, 169, 4)     flattened normalized [cx, cy, w, h] boxes
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBNReLU(nn.Module):
    """Standard Conv2d -> BatchNorm2d -> ReLU building block initialized from scratch."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PCBCNNDetector(nn.Module):
    """
    Lightweight multi-scale grid-based CNN detector for single-class PCB detection.

    Backbone downsamples (B, 3, 416, 416) across 5 stages to a 13x13 grid (stride 32),
    fuses Stage 4 (26x26, stride 16) and Stage 5 (13x13, stride 32) features, and
    predicts 1 bounding box + object confidence per grid cell (169 predictions/image).
    """

    def __init__(self, input_size: int = 416, grid_size: int = 13) -> None:
        super().__init__()
        if input_size % 32 != 0:
            raise ValueError(f"input_size must be divisible by 32, got {input_size}")
        self.input_size = input_size
        self.grid_size = grid_size

        # Stage 1: 416x416 -> 208x208 (low-level edges, solder-mask color boundaries)
        self.stage1 = nn.Sequential(
            ConvBNReLU(3, 24, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Stage 2: 208x208 -> 104x104 (local trace patterns, pads, corners)
        self.stage2 = nn.Sequential(
            ConvBNReLU(24, 48, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Stage 3: 104x104 -> 52x52 (mid-level component clusters & board edges)
        self.stage3 = nn.Sequential(
            ConvBNReLU(48, 96, kernel_size=3, stride=1, padding=1),
            ConvBNReLU(96, 96, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Stage 4: 52x52 -> 26x26 (fine-scale spatial features, stride 16)
        self.stage4 = nn.Sequential(
            ConvBNReLU(96, 160, kernel_size=3, stride=1, padding=1),
            ConvBNReLU(160, 160, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Stage 5: 26x26 -> 13x13 (global whole-board semantic features, stride 32)
        self.stage5 = nn.Sequential(
            ConvBNReLU(160, 256, kernel_size=3, stride=1, padding=1),
            ConvBNReLU(256, 256, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Multi-scale feature fusion neck: combine Stage 4 (26x26 -> 13x13) & Stage 5 (13x13)
        self.p4_downsample = ConvBNReLU(160, 128, kernel_size=3, stride=2, padding=1)
        self.p5_project = ConvBNReLU(256, 128, kernel_size=1, stride=1, padding=0)
        self.fusion = ConvBNReLU(256, 128, kernel_size=3, stride=1, padding=1)

        # Detection head: outputs 5 values per grid cell -> [t_conf, t_x, t_y, t_w, t_h]
        self.head = nn.Sequential(
            ConvBNReLU(128, 128, kernel_size=3, stride=1, padding=1),
            nn.Conv2d(128, 5, kernel_size=1, stride=1, padding=0, bias=True),
        )

        # Precompute grid cell origin offsets (1, G, G) for decoding normalized centers
        gy, gx = torch.meshgrid(
            torch.arange(grid_size, dtype=torch.float32),
            torch.arange(grid_size, dtype=torch.float32),
            indexing="ij",
        )
        self.register_buffer("grid_x", gx.unsqueeze(0), persistent=False)
        self.register_buffer("grid_y", gy.unsqueeze(0), persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize all convolutional and batch-norm parameters from scratch."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        # Bias initial objectness logit toward low background prior (~0.12)
        final_conv = self.head[-1]
        if isinstance(final_conv, nn.Conv2d) and final_conv.bias is not None:
            with torch.no_grad():
                final_conv.bias[0] = -2.0

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run forward pass and decode bounded normalized predictions."""
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected input shape (B, 3, H, W), got {tuple(x.shape)}")
        if x.shape[2] != self.input_size or x.shape[3] != self.input_size:
            raise ValueError(
                f"Expected spatial dimensions ({self.input_size}, {self.input_size}), "
                f"got ({x.shape[2]}, {x.shape[3]})"
            )

        f1 = self.stage1(x)       # (B, 24, 208, 208)
        f2 = self.stage2(f1)      # (B, 48, 104, 104)
        f3 = self.stage3(f2)      # (B, 96, 52, 52)
        f4 = self.stage4(f3)      # (B, 160, 26, 26)
        f5 = self.stage5(f4)      # (B, 256, 13, 13)

        p4_feat = self.p4_downsample(f4)                    # (B, 128, 13, 13)
        p5_feat = self.p5_project(f5)                       # (B, 128, 13, 13)
        fused = self.fusion(torch.cat([p4_feat, p5_feat], dim=1))  # (B, 128, 13, 13)

        raw = self.head(fused)                              # (B, 5, 13, 13)
        raw_grid = raw.permute(0, 2, 3, 1).contiguous()     # (B, 13, 13, 5)

        if raw_grid.shape[1] != self.grid_size or raw_grid.shape[2] != self.grid_size:
            raise RuntimeError(
                f"Unexpected grid shape {tuple(raw_grid.shape[1:3])}, expected {(self.grid_size, self.grid_size)}"
            )

        conf_logits = raw_grid[..., 0:1]                    # (B, 13, 13, 1)
        conf = torch.sigmoid(conf_logits)                   # (B, 13, 13, 1) in (0, 1)

        # Decode global normalized centers. Cell assignment is used for objectness,
        # but global centers allow collision-reassigned objects to retain their true
        # location instead of forcing the box into an adjacent cell.
        cx = torch.sigmoid(raw_grid[..., 1])
        cy = torch.sigmoid(raw_grid[..., 2])
        bw = torch.sigmoid(raw_grid[..., 3]).clamp(min=1e-4)
        bh = torch.sigmoid(raw_grid[..., 4]).clamp(min=1e-4)
        boxes_norm = torch.stack([cx, cy, bw, bh], dim=-1)  # (B, 13, 13, 4)

        batch_size = x.shape[0]
        num_cells = self.grid_size * self.grid_size
        return {
            "raw_grid": raw_grid,
            "conf_logits": conf_logits,
            "conf": conf,
            "boxes_norm": boxes_norm,
            "flat_conf": conf.reshape(batch_size, num_cells),
            "flat_boxes_norm": boxes_norm.reshape(batch_size, num_cells, 4),
        }


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params) counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def run_model_tests() -> None:
    """Test PCBCNNDetector with dummy input and a real DataLoader batch from dataset.py."""
    from dataset import create_dataloaders

    print("=" * 68)
    print("PHASE 2 — STEP 2: CUSTOM CNN DETECTOR VERIFICATION")
    print("=" * 68)

    torch.manual_seed(42)
    model = PCBCNNDetector(input_size=416, grid_size=13)
    total_params, trainable_params = count_parameters(model)
    print(f"Model class                  : {model.__class__.__name__}")
    print(f"Total / Trainable parameters : {total_params:,} / {trainable_params:,}")
    assert total_params > 0 and total_params == trainable_params

    # Verify parameters are non-trivial & finite after initialization
    for name, param in model.named_parameters():
        assert torch.isfinite(param).all(), f"Non-finite parameter {name}"

    # 1. Dummy input forward pass test
    model.eval()
    dummy_x = torch.randn(2, 3, 416, 416, dtype=torch.float32)
    with torch.no_grad():
        dummy_out = model(dummy_x)

    print(f"Dummy input shape            : {tuple(dummy_x.shape)}")
    print(f"Output raw_grid shape        : {tuple(dummy_out['raw_grid'].shape)}")
    print(f"Output conf shape            : {tuple(dummy_out['conf'].shape)}")
    print(f"Output boxes_norm shape      : {tuple(dummy_out['boxes_norm'].shape)}")
    print(f"Output flat_conf shape       : {tuple(dummy_out['flat_conf'].shape)}")
    print(f"Output flat_boxes_norm shape : {tuple(dummy_out['flat_boxes_norm'].shape)}")

    assert dummy_out["raw_grid"].shape == (2, 13, 13, 5)
    assert dummy_out["conf"].shape == (2, 13, 13, 1)
    assert dummy_out["boxes_norm"].shape == (2, 13, 13, 4)
    assert dummy_out["flat_conf"].shape == (2, 169)
    assert dummy_out["flat_boxes_norm"].shape == (2, 169, 4)

    for key, tensor in dummy_out.items():
        assert torch.isfinite(tensor).all(), f"Non-finite output in {key}"

    assert (dummy_out["conf"] > 0.0).all() and (dummy_out["conf"] < 1.0).all()
    assert (dummy_out["boxes_norm"][..., 0:2] >= 0.0).all() and (dummy_out["boxes_norm"][..., 0:2] <= 1.0).all()
    assert (dummy_out["boxes_norm"][..., 2:4] > 0.0).all() and (dummy_out["boxes_norm"][..., 2:4] <= 1.0).all()
    print(
        f"Dummy conf min/mean/max      : "
        f"{dummy_out['conf'].min():.4f} / {dummy_out['conf'].mean():.4f} / {dummy_out['conf'].max():.4f}"
    )
    print(
        f"Dummy w/h min/max            : "
        f"({dummy_out['boxes_norm'][..., 2:4].min():.4f}, {dummy_out['boxes_norm'][..., 2:4].max():.4f})"
    )

    # 2. Real DataLoader batch forward & gradient flow test
    train_loader, _, _, _ = create_dataloaders(batch_size=4, train_augment=False, num_workers=0)
    real_images, real_targets = next(iter(train_loader))

    model.train()
    model.zero_grad(set_to_none=True)
    real_out = model(real_images)

    assert real_out["raw_grid"].shape == (real_images.shape[0], 13, 13, 5)
    for key, tensor in real_out.items():
        assert torch.isfinite(tensor).all(), f"Non-finite output on real batch in {key}"

    # Simple scalar objective purely to verify end-to-end gradient propagation
    test_objective = real_out["conf_logits"].pow(2).mean() + real_out["boxes_norm"].pow(2).mean()
    test_objective.backward()

    zero_grad_layers = []
    nonfinite_grad_layers = []
    for name, param in model.named_parameters():
        if param.grad is None:
            zero_grad_layers.append(name)
        elif not torch.isfinite(param.grad).all():
            nonfinite_grad_layers.append(name)
        elif param.grad.abs().sum().item() == 0.0:
            zero_grad_layers.append(name)

    assert not nonfinite_grad_layers, f"Non-finite gradients in: {nonfinite_grad_layers}"
    assert not zero_grad_layers, f"Missing/zero gradients in: {zero_grad_layers}"

    first_conv_grad_norm = float(model.stage1[0].block[0].weight.grad.norm().item())
    head_conv_grad_norm = float(model.head[-1].weight.grad.norm().item())
    print(f"Real batch input shape       : {tuple(real_images.shape)}")
    print(f"Real batch target box counts : {[int(t['boxes'].shape[0]) for t in real_targets]}")
    print(f"Real batch boxes_norm min/max: ({real_out['boxes_norm'].min():.4f}, {real_out['boxes_norm'].max():.4f})")
    print(f"Gradient norm (stage1 conv)  : {first_conv_grad_norm:.6f}")
    print(f"Gradient norm (head conv)    : {head_conv_grad_norm:.6f}")
    print(f"All {sum(1 for _ in model.parameters())} parameter tensors received finite non-zero gradients.")
    print("=" * 68)
    print("ALL MODEL ARCHITECTURE & GRADIENT TESTS PASSED.")
    print("=" * 68)


if __name__ == "__main__":
    run_model_tests()
