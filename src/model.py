"""
model.py - Custom CNN object detection model for industrial robotic arm detection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """Conv2d + BatchNorm2d + ReLU building block.

    Args:
        in_channels: Number of input feature-map channels.
        out_channels: Number of output feature-map channels.
        **conv_kwargs: Keyword arguments forwarded to ``nn.Conv2d``
                       (e.g. kernel_size, stride, padding).
    """

    def __init__(self, in_channels: int, out_channels: int, **conv_kwargs) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, **conv_kwargs)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.relu(self.bn(self.conv(x)))


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class RoboticArmDetector(nn.Module):
    """Custom CNN for single-class object detection.

    Architecture
    ------------
    Backbone: five ConvBlock stages that progressively downsample the input
    by a total factor of 16x.

    Detection head: two Conv2d layers that predict
    ``num_anchors * (4 + num_classes)`` values per spatial location.

    Output format
    -------------
    - ``bbox_preds``: (B, num_anchors * H/16 * W/16, 4) normalized to [0, 1],
      encoded as (cx, cy, w, h).
    - ``class_scores``: (B, num_anchors * H/16 * W/16, num_classes) raw logits.

    Args:
        num_anchors: Number of anchor boxes per spatial location.
        input_channels: Input image channels (3 for RGB).
        num_classes: Number of object classes (1 = robotic arm only).
    """

    def __init__(
        self,
        num_anchors: int = 5,
        input_channels: int = 3,
        num_classes: int = 1,
    ) -> None:
        super().__init__()

        self.num_anchors = num_anchors
        self.num_classes = num_classes

        # ------------------------------------------------------------------
        # Backbone: 5 conv blocks, total downsampling = 16x
        # ------------------------------------------------------------------
        self.backbone = nn.Sequential(
            # Block 1: input -> 64, downsample 2x via stride-2 conv
            ConvBlock(input_channels, 64, kernel_size=7, stride=2, padding=3),
            nn.MaxPool2d(kernel_size=2, stride=2),  # /4

            # Block 2: 64 -> 128, downsample 2x
            ConvBlock(64, 128, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),  # /8

            # Block 3: 128 -> 256, downsample 2x
            ConvBlock(128, 256, kernel_size=3, stride=1, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),  # /16

            # Block 4: 256 -> 512, same resolution
            ConvBlock(256, 512, kernel_size=3, stride=1, padding=1),

            # Block 5: 512 -> 512, same resolution
            ConvBlock(512, 512, kernel_size=3, stride=1, padding=1),
        )

        # ------------------------------------------------------------------
        # Detection head
        # ------------------------------------------------------------------
        self.detection_head = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, num_anchors * (4 + num_classes), kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Forward pass.

        Args:
            x: Input tensor of shape (B, 3, H, W).

        Returns:
            bbox_preds: (B, A*H'*W', 4) normalized to [0, 1] via sigmoid.
            class_scores: (B, A*H'*W', num_classes) raw logits.

        where A = num_anchors and H', W' = H/16, W/16.
        """
        # Feature extraction
        features = self.backbone(x)                           # (B, 512, H', W')

        # Detection predictions
        detections = self.detection_head(features)            # (B, A*(4+C), H', W')

        # Reshape to (B, A*H'*W', 4+C)
        B, _, H_out, W_out = detections.shape
        detections = detections.view(
            B, self.num_anchors, 4 + self.num_classes, H_out, W_out
        )
        detections = detections.permute(0, 1, 3, 4, 2).contiguous()  # (B, A, H', W', 4+C)
        detections = detections.view(B, -1, 4 + self.num_classes)     # (B, A*H'*W', 4+C)

        # Split and normalize
        bbox_preds = torch.sigmoid(detections[..., :4])       # [0, 1] cx cy w h
        class_scores = detections[..., 4:]                    # raw logits

        return bbox_preds, class_scores


# ---------------------------------------------------------------------------
# Checkpoint utilities
# ---------------------------------------------------------------------------

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    path: Path | str,
) -> None:
    """Persist a training checkpoint.

    Checkpoint layout::

        {
            "epoch": int,
            "model_state_dict": OrderedDict,
            "optimizer_state_dict": dict,
            "loss": float,
            "config": {"num_anchors": int, "num_classes": int}
        }

    Args:
        model: The model to checkpoint.
        optimizer: The optimizer whose state to save.
        epoch: Current epoch number.
        loss: Validation loss at this checkpoint.
        path: Destination file path (created if necessary).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    config: dict = {}
    if isinstance(model, RoboticArmDetector):
        config = {
            "num_anchors": model.num_anchors,
            "num_classes": model.num_classes,
        }

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": loss,
            "config": config,
        },
        path,
    )


def load_checkpoint(
    path: Path | str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = "cpu",
) -> int:
    """Load a checkpoint into an existing model (and optionally optimizer).

    Args:
        path: Path to the ``.pth`` checkpoint file.
        model: Model instance to load weights into.
        optimizer: Optional optimizer to restore state for (e.g. to resume
                   training).
        device: Device to map tensors onto.

    Returns:
        The epoch number stored in the checkpoint.

    Raises:
        FileNotFoundError: If the checkpoint file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint.get("epoch", 0)


# ---------------------------------------------------------------------------
# Convenience: build model from checkpoint config
# ---------------------------------------------------------------------------

def build_model_from_checkpoint(
    path: Path | str,
    device: str = "cpu",
) -> Tuple[RoboticArmDetector, int]:
    """Construct a RoboticArmDetector from a saved checkpoint.

    Args:
        path: Path to the ``.pth`` checkpoint file.
        device: Device to map the model onto.

    Returns:
        (model, epoch) tuple.
    """
    path = Path(path)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    cfg = checkpoint.get("config", {})
    model = RoboticArmDetector(
        num_anchors=cfg.get("num_anchors", 5),
        num_classes=cfg.get("num_classes", 1),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    return model, checkpoint.get("epoch", 0)
