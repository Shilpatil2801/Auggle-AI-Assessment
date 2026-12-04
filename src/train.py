"""
train.py - Training loop with combined detection loss, LR scheduling,
early stopping, and Weights & Biases experiment tracking.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Box format helpers
# ---------------------------------------------------------------------------

def box_cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    """Convert (cx, cy, w, h) -> (x1, y1, x2, y2).

    Args:
        boxes: Tensor of shape (..., 4) in cx-cy-w-h format.

    Returns:
        Tensor of shape (..., 4) in x1-y1-x2-y2 format.
    """
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack(
        [cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1
    )


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------

class DetectionLoss(nn.Module):
    """Combined MSE + IoU + BCE classification loss for object detection.

    Args:
        lambda_bbox: Weight for MSE bounding box coordinate loss.
        lambda_iou: Weight for IoU localization loss.
        lambda_cls: Weight for binary cross-entropy classification loss.
    """

    def __init__(
        self,
        lambda_bbox: float = 1.0,
        lambda_iou: float = 1.0,
        lambda_cls: float = 1.0,
    ) -> None:
        super().__init__()
        self.lambda_bbox = lambda_bbox
        self.lambda_iou = lambda_iou
        self.lambda_cls = lambda_cls
        self.bce_loss = nn.BCEWithLogitsLoss()

    def forward(
        self,
        bbox_preds: Tensor,       # (B, N, 4) predicted, normalized [0,1]
        class_preds: Tensor,      # (B, N, C) logits
        bbox_targets: Tensor,     # (B, M, 4) ground truth
        class_targets: Tensor,    # (B, M)    ground truth labels (0-indexed)
    ) -> Tuple[Tensor, Dict[str, float]]:
        """Compute the combined detection loss.

        When the number of predictions (N) differs from the number of targets
        (M), the tensors are padded / truncated to the same length before loss
        computation (a simple matching strategy suitable for single-class
        detection on small datasets).

        Args:
            bbox_preds: Predicted bounding boxes (B, N, 4) in [cx,cy,w,h].
            class_preds: Predicted class logits (B, N, C).
            bbox_targets: Ground-truth boxes (B, M, 4) in [cx,cy,w,h].
            class_targets: Ground-truth class indices (B, M).

        Returns:
            total_loss: Scalar loss tensor.
            loss_dict: Individual loss values for logging.
        """
        # Simple matching: take the minimum of N and M along the detection dim
        N = bbox_preds.size(1)
        M = bbox_targets.size(1)

        if M == 0:
            # No ground truth in this batch: zero loss
            zero = bbox_preds.sum() * 0.0
            return zero, {"bbox_loss": 0.0, "iou_loss": 0.0, "cls_loss": 0.0, "total_loss": 0.0}

        K = min(N, M)
        matched_preds = bbox_preds[:, :K, :]
        matched_targets = bbox_targets[:, :K, :]
        matched_cls_preds = class_preds[:, :K, :]
        # Build binary targets for BCE (single class -> all ones)
        C = class_preds.size(-1)
        cls_tgt = torch.zeros_like(matched_cls_preds)
        for b in range(class_targets.size(0)):
            for k in range(min(K, class_targets.size(1))):
                label = class_targets[b, k].item()
                if 0 <= label < C:
                    cls_tgt[b, k, label] = 1.0

        # MSE bbox loss
        bbox_loss = F.mse_loss(matched_preds, matched_targets)

        # IoU loss
        iou_loss = self._compute_iou_loss(matched_preds, matched_targets)

        # Classification loss
        cls_loss = self.bce_loss(matched_cls_preds, cls_tgt)

        total_loss = (
            self.lambda_bbox * bbox_loss
            + self.lambda_iou * iou_loss
            + self.lambda_cls * cls_loss
        )

        return total_loss, {
            "bbox_loss": bbox_loss.item(),
            "iou_loss": iou_loss.item(),
            "cls_loss": cls_loss.item(),
            "total_loss": total_loss.item(),
        }

    def _compute_iou_loss(self, pred_boxes: Tensor, target_boxes: Tensor) -> Tensor:
        """IoU loss = 1 - mean(IoU(pred, target)).

        Args:
            pred_boxes: (B, K, 4) in cx-cy-w-h format.
            target_boxes: (B, K, 4) in cx-cy-w-h format.

        Returns:
            Scalar IoU loss tensor.
        """
        iou = self._box_iou(pred_boxes, target_boxes)
        return 1.0 - iou.mean()

    @staticmethod
    def _box_iou(boxes1: Tensor, boxes2: Tensor) -> Tensor:
        """Compute element-wise IoU between two batches of boxes.

        Args:
            boxes1: (..., 4) in cx-cy-w-h format.
            boxes2: (..., 4) in cx-cy-w-h format.

        Returns:
            IoU tensor of shape (...).
        """
        b1 = box_cxcywh_to_xyxy(boxes1)
        b2 = box_cxcywh_to_xyxy(boxes2)

        lt = torch.max(b1[..., :2], b2[..., :2])
        rb = torch.min(b1[..., 2:], b2[..., 2:])
        wh = (rb - lt).clamp(min=0)
        inter = wh[..., 0] * wh[..., 1]

        area1 = boxes1[..., 2] * boxes1[..., 3]
        area2 = boxes2[..., 2] * boxes2[..., 3]
        union = area1 + area2 - inter

        return inter / (union + 1e-6)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """Orchestrates the training loop with W&B integration.

    Args:
        model: Detection model.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        optimizer: PyTorch optimizer.
        loss_fn: DetectionLoss instance.
        scheduler: Optional LR scheduler (e.g. ReduceLROnPlateau).
        device: Device string ("cuda" or "cpu").
        wandb_project: W&B project name. Set to None to disable W&B.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        loss_fn: DetectionLoss,
        scheduler: Optional[Any] = None,
        device: str = "cpu",
        wandb_project: Optional[str] = "robotic-arm-detection",
    ) -> None:
        self.device = device
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.scheduler = scheduler
        self._history: list[dict] = []

        # Optional W&B
        self._wandb_enabled = False
        if wandb_project is not None:
            try:
                import wandb  # type: ignore
                wandb.init(
                    project=wandb_project,
                    config={
                        "architecture": "RoboticArmDetector",
                        "dataset_size": len(train_loader.dataset),
                        "batch_size": train_loader.batch_size,
                        "optimizer": type(optimizer).__name__,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                    },
                )
                self._wandb = wandb
                self._wandb_enabled = True
            except ImportError:
                print("wandb not installed — skipping W&B logging.")

    # ------------------------------------------------------------------
    # Single epoch helpers
    # ------------------------------------------------------------------

    def _prepare_targets(self, targets: list[dict]) -> Tuple[Tensor, Tensor]:
        """Pad a batch of variable-length annotation dicts into dense tensors.

        Args:
            targets: List of target dicts from the DataLoader.

        Returns:
            bbox_targets: (B, max_boxes, 4) in cx-cy-w-h format, normalized.
            cls_targets: (B, max_boxes) int64.
        """
        max_boxes = max(t["boxes"].size(0) for t in targets) if targets else 1
        B = len(targets)
        bbox_t = torch.zeros(B, max_boxes, 4)
        cls_t = torch.zeros(B, max_boxes, dtype=torch.int64)

        for i, t in enumerate(targets):
            boxes = t["boxes"]  # (M, 4) in x1y1x2y2 pixel space
            M = boxes.size(0)
            if M == 0:
                continue
            # Convert x1y1x2y2 -> cxcywh normalized by image size
            # (target_size is encoded indirectly; we normalize to [0,1] using
            # the assumption that boxes are already in target pixel space
            # 640x640 from dataset.py preprocessing)
            img_size = 640.0
            cx = (boxes[:, 0] + boxes[:, 2]) / 2.0 / img_size
            cy = (boxes[:, 1] + boxes[:, 3]) / 2.0 / img_size
            w = (boxes[:, 2] - boxes[:, 0]) / img_size
            h = (boxes[:, 3] - boxes[:, 1]) / img_size
            cxcywh = torch.stack([cx, cy, w, h], dim=-1).clamp(0, 1)
            bbox_t[i, :M] = cxcywh
            cls_t[i, :M] = t["labels"]

        return bbox_t, cls_t

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one training epoch.

        Args:
            epoch: Current epoch number (for progress display).

        Returns:
            Dict of average loss components over all batches.
        """
        self.model.train()
        loss_accum: dict[str, float] = defaultdict(float)
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Train Epoch {epoch}", leave=False)
        for images, targets in pbar:
            images = images.to(self.device)
            bbox_t, cls_t = self._prepare_targets(targets)
            bbox_t = bbox_t.to(self.device)
            cls_t = cls_t.to(self.device)

            bbox_preds, class_preds = self.model(images)
            loss, loss_dict = self.loss_fn(bbox_preds, class_preds, bbox_t, cls_t)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            for k, v in loss_dict.items():
                loss_accum[k] += v
            num_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        if num_batches == 0:
            return {}
        return {k: v / num_batches for k, v in loss_accum.items()}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation loop.

        Returns:
            Dict with "val_loss" (and other components).
        """
        self.model.eval()
        loss_accum: dict[str, float] = defaultdict(float)
        num_batches = 0

        for images, targets in self.val_loader:
            images = images.to(self.device)
            bbox_t, cls_t = self._prepare_targets(targets)
            bbox_t = bbox_t.to(self.device)
            cls_t = cls_t.to(self.device)

            bbox_preds, class_preds = self.model(images)
            _, loss_dict = self.loss_fn(bbox_preds, class_preds, bbox_t, cls_t)

            for k, v in loss_dict.items():
                loss_accum[k] += v
            num_batches += 1

        if num_batches == 0:
            return {"val_loss": 0.0}
        metrics = {f"val_{k}": v / num_batches for k, v in loss_accum.items()}
        return metrics

    # ------------------------------------------------------------------
    # Full training
    # ------------------------------------------------------------------

    def train(
        self,
        num_epochs: int,
        early_stopping_patience: int = 5,
        checkpoint_dir: Path | str = Path("models"),
    ) -> None:
        """Full training loop with early stopping and checkpointing.

        Args:
            num_epochs: Maximum number of training epochs.
            early_stopping_patience: Epochs to wait for improvement before
                stopping early.
            checkpoint_dir: Directory to save ``best_model.pth``.
        """
        from src.model import save_checkpoint  # local import to avoid circular

        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(num_epochs):
            train_metrics = self.train_epoch(epoch)
            val_metrics = self.validate()

            all_metrics = {"epoch": epoch, **train_metrics, **val_metrics}
            self._history.append(all_metrics)

            val_loss = val_metrics.get("val_total_loss", val_metrics.get("val_loss", float("inf")))
            print(
                f"Epoch {epoch:3d} | train_loss={train_metrics.get('total_loss', 0):.4f}"
                f" | val_loss={val_loss:.4f}"
            )

            # LR scheduling
            if self.scheduler is not None:
                self.scheduler.step(val_loss)

            # W&B logging
            if self._wandb_enabled:
                self._wandb.log(all_metrics)

            # Checkpoint if improved
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                save_checkpoint(
                    self.model,
                    self.optimizer,
                    epoch,
                    val_loss,
                    checkpoint_dir / "best_model.pth",
                )
                print(f"  -> Saved best model (val_loss={val_loss:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping triggered at epoch {epoch}.")
                    break

        # Persist training history
        metrics_path = Path("logs") / "training_metrics.json"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_path, "w") as f:
            json.dump(self._history, f, indent=2)
        print(f"Training metrics saved to {metrics_path}")

        if self._wandb_enabled:
            self._wandb.finish()


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train RoboticArmDetector")
    p.add_argument("--coco_json", type=str, default="data/annotations/instances.json")
    p.add_argument("--image_root", type=str, default="data/raw")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--wandb_project", type=str, default=None)
    p.add_argument("--checkpoint_dir", type=str, default="models")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    from src.dataset import RoboticArmDataset, collate_fn
    from src.model import RoboticArmDetector

    # Build datasets
    train_ds = RoboticArmDataset(args.coco_json, args.image_root, split="train")
    val_ds = RoboticArmDataset(args.coco_json, args.image_root, split="val")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    # Build model
    model = RoboticArmDetector(num_anchors=5, num_classes=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=3, factor=0.5, verbose=True
    )
    loss_fn = DetectionLoss(lambda_bbox=1.0, lambda_iou=1.0, lambda_cls=1.0)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        loss_fn=loss_fn,
        scheduler=scheduler,
        device=args.device,
        wandb_project=args.wandb_project,
    )

    trainer.train(
        num_epochs=args.epochs,
        early_stopping_patience=args.patience,
        checkpoint_dir=Path(args.checkpoint_dir),
    )


if __name__ == "__main__":
    main()
