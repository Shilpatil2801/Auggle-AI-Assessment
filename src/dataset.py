"""
dataset.py - PyTorch Dataset for COCO-annotated robotic arm images.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Preprocessing helper
# ---------------------------------------------------------------------------

class Preprocessor:
    """Image preprocessing pipeline."""

    @staticmethod
    def preprocess(
        image: np.ndarray,
        target_size: Tuple[int, int],
    ) -> Tensor:
        """Resize and normalize an image.

        Pipeline:
        1. Resize to (height, width) with INTER_LINEAR.
        2. Convert BGR -> RGB.
        3. Normalize pixel values to [0, 1].
        4. Convert to tensor (C, H, W).

        Args:
            image: NumPy array in BGR format, shape (H, W, 3).
            target_size: (height, width) target dimensions.

        Returns:
            Preprocessed float32 tensor of shape (3, H, W).
        """
        h, w = target_size
        resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        normalized = rgb.astype(np.float32) / 255.0
        tensor = torch.from_numpy(normalized).permute(2, 0, 1)
        return tensor


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class RoboticArmDataset(Dataset):
    """PyTorch Dataset for COCO-annotated robotic arm images.

    Args:
        coco_json_path: Path to the COCO annotations JSON file.
        image_root: Root directory containing the images.
        split: One of "train", "val", "test". Restricts to that split's
               image IDs when a corresponding split file exists.
        transforms: Optional callable applied to (image_tensor, target) after
                    standard preprocessing.
        target_size: (height, width) to resize images to.
    """

    def __init__(
        self,
        coco_json_path: Path | str,
        image_root: Path | str,
        split: str = "train",
        transforms: Optional[Callable] = None,
        target_size: Tuple[int, int] = (640, 640),
    ) -> None:
        self.image_root = Path(image_root)
        self.transforms = transforms
        self.target_size = target_size
        self.split = split

        # Load annotations
        with open(Path(coco_json_path), "r") as f:
            self._coco: dict[str, Any] = json.load(f)

        # Build lookup tables
        self._image_map: dict[int, dict] = {
            img["id"]: img for img in self._coco["images"]
        }
        self._ann_map: dict[int, List[dict]] = {}
        for ann in self._coco["annotations"]:
            self._ann_map.setdefault(ann["image_id"], []).append(ann)

        # Determine which image IDs to use
        self._image_ids: List[int] = self._load_split(split)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_split(self, split: str) -> List[int]:
        """Return image IDs for the requested split.

        If a split file exists at ``data/splits/{split}.txt``, reads IDs from
        there. Otherwise falls back to all image IDs in the COCO file.

        Args:
            split: "train", "val", or "test".

        Returns:
            Ordered list of image IDs.
        """
        split_file = self.image_root.parent / "splits" / f"{split}.txt"
        if split_file.exists():
            ids = [
                int(line.strip())
                for line in split_file.read_text().splitlines()
                if line.strip()
            ]
            return ids
        # Fallback: use all images
        return [img["id"] for img in self._coco["images"]]

    def _load_image(self, image_id: int) -> np.ndarray:
        """Load an image by ID as a BGR NumPy array.

        Args:
            image_id: COCO image ID.

        Returns:
            BGR NumPy array.

        Raises:
            FileNotFoundError: If the image file cannot be read.
        """
        file_name = self._image_map[image_id]["file_name"]
        img_path = self.image_root / file_name
        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        return image

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._image_ids)

    def __getitem__(self, idx: int) -> Tuple[Tensor, dict[str, Any]]:
        """Return a single sample.

        Args:
            idx: Dataset index.

        Returns:
            image: Float32 tensor of shape (3, H, W) in [0, 1].
            target: Dict with keys:
                - "boxes"    : Float32 tensor (N, 4) in [x1, y1, x2, y2] pixels.
                - "labels"   : Int64 tensor (N,) with category IDs.
                - "image_id" : int.
                - "area"     : Float32 tensor (N,).
        """
        image_id = self._image_ids[idx]
        raw_image = self._load_image(image_id)
        image_info = self._image_map[image_id]
        orig_h = image_info.get("height", raw_image.shape[0])
        orig_w = image_info.get("width", raw_image.shape[1])

        # Preprocessing
        image_tensor = Preprocessor.preprocess(raw_image, self.target_size)

        # Gather annotations
        annotations = self._ann_map.get(image_id, [])
        boxes: List[List[float]] = []
        labels: List[int] = []
        areas: List[float] = []

        # Scale factors for resizing
        scale_x = self.target_size[1] / orig_w  # width scale
        scale_y = self.target_size[0] / orig_h  # height scale

        for ann in annotations:
            x, y, w, h = ann["bbox"]
            # Convert COCO [x, y, w, h] -> [x1, y1, x2, y2] and scale
            x1 = x * scale_x
            y1 = y * scale_y
            x2 = (x + w) * scale_x
            y2 = (y + h) * scale_y
            boxes.append([x1, y1, x2, y2])
            labels.append(ann["category_id"])
            areas.append(ann.get("area", w * h))

        boxes_tensor = torch.tensor(boxes, dtype=torch.float32)
        if boxes_tensor.numel() == 0:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)

        target: dict[str, Any] = {
            "boxes": boxes_tensor,
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": image_id,
            "area": torch.tensor(areas, dtype=torch.float32),
        }

        if self.transforms is not None:
            image_tensor, target = self.transforms(image_tensor, target)

        return image_tensor, target


# ---------------------------------------------------------------------------
# Dataset split utility
# ---------------------------------------------------------------------------

def create_splits(
    coco_json_path: Path | str,
    output_dir: Path | str,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, List[int]]:
    """Create train/val/test split files from a COCO dataset.

    Splits image IDs randomly and writes them to
    ``output_dir/{train,val,test}.txt``.

    Args:
        coco_json_path: Path to the COCO annotations JSON file.
        output_dir: Directory where split text files will be written.
        train_ratio: Fraction of data for training.
        val_ratio: Fraction of data for validation.
        seed: Random seed for reproducibility.

    Returns:
        Dict with keys "train", "val", "test" mapping to lists of image IDs.
    """
    rng = np.random.default_rng(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(Path(coco_json_path), "r") as f:
        coco = json.load(f)

    all_ids = [img["id"] for img in coco["images"]]
    shuffled = rng.permutation(all_ids).tolist()

    n = len(shuffled)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits: dict[str, List[int]] = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }

    for name, ids in splits.items():
        (output_dir / f"{name}.txt").write_text("\n".join(str(i) for i in ids))

    return splits


# ---------------------------------------------------------------------------
# Collate function for DataLoader
# ---------------------------------------------------------------------------

def collate_fn(
    batch: List[Tuple[Tensor, dict]],
) -> Tuple[Tensor, List[dict]]:
    """Custom collate for variable-length annotation lists.

    Args:
        batch: List of (image, target) pairs.

    Returns:
        images: Stacked tensor (B, C, H, W).
        targets: List of target dicts (not stacked, lengths vary).
    """
    images, targets = zip(*batch)
    return torch.stack(list(images)), list(targets)


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def get_dataloaders(
    coco_json_path: Path | str,
    image_root: Path | str,
    batch_size: int = 32,
    num_workers: int = 4,
    pin_memory: bool = True,
    target_size: Tuple[int, int] = (640, 640),
) -> dict[str, Any]:
    """Create PyTorch DataLoaders for train/val/test splits.

    Loads COCO-annotated images with preprocessing and returns configured
    DataLoaders for training, validation, and testing.

    **Validates: Requirements FR2.2, FR2.3**

    Args:
        coco_json_path: Path to COCO annotations JSON file.
        image_root: Root directory containing images.
        batch_size: Batch size for DataLoaders (default: 32).
        num_workers: Number of workers for multi-process data loading (default: 4).
                     Set to 0 for single-process loading (useful for debugging).
        pin_memory: Whether to pin memory for GPU training (default: True).
        target_size: (height, width) to resize images to (default: (640, 640)).

    Returns:
        Dictionary with keys "train", "val", "test", each containing a configured
        torch.utils.data.DataLoader:
        - "train": DataLoader with shuffle=True, num_workers=num_workers
        - "val": DataLoader with shuffle=False, num_workers=num_workers
        - "test": DataLoader with shuffle=False, num_workers=num_workers

        All DataLoaders use the custom collate_fn to handle variable-length
        annotation lists (variable number of bounding boxes per image).

    Example:
        >>> dataloaders = get_dataloaders(
        ...     "data/annotations/instances.json",
        ...     "data/raw",
        ...     batch_size=32,
        ...     num_workers=4,
        ...     pin_memory=True
        ... )
        >>> train_loader = dataloaders["train"]
        >>> for images, targets in train_loader:
        ...     # images: Tensor (B, 3, H, W)
        ...     # targets: List[Dict] with keys "boxes", "labels", "image_id", "area"
        ...     pass
    """
    # Create datasets for each split
    train_dataset = RoboticArmDataset(
        coco_json_path=coco_json_path,
        image_root=image_root,
        split="train",
        target_size=target_size,
    )

    val_dataset = RoboticArmDataset(
        coco_json_path=coco_json_path,
        image_root=image_root,
        split="val",
        target_size=target_size,
    )

    test_dataset = RoboticArmDataset(
        coco_json_path=coco_json_path,
        image_root=image_root,
        split="test",
        target_size=target_size,
    )

    # Create DataLoaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
    }
