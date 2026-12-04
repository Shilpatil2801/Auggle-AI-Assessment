"""
COCO Utilities Module - Type Definitions, Validation, and Processing

This module provides comprehensive utilities for working with COCO (Common Objects in Context)
JSON annotation format. COCO is the standard format for object detection datasets, structured
as a JSON file containing:
- **info**: Metadata about the dataset (description, version, year, etc.)
- **licenses**: License information for images
- **images**: List of image metadata (ID, filename, dimensions)
- **annotations**: List of bounding box and category annotations
- **categories**: List of object categories and hierarchies

The module provides type definitions, validation, format conversion, statistics computation,
and visualization capabilities for COCO datasets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypedDict

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Type Definitions - COCO Schema Structure
# ---------------------------------------------------------------------------

class COCOInfo(TypedDict, total=False):
    """
    COCO Dataset Info Metadata.

    This TypedDict represents the 'info' object in a COCO JSON file, containing
    high-level metadata about the entire dataset.

    Attributes:
        description (str): Human-readable description of the dataset purpose.
            Example: "Industrial robotic arms detection dataset"
        version (str): Version identifier for the dataset (semver or custom).
            Example: "1.0.0"
        year (int): Year the dataset was created or released.
            Example: 2024
        date_created (str): ISO-formatted date when the dataset was created.
            Example: "2024-12-04"
        contributor (str): Name/organization that created the dataset.
            Example: "Augle AI"

    Example:
        >>> info: COCOInfo = {
        ...     "description": "Industrial robotic arms detection",
        ...     "version": "1.0",
        ...     "year": 2024,
        ...     "date_created": "2024-12-04",
        ...     "contributor": "Augle AI"
        ... }
    """
    description: str
    version: str
    year: int
    date_created: str
    contributor: str


class COCOImage(TypedDict, total=False):
    """
    COCO Image Metadata.

    This TypedDict represents a single image entry in the COCO 'images' array.
    Each image must be referenced by annotations via the image_id field.

    Attributes:
        id (int): Unique integer identifier for the image within the dataset.
            Must be referenced by all annotations for this image.
            Example: 1
        file_name (str): Relative path to the image file from the dataset root.
            Example: "images/img_001.jpg"
        width (int): Image width in pixels.
            Example: 640
        height (int): Image height in pixels.
            Example: 480
        license (int): License ID referencing the 'licenses' array.
            Use 0 if no specific license is assigned.
            Example: 1

    Example:
        >>> image: COCOImage = {
        ...     "id": 1,
        ...     "file_name": "data/raw/img_001.jpg",
        ...     "width": 640,
        ...     "height": 480,
        ...     "license": 0
        ... }
    """
    id: int
    file_name: str
    width: int
    height: int
    license: int


class COCOAnnotation(TypedDict, total=False):
    """
    COCO Bounding Box Annotation.

    This TypedDict represents a single annotation (object instance) in the COCO
    'annotations' array. Each annotation links an image, category, and bounding box.

    Attributes:
        id (int): Unique integer identifier for this annotation.
            Example: 1
        image_id (int): Foreign key referencing the image this annotation belongs to.
            Must match an id in the 'images' array.
            Example: 1
        category_id (int): Foreign key referencing the object category.
            Must match an id in the 'categories' array.
            Example: 1
        bbox (list[float]): Bounding box in [x, y, width, height] format.
            - x, y: Top-left corner coordinates in pixels
            - width, height: Bounding box dimensions in pixels
            All values must be non-negative; area (width * height) must be > 0.
            Example: [10.5, 20.0, 150.0, 200.0]
        area (float): Pre-computed area of the bounding box (width * height).
            Used for filtering and analysis. Must equal bbox[2] * bbox[3].
            Example: 30000.0
        iscrowd (int): Binary flag indicating if annotation labels a crowd of objects.
            0 = single object, 1 = group/crowd of objects
            Example: 0

    Example:
        >>> annotation: COCOAnnotation = {
        ...     "id": 1,
        ...     "image_id": 1,
        ...     "category_id": 1,
        ...     "bbox": [10.5, 20.0, 150.0, 200.0],
        ...     "area": 30000.0,
        ...     "iscrowd": 0
        ... }
    """
    id: int
    image_id: int
    category_id: int
    bbox: list[float]
    area: float
    iscrowd: int


class COCOCategory(TypedDict, total=False):
    """
    COCO Object Category Definition.

    This TypedDict represents a single category (object class) in the COCO
    'categories' array. Categories define the class labels for all annotations.

    Attributes:
        id (int): Unique integer identifier for this category.
            Used by annotations via category_id. Typically starts at 1.
            Example: 1
        name (str): Human-readable name of the object category.
            Example: "industrial_robotic_arm"
        supercategory (str): Optional parent category for hierarchical organization.
            Useful for grouping related categories.
            Example: "robot"

    Example:
        >>> category: COCOCategory = {
        ...     "id": 1,
        ...     "name": "industrial_robotic_arm",
        ...     "supercategory": "robot"
        ... }
    """
    id: int
    name: str
    supercategory: str


class COCODataset(TypedDict, total=False):
    """
    Complete COCO Dataset Structure.

    This TypedDict represents the entire COCO JSON file structure, combining
    metadata, images, annotations, and categories into a single validated schema.

    Attributes:
        info (COCOInfo): Dataset metadata including description, version, year, etc.
        images (list[COCOImage]): Array of all images in the dataset.
            Each image must have a unique id and valid file_name.
        annotations (list[COCOAnnotation]): Array of all bounding box annotations.
            Each annotation references a valid image_id and category_id.
        categories (list[COCOCategory]): Array of object category definitions.
            Defines all valid category_ids referenced by annotations.
        licenses (list): Array of license objects (typically not used in simple datasets).
            Can be empty list or contain license definitions.

    Example:
        >>> dataset: COCODataset = {
        ...     "info": {
        ...         "description": "Industrial robotic arms",
        ...         "version": "1.0",
        ...         "year": 2024,
        ...         "date_created": "2024-12-04",
        ...         "contributor": "Augle AI"
        ...     },
        ...     "images": [
        ...         {
        ...             "id": 1,
        ...             "file_name": "data/raw/img_001.jpg",
        ...             "width": 640,
        ...             "height": 480,
        ...             "license": 0
        ...         }
        ...     ],
        ...     "annotations": [
        ...         {
        ...             "id": 1,
        ...             "image_id": 1,
        ...             "category_id": 1,
        ...             "bbox": [10.5, 20.0, 150.0, 200.0],
        ...             "area": 30000.0,
        ...             "iscrowd": 0
        ...         }
        ...     ],
        ...     "categories": [
        ...         {
        ...             "id": 1,
        ...             "name": "industrial_robotic_arm",
        ...             "supercategory": "robot"
        ...         }
        ...     ],
        ...     "licenses": []
        ... }
    """
    info: COCOInfo
    images: list[COCOImage]
    annotations: list[COCOAnnotation]
    categories: list[COCOCategory]
    licenses: list


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

COCOData = dict[str, Any]


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class COCOValidationError(Exception):
    """Raised when a COCO file fails schema or content validation."""


# ---------------------------------------------------------------------------
# Load / Save
# ---------------------------------------------------------------------------

def load_coco(path: Path | str) -> COCOData:
    """Load a COCO JSON file and return the parsed dict.

    Args:
        path: Path to the COCO JSON file.

    Returns:
        Parsed COCO data dictionary.

    Raises:
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"COCO file not found: {path}")
    with open(path, "r") as f:
        return json.load(f)


def save_coco(data: COCOData, path: Path | str) -> None:
    """Persist a COCO data dict to a JSON file.

    Args:
        data: COCO data dictionary.
        path: Destination file path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_coco(data: COCOData) -> list[str]:
    """Validate a COCO data dict and return a list of error messages.

    Checks performed:
    - Required top-level keys exist (images, annotations, categories).
    - Every annotation references a valid image_id.
    - Every annotation references a valid category_id.
    - All bounding box areas are positive.
    - Each image has at least one annotation (warning, not error).

    Args:
        data: Parsed COCO data dictionary.

    Returns:
        List of error/warning strings. Empty list means valid.
    """
    errors: list[str] = []

    for key in ("images", "annotations", "categories"):
        if key not in data:
            errors.append(f"Missing required key: '{key}'")

    if errors:
        return errors  # Cannot proceed without required keys

    image_ids = {img["id"] for img in data["images"]}
    category_ids = {cat["id"] for cat in data["categories"]}
    annotated_image_ids: set[int] = set()

    for ann in data["annotations"]:
        if ann["image_id"] not in image_ids:
            errors.append(
                f"Annotation id={ann.get('id')} references unknown image_id={ann['image_id']}"
            )
        if ann["category_id"] not in category_ids:
            errors.append(
                f"Annotation id={ann.get('id')} references unknown category_id={ann['category_id']}"
            )
        bbox = ann.get("bbox", [])
        if len(bbox) == 4:
            area = bbox[2] * bbox[3]
            if area <= 0:
                errors.append(
                    f"Annotation id={ann.get('id')} has non-positive area: {area}"
                )
        else:
            errors.append(f"Annotation id={ann.get('id')} has malformed bbox: {bbox}")
        annotated_image_ids.add(ann["image_id"])

    for img in data["images"]:
        if img["id"] not in annotated_image_ids:
            errors.append(
                f"WARNING: Image id={img['id']} ({img.get('file_name')}) has no annotations"
            )

    return errors


# ---------------------------------------------------------------------------
# Bounding-box format conversions
# ---------------------------------------------------------------------------

def xywh_to_xyxy(bbox: list[float]) -> list[float]:
    """Convert [x, y, w, h] (top-left + size) to [x1, y1, x2, y2].

    Args:
        bbox: [x, y, width, height] bounding box.

    Returns:
        [x1, y1, x2, y2] bounding box.
    """
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def xyxy_to_xywh(bbox: list[float]) -> list[float]:
    """Convert [x1, y1, x2, y2] to [x, y, w, h] (COCO format).

    Args:
        bbox: [x1, y1, x2, y2] bounding box.

    Returns:
        [x, y, width, height] bounding box.
    """
    x1, y1, x2, y2 = bbox
    return [x1, y1, x2 - x1, y2 - y1]


def normalize_bbox(
    bbox: list[float], image_width: int, image_height: int
) -> list[float]:
    """Normalize a [x, y, w, h] bbox to [0, 1] relative coordinates.

    Args:
        bbox: [x, y, width, height] in pixel coordinates.
        image_width: Image width in pixels.
        image_height: Image height in pixels.

    Returns:
        [x, y, w, h] normalized to [0, 1].
    """
    x, y, w, h = bbox
    return [
        x / image_width,
        y / image_height,
        w / image_width,
        h / image_height,
    ]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_statistics(data: COCOData) -> dict[str, Any]:
    """Compute dataset statistics over annotations.

    Returns a dict containing:
    - total_images: int
    - total_annotations: int
    - annotations_per_image_mean: float
    - annotations_per_image_std: float
    - bbox_area_mean: float
    - bbox_area_std: float
    - bbox_aspect_ratio_mean: float  (width / height)
    - category_counts: dict[str, int]

    Args:
        data: Parsed COCO data dictionary.

    Returns:
        Statistics dictionary.
    """
    image_ids = {img["id"] for img in data["images"]}
    ann_counts: dict[int, int] = {iid: 0 for iid in image_ids}
    areas: list[float] = []
    aspect_ratios: list[float] = []
    category_counts: dict[str, int] = {}
    cat_id_to_name = {cat["id"]: cat["name"] for cat in data["categories"]}

    for ann in data["annotations"]:
        ann_counts[ann["image_id"]] = ann_counts.get(ann["image_id"], 0) + 1
        x, y, w, h = ann["bbox"]
        areas.append(w * h)
        if h > 0:
            aspect_ratios.append(w / h)
        cat_name = cat_id_to_name.get(ann["category_id"], str(ann["category_id"]))
        category_counts[cat_name] = category_counts.get(cat_name, 0) + 1

    counts_arr = np.array(list(ann_counts.values()), dtype=float)
    areas_arr = np.array(areas, dtype=float) if areas else np.array([0.0])
    ratios_arr = (
        np.array(aspect_ratios, dtype=float) if aspect_ratios else np.array([1.0])
    )

    return {
        "total_images": len(data["images"]),
        "total_annotations": len(data["annotations"]),
        "annotations_per_image_mean": float(counts_arr.mean()),
        "annotations_per_image_std": float(counts_arr.std()),
        "bbox_area_mean": float(areas_arr.mean()),
        "bbox_area_std": float(areas_arr.std()),
        "bbox_aspect_ratio_mean": float(ratios_arr.mean()),
        "category_counts": category_counts,
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def visualize_annotations(
    data: COCOData,
    image_root: Path | str,
    image_id: int,
    output_path: Path | str | None = None,
) -> np.ndarray:
    """Draw bounding boxes on an image and optionally save to disk.

    Args:
        data: Parsed COCO data dictionary.
        image_root: Root directory containing the images.
        image_id: ID of the image to visualize.
        output_path: If provided, save the annotated image here.

    Returns:
        Annotated image as a BGR NumPy array.

    Raises:
        FileNotFoundError: If the image file is not found.
        ValueError: If image_id is not in the dataset.
    """
    image_root = Path(image_root)
    image_map = {img["id"]: img for img in data["images"]}

    if image_id not in image_map:
        raise ValueError(f"image_id={image_id} not found in dataset")

    img_info = image_map[image_id]
    img_path = image_root / img_info["file_name"]
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")

    image = cv2.imread(str(img_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")

    cat_id_to_name = {cat["id"]: cat["name"] for cat in data["categories"]}
    color = (0, 255, 0)  # green

    for ann in data["annotations"]:
        if ann["image_id"] != image_id:
            continue
        x, y, w, h = [int(v) for v in ann["bbox"]]
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        label = cat_id_to_name.get(ann["category_id"], "?")
        cv2.putText(
            image, label, (x, max(y - 5, 0)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
        )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), image)

    return image
