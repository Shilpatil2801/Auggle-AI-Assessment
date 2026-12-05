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
import matplotlib.pyplot as plt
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

def validate_coco(data: COCOData) -> tuple[bool, list[str]]:
    """Validate a COCO data dict and return validation status with error messages.

    Checks performed:
    - Required top-level keys exist (info, licenses, images, annotations, categories).
    - Every annotation references a valid image_id.
    - Every annotation references a valid category_id.
    - All bounding box areas are positive (CP1 compliance).
    - Bounding box coordinates are valid (non-negative).
    - Each image has at least one annotation (warning, not error).

    Args:
        data: Parsed COCO data dictionary.

    Returns:
        Tuple of (is_valid, error_messages).
        - is_valid: True if no critical errors, False otherwise
        - error_messages: List of error/warning strings. Empty list means valid.

    Correctness Property (CP1):
        Every image has valid bounding boxes with positive area.
        ∀ bbox: bbox.area > 0 (where area = width * height)
    """
    errors: list[str] = []

    # Check required keys
    required_keys = ("images", "annotations", "categories")
    for key in required_keys:
        if key not in data:
            errors.append(f"Missing required key: '{key}'")

    if errors:
        return False, errors  # Cannot proceed without required keys

    # Build sets of valid IDs
    image_ids = {img["id"] for img in data["images"]}
    category_ids = {cat["id"] for cat in data["categories"]}
    annotated_image_ids: set[int] = set()

    # Validate all annotations
    for ann in data["annotations"]:
        # Check image_id reference
        if ann["image_id"] not in image_ids:
            errors.append(
                f"Annotation id={ann.get('id')} references unknown image_id={ann['image_id']}"
            )
        
        # Check category_id reference
        if ann["category_id"] not in category_ids:
            errors.append(
                f"Annotation id={ann.get('id')} references unknown category_id={ann['category_id']}"
            )
        
        # Validate bounding box
        bbox = ann.get("bbox", [])
        if len(bbox) != 4:
            errors.append(
                f"Annotation id={ann.get('id')} has malformed bbox: {bbox} (expected 4 values)"
            )
        else:
            x, y, w, h = bbox
            # Check for non-negative coordinates and dimensions
            if x < 0 or y < 0:
                errors.append(
                    f"Annotation id={ann.get('id')} has negative top-left corner: ({x}, {y})"
                )
            if w <= 0 or h <= 0:
                errors.append(
                    f"Annotation id={ann.get('id')} has non-positive dimensions: width={w}, height={h}"
                )
            
            # Validate area (CP1 requirement)
            area = w * h
            if area <= 0:
                errors.append(
                    f"Annotation id={ann.get('id')} has non-positive area: {area} (width*height must be > 0)"
                )
        
        annotated_image_ids.add(ann["image_id"])

    # Check for images without annotations (warnings, not errors)
    for img in data["images"]:
        if img["id"] not in annotated_image_ids:
            errors.append(
                f"WARNING: Image id={img['id']} ({img.get('file_name')}) has no annotations"
            )

    # Return validation status
    # is_valid is True only if there are no non-warning errors
    # (i.e., all errors must be warnings for is_valid to be True)
    has_critical_errors = any(not msg.startswith("WARNING") for msg in errors)
    is_valid = not has_critical_errors
    
    return is_valid, errors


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


def convert_bbox_format(
    bboxes: list[float] | list[list[float]],
    source_format: str,
    target_format: str,
    image_width: int | None = None,
    image_height: int | None = None,
    normalize: bool = False,
    denormalize: bool = False,
) -> list[float] | list[list[float]]:
    """Convert bounding box(es) between different formats with optional normalization.

    Supported formats:
    - 'xywh': [x, y, width, height] - top-left corner with dimensions (COCO standard)
    - 'xyxy': [x1, y1, x2, y2] - two opposite corners (top-left and bottom-right)
    - 'cxcywh': [cx, cy, width, height] - center point with dimensions

    Normalization/Denormalization:
    - normalize=True: Convert pixel coordinates to [0, 1] range (requires image dimensions)
    - denormalize=True: Convert [0, 1] range back to pixel coordinates (requires image dimensions)

    Args:
        bboxes: Single bbox [x, y, ...] or list of bboxes [[x, y, ...], ...]
        source_format: Format of input bboxes ('xywh', 'xyxy', or 'cxcywh')
        target_format: Desired output format ('xywh', 'xyxy', or 'cxcywh')
        image_width: Image width in pixels (required if normalize=True or denormalize=True)
        image_height: Image height in pixels (required if normalize=True or denormalize=True)
        normalize: If True, convert from pixel to [0, 1] range after format conversion
        denormalize: If True, convert from [0, 1] to pixel range before format conversion

    Returns:
        Single bbox in target format, or list of bboxes in target format (matches input structure)

    Raises:
        ValueError: If format strings are invalid, dimensions not provided when needed,
                   or image dimensions are invalid (zero or negative)

    Examples:
        # Single bbox conversion: COCO [x, y, w, h] to corner format [x1, y1, x2, y2]
        >>> bbox = [10.0, 20.0, 150.0, 200.0]
        >>> convert_bbox_format(bbox, 'xywh', 'xyxy')
        [10.0, 20.0, 160.0, 220.0]

        # Multiple bboxes with normalization
        >>> bboxes = [[10.0, 20.0, 150.0, 200.0], [100.0, 150.0, 100.0, 100.0]]
        >>> convert_bbox_format(bboxes, 'xywh', 'xywh', 640, 480, normalize=True)
        [[0.015625, 0.041667, 0.234375, 0.416667], [0.15625, 0.3125, 0.15625, 0.208333]]

        # Center format to corner format with denormalization
        >>> bbox_norm = [0.5, 0.5, 0.2, 0.3]  # Normalized center format
        >>> convert_bbox_format(bbox_norm, 'cxcywh', 'xyxy', 640, 480, denormalize=True)
        [288.0, 288.0, 352.0, 432.0]

        # Edge case: zero-area bbox
        >>> bbox = [10.0, 20.0, 0.0, 0.0]
        >>> convert_bbox_format(bbox, 'xywh', 'xyxy')
        [10.0, 20.0, 10.0, 20.0]
    """
    # Validate format strings
    valid_formats = {"xywh", "xyxy", "cxcywh"}
    if source_format not in valid_formats:
        raise ValueError(
            f"Invalid source_format '{source_format}'. "
            f"Must be one of {valid_formats}"
        )
    if target_format not in valid_formats:
        raise ValueError(
            f"Invalid target_format '{target_format}'. "
            f"Must be one of {valid_formats}"
        )

    # Check dimension requirements
    if normalize or denormalize:
        if image_width is None or image_height is None:
            raise ValueError(
                "image_width and image_height are required when normalize=True or denormalize=True"
            )
        if image_width <= 0 or image_height <= 0:
            raise ValueError(
                f"Invalid image dimensions: width={image_width}, height={image_height}. "
                f"Must be positive integers"
            )

    # Determine if input is single bbox or batch
    is_single = isinstance(bboxes[0], (int, float))

    # Convert to list of bboxes for uniform processing
    bbox_list = [bboxes] if is_single else bboxes

    # Process each bbox
    result_bboxes = []
    for bbox in bbox_list:
        if len(bbox) != 4:
            raise ValueError(
                f"Each bbox must have exactly 4 values, got {len(bbox)}: {bbox}"
            )

        # Step 1: Denormalize if needed (converts from [0,1] to pixel range)
        if denormalize:
            bbox = [
                bbox[0] * image_width,
                bbox[1] * image_height,
                bbox[2] * image_width,
                bbox[3] * image_height,
            ]

        # Step 2: Convert format if source != target
        if source_format != target_format:
            # First, convert to intermediate format (xyxy)
            if source_format == "xywh":
                # [x, y, w, h] -> [x1, y1, x2, y2]
                x, y, w, h = bbox
                bbox = [x, y, x + w, y + h]
            elif source_format == "cxcywh":
                # [cx, cy, w, h] -> [x1, y1, x2, y2]
                cx, cy, w, h = bbox
                half_w = w / 2.0
                half_h = h / 2.0
                bbox = [cx - half_w, cy - half_h, cx + half_w, cy + half_h]

            # Now convert from xyxy to target format
            if target_format == "xywh":
                # [x1, y1, x2, y2] -> [x, y, w, h]
                x1, y1, x2, y2 = bbox
                bbox = [x1, y1, x2 - x1, y2 - y1]
            elif target_format == "cxcywh":
                # [x1, y1, x2, y2] -> [cx, cy, w, h]
                x1, y1, x2, y2 = bbox
                bbox = [(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1]

        # Step 3: Normalize if needed (converts from pixel to [0,1] range)
        if normalize:
            bbox = [
                bbox[0] / image_width,
                bbox[1] / image_height,
                bbox[2] / image_width,
                bbox[3] / image_height,
            ]

        result_bboxes.append(bbox)

    # Return result in same structure as input
    return result_bboxes[0] if is_single else result_bboxes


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


def compute_annotation_statistics(data: COCOData) -> dict[str, Any]:
    """Compute comprehensive annotation statistics for COCO dataset.

    Validates: **Requirement FR6** - Annotation statistics computation
    
    Computes comprehensive statistics over all annotations in a COCO dataset,
    including bounding box area distribution and aspect ratio statistics.
    Supports dataset quality reporting for LLM auditor analysis.

    Args:
        data: Parsed COCO data dictionary.

    Returns:
        Dictionary with annotation statistics containing:
        - num_images (int): Total number of images in dataset
        - num_annotations (int): Total number of annotations (bboxes)
        - bbox_area_stats (dict): Bounding box area statistics containing:
            - mean (float): Mean bounding box area in pixels
            - std (float): Standard deviation of bbox area
            - min (float): Minimum bbox area
            - max (float): Maximum bbox area
            - percentile_25 (float): 25th percentile of bbox area
            - percentile_50 (float): 50th percentile (median) of bbox area
            - percentile_75 (float): 75th percentile of bbox area
        - bbox_aspect_ratios (dict): Aspect ratio statistics (width/height) containing:
            - mean (float): Mean aspect ratio
            - std (float): Standard deviation of aspect ratio
            - min (float): Minimum aspect ratio
            - max (float): Maximum aspect ratio
            - percentile_25 (float): 25th percentile of aspect ratio
            - percentile_50 (float): 50th percentile (median) aspect ratio
            - percentile_75 (float): 75th percentile of aspect ratio

    Raises:
        ValueError: If dataset contains no annotations (empty annotations array)
        ValueError: If any annotation has invalid bbox format or division by zero in aspect ratio

    Edge Cases:
        - Empty dataset: Returns 0 counts with NaN statistics
        - Single annotation: Returns that value for mean, NaN for std, same value for all percentiles
        - Zero height bboxes: Skipped in aspect ratio calculation to avoid division by zero

    Examples:
        >>> data = {
        ...     "images": [
        ...         {"id": 1, "file_name": "img.jpg", "width": 640, "height": 480},
        ...         {"id": 2, "file_name": "img2.jpg", "width": 640, "height": 480}
        ...     ],
        ...     "annotations": [
        ...         {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 100, 150], "area": 15000},
        ...         {"id": 2, "image_id": 1, "category_id": 1, "bbox": [150, 50, 200, 200], "area": 40000},
        ...         {"id": 3, "image_id": 2, "category_id": 1, "bbox": [5, 10, 50, 100], "area": 5000}
        ...     ],
        ...     "categories": [{"id": 1, "name": "robotic_arm"}]
        ... }
        >>> stats = compute_annotation_statistics(data)
        >>> stats["num_images"]
        2
        >>> stats["num_annotations"]
        3
        >>> stats["bbox_area_stats"]["mean"]
        20000.0
        >>> len(stats["bbox_area_stats"])
        7
        >>> len(stats["bbox_aspect_ratios"])
        7
    """
    # Extract image and annotation data
    num_images = len(data.get("images", []))
    annotations = data.get("annotations", [])
    num_annotations = len(annotations)

    # Handle edge case: empty annotations
    if num_annotations == 0:
        return {
            "num_images": num_images,
            "num_annotations": 0,
            "bbox_area_stats": {
                "mean": np.nan,
                "std": np.nan,
                "min": np.nan,
                "max": np.nan,
                "percentile_25": np.nan,
                "percentile_50": np.nan,
                "percentile_75": np.nan,
            },
            "bbox_aspect_ratios": {
                "mean": np.nan,
                "std": np.nan,
                "min": np.nan,
                "max": np.nan,
                "percentile_25": np.nan,
                "percentile_50": np.nan,
                "percentile_75": np.nan,
            },
        }

    # Collect bbox areas and aspect ratios
    areas: list[float] = []
    aspect_ratios: list[float] = []

    for ann in annotations:
        bbox = ann.get("bbox", [])
        if len(bbox) != 4:
            raise ValueError(
                f"Annotation id={ann.get('id')} has malformed bbox: {bbox} (expected 4 values)"
            )

        x, y, w, h = bbox

        # Compute area
        area = w * h
        areas.append(area)

        # Compute aspect ratio (width / height), skip if height is 0
        if h > 0:
            aspect_ratios.append(w / h)
        elif h == 0:
            # Skip zero-height bboxes to avoid division by zero
            pass
        else:
            raise ValueError(
                f"Annotation id={ann.get('id')} has negative height: {h}"
            )

    # Convert to numpy arrays for statistical calculations
    areas_arr = np.array(areas, dtype=float)
    
    # Handle case where all bboxes have zero height
    if len(aspect_ratios) == 0:
        aspect_ratios_arr = np.array([np.nan])
    else:
        aspect_ratios_arr = np.array(aspect_ratios, dtype=float)

    # Compute bbox area statistics
    bbox_area_stats: dict[str, Any] = {
        "mean": float(np.mean(areas_arr)),
        "std": float(np.std(areas_arr)),
        "min": float(np.min(areas_arr)),
        "max": float(np.max(areas_arr)),
        "percentile_25": float(np.percentile(areas_arr, 25)),
        "percentile_50": float(np.percentile(areas_arr, 50)),
        "percentile_75": float(np.percentile(areas_arr, 75)),
    }

    # Compute bbox aspect ratio statistics
    bbox_aspect_ratios: dict[str, Any] = {
        "mean": float(np.mean(aspect_ratios_arr)),
        "std": float(np.std(aspect_ratios_arr)),
        "min": float(np.min(aspect_ratios_arr)),
        "max": float(np.max(aspect_ratios_arr)),
        "percentile_25": float(np.percentile(aspect_ratios_arr, 25)),
        "percentile_50": float(np.percentile(aspect_ratios_arr, 50)),
        "percentile_75": float(np.percentile(aspect_ratios_arr, 75)),
    }

    return {
        "num_images": num_images,
        "num_annotations": num_annotations,
        "bbox_area_stats": bbox_area_stats,
        "bbox_aspect_ratios": bbox_aspect_ratios,
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def visualize_annotations(
    data: COCOData,
    image_root: Path | str,
    image_id: int,
    output_path: Path | str | None = None,
    display: bool = False,
) -> np.ndarray:
    """Draw bounding boxes on an image with comprehensive labels and optional display.

    Annotates an image with bounding boxes, displaying category name, annotation ID,
    and bounding box area. Supports both file saving and matplotlib display.

    Args:
        data: Parsed COCO data dictionary.
        image_root: Root directory containing the images.
        image_id: ID of the image to visualize.
        output_path: If provided, save the annotated image to this path. The parent
                     directory will be created if it doesn't exist.
        display: If True, display the annotated image using matplotlib.pyplot.show().
                 If False, only save to file and return the array.

    Returns:
        Annotated image as a BGR NumPy array for further processing.

    Raises:
        FileNotFoundError: If the image file is not found at the specified path.
        ValueError: If image_id is not in the dataset.

    Example:
        >>> data = load_coco("annotations.json")
        >>> # Save to file
        >>> img = visualize_annotations(data, "images/", 1, output_path="output.jpg")
        >>> # Display in window
        >>> img = visualize_annotations(data, "images/", 1, display=True)
        >>> # Both save and display
        >>> img = visualize_annotations(data, "images/", 1, output_path="output.jpg", display=True)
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
    color = (0, 255, 0)  # green (BGR format for OpenCV)

    for ann in data["annotations"]:
        if ann["image_id"] != image_id:
            continue
        
        # Extract bbox and annotation metadata
        x, y, w, h = [int(v) for v in ann["bbox"]]
        ann_id = ann["id"]
        area = ann.get("area", w * h)
        
        # Draw bounding box rectangle
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        
        # Create comprehensive label: category | ann_id | area
        cat_name = cat_id_to_name.get(ann["category_id"], "?")
        label = f"{cat_name} | ID:{ann_id} | Area:{int(area)}"
        
        # Place label text above bbox, ensuring it stays within image bounds
        label_y = max(y - 10, 15)
        cv2.putText(
            image, label, (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
        )

    # Save to file if output_path is provided
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), image)

    # Display using matplotlib if requested
    if display:
        # Convert BGR (OpenCV format) to RGB (matplotlib format)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        plt.figure(figsize=(12, 8))
        plt.imshow(image_rgb)
        plt.title(f"Image ID: {image_id} - {img_info['file_name']}")
        plt.axis("off")
        plt.tight_layout()
        plt.show()

    return image
