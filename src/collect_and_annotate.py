"""
collect_and_annotate.py - Automated image scraping and annotation pipeline.

Uses Playwright for web scraping and Grounding DINO for zero-shot bounding
box annotation. Outputs a COCO-format JSON file.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional
from urllib.parse import urljoin

import httpx
import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class ImageMetadata:
    """Metadata for a single scraped image.

    Attributes:
        file_path: Absolute path to the saved image on disk.
        url: Original source URL.
        width: Image width in pixels (populated after download).
        height: Image height in pixels (populated after download).
        image_id: COCO image ID assigned during COCO export.
    """

    file_path: Path
    url: str
    width: int = 0
    height: int = 0
    image_id: int = 0


@dataclass
class BoundingBox:
    """Bounding box prediction from Grounding DINO.

    Attributes:
        x: Left edge in pixels (COCO top-left format).
        y: Top edge in pixels.
        w: Width in pixels.
        h: Height in pixels.
        confidence: Detection confidence in [0, 1].
    """

    x: float
    y: float
    w: float
    h: float
    confidence: float

    def to_coco(self) -> list[float]:
        """Return [x, y, w, h] as a list (COCO bbox format)."""
        return [self.x, self.y, self.w, self.h]

    @property
    def area(self) -> float:
        return self.w * self.h


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ScrapingError(Exception):
    """Raised when scraping cannot meet the minimum image count."""


class AnnotationError(Exception):
    """Raised when annotation generation fails critically."""


# ---------------------------------------------------------------------------
# Scraper
# ---------------------------------------------------------------------------

class ImageScraper:
    """Playwright-based web scraper for industrial robotic arm images.

    Args:
        headless: Run browser headlessly (default True).
        timeout_ms: Page navigation timeout in milliseconds.
        max_retries: Number of retries per URL on network failure.
    """

    def __init__(
        self,
        headless: bool = True,
        timeout_ms: int = 30_000,
        max_retries: int = 3,
    ) -> None:
        self.headless = headless
        self.timeout_ms = timeout_ms
        self.max_retries = max_retries

    async def scrape_images(
        self,
        search_queries: List[str],
        min_images: int = 150,
        output_dir: Path = Path("data/raw"),
    ) -> List[ImageMetadata]:
        """Scrape and download images from Google Images.

        Args:
            search_queries: List of search terms to cycle through.
            min_images: Minimum images to collect before returning.
            output_dir: Directory to save downloaded images.

        Returns:
            List of ImageMetadata for successfully downloaded images.

        Raises:
            ScrapingError: If the minimum image count cannot be reached.
        """
        try:
            from playwright.async_api import async_playwright  # type: ignore
        except ImportError as e:
            raise ImportError(
                "playwright is required. Install with: pip install playwright && "
                "python -m playwright install chromium"
            ) from e

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        collected: List[ImageMetadata] = []

        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=self.headless)
            page = await browser.new_page()
            page.set_default_timeout(self.timeout_ms)

            for query in search_queries:
                if len(collected) >= min_images:
                    break
                logger.info("Scraping query: %s", query)
                try:
                    image_urls = await self._scrape_google_images(page, query)
                except Exception as exc:
                    logger.warning("Failed to scrape query %r: %s", query, exc)
                    continue

                for url in image_urls:
                    if len(collected) >= min_images:
                        break
                    metadata = await self._download_image(url, output_dir, len(collected))
                    if metadata is not None:
                        collected.append(metadata)

            await browser.close()

        if len(collected) < min_images:
            raise ScrapingError(
                f"Only collected {len(collected)} images; needed {min_images}. "
                "Try adding more search queries."
            )

        logger.info("Collected %d images.", len(collected))
        return collected

    async def _scrape_google_images(
        self, page: Any, query: str, max_results: int = 100
    ) -> List[str]:
        """Return a list of image URLs from a Google Images search.

        Args:
            page: Playwright page object.
            query: Search query string.
            max_results: Max image URLs to collect per query.

        Returns:
            List of image URLs.
        """
        search_url = f"https://www.google.com/search?q={query}&tbm=isch&safe=active"
        await page.goto(search_url)
        await page.wait_for_load_state("networkidle")

        # Scroll to load more images
        for _ in range(5):
            await page.keyboard.press("End")
            await asyncio.sleep(1.5)

        # Collect src attributes from img elements
        elements = await page.query_selector_all("img[src^='https']")
        urls: List[str] = []
        for el in elements[:max_results]:
            src = await el.get_attribute("src")
            if src and src.startswith("http") and not "google.com" in src:
                urls.append(src)
        return urls

    async def _download_image(
        self,
        url: str,
        output_dir: Path,
        index: int,
    ) -> Optional[ImageMetadata]:
        """Download a single image with retry logic.

        Args:
            url: Source URL.
            output_dir: Save directory.
            index: Sequence index used to name the file.

        Returns:
            ImageMetadata on success, None on failure.
        """
        import cv2  # type: ignore

        for attempt in range(self.max_retries):
            try:
                async with httpx.AsyncClient(timeout=15.0) as client:
                    r = await client.get(url, follow_redirects=True)
                    r.raise_for_status()
                    content_type = r.headers.get("content-type", "")
                    if "image" not in content_type:
                        return None
                    ext = "jpg"
                    if "png" in content_type:
                        ext = "png"
                    file_path = output_dir / f"image_{index:05d}.{ext}"
                    file_path.write_bytes(r.content)

                    # Verify and get dimensions
                    img = cv2.imread(str(file_path))
                    if img is None:
                        file_path.unlink(missing_ok=True)
                        return None
                    h, w = img.shape[:2]
                    return ImageMetadata(file_path=file_path, url=url, width=w, height=h)

            except Exception as exc:
                logger.debug("Download attempt %d failed for %s: %s", attempt + 1, url, exc)
                await asyncio.sleep(2 ** attempt)

        return None


# ---------------------------------------------------------------------------
# Annotator
# ---------------------------------------------------------------------------

class GroundingDINOAnnotator:
    """Automatic bounding box annotator using Grounding DINO.

    Args:
        model_name: HuggingFace model identifier.
        confidence_threshold: Minimum confidence to keep a detection.
    """

    def __init__(
        self,
        model_name: str = "IDEA-Research/grounding-dino-base",
        confidence_threshold: float = 0.35,
    ) -> None:
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self._model = None
        self._processor = None

    def _load_model(self) -> None:
        """Lazy-load the Grounding DINO model."""
        if self._model is not None:
            return
        try:
            from transformers import (  # type: ignore
                AutoModelForZeroShotObjectDetection,
                AutoProcessor,
            )
            import torch  # type: ignore
        except ImportError as e:
            raise ImportError(
                "transformers and torch are required for Grounding DINO. "
                "Install with: pip install transformers torch"
            ) from e

        logger.info("Loading Grounding DINO model: %s", self.model_name)
        self._processor = AutoProcessor.from_pretrained(self.model_name)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_name)
        self._model.eval()

    def annotate_image(
        self,
        image_path: Path,
        text_prompt: str = "industrial robotic arm",
    ) -> List[BoundingBox]:
        """Predict bounding boxes for a single image.

        Args:
            image_path: Path to the image file.
            text_prompt: Open-vocabulary text description of the object.

        Returns:
            List of BoundingBox predictions above the confidence threshold.
        """
        import cv2
        import torch

        self._load_model()

        image = cv2.imread(str(image_path))
        if image is None:
            logger.warning("Cannot read image: %s", image_path)
            return []

        h, w = image.shape[:2]
        from PIL import Image  # type: ignore
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        inputs = self._processor(
            images=pil_image,
            text=text_prompt + ".",
            return_tensors="pt",
        )

        with torch.no_grad():
            outputs = self._model(**inputs)

        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            box_threshold=self.confidence_threshold,
            text_threshold=self.confidence_threshold,
            target_sizes=[(h, w)],
        )

        boxes: List[BoundingBox] = []
        for box, score in zip(results[0]["boxes"], results[0]["scores"]):
            x1, y1, x2, y2 = box.tolist()
            boxes.append(
                BoundingBox(
                    x=max(0.0, x1),
                    y=max(0.0, y1),
                    w=min(w - x1, x2 - x1),
                    h=min(h - y1, y2 - y1),
                    confidence=float(score),
                )
            )
        return boxes


# ---------------------------------------------------------------------------
# COCO export
# ---------------------------------------------------------------------------

def create_coco_annotations(
    images: List[ImageMetadata],
    annotations: List[List[BoundingBox]],
    output_path: Path,
) -> None:
    """Write a COCO JSON file from collected images and annotations.

    Args:
        images: List of ImageMetadata objects (one per image).
        annotations: Parallel list; ``annotations[i]`` contains the bounding
                     boxes for ``images[i]``.
        output_path: Destination path for the COCO JSON file.
    """
    import datetime

    coco: dict[str, Any] = {
        "info": {
            "description": "Industrial Robotic Arm Dataset",
            "version": "1.0",
            "year": datetime.date.today().year,
            "contributor": "automated pipeline",
            "date_created": datetime.date.today().isoformat(),
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {"id": 1, "name": "industrial_robotic_arm", "supercategory": "robot"}
        ],
    }

    ann_id = 1
    for img_idx, (img_meta, bboxes) in enumerate(zip(images, annotations)):
        image_id = img_idx + 1
        img_meta.image_id = image_id

        coco["images"].append(
            {
                "id": image_id,
                "file_name": img_meta.file_path.name,
                "width": img_meta.width,
                "height": img_meta.height,
                "url": img_meta.url,
            }
        )

        for bbox in bboxes:
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": bbox.to_coco(),
                    "area": bbox.area,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(coco, f, indent=2)

    logger.info(
        "COCO file written: %s (%d images, %d annotations)",
        output_path,
        len(coco["images"]),
        len(coco["annotations"]),
    )


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------

async def run_pipeline(
    search_queries: List[str],
    min_images: int = 150,
    output_dir: Path = Path("data"),
    text_prompt: str = "industrial robotic arm",
    confidence_threshold: float = 0.35,
) -> dict[str, Any]:
    """End-to-end scraping + annotation pipeline.

    Args:
        search_queries: Queries passed to ImageScraper.
        min_images: Minimum images to collect.
        output_dir: Root data directory.
        text_prompt: Grounding DINO text prompt.
        confidence_threshold: Confidence threshold for annotations.

    Returns:
        Dictionary with pipeline results containing:
        - images_collected: Number of images successfully scraped
        - images_annotated: Number of images with at least one annotation
        - total_annotations: Total number of bounding boxes generated
        - coco_path: Path to generated COCO JSON file
        - validation_passed: Whether COCO validation succeeded
        - validation_errors: List of validation errors/warnings (if any)

    Raises:
        ScrapingError: If unable to reach minimum image count.
        AnnotationError: If COCO JSON is invalid after generation.
    """
    from src.coco_utils import load_coco, validate_coco  # type: ignore

    raw_dir = output_dir / "raw"
    ann_path = output_dir / "annotations" / "instances.json"

    logger.info("=" * 70)
    logger.info("STARTING COLLECTION PIPELINE")
    logger.info("=" * 70)
    logger.info("Target minimum images: %d", min_images)
    logger.info("Search queries: %s", ", ".join(search_queries))
    logger.info("Confidence threshold: %.2f", confidence_threshold)

    # =========================================================================
    # PHASE 1: Image Scraping
    # =========================================================================
    logger.info("\n[PHASE 1/3] Scraping images...")
    scraper = ImageScraper()
    try:
        images = await scraper.scrape_images(
            search_queries=search_queries,
            min_images=min_images,
            output_dir=raw_dir,
        )
        logger.info("✓ Successfully scraped %d images", len(images))
    except ScrapingError as e:
        logger.error("✗ Scraping failed: %s", e)
        raise

    # Validate minimum images reached
    if len(images) < min_images:
        error_msg = (
            f"Collected {len(images)} images, but minimum {min_images} required. "
            "Try adding more search queries."
        )
        logger.error("✗ %s", error_msg)
        raise ScrapingError(error_msg)

    # =========================================================================
    # PHASE 2: Image Annotation
    # =========================================================================
    logger.info("\n[PHASE 2/3] Annotating images with Grounding DINO...")
    annotator = GroundingDINOAnnotator(confidence_threshold=confidence_threshold)
    all_annotations: List[List[BoundingBox]] = []
    images_with_annotations = 0
    total_annotations = 0
    skipped_images: list[tuple[str, str]] = []

    for idx, img_meta in enumerate(images, 1):
        try:
            bboxes = annotator.annotate_image(img_meta.file_path, text_prompt=text_prompt)
            if len(bboxes) > 0:
                images_with_annotations += 1
                total_annotations += len(bboxes)
                logger.debug(
                    "Image %d/%d: %s - %d annotations",
                    idx,
                    len(images),
                    img_meta.file_path.name,
                    len(bboxes),
                )
            else:
                logger.debug(
                    "Image %d/%d: %s - NO ANNOTATIONS",
                    idx,
                    len(images),
                    img_meta.file_path.name,
                )
                skipped_images.append((img_meta.file_path.name, "No objects detected"))
        except Exception as exc:
            logger.debug(
                "Image %d/%d: %s - ANNOTATION ERROR: %s",
                idx,
                len(images),
                img_meta.file_path.name,
                str(exc),
            )
            skipped_images.append((img_meta.file_path.name, f"Annotation error: {exc}"))
            bboxes = []

        all_annotations.append(bboxes)

    logger.info(
        "✓ Annotation complete: %d/%d images annotated, %d total annotations",
        images_with_annotations,
        len(images),
        total_annotations,
    )

    if skipped_images:
        logger.warning("\nSkipped images (%d):", len(skipped_images))
        for img_name, reason in skipped_images[:10]:  # Show first 10
            logger.warning("  - %s: %s", img_name, reason)
        if len(skipped_images) > 10:
            logger.warning("  ... and %d more", len(skipped_images) - 10)

    # =========================================================================
    # PHASE 3: COCO JSON Generation
    # =========================================================================
    logger.info("\n[PHASE 3/3] Generating COCO JSON...")
    try:
        create_coco_annotations(images, all_annotations, ann_path)
        logger.info("✓ COCO JSON written: %s", ann_path)
    except Exception as e:
        logger.error("✗ Failed to create COCO annotations: %s", e)
        raise AnnotationError(f"COCO generation failed: {e}") from e

    # =========================================================================
    # VALIDATION: COCO Schema and Content
    # =========================================================================
    logger.info("\n[VALIDATION] Validating COCO JSON...")
    try:
        coco_data = load_coco(ann_path)
        is_valid, errors = validate_coco(coco_data)

        if errors:
            logger.info("Validation messages:")
            for error in errors:
                if error.startswith("WARNING"):
                    logger.warning("  %s", error)
                else:
                    logger.error("  %s", error)

        if not is_valid:
            logger.error("✗ COCO validation FAILED")
            raise AnnotationError(
                f"COCO validation failed with {len(errors)} errors. "
                "Please review the logs above."
            )
        else:
            logger.info("✓ COCO validation PASSED")

    except FileNotFoundError as e:
        logger.error("✗ COCO file not found: %s", e)
        raise AnnotationError(f"COCO file missing: {e}") from e
    except Exception as e:
        logger.error("✗ COCO validation error: %s", e)
        raise AnnotationError(f"Validation error: {e}") from e

    # =========================================================================
    # SUMMARY
    # =========================================================================
    logger.info("\n" + "=" * 70)
    logger.info("PIPELINE COMPLETE - SUMMARY")
    logger.info("=" * 70)
    logger.info("Images collected:        %d", len(images))
    logger.info("Images annotated:        %d", images_with_annotations)
    logger.info("Total annotations:       %d", total_annotations)
    logger.info("Images skipped:          %d", len(skipped_images))
    logger.info("COCO file:               %s", ann_path)
    logger.info("COCO validation:         PASSED ✓")
    logger.info("=" * 70 + "\n")

    return {
        "images_collected": len(images),
        "images_annotated": images_with_annotations,
        "total_annotations": total_annotations,
        "coco_path": str(ann_path),
        "validation_passed": True,
        "validation_errors": errors if errors else [],
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Main CLI entry point for the collection pipeline.

    Orchestrates the full scraping → annotation → COCO generation workflow
    with comprehensive logging, progress reporting, and error handling.

    Command-line Arguments:
        --queries: Search queries to use for scraping (space-separated list)
                  Default: ["industrial robotic arm", "robotic arm manufacturing", ...]
        --min_images: Minimum number of images to collect
                     Default: 150
        --output_dir: Root output directory for data/raw and data/annotations
                     Default: "data"
        --prompt: Text prompt for Grounding DINO detection
                 Default: "industrial robotic arm"
        --confidence: Confidence threshold for object detection
                     Default: 0.35
        --seed: Random seed for reproducibility
               Default: 42
        --log_level: Logging verbosity (DEBUG, INFO, WARNING, ERROR)
                    Default: INFO

    Exit Codes:
        0: Pipeline completed successfully
        1: Scraping failed (minimum images not reached)
        2: Annotation validation failed
        3: COCO generation or validation error
        4: Argument parsing error

    Examples:
        # Run with default settings
        python -m src.collect_and_annotate

        # Increase minimum image count and set custom output
        python -m src.collect_and_annotate --min_images 200 --output_dir data_v2

        # Use custom search queries and confidence threshold
        python -m src.collect_and_annotate --queries "robot arm" "mechanical arm" --confidence 0.4

        # Enable debug logging
        python -m src.collect_and_annotate --log_level DEBUG
    """
    import argparse
    import sys

    # =========================================================================
    # Argument Parsing
    # =========================================================================
    parser = argparse.ArgumentParser(
        description="Scrape and annotate industrial robotic arm images",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.collect_and_annotate --help
  python -m src.collect_and_annotate --min_images 200
  python -m src.collect_and_annotate --log_level DEBUG
        """,
    )

    parser.add_argument(
        "--queries",
        nargs="+",
        default=[
            "industrial robotic arm",
            "robotic arm manufacturing",
            "robot arm factory",
            "industrial robot welding",
            "robotic arm assembly line",
        ],
        help="Search queries for image scraping (default: %(default)s)",
    )
    parser.add_argument(
        "--min_images",
        type=int,
        default=150,
        help="Minimum number of images to collect (default: %(default)s)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data",
        help="Root output directory (default: %(default)s)",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="industrial robotic arm",
        help="Text prompt for Grounding DINO (default: %(default)s)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.35,
        help="Confidence threshold for detection (default: %(default)s)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: %(default)s)",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: %(default)s)",
    )

    try:
        args = parser.parse_args()
    except SystemExit as e:
        sys.exit(4)  # Argument parsing error

    # =========================================================================
    # Initialize Logging
    # =========================================================================
    # Configure root logger with more detailed formatting
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(name)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    logger.info("Collection Pipeline Starting")
    logger.info("Log level: %s", args.log_level)

    # =========================================================================
    # Validate Arguments
    # =========================================================================
    if args.min_images <= 0:
        logger.error("Error: min_images must be positive, got %d", args.min_images)
        sys.exit(4)

    if not 0.0 < args.confidence < 1.0:
        logger.error("Error: confidence must be in (0, 1), got %.2f", args.confidence)
        sys.exit(4)

    if not args.queries:
        logger.error("Error: at least one search query is required")
        sys.exit(4)

    # =========================================================================
    # Set Random Seed
    # =========================================================================
    import random

    random.seed(args.seed)
    np.random.seed(args.seed)
    logger.info("Random seed set to %d", args.seed)

    # =========================================================================
    # Run Pipeline
    # =========================================================================
    logger.info("\nInitializing pipeline with configuration:")
    logger.info("  Queries:     %s", ", ".join(args.queries))
    logger.info("  Min images:  %d", args.min_images)
    logger.info("  Output dir:  %s", args.output_dir)
    logger.info("  Prompt:      %s", args.prompt)
    logger.info("  Confidence:  %.2f", args.confidence)

    try:
        result = asyncio.run(
            run_pipeline(
                search_queries=args.queries,
                min_images=args.min_images,
                output_dir=Path(args.output_dir),
                text_prompt=args.prompt,
                confidence_threshold=args.confidence,
            )
        )

        logger.info("\nPipeline Result:")
        logger.info("  Images collected:    %d", result["images_collected"])
        logger.info("  Images annotated:    %d", result["images_annotated"])
        logger.info("  Total annotations:   %d", result["total_annotations"])
        logger.info("  COCO path:           %s", result["coco_path"])
        logger.info("  Validation passed:   %s", result["validation_passed"])

        if result["validation_errors"]:
            logger.info("\nValidation notes:")
            for error in result["validation_errors"][:5]:
                logger.info("  - %s", error)

        logger.info("\n✓ Pipeline completed successfully!")
        sys.exit(0)

    except ScrapingError as e:
        logger.error("\n✗ SCRAPING ERROR: %s", e)
        sys.exit(1)

    except AnnotationError as e:
        logger.error("\n✗ ANNOTATION/VALIDATION ERROR: %s", e)
        sys.exit(2)

    except KeyboardInterrupt:
        logger.warning("\n! Pipeline interrupted by user")
        sys.exit(3)

    except Exception as e:
        logger.exception("\n✗ UNEXPECTED ERROR during pipeline execution")
        logger.error("Error details: %s", str(e))
        sys.exit(3)


if __name__ == "__main__":
    main()
