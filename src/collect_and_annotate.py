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
) -> None:
    """End-to-end scraping + annotation pipeline.

    Args:
        search_queries: Queries passed to ImageScraper.
        min_images: Minimum images to collect.
        output_dir: Root data directory.
        text_prompt: Grounding DINO text prompt.
        confidence_threshold: Confidence threshold for annotations.
    """
    raw_dir = output_dir / "raw"
    ann_path = output_dir / "annotations" / "instances.json"

    # 1. Scrape
    scraper = ImageScraper()
    images = await scraper.scrape_images(
        search_queries=search_queries,
        min_images=min_images,
        output_dir=raw_dir,
    )

    # 2. Annotate
    annotator = GroundingDINOAnnotator(confidence_threshold=confidence_threshold)
    all_annotations: List[List[BoundingBox]] = []

    for img_meta in images:
        try:
            bboxes = annotator.annotate_image(img_meta.file_path, text_prompt=text_prompt)
        except Exception as exc:
            logger.warning("Annotation failed for %s: %s", img_meta.file_path.name, exc)
            bboxes = []
        all_annotations.append(bboxes)

    # 3. Export COCO
    create_coco_annotations(images, all_annotations, ann_path)

    logger.info("Pipeline complete. Annotations saved to %s", ann_path)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Scrape and annotate robotic arm images")
    p.add_argument(
        "--queries",
        nargs="+",
        default=[
            "industrial robotic arm",
            "robotic arm manufacturing",
            "robot arm factory",
            "industrial robot welding",
            "robotic arm assembly line",
        ],
    )
    p.add_argument("--min_images", type=int, default=150)
    p.add_argument("--output_dir", type=str, default="data")
    p.add_argument("--prompt", type=str, default="industrial robotic arm")
    p.add_argument("--confidence", type=float, default=0.35)
    args = p.parse_args()

    asyncio.run(
        run_pipeline(
            search_queries=args.queries,
            min_images=args.min_images,
            output_dir=Path(args.output_dir),
            text_prompt=args.prompt,
            confidence_threshold=args.confidence,
        )
    )


if __name__ == "__main__":
    main()
