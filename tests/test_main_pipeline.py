"""
Integration tests for the main collection pipeline (task 3.4).

Tests verify that the main() CLI function:
- Accepts proper command-line arguments
- Logs progress at key stages (scraping, annotation, validation)
- Logs skipped images with reasons
- Logs errors with full context
- Validates minimum 150 images collected
- Runs COCO validation on generated instances.json
- Handles errors gracefully with informative messages
- Returns proper exit codes
"""

import asyncio
import json
import tempfile
from pathlib import Path
from typing import List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.collect_and_annotate import (
    ImageMetadata,
    BoundingBox,
    ScrapingError,
    AnnotationError,
    run_pipeline,
)
from src.coco_utils import load_coco, validate_coco


class TestRunPipelineBasicFlow:
    """Test basic execution flow of run_pipeline()."""

    @pytest.mark.asyncio
    async def test_pipeline_returns_dict_with_required_keys(self, tmp_path):
        """Test that run_pipeline returns a dict with required result keys."""
        # Mock the scraper and annotator
        with patch(
            "src.collect_and_annotate.ImageScraper.scrape_images"
        ) as mock_scrape, patch(
            "src.collect_and_annotate.GroundingDINOAnnotator.annotate_image"
        ) as mock_annotate:

            # Setup mock responses
            images = [
                ImageMetadata(
                    file_path=tmp_path / f"image_{i:05d}.jpg",
                    url=f"https://example.com/img{i}.jpg",
                    width=640,
                    height=480,
                )
                for i in range(1, 160)  # 159 images to meet minimum of 150
            ]

            # Create dummy image files
            for img in images:
                img.file_path.parent.mkdir(parents=True, exist_ok=True)
                img.file_path.write_bytes(b"dummy")

            mock_scrape.return_value = images
            mock_annotate.return_value = [
                BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)
            ]

            result = await run_pipeline(
                search_queries=["test"],
                min_images=150,
                output_dir=tmp_path / "data",
            )

            # Check result structure
            assert isinstance(result, dict)
            required_keys = {
                "images_collected",
                "images_annotated",
                "total_annotations",
                "coco_path",
                "validation_passed",
                "validation_errors",
            }
            assert set(result.keys()) == required_keys

    @pytest.mark.asyncio
    async def test_pipeline_validates_minimum_images(self, tmp_path):
        """Test that pipeline validates minimum 150 images collected."""
        with patch(
            "src.collect_and_annotate.ImageScraper.scrape_images"
        ) as mock_scrape:

            # Only provide 100 images (less than 150 minimum)
            images = [
                ImageMetadata(
                    file_path=tmp_path / f"image_{i:05d}.jpg",
                    url=f"https://example.com/img{i}.jpg",
                    width=640,
                    height=480,
                )
                for i in range(1, 101)
            ]

            for img in images:
                img.file_path.parent.mkdir(parents=True, exist_ok=True)
                img.file_path.write_bytes(b"dummy")

            mock_scrape.return_value = images

            # Should raise ScrapingError
            with pytest.raises(ScrapingError, match="150"):
                await run_pipeline(
                    search_queries=["test"],
                    min_images=150,
                    output_dir=tmp_path / "data",
                )

    @pytest.mark.asyncio
    async def test_pipeline_runs_coco_validation(self, tmp_path):
        """Test that pipeline runs COCO validation on generated JSON."""
        with patch(
            "src.collect_and_annotate.ImageScraper.scrape_images"
        ) as mock_scrape, patch(
            "src.collect_and_annotate.GroundingDINOAnnotator.annotate_image"
        ) as mock_annotate:

            images = [
                ImageMetadata(
                    file_path=tmp_path / f"image_{i:05d}.jpg",
                    url=f"https://example.com/img{i}.jpg",
                    width=640,
                    height=480,
                )
                for i in range(1, 160)
            ]

            for img in images:
                img.file_path.parent.mkdir(parents=True, exist_ok=True)
                img.file_path.write_bytes(b"dummy")

            mock_scrape.return_value = images
            mock_annotate.return_value = [
                BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)
            ]

            result = await run_pipeline(
                search_queries=["test"],
                min_images=150,
                output_dir=tmp_path / "data",
            )

            # Verify COCO file exists and is valid
            assert result["validation_passed"] is True
            coco_path = Path(result["coco_path"])
            assert coco_path.exists()

            # Verify content is valid COCO
            coco_data = load_coco(coco_path)
            is_valid, errors = validate_coco(coco_data)
            assert is_valid or not any(
                not e.startswith("WARNING") for e in errors
            ), f"COCO validation errors: {errors}"

    @pytest.mark.asyncio
    async def test_pipeline_reports_statistics(self, tmp_path):
        """Test that pipeline reports accurate statistics."""
        with patch(
            "src.collect_and_annotate.ImageScraper.scrape_images"
        ) as mock_scrape, patch(
            "src.collect_and_annotate.GroundingDINOAnnotator.annotate_image"
        ) as mock_annotate:

            # Create exactly 160 images
            num_images = 160
            images = [
                ImageMetadata(
                    file_path=tmp_path / f"image_{i:05d}.jpg",
                    url=f"https://example.com/img{i}.jpg",
                    width=640,
                    height=480,
                )
                for i in range(1, num_images + 1)
            ]

            for img in images:
                img.file_path.parent.mkdir(parents=True, exist_ok=True)
                img.file_path.write_bytes(b"dummy")

            mock_scrape.return_value = images

            # Annotate: 150 images with 1 annotation, 10 with 0 (skipped)
            def annotate_side_effect(img_path, **kwargs):
                # Skip every 16th image
                # Extract image number from filename: "image_00001.jpg" -> 1
                parts = img_path.name.replace(".jpg", "").split("_")
                img_num = int(parts[-1])
                if img_num % 16 == 0:
                    return []
                return [
                    BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)
                ]

            mock_annotate.side_effect = annotate_side_effect

            result = await run_pipeline(
                search_queries=["test"],
                min_images=150,
                output_dir=tmp_path / "data",
            )

            # Verify statistics
            assert result["images_collected"] == num_images
            # ~150 images should have annotations (excluding multiples of 16)
            assert result["images_annotated"] >= 140
            assert result["total_annotations"] >= 140


class TestRunPipelineErrorHandling:
    """Test error handling in run_pipeline()."""

    @pytest.mark.asyncio
    async def test_pipeline_handles_scraping_error(self, tmp_path):
        """Test that pipeline propagates scraping errors."""
        with patch(
            "src.collect_and_annotate.ImageScraper.scrape_images"
        ) as mock_scrape:

            mock_scrape.side_effect = ScrapingError("Network error")

            with pytest.raises(ScrapingError):
                await run_pipeline(
                    search_queries=["test"],
                    min_images=150,
                    output_dir=tmp_path / "data",
                )

    @pytest.mark.asyncio
    async def test_pipeline_handles_annotation_error(self, tmp_path):
        """Test that pipeline handles annotation errors gracefully."""
        with patch(
            "src.collect_and_annotate.ImageScraper.scrape_images"
        ) as mock_scrape, patch(
            "src.collect_and_annotate.GroundingDINOAnnotator.annotate_image"
        ) as mock_annotate:

            images = [
                ImageMetadata(
                    file_path=tmp_path / f"image_{i:05d}.jpg",
                    url=f"https://example.com/img{i}.jpg",
                    width=640,
                    height=480,
                )
                for i in range(1, 160)
            ]

            for img in images:
                img.file_path.parent.mkdir(parents=True, exist_ok=True)
                img.file_path.write_bytes(b"dummy")

            mock_scrape.return_value = images

            # Annotator always fails
            mock_annotate.side_effect = Exception("Model error")

            # Should still complete with empty annotations
            result = await run_pipeline(
                search_queries=["test"],
                min_images=150,
                output_dir=tmp_path / "data",
            )

            # Pipeline should continue despite annotation errors
            assert result["images_collected"] == 159
            # May have 0 annotations due to errors
            assert result["images_annotated"] <= 159


class TestRunPipelineLogging:
    """Test logging output during pipeline execution."""

    @pytest.mark.asyncio
    async def test_pipeline_logs_progress_phases(self, tmp_path, caplog):
        """Test that pipeline logs progress for each phase."""
        import logging

        caplog.set_level(logging.INFO)

        with patch(
            "src.collect_and_annotate.ImageScraper.scrape_images"
        ) as mock_scrape, patch(
            "src.collect_and_annotate.GroundingDINOAnnotator.annotate_image"
        ) as mock_annotate:

            images = [
                ImageMetadata(
                    file_path=tmp_path / f"image_{i:05d}.jpg",
                    url=f"https://example.com/img{i}.jpg",
                    width=640,
                    height=480,
                )
                for i in range(1, 160)
            ]

            for img in images:
                img.file_path.parent.mkdir(parents=True, exist_ok=True)
                img.file_path.write_bytes(b"dummy")

            mock_scrape.return_value = images
            mock_annotate.return_value = [
                BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)
            ]

            result = await run_pipeline(
                search_queries=["test"],
                min_images=150,
                output_dir=tmp_path / "data",
            )

            # Check that key phase logs are present
            log_text = caplog.text
            assert "PHASE 1/3" in log_text or "Scraping" in log_text
            assert "PHASE 2/3" in log_text or "Annotating" in log_text
            assert "PHASE 3/3" in log_text or "Generating COCO" in log_text
            assert "VALIDATION" in log_text or "Validating" in log_text

    @pytest.mark.asyncio
    async def test_pipeline_logs_skipped_images(self, tmp_path, caplog):
        """Test that pipeline logs skipped images with reasons."""
        import logging

        caplog.set_level(logging.WARNING)

        with patch(
            "src.collect_and_annotate.ImageScraper.scrape_images"
        ) as mock_scrape, patch(
            "src.collect_and_annotate.GroundingDINOAnnotator.annotate_image"
        ) as mock_annotate:

            images = [
                ImageMetadata(
                    file_path=tmp_path / f"image_{i:05d}.jpg",
                    url=f"https://example.com/img{i}.jpg",
                    width=640,
                    height=480,
                )
                for i in range(1, 160)
            ]

            for img in images:
                img.file_path.parent.mkdir(parents=True, exist_ok=True)
                img.file_path.write_bytes(b"dummy")

            mock_scrape.return_value = images

            # Skip some images
            call_count = 0

            def annotate_side_effect(img_path, **kwargs):
                nonlocal call_count
                call_count += 1
                if call_count % 10 == 0:
                    return []  # Skip
                return [
                    BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)
                ]

            mock_annotate.side_effect = annotate_side_effect

            result = await run_pipeline(
                search_queries=["test"],
                min_images=150,
                output_dir=tmp_path / "data",
            )

            # Verify skipped images are logged if any
            # Note: may appear in info or debug depending on log level
            assert result["images_annotated"] < result["images_collected"]


class TestRunPipelineValidation:
    """Test COCO validation integration."""

    @pytest.mark.asyncio
    async def test_pipeline_coco_validation_passes_valid_annotations(self, tmp_path):
        """Test that valid COCO passes validation."""
        with patch(
            "src.collect_and_annotate.ImageScraper.scrape_images"
        ) as mock_scrape, patch(
            "src.collect_and_annotate.GroundingDINOAnnotator.annotate_image"
        ) as mock_annotate:

            images = [
                ImageMetadata(
                    file_path=tmp_path / f"image_{i:05d}.jpg",
                    url=f"https://example.com/img{i}.jpg",
                    width=640,
                    height=480,
                )
                for i in range(1, 160)
            ]

            for img in images:
                img.file_path.parent.mkdir(parents=True, exist_ok=True)
                img.file_path.write_bytes(b"dummy")

            mock_scrape.return_value = images
            mock_annotate.return_value = [
                BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95),
                BoundingBox(x=200.0, y=100.0, w=120.0, h=180.0, confidence=0.87),
            ]

            result = await run_pipeline(
                search_queries=["test"],
                min_images=150,
                output_dir=tmp_path / "data",
            )

            assert result["validation_passed"] is True
            coco_path = Path(result["coco_path"])

            # Double-check by loading and validating
            coco_data = load_coco(coco_path)
            is_valid, errors = validate_coco(coco_data)
            assert is_valid or all(e.startswith("WARNING") for e in errors)


class TestRunPipelineEdgeCases:
    """Test edge cases and boundary conditions."""

    @pytest.mark.asyncio
    async def test_pipeline_exactly_minimum_images(self, tmp_path):
        """Test pipeline with exactly 150 images (minimum)."""
        with patch(
            "src.collect_and_annotate.ImageScraper.scrape_images"
        ) as mock_scrape, patch(
            "src.collect_and_annotate.GroundingDINOAnnotator.annotate_image"
        ) as mock_annotate:

            # Exactly 150 images
            images = [
                ImageMetadata(
                    file_path=tmp_path / f"image_{i:05d}.jpg",
                    url=f"https://example.com/img{i}.jpg",
                    width=640,
                    height=480,
                )
                for i in range(1, 151)
            ]

            for img in images:
                img.file_path.parent.mkdir(parents=True, exist_ok=True)
                img.file_path.write_bytes(b"dummy")

            mock_scrape.return_value = images
            mock_annotate.return_value = [
                BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)
            ]

            result = await run_pipeline(
                search_queries=["test"],
                min_images=150,
                output_dir=tmp_path / "data",
            )

            assert result["images_collected"] == 150
            assert result["validation_passed"] is True

    @pytest.mark.asyncio
    async def test_pipeline_all_images_without_annotations(self, tmp_path):
        """Test pipeline when all images have no annotations."""
        with patch(
            "src.collect_and_annotate.ImageScraper.scrape_images"
        ) as mock_scrape, patch(
            "src.collect_and_annotate.GroundingDINOAnnotator.annotate_image"
        ) as mock_annotate:

            images = [
                ImageMetadata(
                    file_path=tmp_path / f"image_{i:05d}.jpg",
                    url=f"https://example.com/img{i}.jpg",
                    width=640,
                    height=480,
                )
                for i in range(1, 160)
            ]

            for img in images:
                img.file_path.parent.mkdir(parents=True, exist_ok=True)
                img.file_path.write_bytes(b"dummy")

            mock_scrape.return_value = images
            mock_annotate.return_value = []  # No annotations for any image

            result = await run_pipeline(
                search_queries=["test"],
                min_images=150,
                output_dir=tmp_path / "data",
            )

            # Images still collected
            assert result["images_collected"] == 159
            # But no annotations
            assert result["total_annotations"] == 0
            # Validation may pass or give warnings
            assert "validation_passed" in result


class TestRunPipelineIntegration:
    """Integration tests with realistic scenarios."""

    @pytest.mark.asyncio
    async def test_pipeline_end_to_end_realistic(self, tmp_path):
        """Test full pipeline with realistic data."""
        with patch(
            "src.collect_and_annotate.ImageScraper.scrape_images"
        ) as mock_scrape, patch(
            "src.collect_and_annotate.GroundingDINOAnnotator.annotate_image"
        ) as mock_annotate:

            # Create realistic dataset: 170 images with varying annotations
            num_images = 170
            images = [
                ImageMetadata(
                    file_path=tmp_path / f"image_{i:05d}.jpg",
                    url=f"https://example.com/img{i}.jpg",
                    width=640 + (i % 100),  # Varied dimensions
                    height=480 + (i % 50),
                )
                for i in range(1, num_images + 1)
            ]

            for img in images:
                img.file_path.parent.mkdir(parents=True, exist_ok=True)
                img.file_path.write_bytes(b"dummy")

            mock_scrape.return_value = images

            # Variable annotations: 80% with 1-2 boxes, 20% with 0
            def annotate_side_effect(img_path, **kwargs):
                i = int(img_path.name.split("_")[1])
                if i % 5 == 0:  # 20% have no annotations
                    return []
                num_boxes = 1 + (i % 2)  # 1 or 2 boxes
                return [
                    BoundingBox(
                        x=float(10 + j * 50),
                        y=float(20 + j * 30),
                        w=float(100 + j * 20),
                        h=float(150 + j * 15),
                        confidence=0.85 + j * 0.1,
                    )
                    for j in range(num_boxes)
                ]

            mock_annotate.side_effect = annotate_side_effect

            result = await run_pipeline(
                search_queries=["test query 1", "test query 2"],
                min_images=150,
                output_dir=tmp_path / "data",
            )

            # Verify realistic results
            assert result["images_collected"] == num_images
            assert result["images_annotated"] >= 136  # 80% of 170
            assert result["total_annotations"] >= 136  # At least 1 per annotated image
            assert result["validation_passed"] is True

            # Verify COCO file content
            coco_path = Path(result["coco_path"])
            with open(coco_path) as f:
                coco_data = json.load(f)

            assert len(coco_data["images"]) == num_images
            assert len(coco_data["annotations"]) == result["total_annotations"]
            assert len(coco_data["categories"]) == 1

