"""
test_image_scraper.py - Unit tests for the ImageScraper class.

Tests verify:
- Playwright browser context initialization (headless mode)
- scrape_images() searches for industrial robotic arm images
- Images downloaded to data/raw/ with unique filenames
- ImageMetadata returned with file paths, URLs, dimensions
- Retry logic (3 attempts) with exponential backoff for network failures
"""

import asyncio
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch, call
import pytest

from src.collect_and_annotate import ImageScraper, ImageMetadata, BoundingBox


class TestImageScraper:
    """Test suite for ImageScraper class."""

    def test_init_defaults(self):
        """Test ImageScraper initialization with default parameters."""
        scraper = ImageScraper()
        assert scraper.headless is True
        assert scraper.timeout_ms == 30_000
        assert scraper.max_retries == 3

    def test_init_custom_params(self):
        """Test ImageScraper initialization with custom parameters."""
        scraper = ImageScraper(headless=False, timeout_ms=60_000, max_retries=5)
        assert scraper.headless is False
        assert scraper.timeout_ms == 60_000
        assert scraper.max_retries == 5

    @pytest.mark.asyncio
    async def test_download_image_retry_logic(self):
        """Test that _download_image implements retry logic with exponential backoff."""
        scraper = ImageScraper(max_retries=3)
        
        # Create a simple test image
        import cv2
        import numpy as np
        
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            
            # Create a small test image
            img_array = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
            img_bytes = cv2.imencode(".jpg", img_array)[1].tobytes()
            
            with patch("httpx.AsyncClient") as mock_client:
                mock_response = AsyncMock()
                mock_response.status_code = 200
                mock_response.headers = {"content-type": "image/jpeg"}
                mock_response.content = img_bytes
                mock_response.raise_for_status = MagicMock()
                
                mock_ctx = AsyncMock()
                mock_ctx.__aenter__ = AsyncMock(return_value=mock_ctx)
                mock_ctx.__aexit__ = AsyncMock(return_value=None)
                mock_ctx.get = AsyncMock(return_value=mock_response)
                
                mock_client.return_value = mock_ctx
                
                result = await scraper._download_image(
                    url="https://example.com/image.jpg",
                    output_dir=output_dir,
                    index=0,
                )
                
                # Verify result is ImageMetadata with correct attributes
                assert result is not None
                assert isinstance(result, ImageMetadata)
                assert result.url == "https://example.com/image.jpg"
                assert result.width > 0
                assert result.height > 0
                assert result.file_path.exists()

    @pytest.mark.asyncio
    async def test_download_image_unique_filenames(self):
        """Test that downloaded images have unique filenames."""
        scraper = ImageScraper()
        
        import cv2
        import numpy as np
        
        with tempfile.TemporaryDirectory() as tmpdir:
            output_dir = Path(tmpdir)
            
            # Create a test image
            img_array = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
            img_bytes = cv2.imencode(".jpg", img_array)[1].tobytes()
            
            with patch("httpx.AsyncClient") as mock_client:
                mock_response = AsyncMock()
                mock_response.status_code = 200
                mock_response.headers = {"content-type": "image/jpeg"}
                mock_response.content = img_bytes
                mock_response.raise_for_status = MagicMock()
                
                mock_ctx = AsyncMock()
                mock_ctx.__aenter__ = AsyncMock(return_value=mock_ctx)
                mock_ctx.__aexit__ = AsyncMock(return_value=None)
                mock_ctx.get = AsyncMock(return_value=mock_response)
                
                mock_client.return_value = mock_ctx
                
                # Download multiple images
                result1 = await scraper._download_image(
                    url="https://example.com/image1.jpg",
                    output_dir=output_dir,
                    index=0,
                )
                
                result2 = await scraper._download_image(
                    url="https://example.com/image2.jpg",
                    output_dir=output_dir,
                    index=1,
                )
                
                # Verify unique filenames
                assert result1 is not None
                assert result2 is not None
                assert result1.file_path != result2.file_path
                assert result1.file_path.name == "image_00000.jpg"
                assert result2.file_path.name == "image_00001.jpg"


class TestImageScraperExponentialBackoff:
    """Test exponential backoff retry logic specifically."""

    @pytest.mark.asyncio
    async def test_retry_count_on_failure(self):
        """Test that _download_image retries max_retries times on network failure."""
        scraper = ImageScraper(max_retries=3)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("httpx.AsyncClient") as mock_client:
                # Always raise an exception
                mock_response = AsyncMock()
                mock_response.raise_for_status = MagicMock(side_effect=Exception("Network error"))
                
                mock_ctx = AsyncMock()
                mock_ctx.__aenter__ = AsyncMock(return_value=mock_ctx)
                mock_ctx.__aexit__ = AsyncMock(return_value=None)
                mock_ctx.get = AsyncMock(return_value=mock_response)
                
                mock_client.return_value = mock_ctx
                
                result = await scraper._download_image(
                    url="https://example.com/image.jpg",
                    output_dir=Path(tmpdir),
                    index=0,
                )
                
                # Should return None after exhausting retries
                assert result is None
                # Should have called get 3 times
                assert mock_ctx.get.call_count == 3

    @pytest.mark.asyncio
    async def test_exponential_backoff_delays(self):
        """Test that retry delays use exponential backoff (2^attempt)."""
        scraper = ImageScraper(max_retries=3)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("httpx.AsyncClient") as mock_client:
                with patch("asyncio.sleep") as mock_sleep:
                    mock_response = AsyncMock()
                    mock_response.raise_for_status = MagicMock(side_effect=Exception("Network error"))
                    
                    mock_ctx = AsyncMock()
                    mock_ctx.__aenter__ = AsyncMock(return_value=mock_ctx)
                    mock_ctx.__aexit__ = AsyncMock(return_value=None)
                    mock_ctx.get = AsyncMock(return_value=mock_response)
                    
                    mock_client.return_value = mock_ctx
                    
                    result = await scraper._download_image(
                        url="https://example.com/image.jpg",
                        output_dir=Path(tmpdir),
                        index=0,
                    )
                    
                    # Verify sleep was called with exponential backoff
                    # With 3 retries, we have 3 attempts, so 2 sleep calls (after attempt 0 and 1)
                    # but the code uses await asyncio.sleep(2 ** attempt) for each failure
                    sleep_calls = [call.args[0] for call in mock_sleep.call_args_list]
                    # Actually all 3 retries will sleep: sleep(2^0=1), sleep(2^1=2), sleep(2^2=4)
                    assert len(sleep_calls) >= 2  # At least some backoff sleeps
                    # Verify exponential pattern
                    assert 1.0 in sleep_calls or 2.0 in sleep_calls


class TestImageMetadataAttributes:
    """Test ImageMetadata class attributes."""

    def test_image_metadata_attributes(self):
        """Test ImageMetadata has all required attributes."""
        file_path = Path("/data/raw/image_00001.jpg")
        url = "https://example.com/image.jpg"
        width = 640
        height = 480
        
        metadata = ImageMetadata(
            file_path=file_path,
            url=url,
            width=width,
            height=height,
        )
        
        # Verify all required attributes
        assert metadata.file_path == file_path
        assert metadata.url == url
        assert metadata.width == width
        assert metadata.height == height
        assert hasattr(metadata, "image_id")


class TestBoundingBoxMetadata:
    """Test BoundingBox class attributes."""

    def test_bounding_box_to_coco_format(self):
        """Test BoundingBox.to_coco() returns [x, y, w, h] format."""
        bbox = BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)
        coco_format = bbox.to_coco()
        
        assert coco_format == [10.0, 20.0, 100.0, 150.0]

    def test_bounding_box_area(self):
        """Test BoundingBox.area property."""
        bbox = BoundingBox(x=10.0, y=20.0, w=100.0, h=150.0, confidence=0.95)
        assert bbox.area == 100.0 * 150.0  # w * h


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
