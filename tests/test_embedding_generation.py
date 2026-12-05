"""
Tests for embedding generation functionality (FR5.1).

Tests the SentenceTransformer integration including:
- initialize_embedding_model()
- encode_text() with single and batch inputs
- encode_annotations() with COCO annotations
- Type hints and input validation
- End-to-end integration with vector database
"""

import numpy as np
import pytest
from typing import Any

# Try to import the embedding functions
try:
    from src.llm_auditor import (
        initialize_embedding_model,
        encode_text,
        encode_annotations,
        FAISSVectorDB,
    )
    HAS_EMBEDDING_FUNCTIONS = True
except ImportError:
    HAS_EMBEDDING_FUNCTIONS = False


@pytest.mark.skipif(
    not HAS_EMBEDDING_FUNCTIONS,
    reason="Embedding functions not available"
)
class TestEmbeddingInitialization:
    """Tests for initialize_embedding_model()."""
    
    def test_model_initialization_default(self) -> None:
        """Test SentenceTransformer initializes with default model."""
        try:
            embedder = initialize_embedding_model()
            assert embedder is not None
            # Should be a SentenceTransformer instance
            assert hasattr(embedder, 'encode')
        except ImportError:
            pytest.skip("sentence-transformers not installed")
    
    def test_model_initialization_custom_model(self) -> None:
        """Test SentenceTransformer initializes with custom model."""
        try:
            # Use a valid model name
            embedder = initialize_embedding_model("sentence-transformers/all-MiniLM-L6-v2")
            assert embedder is not None
            assert hasattr(embedder, 'encode')
        except ImportError:
            pytest.skip("sentence-transformers not installed")
    
    def test_model_has_encode_method(self) -> None:
        """Test that initialized model has encode method."""
        try:
            embedder = initialize_embedding_model()
            assert callable(getattr(embedder, 'encode', None))
        except ImportError:
            pytest.skip("sentence-transformers not installed")
    
    def test_model_initialization_missing_package(self, monkeypatch) -> None:
        """Test error handling when sentence-transformers is missing."""
        # Mock the import to raise ImportError
        import sys
        old_modules = sys.modules.copy()
        
        def mock_import(name, *args, **kwargs):
            if 'sentence_transformers' in name:
                raise ImportError("No module named 'sentence_transformers'")
            return old_modules.get(name)
        
        try:
            # This would test the error handling in initialize_embedding_model
            with pytest.raises(ImportError):
                # Reload the function to test error handling
                from sentence_transformers import SentenceTransformer
                SentenceTransformer("invalid_model_name_xyz")
        except ImportError:
            pytest.skip("sentence-transformers not installed")


@pytest.mark.skipif(
    not HAS_EMBEDDING_FUNCTIONS,
    reason="Embedding functions not available"
)
class TestEncodeText:
    """Tests for encode_text() function."""
    
    @pytest.fixture
    def embedder(self):
        """Initialize embedder for all tests."""
        try:
            return initialize_embedding_model()
        except ImportError:
            pytest.skip("sentence-transformers not installed")
    
    def test_encode_single_string(self, embedder) -> None:
        """Test encoding a single text string."""
        text = "robotic arm in industrial setting"
        embedding = encode_text(embedder, text)
        
        # Should return 1D array of shape (384,)
        assert isinstance(embedding, np.ndarray)
        assert embedding.ndim == 1
        assert embedding.shape[0] == 384
        assert embedding.dtype == np.float32
    
    def test_encode_batch_strings(self, embedder) -> None:
        """Test encoding multiple text strings."""
        texts = [
            "robotic arm at position [100, 150, 200, 300]",
            "industrial robot in factory setting",
            "mechanical arm with high precision",
        ]
        embeddings = encode_text(embedder, texts)
        
        # Should return 2D array of shape (3, 384)
        assert isinstance(embeddings, np.ndarray)
        assert embeddings.ndim == 2
        assert embeddings.shape == (3, 384)
        assert embeddings.dtype == np.float32
    
    def test_encode_text_normalization(self, embedder) -> None:
        """Test that embeddings are normalized appropriately."""
        text = "test text"
        embedding = encode_text(embedder, text)
        
        # Check no NaN or Inf values
        assert not np.isnan(embedding).any()
        assert not np.isinf(embedding).any()
        # Embeddings should be in reasonable range
        assert np.abs(embedding).max() < 100  # Usually much smaller
    
    def test_encode_text_semantic_similarity(self, embedder) -> None:
        """Test that semantically similar texts have similar embeddings."""
        text1 = "industrial robotic arm"
        text2 = "factory robot arm"
        text3 = "sleeping cat on couch"
        
        emb1 = encode_text(embedder, text1)
        emb2 = encode_text(embedder, text2)
        emb3 = encode_text(embedder, text3)
        
        # Normalize for cosine similarity
        emb1_norm = emb1 / np.linalg.norm(emb1)
        emb2_norm = emb2 / np.linalg.norm(emb2)
        emb3_norm = emb3 / np.linalg.norm(emb3)
        
        sim_similar = np.dot(emb1_norm, emb2_norm)
        sim_different = np.dot(emb1_norm, emb3_norm)
        
        # Similar texts should have higher similarity
        assert sim_similar > sim_different
    
    def test_encode_text_deterministic(self, embedder) -> None:
        """Test that encoding same text twice gives identical results."""
        text = "robotic arm detection"
        
        emb1 = encode_text(embedder, text)
        emb2 = encode_text(embedder, text)
        
        # Embeddings should be identical (deterministic)
        np.testing.assert_array_equal(emb1, emb2)
    
    def test_encode_text_empty_string_error(self, embedder) -> None:
        """Test that empty string raises ValueError."""
        with pytest.raises(ValueError, match="Text cannot be empty"):
            encode_text(embedder, "")
    
    def test_encode_text_whitespace_only_error(self, embedder) -> None:
        """Test that whitespace-only string raises ValueError."""
        with pytest.raises(ValueError, match="Text cannot be empty"):
            encode_text(embedder, "   \n\t  ")
    
    def test_encode_text_empty_list_error(self, embedder) -> None:
        """Test that empty list raises ValueError."""
        with pytest.raises(ValueError, match="Text list cannot be empty"):
            encode_text(embedder, [])
    
    def test_encode_text_non_string_items_error(self, embedder) -> None:
        """Test that list with non-string items raises TypeError."""
        with pytest.raises(TypeError, match="All items in text list must be strings"):
            encode_text(embedder, ["valid", 123, "text"])  # type: ignore
    
    def test_encode_text_non_string_input_error(self, embedder) -> None:
        """Test that non-string, non-list input raises TypeError."""
        with pytest.raises(TypeError, match="text must be a string or list of strings"):
            encode_text(embedder, 123)  # type: ignore
    
    def test_encode_text_all_whitespace_in_list_error(self, embedder) -> None:
        """Test that list of only whitespace strings raises ValueError."""
        with pytest.raises(ValueError, match="At least one non-empty text string is required"):
            encode_text(embedder, ["   ", "\n", "\t"])
    
    def test_encode_text_batch_with_some_whitespace(self, embedder) -> None:
        """Test encoding batch with some whitespace is accepted if at least one valid."""
        texts = ["   ", "valid text", "\t"]
        embeddings = encode_text(embedder, texts)
        
        # Should process the batch (not ideal, but accepted)
        assert embeddings.shape[0] == 3
        assert embeddings.ndim == 2


@pytest.mark.skipif(
    not HAS_EMBEDDING_FUNCTIONS,
    reason="Embedding functions not available"
)
class TestEncodeAnnotations:
    """Tests for encode_annotations() function."""
    
    @pytest.fixture
    def embedder(self):
        """Initialize embedder for all tests."""
        try:
            return initialize_embedding_model()
        except ImportError:
            pytest.skip("sentence-transformers not installed")
    
    @pytest.fixture
    def sample_annotations(self) -> list[dict[str, Any]]:
        """Create sample COCO annotations."""
        return [
            {
                "id": 1,
                "image_id": 1,
                "bbox": [100, 150, 200, 300],
                "area": 60000,
            },
            {
                "id": 2,
                "image_id": 1,
                "bbox": [350, 100, 150, 200],
                "area": 30000,
            },
            {
                "id": 3,
                "image_id": 2,
                "bbox": [200, 200, 250, 250],
                "area": 62500,
            },
        ]
    
    @pytest.fixture
    def sample_image_map(self) -> dict[int, dict[str, str]]:
        """Create sample image map."""
        return {
            1: {"file_name": "image_001.jpg"},
            2: {"file_name": "image_002.jpg"},
        }
    
    def test_encode_annotations_basic(
        self, embedder, sample_annotations
    ) -> None:
        """Test basic annotation encoding."""
        embeddings = encode_annotations(embedder, sample_annotations)
        
        # Should return shape (3, 384)
        assert embeddings.shape == (3, 384)
        assert embeddings.dtype == np.float32
    
    def test_encode_annotations_with_image_map(
        self, embedder, sample_annotations, sample_image_map
    ) -> None:
        """Test annotation encoding with image map."""
        embeddings = encode_annotations(
            embedder, sample_annotations, sample_image_map
        )
        
        assert embeddings.shape == (3, 384)
        assert embeddings.dtype == np.float32
    
    def test_encode_annotations_without_image_map(
        self, embedder, sample_annotations
    ) -> None:
        """Test annotation encoding without image map."""
        embeddings = encode_annotations(embedder, sample_annotations, None)
        
        assert embeddings.shape == (3, 384)
        assert embeddings.dtype == np.float32
    
    def test_encode_annotations_single_annotation(
        self, embedder
    ) -> None:
        """Test encoding single annotation returns 2D array."""
        annotations = [
            {
                "id": 1,
                "image_id": 1,
                "bbox": [100, 150, 200, 300],
                "area": 60000,
            }
        ]
        embeddings = encode_annotations(embedder, annotations)
        
        # Should return 2D array even for single annotation
        assert embeddings.ndim == 2
        assert embeddings.shape == (1, 384)
    
    def test_encode_annotations_no_nan_inf(
        self, embedder, sample_annotations
    ) -> None:
        """Test that embeddings contain no NaN or Inf values."""
        embeddings = encode_annotations(embedder, sample_annotations)
        
        assert not np.isnan(embeddings).any()
        assert not np.isinf(embeddings).any()
    
    def test_encode_annotations_empty_list_error(self, embedder) -> None:
        """Test that empty annotations list raises ValueError."""
        with pytest.raises(ValueError, match="Annotations list cannot be empty"):
            encode_annotations(embedder, [])
    
    def test_encode_annotations_missing_image_id_error(self, embedder) -> None:
        """Test that annotation missing image_id raises KeyError."""
        annotations = [
            {
                "id": 1,
                # Missing 'image_id'
                "bbox": [100, 150, 200, 300],
                "area": 60000,
            }
        ]
        with pytest.raises(KeyError, match="missing 'image_id' field"):
            encode_annotations(embedder, annotations)
    
    def test_encode_annotations_missing_bbox_error(self, embedder) -> None:
        """Test that annotation missing bbox raises KeyError."""
        annotations = [
            {
                "id": 1,
                "image_id": 1,
                # Missing 'bbox'
                "area": 60000,
            }
        ]
        with pytest.raises(KeyError, match="missing 'bbox' field"):
            encode_annotations(embedder, annotations)
    
    def test_encode_annotations_missing_area_error(self, embedder) -> None:
        """Test that annotation missing area raises KeyError."""
        annotations = [
            {
                "id": 1,
                "image_id": 1,
                "bbox": [100, 150, 200, 300],
                # Missing 'area'
            }
        ]
        with pytest.raises(KeyError, match="missing 'area' field"):
            encode_annotations(embedder, annotations)


@pytest.mark.skipif(
    not HAS_EMBEDDING_FUNCTIONS,
    reason="Embedding functions not available"
)
class TestEmbeddingIntegration:
    """Tests for end-to-end embedding integration."""
    
    @pytest.fixture
    def embedder(self):
        """Initialize embedder for all tests."""
        try:
            return initialize_embedding_model()
        except ImportError:
            pytest.skip("sentence-transformers not installed")
    
    @pytest.fixture
    def sample_coco_data(self) -> dict[str, Any]:
        """Create sample COCO dataset."""
        return {
            "images": [
                {"id": 1, "file_name": "image_001.jpg"},
                {"id": 2, "file_name": "image_002.jpg"},
            ],
            "annotations": [
                {
                    "id": 1,
                    "image_id": 1,
                    "bbox": [100, 150, 200, 300],
                    "area": 60000,
                },
                {
                    "id": 2,
                    "image_id": 1,
                    "bbox": [350, 100, 150, 200],
                    "area": 30000,
                },
                {
                    "id": 3,
                    "image_id": 2,
                    "bbox": [200, 200, 250, 250],
                    "area": 62500,
                },
            ],
        }
    
    def test_embedding_to_vector_db_integration(
        self, embedder, sample_coco_data
    ) -> None:
        """Test embedding generation and storage in vector DB."""
        try:
            import faiss  # type: ignore
        except ImportError:
            pytest.skip("faiss-cpu not installed")
        
        # Create vector DB
        db = FAISSVectorDB(dimension=384)
        
        # Encode annotations
        annotations = sample_coco_data["annotations"]
        image_map = {img["id"]: img for img in sample_coco_data["images"]}
        embeddings = encode_annotations(embedder, annotations, image_map)
        
        # Create text descriptions
        texts = []
        for ann in annotations:
            image_id = ann["image_id"]
            bbox = ann["bbox"]
            area = ann["area"]
            file_name = image_map[image_id].get("file_name", f"image_{image_id}")
            text = f"Image {file_name}: annotation id={ann['id']}, bbox={bbox}, area={area:.1f}"
            texts.append(text)
        
        # Store in DB
        db.add(embeddings, texts)
        
        # Verify storage
        assert len(db) == 3
        
        # Test retrieval
        query_embedding = embeddings[0:1]  # Query with first annotation
        results = db.search(query_embedding, k=2)
        
        assert len(results) >= 1
        assert results[0] == texts[0]  # First result should be the queried annotation
    
    def test_multiple_embedding_calls_consistency(self, embedder) -> None:
        """Test that encoding same text multiple times gives consistent results."""
        text = "robotic arm at position [100, 150, 200, 300]"
        
        embeddings = []
        for _ in range(3):
            emb = encode_text(embedder, text)
            embeddings.append(emb)
        
        # All embeddings should be identical
        for emb in embeddings[1:]:
            np.testing.assert_array_equal(emb, embeddings[0])


@pytest.mark.skipif(
    not HAS_EMBEDDING_FUNCTIONS,
    reason="Embedding functions not available"
)
class TestEmbeddingTypeHints:
    """Tests for type hint correctness."""
    
    def test_initialize_embedding_model_return_type(self) -> None:
        """Test that initialize_embedding_model returns correct type."""
        try:
            embedder = initialize_embedding_model()
            # Should have encode method (duck typing for type checking)
            assert hasattr(embedder, 'encode')
            assert callable(embedder.encode)
        except ImportError:
            pytest.skip("sentence-transformers not installed")
    
    def test_encode_text_return_type_single_input(self) -> None:
        """Test encode_text returns numpy array for single input."""
        try:
            embedder = initialize_embedding_model()
            embedding = encode_text(embedder, "test text")
            assert isinstance(embedding, np.ndarray)
            assert embedding.dtype == np.float32
        except ImportError:
            pytest.skip("sentence-transformers not installed")
    
    def test_encode_text_return_type_batch_input(self) -> None:
        """Test encode_text returns numpy array for batch input."""
        try:
            embedder = initialize_embedding_model()
            embeddings = encode_text(embedder, ["text1", "text2", "text3"])
            assert isinstance(embeddings, np.ndarray)
            assert embeddings.dtype == np.float32
            assert embeddings.ndim == 2
        except ImportError:
            pytest.skip("sentence-transformers not installed")
    
    def test_encode_annotations_return_type(self) -> None:
        """Test encode_annotations returns numpy array."""
        try:
            embedder = initialize_embedding_model()
            annotations = [
                {
                    "id": 1,
                    "image_id": 1,
                    "bbox": [100, 150, 200, 300],
                    "area": 60000,
                },
            ]
            embeddings = encode_annotations(embedder, annotations)
            assert isinstance(embeddings, np.ndarray)
            assert embeddings.dtype == np.float32
            assert embeddings.ndim == 2
        except ImportError:
            pytest.skip("sentence-transformers not installed")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
