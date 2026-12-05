"""
llm_auditor.py - LLM-powered dataset quality auditor with RAG and tool-calling.

Supports OpenAI, Anthropic, and Ollama as LLM providers.
Embeddings are stored in FAISS for semantic retrieval.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np


# ---------------------------------------------------------------------------
# Embedding generation utilities (FR5.1)
# ---------------------------------------------------------------------------

def initialize_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> Any:
    """
    Initialize and return a SentenceTransformer embedding model.
    
    The model converts text descriptions to 384-dimensional embeddings
    for semantic search in the vector database.
    
    Args:
        model_name: HuggingFace model identifier for SentenceTransformer.
                   Defaults to all-MiniLM-L6-v2 (384-dim, lightweight).
    
    Returns:
        Initialized SentenceTransformer model instance.
    
    Raises:
        ImportError: If sentence-transformers is not installed.
    
    Example:
        >>> embedder = initialize_embedding_model()
        >>> embeddings = encode_text(embedder, "industrial robotic arm")
        >>> print(embeddings.shape)
        (384,)
    """
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        return SentenceTransformer(model_name)
    except ImportError as e:
        raise ImportError(
            "sentence-transformers is required for embedding generation. "
            "Install with: pip install sentence-transformers"
        ) from e


def encode_text(embedder: Any, text: str | list[str]) -> np.ndarray:
    """
    Encode one or more text descriptions to embedding vectors.
    
    Converts text descriptions of COCO annotations to dense vector
    representations suitable for semantic similarity search and RAG.
    
    Args:
        embedder: SentenceTransformer model instance from initialize_embedding_model().
        text: Single text string or list of text strings to encode.
    
    Returns:
        NumPy array of embeddings:
        - Single string: array of shape (384,)
        - List of strings: array of shape (N, 384)
    
    Raises:
        TypeError: If text is not a string or list of strings.
        ValueError: If text is an empty string or empty list.
    
    Example:
        >>> embedder = initialize_embedding_model()
        >>> # Single text
        >>> emb = encode_text(embedder, "robotic arm at bbox [100, 150, 200, 300]")
        >>> print(emb.shape)
        (384,)
        
        >>> # Batch encoding
        >>> texts = [
        ...     "Image 001: bbox=[100, 150, 200, 300], area=60000",
        ...     "Image 002: bbox=[350, 100, 150, 200], area=30000",
        ... ]
        >>> embeddings = encode_text(embedder, texts)
        >>> print(embeddings.shape)
        (2, 384)
    """
    # Validate input
    if isinstance(text, str):
        if not text.strip():
            raise ValueError("Text cannot be empty")
        text_list = [text]
        squeeze_output = True
    elif isinstance(text, list):
        if not text:
            raise ValueError("Text list cannot be empty")
        if not all(isinstance(t, str) for t in text):
            raise TypeError("All items in text list must be strings")
        if not any(t.strip() for t in text):
            raise ValueError("At least one non-empty text string is required")
        text_list = text
        squeeze_output = False
    else:
        raise TypeError("text must be a string or list of strings")
    
    # Encode texts
    embeddings = embedder.encode(text_list, convert_to_numpy=True, show_progress_bar=False)
    
    # Ensure float32 format for vector DB compatibility
    embeddings = np.array(embeddings, dtype=np.float32)
    
    # Return single embedding for single input
    if squeeze_output and embeddings.ndim == 2:
        return embeddings[0]
    
    return embeddings


def encode_annotations(
    embedder: Any,
    annotations: list[dict[str, Any]],
    image_map: dict[int, dict[str, Any]] | None = None,
) -> np.ndarray:
    """
    Encode COCO annotation descriptions to embeddings.
    
    Converts a batch of COCO annotations to text descriptions,
    then encodes them to embeddings for indexing in the vector database.
    
    Text description format: "Image {filename}: bbox={[x,y,w,h]}, area={area}"
    
    Args:
        embedder: SentenceTransformer model instance.
        annotations: List of COCO annotation dictionaries with keys:
                    - id: Annotation ID
                    - image_id: ID of image containing annotation
                    - bbox: [x, y, width, height] coordinates
                    - area: Bounding box area in pixels
        image_map: Optional dict mapping image IDs to image info dicts.
                  If provided, includes image filename in description.
                  If None, uses generic "Image {image_id}" format.
    
    Returns:
        NumPy array of shape (N, 384) where N is number of annotations.
    
    Raises:
        ValueError: If annotations list is empty.
        KeyError: If required annotation fields are missing.
    
    Example:
        >>> embedder = initialize_embedding_model()
        >>> annotations = [
        ...     {"id": 1, "image_id": 1, "bbox": [100, 150, 200, 300], "area": 60000},
        ...     {"id": 2, "image_id": 1, "bbox": [350, 100, 150, 200], "area": 30000},
        ... ]
        >>> image_map = {
        ...     1: {"file_name": "image_001.jpg"}
        ... }
        >>> embeddings = encode_annotations(embedder, annotations, image_map)
        >>> print(embeddings.shape)
        (2, 384)
    """
    if not annotations:
        raise ValueError("Annotations list cannot be empty")
    
    texts = []
    for ann in annotations:
        # Validate required fields
        if "image_id" not in ann:
            raise KeyError(f"Annotation {ann.get('id')} missing 'image_id' field")
        if "bbox" not in ann:
            raise KeyError(f"Annotation {ann.get('id')} missing 'bbox' field")
        if "area" not in ann:
            raise KeyError(f"Annotation {ann.get('id')} missing 'area' field")
        
        # Build text description
        image_id = ann["image_id"]
        bbox = ann["bbox"]
        area = ann["area"]
        
        if image_map and image_id in image_map:
            file_name = image_map[image_id].get("file_name", f"image_{image_id}")
        else:
            file_name = f"image_{image_id}"
        
        text = f"Image {file_name}: annotation id={ann.get('id', '?')}, bbox={bbox}, area={area:.1f}"
        texts.append(text)
    
    # Encode all texts in batch
    embeddings = encode_text(embedder, texts)
    
    # Ensure 2D output even for single annotation
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)
    
    return embeddings


# ---------------------------------------------------------------------------
# Custom exceptions
# ---------------------------------------------------------------------------

class AuditorError(Exception):
    """Base error for auditor failures."""


class LLMProviderError(AuditorError):
    """Raised when the LLM provider is misconfigured or unavailable."""


# ---------------------------------------------------------------------------
# FAISS vector database wrapper
# ---------------------------------------------------------------------------

class FAISSVectorDB:
    """Thin wrapper around a FAISS flat-L2 index.

    Args:
        dimension: Embedding dimensionality (e.g. 384 for MiniLM).
    """

    def __init__(self, dimension: int = 384) -> None:
        try:
            import faiss  # type: ignore
            self._index = faiss.IndexFlatL2(dimension)
        except ImportError as e:
            raise ImportError(
                "faiss-cpu is required for FAISSVectorDB. "
                "Install with: pip install faiss-cpu"
            ) from e
        self._texts: list[str] = []

    def add(self, embeddings: np.ndarray, texts: list[str]) -> None:
        """Add embeddings and their corresponding text documents.

        Args:
            embeddings: Float32 array of shape (N, dimension).
            texts: List of N text strings.
        """
        embeddings = np.array(embeddings, dtype=np.float32)
        self._index.add(embeddings)
        self._texts.extend(texts)

    def search(self, query_embedding: np.ndarray, k: int = 5) -> list[str]:
        """Retrieve the k most similar documents.

        Args:
            query_embedding: Float32 array of shape (1, dimension).
            k: Number of nearest neighbours to return.

        Returns:
            List of retrieved text documents.
        """
        k = min(k, len(self._texts))
        if k == 0:
            return []
        query_embedding = np.array(query_embedding, dtype=np.float32)
        _, indices = self._index.search(query_embedding, k)
        return [self._texts[i] for i in indices[0] if i < len(self._texts)]

    def __len__(self) -> int:
        return len(self._texts)


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------

def get_dataset_quality_report(
    coco_data: dict[str, Any],
    include_visualizations: bool = False,
) -> dict[str, Any]:
    """Analyse dataset quality and return a structured report.

    Checks bbox distribution, image statistics, and missing annotations.

    Args:
        coco_data: Parsed COCO data dictionary.
        include_visualizations: If True, generate and save distribution plots
                                 to outputs/plots/.

    Returns:
        Dict containing quality metrics and actionable recommendations.
    """
    images = coco_data.get("images", [])
    annotations = coco_data.get("annotations", [])

    image_ids = {img["id"] for img in images}
    ann_per_image: dict[int, int] = {iid: 0 for iid in image_ids}
    areas: list[float] = []
    aspect_ratios: list[float] = []

    for ann in annotations:
        ann_per_image[ann["image_id"]] = ann_per_image.get(ann["image_id"], 0) + 1
        x, y, w, h = ann["bbox"]
        areas.append(w * h)
        if h > 0:
            aspect_ratios.append(w / h)

    missing = [iid for iid, cnt in ann_per_image.items() if cnt == 0]
    counts = list(ann_per_image.values())
    areas_arr = np.array(areas) if areas else np.array([0.0])
    ratios_arr = np.array(aspect_ratios) if aspect_ratios else np.array([1.0])

    report: dict[str, Any] = {
        "total_images": len(images),
        "total_annotations": len(annotations),
        "images_missing_annotations": len(missing),
        "missing_image_ids": missing[:10],  # first 10 for brevity
        "annotations_per_image": {
            "mean": float(np.mean(counts)) if counts else 0.0,
            "std": float(np.std(counts)) if counts else 0.0,
            "min": int(min(counts)) if counts else 0,
            "max": int(max(counts)) if counts else 0,
        },
        "bbox_area": {
            "mean": float(areas_arr.mean()),
            "std": float(areas_arr.std()),
            "min": float(areas_arr.min()),
            "max": float(areas_arr.max()),
        },
        "bbox_aspect_ratio": {
            "mean": float(ratios_arr.mean()),
            "std": float(ratios_arr.std()),
        },
        "recommendations": [],
    }

    # Generate simple recommendations
    if len(missing) > 0:
        report["recommendations"].append(
            f"{len(missing)} image(s) have no annotations — consider re-annotating or removing them."
        )
    if report["annotations_per_image"]["std"] > report["annotations_per_image"]["mean"]:
        report["recommendations"].append(
            "High variance in annotations per image — dataset may be imbalanced."
        )
    if len(annotations) < 150:
        report["recommendations"].append(
            "Dataset has fewer than 150 annotations — consider collecting more data."
        )

    if include_visualizations:
        try:
            import matplotlib  # type: ignore
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            out_dir = Path("outputs/plots")
            out_dir.mkdir(parents=True, exist_ok=True)

            plt.figure(figsize=(8, 4))
            plt.hist(counts, bins=20, color="steelblue", edgecolor="black")
            plt.title("Annotations per Image")
            plt.xlabel("Count")
            plt.ylabel("Frequency")
            plt.tight_layout()
            plt.savefig(out_dir / "annotations_per_image.png")
            plt.close()

            plt.figure(figsize=(8, 4))
            plt.hist(areas, bins=30, color="coral", edgecolor="black")
            plt.title("Bounding Box Area Distribution")
            plt.xlabel("Area (px²)")
            plt.ylabel("Frequency")
            plt.tight_layout()
            plt.savefig(out_dir / "bbox_area_distribution.png")
            plt.close()

            report["visualization_paths"] = [
                str(out_dir / "annotations_per_image.png"),
                str(out_dir / "bbox_area_distribution.png"),
            ]
        except ImportError:
            report["recommendations"].append(
                "matplotlib not installed — skipping visualizations."
            )

    return report


def analyze_model_performance(
    metrics_path: str,
    threshold: float = 1.0,
) -> dict[str, Any]:
    """Analyse training metrics and identify underperforming epochs.

    Args:
        metrics_path: Path to the training_metrics.json file produced by
                      train.py.
        threshold: Loss threshold above which an epoch is flagged as poor.

    Returns:
        Dict with training curves, best/worst epochs, and recommendations.
    """
    metrics_file = Path(metrics_path)
    if not metrics_file.exists():
        return {"error": f"Metrics file not found: {metrics_path}"}

    with open(metrics_file, "r") as f:
        history: list[dict] = json.load(f)

    if not history:
        return {"error": "Metrics file is empty — has training been run yet?"}

    total_losses = [
        ep.get("val_total_loss", ep.get("total_loss", ep.get("val_loss", None)))
        for ep in history
    ]
    total_losses_clean = [l for l in total_losses if l is not None]

    if not total_losses_clean:
        return {"error": "No recognizable loss key found in metrics."}

    best_epoch = int(np.argmin(total_losses_clean))
    worst_epoch = int(np.argmax(total_losses_clean))
    poor_epochs = [i for i, l in enumerate(total_losses_clean) if l > threshold]

    result: dict[str, Any] = {
        "total_epochs": len(history),
        "best_epoch": best_epoch,
        "best_loss": total_losses_clean[best_epoch],
        "worst_epoch": worst_epoch,
        "worst_loss": total_losses_clean[worst_epoch],
        "epochs_above_threshold": poor_epochs,
        "final_loss": total_losses_clean[-1],
        "loss_improved": total_losses_clean[-1] < total_losses_clean[0],
        "recommendations": [],
    }

    if not result["loss_improved"]:
        result["recommendations"].append(
            "Loss did not improve from start to end — the model may not be learning. "
            "Check data quality, learning rate, and loss function."
        )
    if len(poor_epochs) > len(total_losses_clean) * 0.5:
        result["recommendations"].append(
            f"More than 50% of epochs exceed loss threshold {threshold}. "
            "Consider reducing learning rate or increasing dataset size."
        )
    if result["best_loss"] > threshold:
        result["recommendations"].append(
            f"Even the best epoch has loss {result['best_loss']:.4f} > {threshold}. "
            "The model has not converged to acceptable performance."
        )

    return result


# ---------------------------------------------------------------------------
# Dataset Auditor
# ---------------------------------------------------------------------------

class DatasetAuditor:
    """LLM-powered dataset quality auditor with RAG and tool-calling.

    Args:
        coco_json_path: Path to COCO annotations file.
        llm_provider: One of "openai", "anthropic", "ollama".
        embedding_model: SentenceTransformer model name for embedding
                         annotations.
        vector_db: Vector database backend (currently only "faiss").
    """

    def __init__(
        self,
        coco_json_path: Path | str,
        llm_provider: str = "openai",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        vector_db: str = "faiss",
    ) -> None:
        self.coco_json_path = Path(coco_json_path)
        self._coco_data = self._load_coco(self.coco_json_path)
        self._llm_provider = llm_provider
        self._llm = self._init_llm(llm_provider)
        self._embedder = self._init_embedder(embedding_model)
        self._vector_db = self._init_vector_db(vector_db)
        self._tools = self._register_tools()
        self._index_annotations()

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _load_coco(path: Path) -> dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"COCO file not found: {path}")
        with open(path, "r") as f:
            return json.load(f)

    def _init_llm(self, provider: str) -> Any:
        if provider == "openai":
            try:
                from openai import OpenAI  # type: ignore
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise LLMProviderError("OPENAI_API_KEY environment variable not set.")
                return OpenAI(api_key=api_key)
            except ImportError as e:
                raise ImportError("openai package not installed.") from e

        if provider == "anthropic":
            try:
                from anthropic import Anthropic  # type: ignore
                api_key = os.getenv("ANTHROPIC_API_KEY")
                if not api_key:
                    raise LLMProviderError("ANTHROPIC_API_KEY environment variable not set.")
                return Anthropic(api_key=api_key)
            except ImportError as e:
                raise ImportError("anthropic package not installed.") from e

        if provider == "ollama":
            # Uses the OpenAI-compatible endpoint exposed by Ollama
            try:
                from openai import OpenAI  # type: ignore
                return OpenAI(
                    base_url="http://localhost:11434/v1",
                    api_key="ollama",  # required but unused by Ollama
                )
            except ImportError as e:
                raise ImportError("openai package required for Ollama compatibility.") from e

        raise ValueError(f"Unsupported LLM provider: {provider!r}")

    @staticmethod
    def _init_embedder(model_name: str) -> Any:
        """Initialize embedder using the embedding generation utility."""
        return initialize_embedding_model(model_name)

    @staticmethod
    def _init_vector_db(db_type: str) -> FAISSVectorDB:
        if db_type == "faiss":
            return FAISSVectorDB(dimension=384)
        raise ValueError(f"Unsupported vector DB: {db_type!r}")

    def _index_annotations(self) -> None:
        """Embed all annotations and store them in the vector database."""
        image_map = {img["id"]: img for img in self._coco_data.get("images", [])}
        annotations = self._coco_data.get("annotations", [])
        
        if not annotations:
            return
        
        # Use the embedding utility function
        embeddings = encode_annotations(self._embedder, annotations, image_map)
        
        # Create corresponding text descriptions for storage
        texts = []
        for ann in annotations:
            image_id = ann["image_id"]
            bbox = ann["bbox"]
            area = ann["area"]
            
            if image_map and image_id in image_map:
                file_name = image_map[image_id].get("file_name", f"image_{image_id}")
            else:
                file_name = f"image_{image_id}"
            
            text = (
                f"Image {file_name}: annotation id={ann['id']}, "
                f"bbox={bbox}, area={area:.1f}"
            )
            texts.append(text)
        
        # Store in vector database
        self._vector_db.add(embeddings, texts)

    # ------------------------------------------------------------------
    # Tool registration
    # ------------------------------------------------------------------

    def _register_tools(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible tool definitions."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_dataset_quality_report",
                    "description": (
                        "Analyse dataset quality including bbox distribution, "
                        "image statistics, and missing annotations."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "include_visualizations": {
                                "type": "boolean",
                                "description": "Whether to generate distribution plots.",
                            }
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "analyze_model_performance",
                    "description": (
                        "Analyse training metrics and identify underperforming epochs."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "metrics_path": {
                                "type": "string",
                                "description": "Path to training metrics JSON file.",
                            },
                            "threshold": {
                                "type": "number",
                                "description": "Loss threshold for flagging poor epochs.",
                            },
                        },
                        "required": ["metrics_path"],
                    },
                },
            },
        ]

    def _dispatch_tool(self, tool_name: str, tool_args: dict[str, Any]) -> str:
        """Execute the named tool and return a JSON string result.

        Args:
            tool_name: One of the registered tool names.
            tool_args: Arguments parsed from the LLM tool call.

        Returns:
            JSON-serialized tool result.
        """
        if tool_name == "get_dataset_quality_report":
            result = get_dataset_quality_report(
                self._coco_data,
                include_visualizations=tool_args.get("include_visualizations", False),
            )
        elif tool_name == "analyze_model_performance":
            result = analyze_model_performance(
                metrics_path=tool_args.get("metrics_path", "logs/training_metrics.json"),
                threshold=tool_args.get("threshold", 1.0),
            )
        else:
            result = {"error": f"Unknown tool: {tool_name}"}

        return json.dumps(result, indent=2)

    # ------------------------------------------------------------------
    # Query interface
    # ------------------------------------------------------------------

    def query(self, user_query: str, model: str = "gpt-4o-mini") -> str:
        """Answer a natural-language question about the dataset.

        Process:
        1. Retrieve relevant annotation snippets via semantic search.
        2. Build a system + user prompt with retrieved context.
        3. Call the LLM with registered tools.
        4. If the LLM requests a tool, dispatch it and continue the loop.
        5. Return the final text response.

        Args:
            user_query: Natural language question.
            model: LLM model name (provider-specific).

        Returns:
            LLM response text with tool-augmented insights.
        """
        # RAG: retrieve relevant context
        q_emb = self._embedder.encode([user_query])
        retrieved = self._vector_db.search(np.array(q_emb, dtype=np.float32), k=5)
        context = "\n".join(retrieved) if retrieved else "No annotations indexed yet."

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a dataset quality auditor for an industrial robotic arm "
                    "detection project. Use the provided tools to analyse the COCO dataset "
                    "and return actionable insights."
                ),
            },
            {
                "role": "user",
                "content": f"Dataset context (retrieved annotations):\n{context}\n\nQuery: {user_query}",
            },
        ]

        # Agentic tool-call loop (max 5 iterations)
        for _ in range(5):
            if self._llm_provider in ("openai", "ollama"):
                response = self._llm.chat.completions.create(
                    model=model,
                    messages=messages,
                    tools=self._tools,
                    tool_choice="auto",
                )
                choice = response.choices[0]

                # No tool call -> return text
                if choice.finish_reason == "stop":
                    return choice.message.content or ""

                # Tool call requested
                if choice.finish_reason == "tool_calls":
                    tool_calls = choice.message.tool_calls
                    messages.append(choice.message)  # append assistant message
                    for tc in tool_calls:
                        args = json.loads(tc.function.arguments or "{}")
                        result_str = self._dispatch_tool(tc.function.name, args)
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result_str,
                        })
                    continue

                # Other finish reason
                return choice.message.content or ""

            elif self._llm_provider == "anthropic":
                # Anthropic uses a different API shape
                response = self._llm.messages.create(
                    model=model,
                    max_tokens=1024,
                    system=messages[0]["content"],
                    messages=messages[1:],
                )
                return response.content[0].text

        return "Max tool-call iterations reached without a final response."


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="LLM Dataset Auditor")
    p.add_argument("--coco_json", type=str, default="data/annotations/instances.json")
    p.add_argument(
        "--provider",
        type=str,
        default="openai",
        choices=["openai", "anthropic", "ollama"],
    )
    p.add_argument(
        "--query",
        type=str,
        default="Summarise the dataset quality and suggest improvements.",
    )
    p.add_argument("--model", type=str, default="gpt-4o-mini")
    args = p.parse_args()

    auditor = DatasetAuditor(
        coco_json_path=args.coco_json,
        llm_provider=args.provider,
    )
    response = auditor.query(args.query, model=args.model)
    print("\n=== Auditor Response ===")
    print(response)


if __name__ == "__main__":
    main()
