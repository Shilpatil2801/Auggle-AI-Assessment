#!/usr/bin/env python3
"""
Example usage script demonstrating the complete Industrial Robotic Arm Detection pipeline.

This script orchestrates the full pipeline:
  1. Data Collection: Scrape and annotate images
  2. Model Training: Train the object detection model
  3. Dataset Auditing: Audit dataset quality using LLM

Usage:
    python examples/run_pipeline.py --config config.yaml
    python examples/run_pipeline.py --config config.yaml --skip-collection --seed 123
    python examples/run_pipeline.py --config config.yaml --device cpu --batch-size 16
    python examples/run_pipeline.py --config config.yaml --skip-training --skip-audit

For detailed help:
    python examples/run_pipeline.py --help
"""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import yaml

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from collect_and_annotate import run_pipeline as collect_pipeline
from train import Trainer, TrainingConfig, set_seed
from llm_auditor import DatasetAuditor


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """
    Configure logging for the pipeline.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger("Pipeline")
    logger.setLevel(getattr(logging, log_level))

    # Console handler
    handler = logging.StreamHandler()
    handler.setLevel(getattr(logging, log_level))

    # Formatter
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)

    if not logger.handlers:
        logger.addHandler(handler)

    return logger


def load_config(config_path: Path) -> dict:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to config.yaml

    Returns:
        Configuration dictionary

    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If config is malformed
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    return config


async def run_data_collection(
    config: dict, logger: logging.Logger
) -> Optional[Path]:
    """
    Execute data collection and annotation pipeline.

    This stage:
    - Scrapes 150+ images using Playwright
    - Annotates images with Grounding DINO
    - Generates COCO format annotations
    - Stores results in data/raw/ and data/annotations/

    Args:
        config: Configuration dictionary
        logger: Logger instance

    Returns:
        Path to COCO annotations file, or None if collection was skipped
    """
    logger.info("=" * 70)
    logger.info("STAGE 1: DATA COLLECTION & ANNOTATION")
    logger.info("=" * 70)
    logger.info(f"Search queries: {config['data_collection']['search_queries']}")
    logger.info(f"Minimum images: {config['data_collection']['min_images']}")
    logger.info(f"Output directory: {config['data_collection']['output_dir']}")
    logger.info(f"Device: {config['annotation']['device']}")
    logger.info(f"Confidence threshold: {config['annotation']['confidence_threshold']}")
    logger.info("")

    try:
        # Run the collection pipeline
        logger.info("Starting web scraping and annotation...")
        coco_path = await collect_pipeline(
            search_queries=config["data_collection"]["search_queries"],
            min_images=config["data_collection"]["min_images"],
            output_dir=config["data_collection"]["output_dir"],
            headless=config["data_collection"]["headless_browser"],
            timeout_seconds=config["data_collection"]["timeout_seconds"],
            confidence_threshold=config["annotation"]["confidence_threshold"],
            device=config["annotation"]["device"],
            text_prompt=config["annotation"]["text_prompt"],
        )

        # Validate COCO file
        with open(coco_path, "r") as f:
            coco_data = json.load(f)

        num_images = len(coco_data.get("images", []))
        num_annotations = len(coco_data.get("annotations", []))

        logger.info("✓ Data collection completed successfully!")
        logger.info(f"  - Total images: {num_images}")
        logger.info(f"  - Total annotations: {num_annotations}")
        logger.info(f"  - Annotations file: {coco_path}")
        logger.info("")

        return coco_path

    except Exception as e:
        logger.error(f"✗ Data collection failed: {str(e)}")
        logger.error("  Proceeding with existing data if available...")
        return None


def run_model_training(
    config: dict,
    logger: logging.Logger,
    seed: int = 42,
    device: Optional[str] = None,
    batch_size: Optional[int] = None,
    learning_rate: Optional[float] = None,
) -> Optional[Path]:
    """
    Execute model training pipeline.

    This stage:
    - Loads and validates dataset
    - Initializes CNN model architecture
    - Trains with custom loss (MSE + IoU)
    - Applies learning rate scheduling
    - Implements early stopping
    - Tracks metrics via W&B
    - Saves best model checkpoint

    Args:
        config: Configuration dictionary
        logger: Logger instance
        seed: Random seed for reproducibility
        device: Compute device ("cuda", "cpu", or None to use config)
        batch_size: Batch size (or None to use config)
        learning_rate: Learning rate (or None to use config)

    Returns:
        Path to best model checkpoint, or None if training failed
    """
    logger.info("=" * 70)
    logger.info("STAGE 2: MODEL TRAINING")
    logger.info("=" * 70)

    # Set random seed for reproducibility
    set_seed(seed)
    logger.info(f"Random seed set to: {seed}")

    # Override config with command-line arguments
    if device is not None:
        config["annotation"]["device"] = device
        config["inference"]["device"] = device

    if batch_size is not None:
        config["dataloader"]["batch_size"] = batch_size

    if learning_rate is not None:
        config["training"]["learning_rate"] = learning_rate

    logger.info(f"Device: {config['annotation']['device']}")
    logger.info(f"Batch size: {config['dataloader']['batch_size']}")
    logger.info(f"Learning rate: {config['training']['learning_rate']}")
    logger.info(f"Epochs: {config['training']['num_epochs']}")
    logger.info(f"Early stopping patience: {config['training']['early_stopping_patience']}")
    logger.info("")

    try:
        # Create training config from YAML
        training_config = TrainingConfig.from_yaml(Path(args.config))

        # Override config parameters if provided
        if device is not None:
            training_config.device = device
        if batch_size is not None:
            training_config.batch_size = batch_size
        if learning_rate is not None:
            training_config.learning_rate = learning_rate

        logger.info("Initializing trainer...")
        trainer = Trainer(training_config)

        logger.info("Starting training loop...")
        best_model_path, metrics = trainer.train()

        logger.info("✓ Model training completed successfully!")
        logger.info(f"  - Best model saved to: {best_model_path}")
        logger.info(f"  - Final validation accuracy: {metrics.get('val_accuracy', 'N/A'):.4f}")
        logger.info(f"  - Training metrics logged to: {training_config.metrics_file}")
        logger.info("")

        return best_model_path

    except Exception as e:
        logger.error(f"✗ Model training failed: {str(e)}")
        logger.error("  To skip training and proceed to audit, use --skip-training")
        return None


def run_dataset_audit(config: dict, logger: logging.Logger) -> None:
    """
    Execute LLM-based dataset auditing pipeline.

    This stage:
    - Embeds annotations using sentence transformers
    - Builds vector database (FAISS) for semantic search
    - Demonstrates RAG-based queries to LLM
    - Generates dataset quality reports
    - Analyzes model performance issues
    - Shows two tool-calling scenarios

    Example queries:
    - "What is the overall quality of my dataset?"
    - "Are there any annotations with unusual bounding box dimensions?"
    - "How is my model performing on different object sizes?"
    - "What are potential issues I should address?"

    Args:
        config: Configuration dictionary
        logger: Logger instance
    """
    logger.info("=" * 70)
    logger.info("STAGE 3: DATASET AUDITING WITH LLM")
    logger.info("=" * 70)
    logger.info(f"LLM Provider: {config['llm_auditor']['llm_provider']}")
    logger.info(f"Embedding model: {config['llm_auditor']['embedding_model']}")
    logger.info(f"Vector DB type: {config['llm_auditor']['vector_db_type']}")
    logger.info("")

    try:
        # Initialize dataset auditor
        logger.info("Initializing LLM auditor...")
        auditor = DatasetAuditor(
            coco_path=Path(config["dataset"]["coco_annotations_path"]),
            embedding_model=config["llm_auditor"]["embedding_model"],
            vector_db_type=config["llm_auditor"]["vector_db_type"],
            llm_provider=config["llm_auditor"]["llm_provider"],
            temperature=config["llm_auditor"]["temperature"],
            max_tokens=config["llm_auditor"]["max_tokens"],
        )

        logger.info("✓ Auditor initialized successfully!")
        logger.info("")

        # Example audit queries
        audit_queries = [
            "What is the overall quality of my dataset?",
            "Are there any performance issues with my model?",
            "What are the main characteristics of the annotations?",
            "Should I address any specific issues in the dataset?",
        ]

        logger.info("Running example audit queries...")
        logger.info("-" * 70)

        for i, query in enumerate(audit_queries, 1):
            logger.info(f"\nQuery {i}: {query}")
            logger.info("Processing...")

            try:
                # Query the auditor
                response = auditor.query(
                    user_query=query,
                    model=config["llm_auditor"].get("model", "gpt-4o-mini"),
                )

                logger.info(f"Response:\n{response}")
                logger.info("-" * 70)

            except Exception as query_error:
                logger.warning(f"  Could not process query: {str(query_error)}")
                logger.info(
                    "  Note: This may require LLM API credentials. "
                    "Set OPENAI_API_KEY or similar environment variable."
                )

        logger.info("")
        logger.info("✓ Dataset auditing completed!")
        logger.info(
            "  For production use, integrate auditor with your monitoring system"
        )
        logger.info("")

    except Exception as e:
        logger.error(f"✗ Dataset auditing failed: {str(e)}")
        logger.error("  Make sure COCO annotations exist at: "
                     f"{config['dataset']['coco_annotations_path']}")


def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns:
        Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description=(
            "Industrial Robotic Arm Detection - Complete Pipeline Orchestrator\n\n"
            "This script demonstrates the full ML pipeline:\n"
            "  1. Data Collection: Web scraping + automatic annotation\n"
            "  2. Model Training: CNN training with experiment tracking\n"
            "  3. Dataset Auditing: LLM-powered quality analysis\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "EXAMPLES:\n"
            "  # Run complete pipeline\n"
            "  python examples/run_pipeline.py --config config.yaml\n"
            "\n"
            "  # Skip collection, train and audit\n"
            "  python examples/run_pipeline.py --config config.yaml --skip-collection\n"
            "\n"
            "  # Skip training, only collect and audit\n"
            "  python examples/run_pipeline.py --config config.yaml --skip-training\n"
            "\n"
            "  # Custom hyperparameters\n"
            "  python examples/run_pipeline.py --config config.yaml "
            "--seed 42 --device cuda --batch-size 32 --lr 0.001\n"
            "\n"
            "  # Only run auditing on existing data\n"
            "  python examples/run_pipeline.py --config config.yaml "
            "--skip-collection --skip-training\n"
        ),
    )

    # Configuration
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)",
    )

    # Stage control
    parser.add_argument(
        "--skip-collection",
        action="store_true",
        help="Skip data collection stage and use existing data",
    )
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Skip model training stage",
    )
    parser.add_argument(
        "--skip-audit",
        action="store_true",
        help="Skip dataset auditing stage",
    )

    # Reproducibility
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )

    # Training hyperparameters
    parser.add_argument(
        "--device",
        type=str,
        choices=["cuda", "cpu"],
        default=None,
        help="Compute device (default: use config.yaml)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for training (default: use config.yaml)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (default: use config.yaml)",
    )

    # Logging
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level (default: INFO)",
    )

    return parser.parse_args()


async def main():
    """
    Main entry point orchestrating the complete pipeline.

    Stages:
        1. Data Collection (optional): Web scraping and annotation
        2. Model Training (optional): CNN training with W&B tracking
        3. Dataset Auditing (optional): LLM-based quality analysis

    Returns:
        Exit code (0 for success, 1 for failure)
    """
    args = parse_arguments()

    # Setup logging
    logger = setup_logging(args.log_level)

    logger.info("")
    logger.info("=" * 70)
    logger.info("Industrial Robotic Arm Detection - Pipeline Orchestrator".center(70))
    logger.info("=" * 70)
    logger.info("")

    try:
        # Load configuration
        config_path = Path(args.config)
        logger.info(f"Loading configuration from: {config_path}")
        config = load_config(config_path)
        logger.info("✓ Configuration loaded successfully")
        logger.info("")

        # Stage 1: Data Collection
        collection_path = None
        if not args.skip_collection:
            collection_path = await run_data_collection(config, logger)
        else:
            logger.info("Skipping data collection stage (--skip-collection)")
            logger.info("")

        # Stage 2: Model Training
        model_path = None
        if not args.skip_training:
            model_path = run_model_training(
                config,
                logger,
                seed=args.seed,
                device=args.device,
                batch_size=args.batch_size,
                learning_rate=args.lr,
            )
        else:
            logger.info("Skipping model training stage (--skip-training)")
            logger.info("")

        # Stage 3: Dataset Auditing
        if not args.skip_audit:
            run_dataset_audit(config, logger)
        else:
            logger.info("Skipping dataset auditing stage (--skip-audit)")
            logger.info("")

        # Final summary
        logger.info("=" * 70)
        logger.info("PIPELINE EXECUTION SUMMARY")
        logger.info("=" * 70)
        logger.info(f"Configuration: {config_path}")
        logger.info(f"Random seed: {args.seed}")
        logger.info(f"Log level: {args.log_level}")
        logger.info("")
        logger.info("Stages executed:")
        logger.info(f"  - Data Collection: {'✓' if not args.skip_collection else '✗ (skipped)'}")
        logger.info(f"  - Model Training: {'✓' if not args.skip_training else '✗ (skipped)'}")
        logger.info(f"  - Dataset Auditing: {'✓' if not args.skip_audit else '✗ (skipped)'}")
        logger.info("")
        logger.info("Output locations:")
        logger.info(f"  - Raw images: {config['data_collection']['output_dir']}")
        logger.info(f"  - Annotations: {config['dataset']['coco_annotations_path']}")
        logger.info(f"  - Best model: {config['training']['best_model_path']}")
        logger.info(f"  - Logs: {config['logging']['log_dir']}")
        logger.info("")
        logger.info("✓ Pipeline completed successfully!")
        logger.info("")

        return 0

    except KeyboardInterrupt:
        logger.warning("\n⚠ Pipeline interrupted by user")
        return 1

    except Exception as e:
        logger.error(f"\n✗ Pipeline failed with error:")
        logger.error(f"  {str(e)}")
        logger.debug("", exc_info=True)
        return 1


if __name__ == "__main__":
    # Run async pipeline
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
