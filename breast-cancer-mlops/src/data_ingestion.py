"""
Data Ingestion module for the Breast Cancer MLOps pipeline.

Loads the Breast Cancer Wisconsin Diagnostic Dataset from sklearn,
converts it to a pandas DataFrame, and saves it to disk as CSV.

The dataset contains 569 samples with 30 numeric features computed
from digitized images of fine needle aspirates (FNA) of breast masses.
Each sample is classified as Malignant (0) or Benign (1).

Usage:
    python -m src.data_ingestion
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer

from src.config import Config, PATHS
from src.logger import get_logger
from src.utils import save_dataframe, display_dataframe_info, display_target_distribution

logger = get_logger(__name__)

# Label mapping for human-readable target names
TARGET_LABELS = {0: "Malignant", 1: "Benign"}


def ingest_data(output_path: Path = PATHS.raw_dataset) -> pd.DataFrame:
    """
    Load the Breast Cancer dataset from sklearn and save it as CSV.

    Steps:
        1. Load dataset from sklearn.datasets.load_breast_cancer()
        2. Convert features and target into a single DataFrame
        3. Save to data/raw/breast_cancer.csv

    Args:
        output_path: File path to save the raw CSV dataset.

    Returns:
        DataFrame containing all features and the target column.

    Raises:
        Exception: If data loading or saving fails.
    """
    logger.info("=" * 60)
    logger.info("  PHASE 2: DATA INGESTION")
    logger.info("=" * 60)

    # ------------------------------------------
    # Step 1: Load the dataset from sklearn
    # ------------------------------------------
    logger.info("Loading Breast Cancer Wisconsin Diagnostic Dataset...")

    try:
        data = load_breast_cancer()
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        raise

    logger.info("Dataset loaded successfully from sklearn.datasets.")

    # ------------------------------------------
    # Step 2: Convert to DataFrame
    # ------------------------------------------
    logger.info("Converting to pandas DataFrame...")

    # Create feature DataFrame with proper column names
    df = pd.DataFrame(data.data, columns=data.feature_names)

    # Add target column
    df["target"] = data.target

    logger.info(f"DataFrame created with shape: {df.shape}")

    # ------------------------------------------
    # Step 3: Display dataset information
    # ------------------------------------------
    _display_dataset_details(df, data)

    # ------------------------------------------
    # Step 4: Save to CSV
    # ------------------------------------------
    logger.info(f"Saving raw dataset to: {output_path}")
    save_dataframe(df, output_path)
    logger.info(f"Raw dataset saved successfully! ✓")

    return df


def _display_dataset_details(df: pd.DataFrame, data: object) -> None:
    """
    Display comprehensive dataset information.

    Args:
        df: The breast cancer DataFrame.
        data: The sklearn Bunch object with metadata.
    """
    # Dataset shape
    logger.info(f"\n{'='*60}")
    logger.info(f"  DATASET DETAILS")
    logger.info(f"{'='*60}")
    logger.info(f"  Shape: {df.shape[0]} samples × {df.shape[1]} columns")
    logger.info(f"  Features: {df.shape[1] - 1}")
    logger.info(f"  Target classes: {list(data.target_names)}")

    # Feature names (grouped by category)
    logger.info(f"\n  Feature Names ({len(data.feature_names)} features):")
    logger.info(f"  {'-'*50}")

    # Features are grouped in sets of 10: mean, SE, worst
    feature_groups = {
        "Mean features (1-10)": data.feature_names[:10],
        "Std Error features (11-20)": data.feature_names[10:20],
        "Worst features (21-30)": data.feature_names[20:30],
    }

    for group_name, features in feature_groups.items():
        logger.info(f"\n  {group_name}:")
        for i, feat in enumerate(features, 1):
            logger.info(f"    {i}. {feat}")

    # Target distribution
    display_target_distribution(df, target_col="target", label_map=TARGET_LABELS)

    # Missing values check
    display_dataframe_info(df, name="Breast Cancer Dataset")

    # Basic statistics
    logger.info(f"\n  First 5 rows:")
    logger.info(f"\n{df.head().to_string()}")

    # Data types summary
    logger.info(f"\n  Data Types:")
    for dtype, count in df.dtypes.value_counts().items():
        logger.info(f"    {dtype}: {count} columns")


def main() -> None:
    """Entry point for data ingestion."""
    logger.info("Starting data ingestion pipeline...")

    try:
        df = ingest_data()

        logger.info("\n" + "=" * 60)
        logger.info("  DATA INGESTION COMPLETED SUCCESSFULLY ✓")
        logger.info("=" * 60)
        logger.info(f"  Output: {PATHS.raw_dataset}")
        logger.info(f"  Rows: {df.shape[0]}")
        logger.info(f"  Columns: {df.shape[1]}")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"Data ingestion failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
