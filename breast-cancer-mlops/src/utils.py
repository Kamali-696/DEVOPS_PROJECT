"""
Utility functions for the Breast Cancer MLOps pipeline.

Provides reusable helper functions for:
- DataFrame I/O (CSV read/write with logging)
- Model serialization (joblib save/load)
- Directory management
- Parameter loading

Usage:
    from src.utils import save_dataframe, load_dataframe, save_model, load_model

    save_dataframe(df, path)
    df = load_dataframe(path)
    save_model(model, path)
    model = load_model(path)
"""

from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd

from src.logger import get_logger

logger = get_logger(__name__)


def ensure_directory(path: Path) -> Path:
    """
    Create a directory (and parents) if it does not exist.

    Args:
        path: Directory path to create.

    Returns:
        The created/existing directory path.

    Raises:
        OSError: If directory creation fails due to permissions.
    """
    try:
        path.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Directory ensured: {path}")
        return path
    except OSError as e:
        logger.error(f"Failed to create directory {path}: {e}")
        raise


def save_dataframe(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    """
    Save a DataFrame to CSV with logging.

    Args:
        df: DataFrame to save.
        path: File path for the CSV output.
        index: Whether to write row indices. Defaults to False.

    Raises:
        OSError: If the file cannot be written.
    """
    try:
        ensure_directory(path.parent)
        df.to_csv(path, index=index)
        logger.info(f"DataFrame saved: {path} (shape: {df.shape})")
    except Exception as e:
        logger.error(f"Failed to save DataFrame to {path}: {e}")
        raise


def load_dataframe(path: Path) -> pd.DataFrame:
    """
    Load a DataFrame from CSV with logging.

    Args:
        path: Path to the CSV file.

    Returns:
        Loaded DataFrame.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path)
    logger.info(f"DataFrame loaded: {path} (shape: {df.shape})")
    return df


def save_model(model: Any, path: Path) -> None:
    """
    Serialize a model to disk using joblib.

    Args:
        model: Trained model or transformer (e.g., scaler, classifier).
        path: File path for the serialized model.

    Raises:
        OSError: If the file cannot be written.
    """
    try:
        ensure_directory(path.parent)
        joblib.dump(model, path)
        logger.info(f"Model saved: {path}")
    except Exception as e:
        logger.error(f"Failed to save model to {path}: {e}")
        raise


def load_model(path: Path) -> Any:
    """
    Load a serialized model from disk using joblib.

    Args:
        path: Path to the serialized model file.

    Returns:
        Deserialized model object.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    model = joblib.load(path)
    logger.info(f"Model loaded: {path}")
    return model


def display_dataframe_info(df: pd.DataFrame, name: str = "DataFrame") -> None:
    """
    Display summary information about a DataFrame.

    Logs the shape, column types, missing values, and basic statistics.

    Args:
        df: DataFrame to inspect.
        name: Display name for logging context.
    """
    logger.info(f"\n{'='*60}")
    logger.info(f"  {name} Summary")
    logger.info(f"{'='*60}")
    logger.info(f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    logger.info(f"  Columns: {list(df.columns)}")

    missing = df.isnull().sum()
    total_missing = missing.sum()
    if total_missing > 0:
        logger.warning(f"  Missing values found: {total_missing}")
        for col in missing[missing > 0].index:
            logger.warning(f"    - {col}: {missing[col]} missing")
    else:
        logger.info(f"  Missing values: None ✓")

    logger.info(f"  Data types:\n{df.dtypes.value_counts().to_string()}")
    logger.info(f"{'='*60}\n")


def display_target_distribution(
    df: pd.DataFrame,
    target_col: str = "target",
    label_map: Optional[Dict[int, str]] = None,
) -> None:
    """
    Display the distribution of the target variable.

    Args:
        df: DataFrame containing the target column.
        target_col: Name of the target column.
        label_map: Optional mapping from numeric labels to string names.
    """
    if target_col not in df.columns:
        logger.warning(f"Target column '{target_col}' not found in DataFrame.")
        return

    distribution = df[target_col].value_counts()

    logger.info(f"\n{'='*40}")
    logger.info(f"  Target Distribution: '{target_col}'")
    logger.info(f"{'='*40}")

    for value, count in distribution.items():
        label = label_map.get(value, str(value)) if label_map else str(value)
        pct = count / len(df) * 100
        logger.info(f"  {label} ({value}): {count} samples ({pct:.1f}%)")

    logger.info(f"{'='*40}\n")
