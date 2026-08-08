"""
Data Preprocessing module for the Breast Cancer MLOps pipeline.

Implements a reusable preprocessing pipeline that:
- Loads raw data from CSV
- Splits into train/test sets
- Applies StandardScaler (fit on train only to prevent data leakage)
- Saves processed datasets and the fitted scaler

The module also provides a `preprocess_input()` function for inference,
which loads the saved scaler and transforms new feature vectors.

Usage:
    # As a pipeline stage:
    python -m src.preprocessing

    # For inference (reuse in predict.py):
    from src.preprocessing import preprocess_input
    scaled_features = preprocess_input(raw_features)
"""

import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import Config, PATHS
from src.logger import get_logger
from src.utils import (
    load_dataframe,
    save_dataframe,
    save_model,
    load_model,
    ensure_directory,
)

logger = get_logger(__name__)


def load_raw_data(path: Path = PATHS.raw_dataset) -> pd.DataFrame:
    """
    Load the raw breast cancer dataset from CSV.

    Args:
        path: Path to the raw CSV file.

    Returns:
        Raw DataFrame with features and target column.

    Raises:
        FileNotFoundError: If the raw CSV does not exist.
            Run data_ingestion first: python -m src.data_ingestion
    """
    logger.info(f"Loading raw data from: {path}")

    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. "
            f"Run data ingestion first: python -m src.data_ingestion"
        )

    return load_dataframe(path)


def split_features_target(
    df: pd.DataFrame, target_col: str = "target"
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separate features and target from the DataFrame.

    Args:
        df: Full DataFrame with features and target.
        target_col: Name of the target column.

    Returns:
        Tuple of (features_df, target_series).

    Raises:
        KeyError: If target column is not in the DataFrame.
    """
    if target_col not in df.columns:
        raise KeyError(
            f"Target column '{target_col}' not found. "
            f"Available columns: {list(df.columns)}"
        )

    X = df.drop(columns=[target_col])
    y = df[target_col]

    logger.info(f"Features shape: {X.shape}, Target shape: {y.shape}")
    return X, y


def perform_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into training and testing sets.

    Uses stratified splitting to maintain class distribution
    in both train and test sets.

    Args:
        X: Feature DataFrame.
        y: Target Series.
        test_size: Fraction of data for testing (0.0 to 1.0).
        random_state: Seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,  # Preserve class distribution
    )

    logger.info(f"Train/Test split completed (test_size={test_size}):")
    logger.info(f"  X_train: {X_train.shape}  |  y_train: {y_train.shape}")
    logger.info(f"  X_test:  {X_test.shape}  |  y_test:  {y_test.shape}")

    # Log class distribution in both sets
    train_dist = y_train.value_counts(normalize=True)
    test_dist = y_test.value_counts(normalize=True)
    logger.info(f"  Train class distribution: { {k: f'{v:.1%}' for k, v in train_dist.items()} }")
    logger.info(f"  Test class distribution:  { {k: f'{v:.1%}' for k, v in test_dist.items()} }")

    return X_train, X_test, y_train, y_test


def fit_scaler(
    X_train: pd.DataFrame, scaler_path: Path = PATHS.scaler
) -> StandardScaler:
    """
    Fit a StandardScaler on the training data and save it.

    The scaler is fit ONLY on training data to prevent data leakage.
    It is saved to disk for reuse during inference.

    Args:
        X_train: Training feature DataFrame.
        scaler_path: Path to save the fitted scaler.

    Returns:
        Fitted StandardScaler instance.
    """
    logger.info("Fitting StandardScaler on training data...")

    scaler = StandardScaler()
    scaler.fit(X_train)

    # Save the fitted scaler for inference
    save_model(scaler, scaler_path)
    logger.info(f"Scaler fitted and saved to: {scaler_path}")

    return scaler


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    scaler: StandardScaler,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Transform features using a fitted StandardScaler.

    Preserves column names and index for traceability.

    Args:
        X_train: Training features (unscaled).
        X_test: Testing features (unscaled).
        scaler: Fitted StandardScaler instance.

    Returns:
        Tuple of (X_train_scaled, X_test_scaled) as DataFrames.
    """
    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )

    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )

    logger.info("Feature scaling completed.")
    logger.info(f"  Train — mean: {X_train_scaled.mean().mean():.6f}, "
                f"std: {X_train_scaled.std().mean():.6f}")
    logger.info(f"  Test  — mean: {X_test_scaled.mean().mean():.6f}, "
                f"std: {X_test_scaled.std().mean():.6f}")

    return X_train_scaled, X_test_scaled


def save_processed_data(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: Path = PATHS.processed_data_dir,
) -> None:
    """
    Save all processed datasets to CSV files.

    Args:
        X_train: Scaled training features.
        X_test: Scaled testing features.
        y_train: Training labels.
        y_test: Testing labels.
        output_dir: Directory to save processed files.
    """
    ensure_directory(output_dir)

    save_dataframe(X_train, output_dir / "X_train.csv")
    save_dataframe(X_test, output_dir / "X_test.csv")
    save_dataframe(y_train.to_frame(), output_dir / "y_train.csv")
    save_dataframe(y_test.to_frame(), output_dir / "y_test.csv")

    logger.info(f"All processed datasets saved to: {output_dir}")


def run_preprocessing() -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Execute the full preprocessing pipeline.

    Steps:
        1. Load raw data
        2. Split features and target
        3. Train/test split (stratified)
        4. Fit StandardScaler on train set
        5. Scale train and test features
        6. Save all processed data

    Returns:
        Tuple of (X_train_scaled, X_test_scaled, y_train, y_test).
    """
    logger.info("=" * 60)
    logger.info("  PHASE 4: DATA PREPROCESSING")
    logger.info("=" * 60)

    # Load configuration
    config = Config()

    # Step 1: Load raw data
    df = load_raw_data()

    # Step 2: Split features and target
    X, y = split_features_target(df, target_col=config.target_column)

    # Step 3: Train/test split
    X_train, X_test, y_train, y_test = perform_train_test_split(
        X, y,
        test_size=config.test_size,
        random_state=config.random_state,
    )

    # Step 4: Fit scaler on training data only
    scaler = fit_scaler(X_train)

    # Step 5: Scale features
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test, scaler)

    # Step 6: Save processed data
    save_processed_data(X_train_scaled, X_test_scaled, y_train, y_test)

    return X_train_scaled, X_test_scaled, y_train, y_test


# ==========================================
# Reusable function for inference
# ==========================================

def preprocess_input(
    features: np.ndarray,
    scaler_path: Path = PATHS.scaler,
) -> np.ndarray:
    """
    Preprocess raw feature values for model inference.

    Loads the saved StandardScaler and transforms the input features.
    This function is designed to be called from the prediction API.

    Args:
        features: Raw feature array of shape (1, 30) or (n, 30).
        scaler_path: Path to the saved fitted scaler.

    Returns:
        Scaled feature array with the same shape.

    Raises:
        FileNotFoundError: If the saved scaler is not found.
        ValueError: If feature dimensions don't match.

    Example:
        >>> import numpy as np
        >>> raw = np.array([[17.99, 10.38, 122.8, ...]])  # 30 features
        >>> scaled = preprocess_input(raw)
    """
    # Load the fitted scaler
    scaler = load_model(scaler_path)

    # Ensure input is 2D
    if features.ndim == 1:
        features = features.reshape(1, -1)

    # Validate feature count
    expected_features = scaler.n_features_in_
    if features.shape[1] != expected_features:
        raise ValueError(
            f"Expected {expected_features} features, "
            f"got {features.shape[1]}."
        )

    # Transform using the saved scaler
    scaled_features = scaler.transform(features)
    logger.debug(f"Input preprocessed: shape={scaled_features.shape}")

    return scaled_features


def main() -> None:
    """Entry point for the preprocessing pipeline."""
    logger.info("Starting preprocessing pipeline...")

    try:
        X_train, X_test, y_train, y_test = run_preprocessing()

        logger.info("\n" + "=" * 60)
        logger.info("  PREPROCESSING COMPLETED SUCCESSFULLY ✓")
        logger.info("=" * 60)
        logger.info(f"  Train set: {X_train.shape[0]} samples")
        logger.info(f"  Test set:  {X_test.shape[0]} samples")
        logger.info(f"  Features:  {X_train.shape[1]} (scaled)")
        logger.info(f"  Scaler:    {PATHS.scaler}")
        logger.info(f"  Output:    {PATHS.processed_data_dir}")
        logger.info("=" * 60)

    except Exception as e:
        logger.error(f"Preprocessing failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
