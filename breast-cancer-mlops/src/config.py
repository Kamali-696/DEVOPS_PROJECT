"""
Configuration module for the Breast Cancer MLOps pipeline.

This module provides centralized configuration management by:
- Defining path constants for all project directories
- Loading parameters from params.yaml
- Providing typed access to configuration values

Usage:
    from src.config import Config, PATHS

    config = Config()
    test_size = config.data["test_size"]
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, Dict

import yaml


# ==========================================
# Path Constants
# ==========================================

# Project root is the parent of the 'src' directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Directory paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"
LOGS_DIR = PROJECT_ROOT / "logs"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# File paths
PARAMS_FILE = PROJECT_ROOT / "params.yaml"
RAW_DATASET_PATH = RAW_DATA_DIR / "breast_cancer.csv"
SCALER_PATH = MODELS_DIR / "scaler.joblib"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_COMPARISON_PATH = MODELS_DIR / "model_comparison.csv"


@dataclass
class PathConfig:
    """Typed container for all project paths."""

    project_root: Path = PROJECT_ROOT
    data_dir: Path = DATA_DIR
    raw_data_dir: Path = RAW_DATA_DIR
    processed_data_dir: Path = PROCESSED_DATA_DIR
    models_dir: Path = MODELS_DIR
    mlruns_dir: Path = MLRUNS_DIR
    logs_dir: Path = LOGS_DIR
    raw_dataset: Path = RAW_DATASET_PATH
    scaler: Path = SCALER_PATH
    best_model: Path = BEST_MODEL_PATH
    model_comparison: Path = MODEL_COMPARISON_PATH


# Singleton path config
PATHS = PathConfig()


def load_params(params_path: Path = PARAMS_FILE) -> Dict[str, Any]:
    """
    Load pipeline parameters from a YAML file.

    Args:
        params_path: Path to the params.yaml file.

    Returns:
        Dictionary containing all pipeline parameters.

    Raises:
        FileNotFoundError: If params.yaml does not exist.
        yaml.YAMLError: If the YAML file is malformed.
    """
    if not params_path.exists():
        raise FileNotFoundError(
            f"Parameters file not found: {params_path}. "
            f"Ensure params.yaml exists in the project root."
        )

    with open(params_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    if params is None:
        raise ValueError(f"Parameters file is empty: {params_path}")

    return params


@dataclass
class Config:
    """
    Central configuration for the ML pipeline.

    Loads parameters from params.yaml and provides typed access
    to data, training, model, and MLflow settings.

    Attributes:
        params: Raw dictionary of all parameters.
        data: Data-related parameters (test_size, random_state, etc.).
        training: Training parameters (cv_folds, scoring, etc.).
        models: Model hyperparameters for all 5 models.
        mlflow: MLflow configuration (experiment name, registry name, etc.).
        paths: Path configuration for all project directories and files.
    """

    params: Dict[str, Any] = field(default_factory=dict)
    data: Dict[str, Any] = field(default_factory=dict)
    training: Dict[str, Any] = field(default_factory=dict)
    models: Dict[str, Any] = field(default_factory=dict)
    mlflow: Dict[str, Any] = field(default_factory=dict)
    paths: PathConfig = field(default_factory=PathConfig)

    def __post_init__(self) -> None:
        """Load parameters from params.yaml after initialization."""
        try:
            self.params = load_params()
            self.data = self.params.get("data", {})
            self.training = self.params.get("training", {})
            self.models = self.params.get("models", {})
            self.mlflow = self.params.get("mlflow", {})
        except FileNotFoundError:
            # Allow Config to initialize with defaults if params.yaml
            # is not available (e.g., during testing)
            pass

    @property
    def test_size(self) -> float:
        """Get train/test split ratio."""
        return self.data.get("test_size", 0.2)

    @property
    def random_state(self) -> int:
        """Get random state for reproducibility."""
        return self.data.get("random_state", 42)

    @property
    def target_column(self) -> str:
        """Get target column name."""
        return self.data.get("target_column", "target")

    @property
    def experiment_name(self) -> str:
        """Get MLflow experiment name."""
        return self.mlflow.get("experiment_name", "BreastCancerClassification")

    @property
    def model_registry_name(self) -> str:
        """Get MLflow model registry name."""
        return self.mlflow.get("model_registry_name", "BreastCancerClassifier")
