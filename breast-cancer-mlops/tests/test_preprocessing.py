"""
Tests for the preprocessing module.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    load_raw_data,
    split_features_target,
    perform_train_test_split,
    fit_scaler,
    scale_features,
    preprocess_input,
)
from src.config import Config


@pytest.fixture
def sample_raw_data():
    """Create a small dummy dataset for testing."""
    np.random.seed(42)
    # 50 samples, 30 features
    features = pd.DataFrame(
        np.random.rand(50, 30),
        columns=[f"feature_{i}" for i in range(30)]
    )
    # Add target column (0 or 1)
    features["target"] = np.random.randint(0, 2, size=50)
    return features


def test_split_features_target(sample_raw_data):
    """Test feature and target separation."""
    X, y = split_features_target(sample_raw_data, target_col="target")
    
    assert "target" not in X.columns
    assert X.shape == (50, 30)
    assert y.name == "target"
    assert y.shape == (50,)


def test_perform_train_test_split(sample_raw_data):
    """Test stratified train/test split."""
    X = sample_raw_data.drop(columns=["target"])
    y = sample_raw_data["target"]
    
    X_train, X_test, y_train, y_test = perform_train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Check sizes (50 * 0.8 = 40 train, 10 test)
    assert len(X_train) == 40
    assert len(X_test) == 10
    assert len(y_train) == 40
    assert len(y_test) == 10
    
    # Check that it's stratified (distribution should be roughly equal)
    train_dist = y_train.value_counts(normalize=True)
    test_dist = y_test.value_counts(normalize=True)
    
    # Relaxed check for small sample size
    assert abs(train_dist.get(0, 0) - test_dist.get(0, 0)) < 0.2


def test_scaling(sample_raw_data, tmp_path):
    """Test scaler fitting and transformation."""
    X = sample_raw_data.drop(columns=["target"])
    y = sample_raw_data["target"]
    
    X_train, X_test, y_train, y_test = perform_train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    scaler_path = tmp_path / "scaler.joblib"
    
    # Fit scaler
    scaler = fit_scaler(X_train, scaler_path=scaler_path)
    
    # Check if saved
    assert scaler_path.exists()
    
    # Transform
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test, scaler)
    
    # Check mean is approx 0 and std is approx 1 for train data
    assert np.allclose(X_train_scaled.mean(), 0, atol=1e-7)
    assert np.allclose(X_train_scaled.std(ddof=0), 1, atol=1e-7)
    
    # Test inference function
    raw_sample = X_test.iloc[[0]].values
    scaled_sample = preprocess_input(raw_sample, scaler_path=scaler_path)
    
    # Compare with scale_features output
    assert np.allclose(scaled_sample, X_test_scaled.iloc[[0]].values, atol=1e-7)
