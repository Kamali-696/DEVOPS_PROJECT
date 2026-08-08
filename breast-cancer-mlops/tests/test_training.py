"""
Tests for the model training module.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.train import (
    build_models,
    train_single_model,
)
from src.evaluate import evaluate_model
from src.config import Config


@pytest.fixture
def mock_config():
    """Create a mock Config with minimal hyperparameters."""
    config = Config()
    config.models = {
        "logistic_regression": {
            "C": 1.0,
            "max_iter": 100,
            "solver": "lbfgs"
        },
        "decision_tree": {
            "max_depth": 2,
            "min_samples_split": 2,
            "min_samples_leaf": 1
        },
        "random_forest": {
            "n_estimators": 10,
            "max_depth": 2,
            "min_samples_split": 2,
            "min_samples_leaf": 1
        },
        "svm": {
            "C": 1.0,
            "kernel": "rbf",
            "probability": True
        },
        "gradient_boosting": {
            "n_estimators": 10,
            "learning_rate": 0.1,
            "max_depth": 2,
            "min_samples_split": 2
        }
    }
    return config


@pytest.fixture
def dummy_data():
    """Create a small dummy classification dataset."""
    np.random.seed(42)
    # 100 samples, 5 features for speed
    X_train = np.random.rand(80, 5)
    y_train = np.random.randint(0, 2, size=80)
    
    X_test = np.random.rand(20, 5)
    y_test = np.random.randint(0, 2, size=20)
    
    return X_train, X_test, y_train, y_test


def test_build_models(mock_config):
    """Test that all 5 models are instantiated correctly."""
    models = build_models(mock_config)
    
    assert len(models) == 5
    assert "Logistic Regression" in models
    assert isinstance(models["Logistic Regression"], LogisticRegression)


def test_train_single_model(dummy_data, mock_config):
    """Test training a single model."""
    X_train, X_test, y_train, y_test = dummy_data
    
    models = build_models(mock_config)
    model = models["Logistic Regression"]
    
    trained_model, train_time = train_single_model(
        model, "Logistic Regression", X_train, y_train
    )
    
    # Ensure model has classes_ attribute (meaning it was fitted)
    assert hasattr(trained_model, "classes_")
    assert train_time >= 0


def test_evaluate_model(dummy_data, mock_config):
    """Test model evaluation metrics."""
    X_train, X_test, y_train, y_test = dummy_data
    
    models = build_models(mock_config)
    model = models["Logistic Regression"]
    model.fit(X_train, y_train)
    
    metrics = evaluate_model(model, X_test, y_test, "TestModel")
    
    assert "accuracy" in metrics
    assert "roc_auc" in metrics
    assert "confusion_matrix" in metrics
    
    # Metric bounds
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0
