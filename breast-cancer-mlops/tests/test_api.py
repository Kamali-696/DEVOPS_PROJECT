"""
Tests for the FastAPI prediction service.
"""

from fastapi.testclient import TestClient
import pytest
from unittest.mock import patch, MagicMock

from src.app import app
from src.schemas import PredictionRequest


# Use the TestClient for API tests
client = TestClient(app)

# Example valid payload
VALID_PAYLOAD = {
    "mean_radius": 17.99,
    "mean_texture": 10.38,
    "mean_perimeter": 122.8,
    "mean_area": 1001.0,
    "mean_smoothness": 0.1184,
    "mean_compactness": 0.2776,
    "mean_concavity": 0.3001,
    "mean_concave_points": 0.1471,
    "mean_symmetry": 0.2419,
    "mean_fractal_dimension": 0.07871,
    "radius_error": 1.095,
    "texture_error": 0.9053,
    "perimeter_error": 8.589,
    "area_error": 153.4,
    "smoothness_error": 0.006399,
    "compactness_error": 0.04904,
    "concavity_error": 0.05373,
    "concave_points_error": 0.01587,
    "symmetry_error": 0.03003,
    "fractal_dimension_error": 0.006193,
    "worst_radius": 25.38,
    "worst_texture": 17.33,
    "worst_perimeter": 184.6,
    "worst_area": 2019.0,
    "worst_smoothness": 0.1622,
    "worst_compactness": 0.6656,
    "worst_concavity": 0.7119,
    "worst_concave_points": 0.2654,
    "worst_symmetry": 0.4601,
    "worst_fractal_dimension": 0.1189
}

def test_home_endpoint():
    """Test the root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    assert "Breast Cancer Prediction API" in response.json()["message"]


@patch("src.app.prediction_service")
def test_health_endpoint_ready(mock_prediction_service):
    """Test the health endpoint when the service is ready."""
    # Ensure prediction_service is not None for this test
    mock_prediction_service.return_value = MagicMock()
    
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_predict_validation_error():
    """Test prediction endpoint with invalid payload (missing features)."""
    # Missing 29 features
    invalid_payload = {"mean_radius": 17.99}
    
    # We bypass lifespan for testing by not using 'with TestClient(app) as client', 
    # but the predict endpoint still does validation first
    response = client.post("/predict", json=invalid_payload)
    assert response.status_code == 422  # Unprocessable Entity (validation error)


@patch("src.app.prediction_service")
def test_predict_success(mock_prediction_service):
    """Test successful prediction with mock service."""
    # Setup mock response
    mock_result = {
        "prediction": "Malignant",
        "prediction_id": 0,
        "probabilities": {"Malignant": 0.95, "Benign": 0.05},
        "confidence": 95.0
    }
    mock_prediction_service.predict.return_value = mock_result
    
    # Call endpoint
    response = client.post("/predict", json=VALID_PAYLOAD)
    
    # Verify response
    assert response.status_code == 200
    
    data = response.json()
    assert data["prediction"] == "Malignant"
    assert data["prediction_id"] == 0
    assert data["confidence"] == 95.0
    assert "probabilities" in data
