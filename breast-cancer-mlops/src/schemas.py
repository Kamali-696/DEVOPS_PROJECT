"""
Pydantic schemas for the Breast Cancer Prediction API.

Defines request and response models for the /predict endpoint.
"""

# pyrefly: ignore [missing-import]
from pydantic import BaseModel, Field
from typing import Dict, Optional


class PredictionRequest(BaseModel):
    """
    Input schema for prediction. All 30 features from the
    Breast Cancer Wisconsin Diagnostic Dataset.

    Field names use underscores to be valid Python identifiers,
    and are mapped to the sklearn feature names (with spaces)
    inside the predict function.
    """

    # Mean features (1-10)
    mean_radius: float = Field(..., description="Mean radius of the cell nuclei")
    mean_texture: float = Field(..., description="Mean texture")
    mean_perimeter: float = Field(..., description="Mean perimeter")
    mean_area: float = Field(..., description="Mean area")
    mean_smoothness: float = Field(..., description="Mean smoothness")
    mean_compactness: float = Field(..., description="Mean compactness")
    mean_concavity: float = Field(..., description="Mean concavity")
    mean_concave_points: float = Field(..., description="Mean concave points")
    mean_symmetry: float = Field(..., description="Mean symmetry")
    mean_fractal_dimension: float = Field(..., description="Mean fractal dimension")

    # Standard error features (11-20)
    radius_error: float = Field(..., description="Radius standard error")
    texture_error: float = Field(..., description="Texture standard error")
    perimeter_error: float = Field(..., description="Perimeter standard error")
    area_error: float = Field(..., description="Area standard error")
    smoothness_error: float = Field(..., description="Smoothness standard error")
    compactness_error: float = Field(..., description="Compactness standard error")
    concavity_error: float = Field(..., description="Concavity standard error")
    concave_points_error: float = Field(..., description="Concave points standard error")
    symmetry_error: float = Field(..., description="Symmetry standard error")
    fractal_dimension_error: float = Field(..., description="Fractal dimension standard error")

    # Worst features (21-30)
    worst_radius: float = Field(..., description="Worst radius")
    worst_texture: float = Field(..., description="Worst texture")
    worst_perimeter: float = Field(..., description="Worst perimeter")
    worst_area: float = Field(..., description="Worst area")
    worst_smoothness: float = Field(..., description="Worst smoothness")
    worst_compactness: float = Field(..., description="Worst compactness")
    worst_concavity: float = Field(..., description="Worst concavity")
    worst_concave_points: float = Field(..., description="Worst concave points")
    worst_symmetry: float = Field(..., description="Worst symmetry")
    worst_fractal_dimension: float = Field(..., description="Worst fractal dimension")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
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
                    "worst_fractal_dimension": 0.1189,
                }
            ]
        }
    }


class PredictionResponse(BaseModel):
    """
    Output schema for the /predict endpoint.
    """

    prediction: str = Field(..., description="Prediction label: 'Malignant' or 'Benign'")
    prediction_id: int = Field(..., description="Numeric prediction: 0=Malignant, 1=Benign")
    probabilities: Optional[Dict[str, float]] = Field(
        None, description="Class probabilities"
    )
    confidence: Optional[float] = Field(
        None, description="Confidence score (0-100%)"
    )