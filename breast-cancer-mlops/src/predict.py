"""
Prediction Service for the Breast Cancer MLOps pipeline.

Loads the registered MLflow model and performs inference.
Handles column name mapping between the API schema (underscores)
and sklearn feature names (spaces).

Usage:
    from src.predict import PredictionService

    service = PredictionService()
    result = service.predict(features_dict)
"""

from typing import Dict, Any

# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import pandas as pd
# pyrefly: ignore [missing-import]
import mlflow
# pyrefly: ignore [missing-import]
import mlflow.pyfunc
# pyrefly: ignore [missing-import]
from mlflow import MlflowClient

from src.config import Config, PATHS
from src.logger import get_logger
from src.utils import load_model

logger = get_logger(__name__)

# Mapping from API field names (underscores) to sklearn feature names (spaces)
FEATURE_NAME_MAP = {
    "mean_radius": "mean radius",
    "mean_texture": "mean texture",
    "mean_perimeter": "mean perimeter",
    "mean_area": "mean area",
    "mean_smoothness": "mean smoothness",
    "mean_compactness": "mean compactness",
    "mean_concavity": "mean concavity",
    "mean_concave_points": "mean concave points",
    "mean_symmetry": "mean symmetry",
    "mean_fractal_dimension": "mean fractal dimension",
    "radius_error": "radius error",
    "texture_error": "texture error",
    "perimeter_error": "perimeter error",
    "area_error": "area error",
    "smoothness_error": "smoothness error",
    "compactness_error": "compactness error",
    "concavity_error": "concavity error",
    "concave_points_error": "concave points error",
    "symmetry_error": "symmetry error",
    "fractal_dimension_error": "fractal dimension error",
    "worst_radius": "worst radius",
    "worst_texture": "worst texture",
    "worst_perimeter": "worst perimeter",
    "worst_area": "worst area",
    "worst_smoothness": "worst smoothness",
    "worst_compactness": "worst compactness",
    "worst_concavity": "worst concavity",
    "worst_concave_points": "worst concave points",
    "worst_symmetry": "worst symmetry",
    "worst_fractal_dimension": "worst fractal dimension",
}


class PredictionService:
    """
    Loads the best model and performs inference.

    Tries to load the MLflow registered model first. If that fails
    (e.g., in Docker without the SQLite DB), falls back to the
    locally saved best_model.joblib + scaler.joblib.
    """

    def __init__(self) -> None:
        self.config = Config()
        self.model = None
        self.scaler = None
        self._use_mlflow = False
        self._load_model()

    def _load_model(self) -> None:
        """
        Load the model. Tries MLflow registry first, then local fallback.
        Always loads the scaler since models were trained on scaled data.
        """
        # Always load the scaler — models were trained on scaled features
        self.scaler = load_model(PATHS.scaler)
        logger.info("Scaler loaded ✓")

        # Try MLflow model registry
        try:
            db_path = PATHS.project_root / "mlflow.db"
            if db_path.exists():
                tracking_uri = f"sqlite:///{db_path.as_posix()}"
                mlflow.set_tracking_uri(tracking_uri)

                model_name = self.config.model_registry_name
                client = MlflowClient()

                latest_versions = client.search_model_versions(
                    f"name='{model_name}'"
                )

                if latest_versions:
                    latest_version = max(
                        latest_versions,
                        key=lambda mv: int(mv.version),
                    ).version

                    model_uri = f"models:/{model_name}/{latest_version}"
                    logger.info(f"Loading MLflow model: {model_uri}")

                    self.model = mlflow.pyfunc.load_model(model_uri)
                    self._use_mlflow = True
                    logger.info("MLflow model loaded successfully ✓")
                    return

        except Exception as e:
            logger.warning(f"MLflow model loading failed: {e}")

        # Fallback: load local joblib model
        logger.info("Loading local model from best_model.joblib...")
        self.model = load_model(PATHS.best_model)
        self._use_mlflow = False
        logger.info("Local model loaded successfully ✓")

    def predict(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform prediction on a single sample.

        Args:
            features: Dict of feature name → value (using underscore names).

        Returns:
            Dict with prediction, prediction_id, probabilities, confidence.
        """
        # Map underscore names to sklearn space-separated names
        mapped_features = {}
        for api_name, value in features.items():
            sklearn_name = FEATURE_NAME_MAP.get(api_name, api_name)
            mapped_features[sklearn_name] = value

        input_df = pd.DataFrame([mapped_features])

        # Always scale — all models were trained on scaled features
        scaled_df = pd.DataFrame(
            self.scaler.transform(input_df),
            columns=input_df.columns,
        )

        if self._use_mlflow:
            # MLflow pyfunc model
            prediction = self.model.predict(scaled_df)
            prediction_id = int(prediction[0])
        else:
            # Local sklearn model
            prediction = self.model.predict(scaled_df)
            prediction_id = int(prediction[0])

        prediction_label = "Malignant" if prediction_id == 0 else "Benign"

        result: Dict[str, Any] = {
            "prediction": prediction_label,
            "prediction_id": prediction_id,
        }

        # Try to get probabilities
        try:
            if self._use_mlflow:
                # pyfunc models don't have predict_proba,
                # use the underlying sklearn model
                unwrapped = self.model._model_impl.sklearn_model
                probabilities = unwrapped.predict_proba(scaled_df)[0]
            else:
                probabilities = self.model.predict_proba(scaled_df)[0]

            result["probabilities"] = {
                "Malignant": round(float(probabilities[0]), 4),
                "Benign": round(float(probabilities[1]), 4),
            }
            result["confidence"] = round(float(max(probabilities)) * 100, 2)

        except Exception as e:
            logger.warning(f"Could not compute probabilities: {e}")
            result["probabilities"] = None
            result["confidence"] = None

        logger.info(
            f"Prediction: {prediction_label} "
            f"(confidence: {result.get('confidence', 'N/A')}%)"
        )

        return result