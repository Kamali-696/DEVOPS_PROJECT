"""
FastAPI Prediction Service for the Breast Cancer MLOps pipeline.

Endpoints:
    GET  /         — Welcome message with documentation link
    GET  /health   — Health check (model loaded status)
    POST /predict  — Predict breast cancer class from 30 features

Usage:
    uvicorn src.app:app --host 0.0.0.0 --port 8000 --reload
"""

from contextlib import asynccontextmanager

# pyrefly: ignore [missing-import]
from fastapi import FastAPI, HTTPException

from src.schemas import PredictionRequest, PredictionResponse
from src.predict import PredictionService
from src.config import Config
from src.logger import get_logger

logger = get_logger(__name__)
config = Config()

prediction_service = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.
    Loads the ML model on startup, releases on shutdown.
    """
    global prediction_service

    logger.info("Starting FastAPI application...")

    try:
        prediction_service = PredictionService()
        logger.info("Prediction service initialized successfully ✓")
    except Exception as e:
        logger.error(f"Failed to initialize prediction service: {e}")
        raise

    yield

    logger.info("Shutting down FastAPI application...")


app = FastAPI(
    title="Breast Cancer Prediction API",
    version="1.0.0",
    description=(
        "A production-quality prediction API for classifying breast tumors "
        "as **Malignant** or **Benign** using the Breast Cancer Wisconsin "
        "Diagnostic Dataset.\n\n"
        "Built with FastAPI, MLflow, and scikit-learn."
    ),
    lifespan=lifespan,
)


@app.get("/", tags=["General"])
def home():
    """
    Root endpoint — returns welcome message and links.
    """
    return {
        "message": "Breast Cancer Prediction API",
        "version": "1.0.0",
        "status": "Running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["General"])
def health():
    """
    Health check endpoint — verifies the model is loaded and ready.
    """
    if prediction_service is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction service not initialized.",
        )

    return {
        "status": "healthy",
        "model_loaded": True,
        "model_registry": config.model_registry_name,
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(request: PredictionRequest):
    """
    Predict whether a breast tumor is Malignant or Benign.

    Accepts 30 numeric features and returns:
    - **prediction**: "Malignant" or "Benign"
    - **prediction_id**: 0 (Malignant) or 1 (Benign)
    - **probabilities**: class-wise probabilities
    - **confidence**: confidence score (0-100%)
    """
    if prediction_service is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction service not initialized.",
        )

    try:
        features = request.model_dump()
        result = prediction_service.predict(features)
        return PredictionResponse(**result)

    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}",
        )