"""
Model Training module for the Breast Cancer MLOps pipeline.

Trains 5 classification models on the preprocessed breast cancer dataset:
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)
5. Gradient Boosting

For each model:
- Trains with hyperparameters from params.yaml
- Evaluates all metrics (accuracy, precision, recall, F1, ROC-AUC)
- Logs everything to MLflow (params, metrics, artifacts)
- Generates confusion matrix plot

Automatically selects the best model by ROC-AUC, saves it locally,
and registers it in the MLflow Model Registry.

Usage:
    python -m src.train

    # Launch MLflow UI after training:
    mlflow ui --backend-store-uri mlruns
"""

import sys
import time
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
# pyrefly: ignore [missing-import]
import mlflow
# pyrefly: ignore [missing-import]
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

from src.config import Config, PATHS
from src.logger import get_logger
from src.utils import load_dataframe, save_model, ensure_directory
from src.evaluate import (
    evaluate_model,
    generate_confusion_matrix_plot,
    generate_individual_confusion_matrix,
    build_comparison_table,
    identify_best_model,
)

logger = get_logger(__name__)


def setup_mlflow(config: Config) -> str:
    """
    Configure MLflow tracking URI and experiment.

    Uses a SQLite database for the backend store, which supports
    the MLflow Model Registry (plain file-based storage does not).

    Args:
        config: Configuration with MLflow settings.

    Returns:
        The experiment ID.
    """
    # SQLite backend — required for Model Registry support
    db_path = PATHS.project_root / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)

    # Artifact location uses file URI (cross-platform safe)
    artifact_location = PATHS.mlruns_dir.resolve().as_uri()

    experiment_name = config.experiment_name

    # Create experiment if it doesn't exist
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = mlflow.create_experiment(
            experiment_name,
            artifact_location=artifact_location,
        )
        logger.info(f"Created MLflow experiment: '{experiment_name}' (ID: {experiment_id})")
    else:
        experiment_id = experiment.experiment_id
        logger.info(f"Using existing MLflow experiment: '{experiment_name}' (ID: {experiment_id})")

    mlflow.set_experiment(experiment_name)
    return experiment_id


def get_model_params(model_name: str, config: Config) -> Dict[str, Any]:
    """
    Get the hyperparameters dict for a given model from config.

    Args:
        model_name: Display name of the model.
        config: Configuration with model hyperparameters.

    Returns:
        Dictionary of hyperparameter name-value pairs.
    """
    # Map display names to config keys
    name_to_key = {
        "Logistic Regression": "logistic_regression",
        "Decision Tree": "decision_tree",
        "Random Forest": "random_forest",
        "SVM": "svm",
        "Gradient Boosting": "gradient_boosting",
    }

    config_key = name_to_key.get(model_name)
    if config_key and config_key in config.models:
        return config.models[config_key]
    return {}


def load_processed_data(
    data_dir: Path = PATHS.processed_data_dir,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Load preprocessed train/test datasets from CSV.

    Args:
        data_dir: Directory containing processed CSV files.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).

    Raises:
        FileNotFoundError: If any processed file is missing.
    """
    logger.info(f"Loading processed data from: {data_dir}")

    X_train = load_dataframe(data_dir / "X_train.csv")
    X_test = load_dataframe(data_dir / "X_test.csv")
    y_train = load_dataframe(data_dir / "y_train.csv").squeeze()
    y_test = load_dataframe(data_dir / "y_test.csv").squeeze()

    logger.info(f"Data loaded — Train: {X_train.shape}, Test: {X_test.shape}")
    return X_train, X_test, y_train, y_test


def build_models(config: Config) -> Dict[str, Any]:
    """
    Instantiate all 5 classification models with params from config.

    Args:
        config: Configuration object with model hyperparameters.

    Returns:
        Dictionary mapping model names to instantiated (untrained) models.
    """
    model_params = config.models
    random_state = config.training.get("random_state", 42)

    models = {
        "Logistic Regression": LogisticRegression(
            C=model_params["logistic_regression"]["C"],
            max_iter=model_params["logistic_regression"]["max_iter"],
            solver=model_params["logistic_regression"]["solver"],
            random_state=random_state,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=model_params["decision_tree"]["max_depth"],
            min_samples_split=model_params["decision_tree"]["min_samples_split"],
            min_samples_leaf=model_params["decision_tree"]["min_samples_leaf"],
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=model_params["random_forest"]["n_estimators"],
            max_depth=model_params["random_forest"]["max_depth"],
            min_samples_split=model_params["random_forest"]["min_samples_split"],
            min_samples_leaf=model_params["random_forest"]["min_samples_leaf"],
            random_state=random_state,
        ),
        "SVM": SVC(
            C=model_params["svm"]["C"],
            kernel=model_params["svm"]["kernel"],
            probability=model_params["svm"]["probability"],
            random_state=random_state,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=model_params["gradient_boosting"]["n_estimators"],
            learning_rate=model_params["gradient_boosting"]["learning_rate"],
            max_depth=model_params["gradient_boosting"]["max_depth"],
            min_samples_split=model_params["gradient_boosting"]["min_samples_split"],
            random_state=random_state,
        ),
    }

    logger.info(f"Built {len(models)} models: {list(models.keys())}")
    return models


def train_single_model(
    model: Any,
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> Tuple[Any, float]:
    """
    Train a single model and measure training time.

    Args:
        model: Untrained sklearn classifier.
        model_name: Name of the model for logging.
        X_train: Training features.
        y_train: Training labels.

    Returns:
        Tuple of (trained_model, training_time_seconds).
    """
    logger.info(f"\n{'─'*50}")
    logger.info(f"Training: {model_name}")
    logger.info(f"{'─'*50}")

    start_time = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start_time

    logger.info(f"  Training completed in {training_time:.3f}s")
    return model, training_time


def log_to_mlflow(
    model: Any,
    model_name: str,
    params: Dict[str, Any],
    result: Dict[str, Any],
    training_time: float,
    feature_count: int,
    cm_plot_path: Path,
) -> str:
    """
    Log a single model's training run to MLflow.

    Logs parameters, metrics, the model artifact, confusion matrix image,
    and classification report as a text artifact.

    Args:
        model: Trained sklearn classifier.
        model_name: Display name of the model.
        params: Hyperparameters dict.
        result: Evaluation result dict from evaluate_model().
        training_time: Training duration in seconds.
        feature_count: Number of input features.
        cm_plot_path: Path to the confusion matrix PNG.

    Returns:
        The MLflow run ID.
    """
    with mlflow.start_run(run_name=model_name) as run:
        run_id = run.info.run_id
        logger.info(f"  MLflow Run ID: {run_id}")

        # ── Log Parameters ──────────────────────────────
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("feature_count", feature_count)

        # Log each hyperparameter individually
        for param_name, param_value in params.items():
            mlflow.log_param(param_name, param_value)

        # ── Log Metrics ─────────────────────────────────
        mlflow.log_metric("accuracy", result["accuracy"])
        mlflow.log_metric("precision", result["precision"])
        mlflow.log_metric("recall", result["recall"])
        mlflow.log_metric("f1_score", result["f1_score"])
        mlflow.log_metric("roc_auc", result["roc_auc"])
        mlflow.log_metric("training_time_seconds", training_time)

        # ── Log Model Artifact ──────────────────────────
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name=None,  # We register the best model later
        )
        logger.info(f"  Model artifact logged to MLflow")

        # ── Log Confusion Matrix Image ──────────────────
        if cm_plot_path.exists():
            mlflow.log_artifact(str(cm_plot_path), artifact_path="plots")
            logger.info(f"  Confusion matrix plot logged as artifact")

        # ── Log Classification Report as Text ───────────
        report_path = PATHS.models_dir / f"classification_report_{model_name.lower().replace(' ', '_')}.txt"
        ensure_directory(report_path.parent)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(f"Classification Report — {model_name}\n")
            f.write("=" * 50 + "\n\n")
            f.write(result["classification_report"])
        mlflow.log_artifact(str(report_path), artifact_path="reports")
        logger.info(f"  Classification report logged as artifact")

        logger.info(f"  ✓ All data logged to MLflow for {model_name}")

    return run_id


def register_best_model(
    best_model: Any,
    best_model_name: str,
    best_result: Dict[str, Any],
    config: Config,
) -> None:
    """
    Register the best model in the MLflow Model Registry.

    Creates a new run specifically for the best model registration,
    logs the model with a registered name, and tags it.

    Args:
        best_model: The trained best-performing model.
        best_model_name: Name of the best model.
        best_result: Evaluation results for the best model.
        config: Configuration with registry settings.
    """
    registry_name = config.model_registry_name

    logger.info(f"\n{'='*50}")
    logger.info(f"  REGISTERING BEST MODEL IN MLFLOW REGISTRY")
    logger.info(f"{'='*50}")
    logger.info(f"  Model: {best_model_name}")
    logger.info(f"  Registry Name: {registry_name}")

    with mlflow.start_run(run_name=f"Best Model - {best_model_name}") as run:
        # Log the best model with registration
        mlflow.sklearn.log_model(
            best_model,
            artifact_path="best_model",
            registered_model_name=registry_name,
        )

        # Log best model metrics
        mlflow.log_metric("accuracy", best_result["accuracy"])
        mlflow.log_metric("precision", best_result["precision"])
        mlflow.log_metric("recall", best_result["recall"])
        mlflow.log_metric("f1_score", best_result["f1_score"])
        mlflow.log_metric("roc_auc", best_result["roc_auc"])

        # Add tags
        mlflow.set_tag("model_type", best_model_name)
        mlflow.set_tag("stage", "production")
        mlflow.set_tag("best_model", "true")

        logger.info(f"  ✓ Model registered as '{registry_name}'")
        logger.info(f"  ✓ Run ID: {run.info.run_id}")

    logger.info(f"{'='*50}\n")


def train_all_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    config: Config,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Train all 5 models, evaluate each, log to MLflow, and find the best.

    Each model's training is wrapped in an MLflow run that logs
    parameters, metrics, the model artifact, confusion matrix plot,
    and classification report.

    Args:
        X_train: Scaled training features.
        X_test: Scaled test features.
        y_train: Training labels.
        y_test: Test labels.
        config: Configuration with hyperparameters.

    Returns:
        Tuple of:
            - results: List of evaluation result dicts (one per model)
            - trained_models: Dict mapping model names to trained models
    """
    models = build_models(config)
    results: List[Dict[str, Any]] = []
    trained_models: Dict[str, Any] = {}

    logger.info("\n" + "=" * 60)
    logger.info("  TRAINING ALL MODELS WITH MLFLOW TRACKING")
    logger.info("=" * 60)

    for model_name, model in models.items():
        # Train
        trained_model, training_time = train_single_model(
            model, model_name, X_train.values, y_train.values
        )
        trained_models[model_name] = trained_model

        # Evaluate
        result = evaluate_model(
            trained_model, X_test.values, y_test.values, model_name
        )
        result["training_time"] = training_time
        result["feature_count"] = X_train.shape[1]

        # Generate individual confusion matrix plot
        cm_plot_path = generate_individual_confusion_matrix(
            y_test.values, result["y_pred"], model_name
        )

        # Log everything to MLflow
        model_params = get_model_params(model_name, config)
        run_id = log_to_mlflow(
            trained_model,
            model_name,
            model_params,
            result,
            training_time,
            X_train.shape[1],
            cm_plot_path,
        )
        result["mlflow_run_id"] = run_id

        results.append(result)

    return results, trained_models


def run_training() -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Execute the full training pipeline with MLflow integration.

    Steps:
        1. Load processed data
        2. Setup MLflow experiment
        3. Build 5 models with hyperparameters from params.yaml
        4. Train, evaluate, and log each model to MLflow
        5. Build comparison table
        6. Identify best model by ROC-AUC
        7. Save best model to disk
        8. Register best model in MLflow Model Registry
        9. Generate confusion matrix for best model

    Returns:
        Tuple of (best_result_dict, comparison_dataframe).
    """
    logger.info("=" * 60)
    logger.info("  PHASE 5+6: MODEL TRAINING, EVALUATION & MLFLOW")
    logger.info("=" * 60)

    config = Config()

    # Step 1: Load processed data
    X_train, X_test, y_train, y_test = load_processed_data()

    # Step 2: Setup MLflow
    experiment_id = setup_mlflow(config)
    logger.info(f"MLflow experiment ID: {experiment_id}")

    # Step 3-4: Train, evaluate, and log all models
    results, trained_models = train_all_models(
        X_train, X_test, y_train, y_test, config
    )

    # Step 5: Build comparison table
    comparison_df = build_comparison_table(results)

    # Step 6: Identify best model
    best_result = identify_best_model(results, metric="roc_auc")
    best_model_name = best_result["model_name"]

    # Step 7: Save the best model locally
    best_model = trained_models[best_model_name]
    save_model(best_model, PATHS.best_model)
    logger.info(f"Best model saved locally: {PATHS.best_model}")

    # Step 8: Register best model in MLflow Model Registry
    register_best_model(best_model, best_model_name, best_result, config)

    # Step 9: Generate confusion matrix for the best model
    generate_confusion_matrix_plot(
        y_test.values,
        best_result["y_pred"],
        model_name=f"{best_model_name} (Best)",
        output_path=PATHS.models_dir / "confusion_matrix.png",
    )

    return best_result, comparison_df


def main() -> None:
    """Entry point for model training."""
    logger.info("Starting model training pipeline with MLflow tracking...")

    try:
        best_result, comparison_df = run_training()

        logger.info("\n" + "=" * 60)
        logger.info("  MODEL TRAINING COMPLETED SUCCESSFULLY ✓")
        logger.info("=" * 60)
        logger.info(f"  Best Model:  {best_result['model_name']}")
        logger.info(f"  ROC-AUC:     {best_result['roc_auc']:.4f}")
        logger.info(f"  Accuracy:    {best_result['accuracy']:.4f}")
        logger.info(f"  F1 Score:    {best_result['f1_score']:.4f}")
        logger.info(f"  Saved to:    {PATHS.best_model}")
        logger.info(f"  Comparison:  {PATHS.model_comparison}")
        logger.info(f"  MLflow Run:  {best_result.get('mlflow_run_id', 'N/A')}")
        logger.info("=" * 60)
        logger.info("")
        logger.info("  To view experiments in MLflow UI, run:")
        logger.info(f"    mlflow ui --backend-store-uri {PATHS.mlruns_dir}")
        logger.info("  Then open: http://127.0.0.1:5000")
        logger.info("")

    except Exception as e:
        logger.error(f"Model training failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
