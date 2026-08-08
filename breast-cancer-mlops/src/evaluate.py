"""
Model Evaluation module for the Breast Cancer MLOps pipeline.

Provides reusable evaluation functions for classification models:
- Compute all metrics (accuracy, precision, recall, F1, ROC-AUC)
- Generate confusion matrix plots
- Generate classification reports
- Compare multiple models in a summary table

Usage:
    from src.evaluate import evaluate_model, generate_confusion_matrix_plot

    metrics = evaluate_model(model, X_test, y_test, model_name="RandomForest")
    generate_confusion_matrix_plot(y_test, y_pred, model_name="RandomForest")
"""

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/CI environments
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from src.config import PATHS
from src.logger import get_logger
from src.utils import ensure_directory

logger = get_logger(__name__)

# Target label names for display
TARGET_NAMES = ["Malignant", "Benign"]


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str = "Model",
) -> Dict[str, float]:
    """
    Evaluate a trained classification model on test data.

    Computes all standard classification metrics and logs the results.

    Args:
        model: Trained sklearn classifier with predict() and predict_proba().
        X_test: Test feature array.
        y_test: True test labels.
        model_name: Name of the model for display purposes.

    Returns:
        Dictionary containing:
            - accuracy, precision, recall, f1_score, roc_auc
            - y_pred (predictions array)
            - y_proba (probability array for positive class)
            - classification_report (formatted string)
            - confusion_matrix (2D numpy array)
    """
    logger.info(f"Evaluating model: {model_name}")

    # Generate predictions
    y_pred = model.predict(X_test)

    # Get prediction probabilities (for ROC-AUC)
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
    else:
        # Fallback for models without predict_proba (e.g., some SVM configs)
        y_proba = model.decision_function(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="binary")
    recall = recall_score(y_test, y_pred, average="binary")
    f1 = f1_score(y_test, y_pred, average="binary")
    roc_auc = roc_auc_score(y_test, y_proba)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # Classification report
    report = classification_report(
        y_test, y_pred, target_names=TARGET_NAMES
    )

    # Log results
    logger.info(f"\n{'='*50}")
    logger.info(f"  {model_name} — Evaluation Results")
    logger.info(f"{'='*50}")
    logger.info(f"  Accuracy:  {accuracy:.4f}")
    logger.info(f"  Precision: {precision:.4f}")
    logger.info(f"  Recall:    {recall:.4f}")
    logger.info(f"  F1 Score:  {f1:.4f}")
    logger.info(f"  ROC-AUC:   {roc_auc:.4f}")
    logger.info(f"\n  Confusion Matrix:\n{cm}")
    logger.info(f"\n  Classification Report:\n{report}")
    logger.info(f"{'='*50}\n")

    return {
        "model_name": model_name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "classification_report": report,
        "confusion_matrix": cm,
    }


def generate_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    output_path: Path = PATHS.models_dir / "confusion_matrix.png",
) -> Path:
    """
    Generate and save a confusion matrix heatmap.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        model_name: Model name for the plot title.
        output_path: File path to save the plot.

    Returns:
        Path to the saved plot image.
    """
    ensure_directory(output_path.parent)

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=TARGET_NAMES,
        yticklabels=TARGET_NAMES,
        ax=ax,
        linewidths=1,
        linecolor="white",
        cbar_kws={"label": "Count"},
    )
    ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=12, fontweight="bold")
    ax.set_title(
        f"Confusion Matrix — {model_name}",
        fontsize=14,
        fontweight="bold",
        pad=15,
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    logger.info(f"Confusion matrix plot saved: {output_path}")
    return output_path


def generate_individual_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_dir: Path = PATHS.models_dir,
) -> Path:
    """
    Generate a confusion matrix plot for an individual model.

    Saved with a model-specific filename for MLflow artifact logging.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        model_name: Model name (used in filename).
        output_dir: Directory to save the plot.

    Returns:
        Path to the saved plot image.
    """
    safe_name = model_name.lower().replace(" ", "_")
    output_path = output_dir / f"confusion_matrix_{safe_name}.png"
    return generate_confusion_matrix_plot(y_true, y_pred, model_name, output_path)


def build_comparison_table(
    results: List[Dict[str, Any]],
    output_path: Path = PATHS.model_comparison,
) -> pd.DataFrame:
    """
    Build and save a model comparison table.

    Creates a summary DataFrame with all models' metrics,
    sorted by ROC-AUC (descending). Saves to CSV.

    Args:
        results: List of evaluation result dicts from evaluate_model().
        output_path: Path to save the comparison CSV.

    Returns:
        DataFrame with model comparison metrics.
    """
    # Extract scalar metrics only
    comparison_data = []
    for result in results:
        comparison_data.append({
            "Model": result["model_name"],
            "Accuracy": round(result["accuracy"], 4),
            "Precision": round(result["precision"], 4),
            "Recall": round(result["recall"], 4),
            "F1_Score": round(result["f1_score"], 4),
            "ROC_AUC": round(result["roc_auc"], 4),
        })

    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values("ROC_AUC", ascending=False)
    comparison_df = comparison_df.reset_index(drop=True)

    # Save to CSV
    ensure_directory(output_path.parent)
    comparison_df.to_csv(output_path, index=False)

    # Log the comparison table
    logger.info(f"\n{'='*70}")
    logger.info(f"  MODEL COMPARISON TABLE (sorted by ROC-AUC)")
    logger.info(f"{'='*70}")
    logger.info(f"\n{comparison_df.to_string(index=False)}")
    logger.info(f"\n{'='*70}")
    logger.info(f"Comparison table saved: {output_path}")

    return comparison_df


def identify_best_model(
    results: List[Dict[str, Any]], metric: str = "roc_auc"
) -> Dict[str, Any]:
    """
    Identify the best-performing model based on a given metric.

    Args:
        results: List of evaluation result dicts.
        metric: Metric to use for comparison (default: roc_auc).

    Returns:
        The result dict of the best-performing model.

    Raises:
        ValueError: If results list is empty.
    """
    if not results:
        raise ValueError("No model results to compare.")

    best = max(results, key=lambda r: r[metric])

    logger.info(f"\n{'='*50}")
    logger.info(f"  🏆 BEST MODEL: {best['model_name']}")
    logger.info(f"{'='*50}")
    logger.info(f"  Selected by: {metric} = {best[metric]:.4f}")
    logger.info(f"  Accuracy:    {best['accuracy']:.4f}")
    logger.info(f"  Precision:   {best['precision']:.4f}")
    logger.info(f"  Recall:      {best['recall']:.4f}")
    logger.info(f"  F1 Score:    {best['f1_score']:.4f}")
    logger.info(f"{'='*50}\n")

    return best
