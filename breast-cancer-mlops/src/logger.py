"""
Logging module for the Breast Cancer MLOps pipeline.

Provides a configured logger with both console and file handlers.
Log level can be controlled via the LOG_LEVEL environment variable.

Usage:
    from src.logger import get_logger

    logger = get_logger(__name__)
    logger.info("Training started")
    logger.error("Model training failed", exc_info=True)
"""

import os
import logging
import sys
from pathlib import Path
from datetime import datetime

from src.config import LOGS_DIR


def get_logger(name: str, log_dir: Path = LOGS_DIR) -> logging.Logger:
    """
    Create and configure a logger with console and file handlers.

    Args:
        name: Logger name (typically __name__ of the calling module).
        log_dir: Directory to store log files.

    Returns:
        Configured logging.Logger instance.

    Example:
        >>> logger = get_logger(__name__)
        >>> logger.info("Pipeline started")
    """
    # Create logger
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if logger already configured
    if logger.handlers:
        return logger

    # Get log level from environment variable, default to INFO
    log_level = os.environ.get("LOG_LEVEL", "INFO").upper()
    logger.setLevel(getattr(logging, log_level, logging.INFO))

    # Log format with timestamp, module, level, and message
    log_format = logging.Formatter(
        fmt="%(asctime)s | %(name)-25s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler — outputs to stdout
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(log_format)
    logger.addHandler(console_handler)

    # File handler — outputs to timestamped log file
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_filename = f"pipeline_{datetime.now().strftime('%Y%m%d')}.log"
        file_handler = logging.FileHandler(
            log_dir / log_filename, encoding="utf-8"
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(log_format)
        logger.addHandler(file_handler)
    except (OSError, PermissionError) as e:
        logger.warning(f"Could not create file handler: {e}. Logging to console only.")

    return logger
