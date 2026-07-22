"""Utility utilities and helper functions for the Industrial Safety AI dataset generator.

This module provides logging configuration, statistical noise functions, and
mathematical operations for time-series generation.
"""

import logging
import sys
import numpy as np
from pathlib import Path
from typing import Optional

# Reconfigure stdout to use utf-8 on Windows systems to support unicode characters in logs
try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def setup_logger(name: str, log_file: Optional[Path] = None, level: int = logging.INFO) -> logging.Logger:
    """Sets up a standardized logger outputting to console and optionally to a file.

    Args:
        name: Name of the logger.
        log_file: Path to the log file (optional).
        level: Logging level (default INFO).

    Returns:
        A configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)

    # Console formatter and handler
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler if file path provided
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# Initialize a default root logger for the src pack
logger = setup_logger("industrial_safety_ai")


def add_gaussian_noise(value: float, scale: float, rng: np.random.Generator) -> float:
    """Adds small Gaussian fluctuations around a base sensor setpoint value.

    Args:
        value: Baseline value.
        scale: Standard deviation of noise (relative or absolute).
        rng: NumPy random generator instance.

    Returns:
        The value with added noise.
    """
    return float(value + rng.normal(0.0, scale))


def apply_exponential_decay(initial_value: float, target_value: float, time_step: int, decay_rate: float) -> float:
    """Calculates continuous exponential decay or convergence from an initial to a target value.

    Args:
        initial_value: Starting value.
        target_value: Value to decay or converge towards.
        time_step: Steps (minutes) since the transition started.
        decay_rate: Decay rate coefficient.

    Returns:
        The calculated value at time_step.
    """
    return float(target_value + (initial_value - target_value) * np.exp(-decay_rate * time_step))


def apply_linear_transition(start_val: float, end_val: float, current_step: int, total_steps: int) -> float:
    """Linearly interpolates between two values over a fixed duration.

    Args:
        start_val: Starting value.
        end_val: Ending value.
        current_step: Current progress index.
        total_steps: Total duration steps of transition.

    Returns:
        The interpolated value.
    """
    if total_steps <= 0:
        return end_val
    fraction = min(1.0, max(0.0, current_step / total_steps))
    return float(start_val + (end_val - start_val) * fraction)
