"""
Utility helpers — logging setup, path management, reproducibility.
"""
from __future__ import annotations

import logging
import os
import random
import time
from functools import wraps
from pathlib import Path
from typing import Any, Callable, TypeVar

import numpy as np
import pandas as pd

F = TypeVar("F", bound=Callable[..., Any])


# ─── Logging ─────────────────────────────────────────────────────────────────

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a configured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s | %(name)-25s | %(levelname)-8s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ─── Reproducibility ─────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """Set all relevant random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# ─── Timing ──────────────────────────────────────────────────────────────────

def timer(func: F) -> F:
    """Decorator to log execution time of a function."""
    logger = get_logger("timer")

    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info(f"{func.__qualname__} completed in {elapsed:.2f}s")
        return result

    return wrapper  # type: ignore[return-value]


# ─── Path helpers ─────────────────────────────────────────────────────────────

def ensure_dir(path: str | Path) -> Path:
    """Create directory if it doesn't exist, return Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ─── Data helpers ─────────────────────────────────────────────────────────────

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Division with fallback for zero denominator."""
    return numerator / denominator if denominator != 0 else default


def clip_outliers_iqr(
    df: pd.DataFrame,
    columns: list[str],
    factor: float = 1.5,
) -> pd.DataFrame:
    """Clip outliers beyond IQR * factor."""
    df = df.copy()
    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - factor * iqr, q3 + factor * iqr
        df[col] = df[col].clip(lower, upper)
    return df


def normalise_0_1(series: pd.Series) -> pd.Series:
    """Min-max normalisation to [0, 1]."""
    min_val, max_val = series.min(), series.max()
    if max_val == min_val:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - min_val) / (max_val - min_val)


def weighted_average(
    df: pd.DataFrame,
    value_col: str,
    weight_col: str,
    group_col: str | None = None,
) -> float | pd.Series:
    """Compute weighted average, optionally by group."""
    if group_col:
        def _wa(g):
            return np.average(g[value_col], weights=g[weight_col])
        return df.groupby(group_col).apply(_wa)
    return float(np.average(df[value_col], weights=df[weight_col]))


# ─── Display ─────────────────────────────────────────────────────────────────

def risk_label(score: float) -> str:
    """Convert numeric score [0,1] to text label."""
    if score < 0.25:
        return "Low"
    elif score < 0.50:
        return "Medium"
    elif score < 0.75:
        return "High"
    return "Critical"


def risk_color(score: float) -> str:
    """Return hex color for score."""
    if score < 0.25:
        return "#2ecc71"
    elif score < 0.50:
        return "#f39c12"
    elif score < 0.75:
        return "#e67e22"
    return "#e74c3c"


def format_pct(value: float, decimals: int = 1) -> str:
    """Format float as percentage string."""
    return f"{value * 100:.{decimals}f}%"


def format_currency(value: float, unit: str = "M$") -> str:
    """Format float as currency string."""
    return f"{value:,.1f} {unit}"
