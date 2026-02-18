"""
Custom climate risk metrics.

Implements financial and climate-specific risk measures:
- Climate VaR / CVaR
- Weighted Average Carbon Intensity (WACI)
- Stranded Asset Ratio
- Paris Alignment Score
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from typing import Sequence


# ─── Value at Risk & CVaR ────────────────────────────────────────────────────

def var(losses: np.ndarray, confidence: float = 0.95) -> float:
    """
    Value at Risk at given confidence level.

    Parameters
    ----------
    losses : array of simulated losses (positive = loss)
    confidence : confidence level (default 95%)

    Returns
    -------
    VaR threshold (scalar)
    """
    return float(np.percentile(losses, confidence * 100))


def cvar(losses: np.ndarray, confidence: float = 0.95) -> float:
    """
    Conditional Value at Risk (Expected Shortfall) — mean of tail losses.

    Parameters
    ----------
    losses : array of simulated losses
    confidence : confidence level

    Returns
    -------
    CVaR (scalar)
    """
    threshold = var(losses, confidence)
    tail = losses[losses >= threshold]
    return float(tail.mean()) if len(tail) > 0 else threshold


def climate_var(
    base_revenue: float,
    loss_distribution: np.ndarray,
    confidence: float = 0.95,
) -> dict:
    """
    Climate VaR — loss expressed in absolute and % of revenue.

    Returns
    -------
    dict with keys: var_pct, cvar_pct, var_abs, cvar_abs
    """
    v = var(loss_distribution, confidence)
    cv = cvar(loss_distribution, confidence)
    return {
        "var_pct": v,
        "cvar_pct": cv,
        "var_abs": v * base_revenue,
        "cvar_abs": cv * base_revenue,
    }


# ─── Carbon Intensity Metrics ────────────────────────────────────────────────

def carbon_intensity(emissions_tco2: float, revenue_musd: float) -> float:
    """Carbon intensity in tCO2e / M$ revenue."""
    if revenue_musd <= 0:
        return np.nan
    return emissions_tco2 / revenue_musd


def waci(
    weights: np.ndarray,
    carbon_intensities: np.ndarray,
) -> float:
    """
    Weighted Average Carbon Intensity (WACI) — TCFD portfolio metric.

    Parameters
    ----------
    weights : portfolio weights (sum to 1)
    carbon_intensities : tCO2e/M$ for each holding

    Returns
    -------
    WACI in tCO2e/M$
    """
    weights = np.array(weights)
    carbon_intensities = np.array(carbon_intensities)
    weights = weights / weights.sum()
    return float(np.nansum(weights * carbon_intensities))


# ─── Stranded Asset Risk ─────────────────────────────────────────────────────

def stranded_asset_ratio(
    fossil_assets: float,
    total_assets: float,
    stranding_probability: float,
) -> float:
    """
    Expected fraction of total assets at risk of stranding.

    stranding_probability : P(asset becomes stranded under transition scenario)
    """
    if total_assets <= 0:
        return 0.0
    return (fossil_assets / total_assets) * stranding_probability


# ─── Paris Alignment Score ───────────────────────────────────────────────────

def paris_alignment_score(
    current_intensity: float,
    sector_budget_intensity: float,
    target_year: int = 2050,
    current_year: int = 2024,
) -> float:
    """
    Score [0, 1] measuring how aligned the company is with a 1.5°C pathway.

    1.0 = fully aligned (below or at budget)
    0.0 = not aligned at all (far above budget)
    """
    if sector_budget_intensity <= 0:
        return 0.0
    ratio = current_intensity / sector_budget_intensity
    # Score decays rapidly above budget
    score = np.exp(-max(0.0, ratio - 1.0))
    return float(np.clip(score, 0.0, 1.0))


# ─── Risk-Adjusted Return ────────────────────────────────────────────────────

def climate_sharpe(
    expected_return: float,
    climate_var_pct: float,
    risk_free_rate: float = 0.03,
) -> float:
    """
    Climate-adjusted Sharpe ratio using CVaR as risk denominator.

    Returns NaN if climate_var_pct == 0.
    """
    if climate_var_pct == 0:
        return np.nan
    return (expected_return - risk_free_rate) / climate_var_pct


# ─── Physical Loss Ratio ─────────────────────────────────────────────────────

def physical_loss_ratio(
    expected_annual_loss: float,
    insured_assets: float,
) -> float:
    """Expected physical losses as fraction of insured asset value."""
    if insured_assets <= 0:
        return 0.0
    return expected_annual_loss / insured_assets


# ─── Aggregate Portfolio Risk ────────────────────────────────────────────────

def portfolio_climate_risk(
    df: pd.DataFrame,
    weight_col: str = "weight",
    risk_col: str = "vulnerability_score",
) -> dict:
    """
    Compute portfolio-level climate risk metrics.

    Parameters
    ----------
    df : DataFrame with columns [weight_col, risk_col, ...]
    """
    df = df.copy()
    df[weight_col] = df[weight_col] / df[weight_col].sum()

    weighted_risk = (df[weight_col] * df[risk_col]).sum()
    risk_std = df[risk_col].std()
    concentration = (df[weight_col] ** 2).sum()  # Herfindahl index

    return {
        "weighted_avg_risk": float(weighted_risk),
        "risk_std": float(risk_std),
        "herfindahl_index": float(concentration),
        "n_holdings": len(df),
        "high_risk_weight": float(df.loc[df[risk_col] > 0.5, weight_col].sum()),
    }


# ─── Model Evaluation ────────────────────────────────────────────────────────

def risk_weighted_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    risk_weights: np.ndarray | None = None,
) -> float:
    """
    Accuracy weighted by risk level — misclassifying high-risk companies
    as low-risk is penalized more heavily.
    """
    if risk_weights is None:
        risk_weights = np.ones(len(y_true))
    correct = (y_true == y_pred).astype(float)
    return float(np.average(correct, weights=risk_weights))


def quantile_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float = 0.9) -> float:
    """Pinball / quantile loss for interval estimation."""
    errors = y_true - y_pred
    return float(np.mean(np.where(errors >= 0, q * errors, (q - 1) * errors)))
