"""
Tests for utility modules: metrics, helpers, config.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.utils.helpers import (
    clip_outliers_iqr,
    format_currency,
    format_pct,
    normalise_0_1,
    risk_color,
    risk_label,
    safe_divide,
)
from src.utils.metrics import (
    carbon_intensity,
    climate_var,
    cvar,
    paris_alignment_score,
    physical_loss_ratio,
    portfolio_climate_risk,
    quantile_loss,
    stranded_asset_ratio,
    var,
    waci,
)


# ─── VaR / CVaR ──────────────────────────────────────────────────────────────

class TestVaRCVaR:
    def test_var_basic(self):
        losses = np.linspace(0, 1, 1000)
        v = var(losses, 0.95)
        assert abs(v - 0.95) < 0.01

    def test_cvar_greater_than_var(self):
        rng = np.random.default_rng(0)
        losses = rng.exponential(0.05, 5000)
        v = var(losses, 0.95)
        cv = cvar(losses, 0.95)
        assert cv >= v

    def test_var_all_zeros(self):
        losses = np.zeros(100)
        assert var(losses, 0.95) == 0.0

    def test_climate_var_returns_dict(self):
        losses = np.random.exponential(0.05, 1000)
        result = climate_var(100.0, losses)
        assert "var_pct" in result
        assert "cvar_pct" in result
        assert "var_abs" in result
        assert "cvar_abs" in result
        assert result["var_abs"] == pytest.approx(result["var_pct"] * 100.0, rel=1e-5)


# ─── Carbon Metrics ───────────────────────────────────────────────────────────

class TestCarbonMetrics:
    def test_carbon_intensity_basic(self):
        ci = carbon_intensity(1000.0, 10.0)
        assert ci == pytest.approx(100.0)

    def test_carbon_intensity_zero_revenue(self):
        result = carbon_intensity(1000.0, 0.0)
        assert np.isnan(result)

    def test_waci_basic(self):
        weights = np.array([0.5, 0.3, 0.2])
        intensities = np.array([100.0, 50.0, 200.0])
        result = waci(weights, intensities)
        expected = 0.5 * 100 + 0.3 * 50 + 0.2 * 200
        assert result == pytest.approx(expected)

    def test_waci_normalises_weights(self):
        weights = np.array([2.0, 1.0])
        intensities = np.array([100.0, 200.0])
        # Should normalise weights to [2/3, 1/3]
        result = waci(weights, intensities)
        expected = (2/3) * 100 + (1/3) * 200
        assert result == pytest.approx(expected, rel=1e-5)


# ─── Stranded Assets ─────────────────────────────────────────────────────────

class TestStrandedAssets:
    def test_stranded_ratio_basic(self):
        result = stranded_asset_ratio(
            fossil_assets=100.0,
            total_assets=500.0,
            stranding_probability=0.5,
        )
        assert result == pytest.approx(0.1)

    def test_stranded_ratio_zero_assets(self):
        result = stranded_asset_ratio(100.0, 0.0, 0.5)
        assert result == 0.0


# ─── Paris Alignment ─────────────────────────────────────────────────────────

class TestParisAlignment:
    def test_at_budget_scores_1(self):
        score = paris_alignment_score(50.0, 50.0)
        assert score == pytest.approx(1.0)

    def test_below_budget_scores_1(self):
        score = paris_alignment_score(30.0, 50.0)
        assert score == pytest.approx(1.0)

    def test_far_above_budget_scores_low(self):
        score = paris_alignment_score(500.0, 50.0)
        assert score < 0.1

    def test_score_bounded_0_1(self):
        for ci in [0, 10, 50, 100, 500, 1000]:
            score = paris_alignment_score(float(ci), 50.0)
            assert 0.0 <= score <= 1.0


# ─── Helpers ─────────────────────────────────────────────────────────────────

class TestHelpers:
    def test_safe_divide(self):
        assert safe_divide(10, 2) == 5.0
        assert safe_divide(10, 0) == 0.0
        assert safe_divide(10, 0, default=99) == 99

    def test_normalise_0_1(self):
        s = pd.Series([0, 1, 2, 3, 4])
        result = normalise_0_1(s)
        assert result.min() == pytest.approx(0.0)
        assert result.max() == pytest.approx(1.0)

    def test_normalise_constant(self):
        s = pd.Series([5.0] * 10)
        result = normalise_0_1(s)
        assert (result == 0.0).all()

    def test_clip_outliers_iqr(self):
        df = pd.DataFrame({"x": [1, 2, 3, 4, 1000, -500]})
        result = clip_outliers_iqr(df, ["x"])
        assert result["x"].max() < 1000
        assert result["x"].min() > -500

    def test_risk_label(self):
        assert risk_label(0.10) == "Low"
        assert risk_label(0.30) == "Medium"
        assert risk_label(0.60) == "High"
        assert risk_label(0.80) == "Critical"

    def test_risk_color_returns_hex(self):
        for score in [0.1, 0.3, 0.6, 0.8]:
            color = risk_color(score)
            assert color.startswith("#")
            assert len(color) == 7

    def test_format_pct(self):
        assert format_pct(0.123) == "12.3%"
        assert format_pct(0.5, 0) == "50%"

    def test_format_currency(self):
        assert "1,000.0 M$" in format_currency(1000.0)


# ─── Quantile Loss ────────────────────────────────────────────────────────────

class TestQuantileLoss:
    def test_symmetric_at_median(self):
        y = np.array([0.0, 1.0])
        # At q=0.5, quantile loss should be symmetric
        pred_high = quantile_loss(y, np.array([1.0, 1.0]), q=0.5)
        pred_low  = quantile_loss(y, np.array([0.0, 0.0]), q=0.5)
        assert abs(pred_high - pred_low) < 0.01

    def test_perfect_prediction_zero_loss(self):
        y = np.array([0.1, 0.5, 0.9])
        loss = quantile_loss(y, y, q=0.9)
        assert loss == pytest.approx(0.0)


# ─── Portfolio Risk ───────────────────────────────────────────────────────────

class TestPortfolioRisk:
    def test_portfolio_climate_risk(self):
        df = pd.DataFrame({
            "weight": [1.0] * 10,
            "vulnerability_score": np.linspace(0, 1, 10),
        })
        result = portfolio_climate_risk(df)
        assert "weighted_avg_risk" in result
        assert "herfindahl_index" in result
        assert result["n_holdings"] == 10

    def test_physical_loss_ratio(self):
        result = physical_loss_ratio(50.0, 1000.0)
        assert result == pytest.approx(0.05)

    def test_physical_loss_ratio_zero_assets(self):
        result = physical_loss_ratio(50.0, 0.0)
        assert result == 0.0
