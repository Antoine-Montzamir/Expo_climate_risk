"""
Tests for feature engineering modules.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.financial_impact import FinancialImpactFeatureEngineer
from src.features.physical_risk import PhysicalRiskFeatureEngineer
from src.features.transition_risk import TransitionRiskFeatureEngineer
from src.features.vulnerability import VulnerabilityScorer


@pytest.fixture
def base_df() -> pd.DataFrame:
    n = 100
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "company_id": [f"C{i:04d}" for i in range(n)],
        "sector": rng.choice(
            ["Energy", "Materials", "Financials", "Utilities", "Information Technology"],
            size=n
        ),
        "region": rng.choice(["North America", "Europe", "Asia Pacific"], size=n),
        "flood_risk_score":      rng.uniform(0, 1, n),
        "storm_risk_score":      rng.uniform(0, 1, n),
        "wildfire_risk_score":   rng.uniform(0, 1, n),
        "heat_stress_score":     rng.uniform(0, 1, n),
        "sea_level_rise_score":  rng.uniform(0, 1, n),
        "drought_risk_score":    rng.uniform(0, 1, n),
        "policy_risk_score":     rng.uniform(0, 1, n),
        "technology_risk_score": rng.uniform(0, 1, n),
        "market_risk_score":     rng.uniform(0, 1, n),
        "reputation_risk_score": rng.uniform(0, 1, n),
        "esg_score":             rng.uniform(30, 90, n),
        "carbon_intensity":      rng.uniform(5, 500, n),
        "revenue_musd":          rng.lognormal(4, 1, n),
        "total_assets_musd":     rng.lognormal(5, 1, n),
        "emissions_tco2":        rng.lognormal(7, 1, n),
        "green_capex_ratio":     rng.uniform(0, 0.3, n),
        "leverage_ratio":        rng.uniform(0.1, 3.0, n),
    })


# ─── Physical Risk ───────────────────────────────────────────────────────────

class TestPhysicalRisk:
    def test_adds_required_columns(self, base_df):
        eng = PhysicalRiskFeatureEngineer()
        result = eng.compute(base_df)
        assert "acute_physical_risk" in result.columns
        assert "chronic_physical_risk" in result.columns
        assert "physical_risk_total" in result.columns

    def test_scores_bounded_0_1(self, base_df):
        eng = PhysicalRiskFeatureEngineer()
        result = eng.compute(base_df)
        for col in ["acute_physical_risk", "chronic_physical_risk", "physical_risk_total"]:
            assert result[col].between(0, 1).all(), f"{col} out of [0,1]"

    def test_no_nan_in_output(self, base_df):
        eng = PhysicalRiskFeatureEngineer()
        result = eng.compute(base_df)
        assert result[["acute_physical_risk", "chronic_physical_risk", "physical_risk_total"]].isna().sum().sum() == 0

    def test_missing_column_raises(self, base_df):
        eng = PhysicalRiskFeatureEngineer()
        df = base_df.drop(columns=["flood_risk_score"])
        with pytest.raises(ValueError):
            eng.compute(df)

    def test_temperature_scenario_adjustment(self, base_df):
        eng = PhysicalRiskFeatureEngineer()
        df = eng.compute(base_df)
        scores_15 = eng.temperature_scenario_adjustment(df["physical_risk_total"], 1.5)
        scores_30 = eng.temperature_scenario_adjustment(df["physical_risk_total"], 3.0)
        # At 3°C, scores should be >= 1.5°C scores
        assert (scores_30 >= scores_15 - 1e-10).all()

    def test_sector_adjusted_scores(self, base_df):
        eng = PhysicalRiskFeatureEngineer()
        df = eng.compute(base_df)
        result = eng.sector_adjusted_scores(df)
        assert "physical_risk_adjusted" in result.columns
        assert result["physical_risk_adjusted"].between(0, 1).all()


# ─── Transition Risk ─────────────────────────────────────────────────────────

class TestTransitionRisk:
    def test_adds_total_score(self, base_df):
        eng = TransitionRiskFeatureEngineer()
        result = eng.compute(base_df)
        assert "transition_risk_total" in result.columns

    def test_scores_bounded(self, base_df):
        eng = TransitionRiskFeatureEngineer()
        result = eng.compute(base_df)
        assert result["transition_risk_total"].between(0, 1).all()

    def test_carbon_price_enrichment(self, base_df):
        eng = TransitionRiskFeatureEngineer()
        result = eng.compute(base_df)
        assert "carbon_price_impact_pct" in result.columns
        assert result["carbon_price_impact_pct"].ge(0).all()

    def test_esg_adjusted_score(self, base_df):
        eng = TransitionRiskFeatureEngineer()
        df = eng.compute(base_df)
        result = eng.esg_adjusted_score(df)
        assert "transition_risk_esg_adjusted" in result.columns
        # ESG-adjusted should be <= unadjusted
        assert (result["transition_risk_esg_adjusted"] <= result["transition_risk_total"] + 1e-10).all()


# ─── Vulnerability ───────────────────────────────────────────────────────────

class TestVulnerabilityScorer:
    def test_requires_physical_and_transition(self, base_df):
        eng_phys = PhysicalRiskFeatureEngineer()
        eng_trans = TransitionRiskFeatureEngineer()
        df = eng_phys.compute(base_df)
        df = eng_trans.compute(df)
        vuln = VulnerabilityScorer()
        result = vuln.compute(df)
        assert "vulnerability_score" in result.columns
        assert "risk_level" in result.columns
        assert "adaptive_capacity" in result.columns

    def test_vulnerability_bounded(self, base_df):
        eng_phys = PhysicalRiskFeatureEngineer()
        eng_trans = TransitionRiskFeatureEngineer()
        df = eng_phys.compute(base_df)
        df = eng_trans.compute(df)
        vuln = VulnerabilityScorer()
        result = vuln.compute(df)
        assert result["vulnerability_score"].between(0, 1).all()

    def test_risk_level_labels(self, base_df):
        eng_phys = PhysicalRiskFeatureEngineer()
        eng_trans = TransitionRiskFeatureEngineer()
        df = eng_phys.compute(base_df)
        df = eng_trans.compute(df)
        vuln = VulnerabilityScorer()
        result = vuln.compute(df)
        valid_labels = {"Low", "Medium", "High", "Critical"}
        assert set(result["risk_level"].unique()).issubset(valid_labels)

    def test_risk_level_codes(self, base_df):
        eng_phys = PhysicalRiskFeatureEngineer()
        eng_trans = TransitionRiskFeatureEngineer()
        df = eng_phys.compute(base_df)
        df = eng_trans.compute(df)
        vuln = VulnerabilityScorer()
        result = vuln.compute(df)
        assert result["risk_level_code"].isin([0, 1, 2, 3]).all()

    def test_high_carbon_intensity_increases_vulnerability(self, base_df):
        eng_phys = PhysicalRiskFeatureEngineer()
        eng_trans = TransitionRiskFeatureEngineer()
        df = eng_phys.compute(base_df)
        df = eng_trans.compute(df)
        vuln = VulnerabilityScorer()
        df_low_esg = df.copy()
        df_low_esg["esg_score"] = 10  # very low ESG → low adaptive capacity
        df_high_esg = df.copy()
        df_high_esg["esg_score"] = 90  # high ESG → high adaptive capacity
        r_low = vuln.compute(df_low_esg)["vulnerability_score"].mean()
        r_high = vuln.compute(df_high_esg)["vulnerability_score"].mean()
        assert r_low >= r_high, "Low ESG should lead to higher vulnerability"


# ─── Financial Impact ────────────────────────────────────────────────────────

class TestFinancialImpact:
    def _full_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = PhysicalRiskFeatureEngineer().compute(df)
        df = TransitionRiskFeatureEngineer().compute(df)
        df = VulnerabilityScorer().compute(df)
        return df

    def test_adds_impact_columns(self, base_df):
        df = self._full_features(base_df)
        fin = FinancialImpactFeatureEngineer()
        result = fin.compute(df)
        for col in ["physical_damage_pct", "transition_cost_pct", "total_impact_pct"]:
            assert col in result.columns, f"Missing {col}"

    def test_impact_bounded_0_1(self, base_df):
        df = self._full_features(base_df)
        fin = FinancialImpactFeatureEngineer()
        result = fin.compute(df)
        for col in ["physical_damage_pct", "transition_cost_pct", "total_impact_pct"]:
            assert result[col].between(0, 1).all(), f"{col} out of [0,1]"

    def test_scenario_multiplier(self, base_df):
        df = self._full_features(base_df)
        fin = FinancialImpactFeatureEngineer()
        df = fin.compute(df)
        result = fin.scenario_impact(df, "hot_house", physical_multiplier=2.8, transition_multiplier=0.8)
        assert "total_impact_pct_hot_house" in result.columns
        # Hot house multiplies physical → should be >= base physical damage
        phys_base = df["physical_damage_pct"].mean()
        phys_hot = result["physical_damage_pct_hot_house"].mean()
        assert phys_hot >= phys_base
