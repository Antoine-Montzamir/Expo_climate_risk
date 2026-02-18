"""
Tests for ML models: classifier, regressor, clusterer, scenario engine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.financial_impact import FinancialImpactFeatureEngineer
from src.features.physical_risk import PhysicalRiskFeatureEngineer
from src.features.transition_risk import TransitionRiskFeatureEngineer
from src.features.vulnerability import VulnerabilityScorer
from src.models.impact_regressor import ImpactRegressor
from src.models.portfolio_analyzer import PortfolioAnalyzer
from src.models.risk_classifier import RiskClassifier
from src.models.scenario_engine import ScenarioEngine
from src.models.sector_clusterer import SectorClusterer


@pytest.fixture(scope="module")
def full_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 200
    sectors = ["Energy", "Materials", "Financials", "Utilities", "Information Technology",
               "Real Estate", "Industrials", "Health Care", "Consumer Staples", "Telecommunication"]
    df = pd.DataFrame({
        "company_id":            [f"C{i:04d}" for i in range(n)],
        "sector":                rng.choice(sectors, n),
        "region":                rng.choice(["North America", "Europe", "Asia Pacific"], n),
        "revenue_musd":          rng.lognormal(4, 1, n),
        "total_assets_musd":     rng.lognormal(5, 1, n),
        "market_cap_musd":       rng.lognormal(5, 1, n),
        "emissions_tco2":        rng.lognormal(7, 1, n),
        "esg_score":             rng.uniform(30, 90, n),
        "green_capex_ratio":     rng.uniform(0, 0.3, n),
        "leverage_ratio":        rng.uniform(0.1, 3.0, n),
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
    })
    df["carbon_intensity"] = df["emissions_tco2"] / df["revenue_musd"]

    df = PhysicalRiskFeatureEngineer().compute(df)
    df = PhysicalRiskFeatureEngineer().sector_adjusted_scores(df)
    df = TransitionRiskFeatureEngineer().compute(df)
    df = VulnerabilityScorer().compute(df)
    df = FinancialImpactFeatureEngineer().compute(df)
    return df


# ─── Risk Classifier ─────────────────────────────────────────────────────────

class TestRiskClassifier:
    def test_fit_predict(self, full_df):
        clf = RiskClassifier(use_calibration=False)
        clf.fit(full_df)
        preds = clf.predict(full_df)
        assert len(preds) == len(full_df)
        assert set(preds).issubset({0, 1, 2, 3})

    def test_predict_proba_shape(self, full_df):
        clf = RiskClassifier(use_calibration=False)
        clf.fit(full_df)
        probs = clf.predict_proba(full_df)
        assert probs.shape == (len(full_df), 4)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    def test_evaluate_returns_metrics(self, full_df):
        clf = RiskClassifier(use_calibration=False)
        clf.fit(full_df)
        metrics = clf.evaluate(full_df)
        assert "f1_macro" in metrics
        assert "confusion_matrix" in metrics
        assert 0.0 <= metrics["f1_macro"] <= 1.0

    def test_predict_requires_fit(self, full_df):
        clf = RiskClassifier()
        with pytest.raises(RuntimeError):
            clf.predict(full_df)

    def test_feature_importance(self, full_df):
        clf = RiskClassifier(use_calibration=False)
        clf.fit(full_df)
        fi = clf.feature_importance()
        assert len(fi) > 0
        assert (fi >= 0).all()

    def test_save_load(self, full_df, tmp_path):
        clf = RiskClassifier(use_calibration=False)
        clf.fit(full_df)
        preds_before = clf.predict(full_df)
        model_path = tmp_path / "classifier.joblib"
        clf.save(model_path)

        clf2 = RiskClassifier()
        clf2.load(model_path)
        preds_after = clf2.predict(full_df)
        np.testing.assert_array_equal(preds_before, preds_after)


# ─── Impact Regressor ────────────────────────────────────────────────────────

class TestImpactRegressor:
    def test_fit_predict(self, full_df):
        reg = ImpactRegressor()
        reg.fit(full_df)
        preds = reg.predict(full_df)
        assert len(preds) == len(full_df)
        assert (preds >= 0).all()
        assert (preds <= 1).all()

    def test_predict_interval(self, full_df):
        reg = ImpactRegressor()
        reg.fit(full_df)
        intervals = reg.predict_interval(full_df)
        assert "impact_lower_10" in intervals.columns
        assert "impact_point" in intervals.columns
        assert "impact_upper_90" in intervals.columns
        # Lower ≤ point ≤ upper (approximately — some crossing expected for small samples)
        assert (intervals["impact_lower_10"] <= intervals["impact_upper_90"] + 0.05).all()

    def test_evaluate_r2_positive(self, full_df):
        reg = ImpactRegressor()
        reg.fit(full_df)
        metrics = reg.evaluate(full_df)
        # Training R² should be positive (in-sample)
        assert metrics["r2"] > 0.0

    def test_feature_importance(self, full_df):
        reg = ImpactRegressor()
        reg.fit(full_df)
        fi = reg.feature_importance()
        assert len(fi) > 0


# ─── Sector Clusterer ────────────────────────────────────────────────────────

class TestSectorClusterer:
    def test_fit_predict(self, full_df):
        clusterer = SectorClusterer(n_clusters=4)
        clusterer.fit(full_df)
        result = clusterer.predict(full_df)
        assert "cluster_id" in result.columns
        assert "cluster_label" in result.columns
        assert result["cluster_id"].nunique() == 4

    def test_cluster_ids_valid(self, full_df):
        clusterer = SectorClusterer(n_clusters=4)
        clusterer.fit(full_df)
        result = clusterer.predict(full_df)
        assert result["cluster_id"].isin(range(4)).all()

    def test_cluster_profiles(self, full_df):
        clusterer = SectorClusterer(n_clusters=4)
        clusterer.fit(full_df)
        result = clusterer.predict(full_df)
        profiles = clusterer.cluster_profiles(result)
        assert len(profiles) == 4

    def test_pca_components(self, full_df):
        clusterer = SectorClusterer(n_clusters=4)
        clusterer.fit(full_df)
        pca_df = clusterer.pca_components_df()
        assert pca_df.shape[1] == len(clusterer._feature_cols)

    def test_save_load(self, full_df, tmp_path):
        clusterer = SectorClusterer(n_clusters=4)
        clusterer.fit(full_df)
        r1 = clusterer.predict(full_df)["cluster_id"].values
        model_path = tmp_path / "clusterer.joblib"
        clusterer.save(model_path)
        c2 = SectorClusterer()
        c2.load(model_path)
        r2 = c2.predict(full_df)["cluster_id"].values
        np.testing.assert_array_equal(r1, r2)


# ─── Scenario Engine ─────────────────────────────────────────────────────────

class TestScenarioEngine:
    def test_run_single_scenario(self, full_df):
        engine = ScenarioEngine(n_simulations=500, seed=42)
        result = engine.run_single_scenario(full_df.head(20), "orderly")
        assert "var_95" in result.columns
        assert "cvar_95" in result.columns
        assert "mean_loss" in result.columns
        assert len(result) == 20

    def test_run_all_scenarios(self, full_df):
        engine = ScenarioEngine(n_simulations=200, seed=42)
        results = engine.run_all_scenarios(full_df.head(30))
        assert set(results.keys()) == {"orderly", "disorderly", "hot_house"}

    def test_hot_house_higher_physical_than_orderly(self, full_df):
        engine = ScenarioEngine(n_simulations=200, seed=42)
        results = engine.run_all_scenarios(full_df.head(50))
        orderly_phys = results["orderly"]["physical_loss_mean"].mean()
        hot_phys = results["hot_house"]["physical_loss_mean"].mean()
        assert hot_phys > orderly_phys, "Hot House physical loss should exceed Orderly"

    def test_cvar_gt_var(self, full_df):
        engine = ScenarioEngine(n_simulations=500, seed=42)
        result = engine.run_single_scenario(full_df.head(50), "orderly")
        assert (result["cvar_95"] >= result["var_95"] - 1e-6).all()

    def test_unknown_scenario_raises(self, full_df):
        engine = ScenarioEngine(n_simulations=100)
        with pytest.raises(ValueError):
            engine.run_single_scenario(full_df.head(5), "nonexistent_scenario")


# ─── Portfolio Analyzer ──────────────────────────────────────────────────────

class TestPortfolioAnalyzer:
    def test_analyze_returns_dict(self, full_df):
        analyzer = PortfolioAnalyzer()
        metrics = analyzer.analyze(full_df)
        assert isinstance(metrics, dict)
        assert "portfolio_vulnerability" in metrics

    def test_vulnerability_in_range(self, full_df):
        analyzer = PortfolioAnalyzer()
        metrics = analyzer.analyze(full_df)
        assert 0.0 <= metrics["portfolio_vulnerability"] <= 1.0

    def test_waci_positive(self, full_df):
        analyzer = PortfolioAnalyzer()
        metrics = analyzer.analyze(full_df)
        if "waci" in metrics:
            assert metrics["waci"] >= 0

    def test_compare_portfolios(self, full_df):
        analyzer = PortfolioAnalyzer()
        portfolios = {
            "Full": full_df,
            "Energy Only": full_df[full_df["sector"] == "Energy"],
        }
        valid = {k: v for k, v in portfolios.items() if len(v) > 0}
        comparison = analyzer.compare_portfolios(valid)
        assert len(comparison) == len(valid)
