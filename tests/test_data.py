"""
Tests for data loading, validation, and preprocessing.
"""
from __future__ import annotations

import pytest
import numpy as np
import pandas as pd

from src.data.preprocessor import Preprocessor, add_derived_features
from src.data.validator import (
    COMPANY_SCHEMA,
    PHYSICAL_RISK_SCHEMA,
    TRANSITION_RISK_SCHEMA,
    DataValidator,
)


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_companies() -> pd.DataFrame:
    return pd.DataFrame({
        "company_id": [f"COMP_{i:04d}" for i in range(50)],
        "sector": (["Energy"] * 15 + ["Materials"] * 10 + ["Financials"] * 10
                   + ["Utilities"] * 8 + ["Real Estate"] * 7),
        "region": (["North America"] * 20 + ["Europe"] * 15 + ["Asia Pacific"] * 15),
        "size_class": ["Mid Cap"] * 50,
        "market_cap_musd": np.random.lognormal(5, 1, 50),
        "revenue_musd": np.random.lognormal(4, 1, 50),
        "total_assets_musd": np.random.lognormal(5, 1, 50),
        "emissions_tco2": np.random.lognormal(7, 1, 50),
        "esg_score": np.random.uniform(30, 90, 50),
        "green_capex_ratio": np.random.uniform(0, 0.3, 50),
        "leverage_ratio": np.random.lognormal(0, 0.5, 50),
        "fiscal_year": 2023,
    })


@pytest.fixture
def sample_physical_risk(sample_companies) -> pd.DataFrame:
    n = len(sample_companies)
    return pd.DataFrame({
        "company_id": sample_companies["company_id"],
        "flood_risk_score": np.random.uniform(0, 1, n),
        "storm_risk_score": np.random.uniform(0, 1, n),
        "wildfire_risk_score": np.random.uniform(0, 1, n),
        "heat_stress_score": np.random.uniform(0, 1, n),
        "sea_level_rise_score": np.random.uniform(0, 1, n),
        "drought_risk_score": np.random.uniform(0, 1, n),
    })


@pytest.fixture
def sample_transition_risk(sample_companies) -> pd.DataFrame:
    n = len(sample_companies)
    return pd.DataFrame({
        "company_id": sample_companies["company_id"],
        "policy_risk_score": np.random.uniform(0, 1, n),
        "technology_risk_score": np.random.uniform(0, 1, n),
        "market_risk_score": np.random.uniform(0, 1, n),
        "reputation_risk_score": np.random.uniform(0, 1, n),
    })


# ─── Validator tests ──────────────────────────────────────────────────────────

class TestDataValidator:
    def test_valid_companies(self, sample_companies):
        validator = DataValidator()
        report = validator.validate(sample_companies, COMPANY_SCHEMA, "companies")
        assert report.passed, report.summary()

    def test_missing_required_column(self, sample_companies):
        validator = DataValidator()
        df = sample_companies.drop(columns=["revenue_musd"])
        report = validator.validate(df, COMPANY_SCHEMA, "companies")
        assert not report.passed
        assert any("revenue_musd" in e for e in report.errors)

    def test_negative_values(self, sample_companies):
        validator = DataValidator()
        df = sample_companies.copy()
        df.loc[0, "revenue_musd"] = -100.0
        report = validator.validate(df, COMPANY_SCHEMA, "companies")
        assert not report.passed

    def test_esg_out_of_range(self, sample_companies):
        validator = DataValidator()
        df = sample_companies.copy()
        df.loc[0, "esg_score"] = 150.0
        report = validator.validate(df, COMPANY_SCHEMA, "companies")
        assert not report.passed

    def test_duplicate_company_id(self, sample_companies):
        validator = DataValidator()
        df = pd.concat([sample_companies, sample_companies.head(1)], ignore_index=True)
        report = validator.validate(df, COMPANY_SCHEMA, "companies")
        assert not report.passed

    def test_infinite_values(self, sample_companies):
        validator = DataValidator()
        df = sample_companies.copy()
        df.loc[0, "revenue_musd"] = np.inf
        report = validator.validate(df, COMPANY_SCHEMA, "companies")
        assert not report.passed

    def test_valid_physical_risk(self, sample_physical_risk):
        validator = DataValidator()
        report = validator.validate(sample_physical_risk, PHYSICAL_RISK_SCHEMA, "physical_risk")
        assert report.passed, report.summary()

    def test_score_above_1(self, sample_physical_risk):
        validator = DataValidator()
        df = sample_physical_risk.copy()
        df.loc[0, "flood_risk_score"] = 1.5
        report = validator.validate(df, PHYSICAL_RISK_SCHEMA, "physical_risk")
        assert not report.passed


# ─── Preprocessor tests ───────────────────────────────────────────────────────

class TestPreprocessor:
    def test_fit_transform_returns_dataframe(self, sample_companies):
        pp = Preprocessor()
        result = pp.fit_transform(sample_companies)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(sample_companies)

    def test_no_missing_values_after_transform(self, sample_companies):
        df = sample_companies.copy()
        df.loc[0, "esg_score"] = np.nan
        df.loc[1, "revenue_musd"] = np.nan
        pp = Preprocessor()
        result = pp.fit_transform(df)
        num_cols = result.select_dtypes(include=[np.number]).columns
        assert result[num_cols].isna().sum().sum() == 0

    def test_transform_requires_fit(self, sample_companies):
        pp = Preprocessor()
        with pytest.raises(RuntimeError):
            pp.transform(sample_companies)

    def test_no_duplicates_after_transform(self, sample_companies):
        df = pd.concat([sample_companies, sample_companies.head(5)], ignore_index=True)
        pp = Preprocessor()
        result = pp.fit_transform(df)
        assert len(result) == len(sample_companies)

    def test_derived_features(self, sample_companies):
        result = add_derived_features(sample_companies)
        assert "carbon_intensity" in result.columns
        assert "asset_turnover" in result.columns
        assert (result["carbon_intensity"] >= 0).all()


# ─── Integration test ─────────────────────────────────────────────────────────

class TestDataIntegration:
    def test_merge_all(self, sample_companies, sample_physical_risk, sample_transition_risk):
        from src.data.loader import DataLoader
        loader = DataLoader()
        datasets = {
            "companies": sample_companies,
            "physical_risk": sample_physical_risk,
            "transition_risk": sample_transition_risk,
        }
        merged = loader.merge_all(datasets)
        assert len(merged) == len(sample_companies)
        assert "flood_risk_score" in merged.columns
        assert "policy_risk_score" in merged.columns
