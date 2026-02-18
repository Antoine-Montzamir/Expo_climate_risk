"""
Transition Risk Feature Engineering

Computes scores for climate transition risks:
- Policy & Legal: carbon pricing, regulatory stringency, litigation
- Technology: stranded assets, fossil fuel dependency, green capex gap
- Market: demand shift, commodity price, competitiveness
- Reputation: ESG controversies, greenwashing exposure

All scores normalised to [0, 1].

Methodology:
- TCFD Transition Risk guidance
- NGFS climate scenarios
- Carbon Tracker methodology for stranded assets
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import get_config
from src.utils.helpers import get_logger

logger = get_logger(__name__)


class TransitionRiskFeatureEngineer:
    """
    Computes transition risk scores from raw policy / market indicators.

    Input columns expected:
        policy_risk_score, technology_risk_score,
        market_risk_score, reputation_risk_score

    Optional enrichment columns:
        carbon_price_exposure, fossil_asset_ratio, esg_score,
        green_capex_ratio, policy_stringency
    """

    def __init__(self):
        cfg = get_config()
        self.weights = cfg["transition_risk"]["weights"]

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add transition risk score column to df.

        New columns:
            transition_risk_total       — weighted transition risk score
            carbon_price_impact         — estimated carbon price impact (if data available)
            stranded_asset_exposure     — stranded asset exposure score
        """
        df = df.copy()
        df = self._validate_inputs(df)
        df["transition_risk_total"] = self._compute_total(df)
        df = self._enrich_with_carbon_price(df)
        df = self._compute_stranded_asset_exposure(df)
        logger.info(
            f"Transition risk computed. Mean total={df['transition_risk_total'].mean():.3f}"
        )
        return df

    # ─── Private ─────────────────────────────────────────────────────────────

    def _compute_total(self, df: pd.DataFrame) -> pd.Series:
        w = self.weights
        return (
            w["policy"] * df["policy_risk_score"]
            + w["technology"] * df["technology_risk_score"]
            + w["market"] * df["market_risk_score"]
            + w["reputation"] * df["reputation_risk_score"]
        ).clip(0, 1)

    def _enrich_with_carbon_price(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Estimate revenue impact of carbon pricing.
        Impact (%) = carbon_intensity × carbon_price / 1000
        where carbon_intensity is tCO2/$M revenue.
        """
        if "carbon_intensity" in df.columns:
            # Assume current effective carbon price ~$50/tCO2
            carbon_price = 50.0
            df["carbon_price_impact_pct"] = (
                df["carbon_intensity"] * carbon_price / 1_000_000
            ).clip(0, 0.5)
        return df

    def _compute_stranded_asset_exposure(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Proxy for stranded asset risk using fossil_asset_ratio.
        If not available, use technology_risk_score as proxy.
        """
        if "fossil_asset_ratio" in df.columns:
            df["stranded_asset_exposure"] = df["fossil_asset_ratio"].clip(0, 1)
        else:
            df["stranded_asset_exposure"] = df["technology_risk_score"].clip(0, 1)
        return df

    def _validate_inputs(self, df: pd.DataFrame) -> pd.DataFrame:
        required = [
            "policy_risk_score", "technology_risk_score",
            "market_risk_score", "reputation_risk_score",
        ]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing transition risk columns: {missing}")
        df[required] = df[required].clip(0, 1)
        return df

    def carbon_price_scenario(
        self,
        df: pd.DataFrame,
        carbon_price: float,
        scenario_name: str = "custom",
    ) -> pd.DataFrame:
        """
        Recompute policy risk and carbon impact for a given carbon price.

        policy_risk_score is adjusted upward as carbon price increases.
        """
        df = df.copy()
        # Normalise carbon price to [0, 1] range (max assumed $600/tCO2)
        price_normalised = min(carbon_price / 600.0, 1.0)
        if "sector" in df.columns:
            cfg = get_config()
            sector_carbon = {s["name"]: s["carbon_intensity"] for s in cfg["sectors"]}
            sector_sensitivity = df["sector"].map(sector_carbon).fillna(0.5)
        else:
            sector_sensitivity = pd.Series(0.5, index=df.index)

        df[f"policy_risk_{scenario_name}"] = (
            df["policy_risk_score"] * (1 + price_normalised * sector_sensitivity)
        ).clip(0, 1)

        if "carbon_intensity" in df.columns:
            df[f"carbon_price_impact_{scenario_name}_pct"] = (
                df["carbon_intensity"] * carbon_price / 1_000_000
            ).clip(0, 0.5)
        return df

    def esg_adjusted_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Reduce transition risk for companies with high ESG scores.
        ESG score [0, 100] → adaptive capacity component.
        """
        df = df.copy()
        if "esg_score" in df.columns:
            esg_normalised = (df["esg_score"] / 100.0).clip(0, 1)
            # High ESG reduces reputation and partially policy risk
            df["transition_risk_esg_adjusted"] = (
                df["transition_risk_total"] * (1 - 0.2 * esg_normalised)
            ).clip(0, 1)
        return df
