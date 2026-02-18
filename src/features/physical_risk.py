"""
Physical Risk Feature Engineering

Computes scores for acute and chronic physical climate risks:
- Acute: flood, tropical storm, wildfire
- Chronic: heat stress, sea level rise, drought

All scores are normalised to [0, 1].

Methodology references:
- TCFD Physical Risk guidance (2021)
- JRC Global Flood Risk Assessment
- NOAA Storm data
- IPCC AR6 WG1 Chapter 11-12
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import get_config
from src.utils.helpers import get_logger, normalise_0_1

logger = get_logger(__name__)


class PhysicalRiskFeatureEngineer:
    """
    Computes physical risk scores from raw hazard indicators.

    Input columns expected in `df`:
        flood_risk_score, storm_risk_score, wildfire_risk_score,
        heat_stress_score, sea_level_rise_score, drought_risk_score
    """

    def __init__(self):
        cfg = get_config()
        prisk = cfg["physical_risk"]
        self.acute_weights = prisk["weights"]["acute"]
        self.chronic_weights = prisk["weights"]["chronic"]
        self.w_acute = prisk["acute_weight"]
        self.w_chronic = prisk["chronic_weight"]

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add physical risk score columns to df.

        New columns added:
            acute_physical_risk      — weighted acute hazard score
            chronic_physical_risk    — weighted chronic hazard score
            physical_risk_total      — combined physical risk score
        """
        df = df.copy()
        df = self._validate_inputs(df)
        df["acute_physical_risk"] = self._compute_acute(df)
        df["chronic_physical_risk"] = self._compute_chronic(df)
        df["physical_risk_total"] = (
            self.w_acute * df["acute_physical_risk"]
            + self.w_chronic * df["chronic_physical_risk"]
        ).clip(0, 1)
        logger.info(
            f"Physical risk computed. Mean total={df['physical_risk_total'].mean():.3f}"
        )
        return df

    # ─── Private ─────────────────────────────────────────────────────────────

    def _compute_acute(self, df: pd.DataFrame) -> pd.Series:
        """Weighted sum of acute hazard scores."""
        w = self.acute_weights
        return (
            w["flood"] * df["flood_risk_score"]
            + w["storm"] * df["storm_risk_score"]
            + w["wildfire"] * df["wildfire_risk_score"]
        ).clip(0, 1)

    def _compute_chronic(self, df: pd.DataFrame) -> pd.Series:
        """Weighted sum of chronic hazard scores."""
        w = self.chronic_weights
        return (
            w["heat_stress"] * df["heat_stress_score"]
            + w["sea_level_rise"] * df["sea_level_rise_score"]
            + w["drought"] * df["drought_risk_score"]
        ).clip(0, 1)

    def _validate_inputs(self, df: pd.DataFrame) -> pd.DataFrame:
        required = [
            "flood_risk_score", "storm_risk_score", "wildfire_risk_score",
            "heat_stress_score", "sea_level_rise_score", "drought_risk_score",
        ]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing physical risk columns: {missing}")
        # Clip to [0, 1] in case of upstream issues
        df[required] = df[required].clip(0, 1)
        return df

    def sector_adjusted_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply sector-specific physical sensitivity multipliers.

        Sectors more exposed to supply chain disruptions (e.g. food, materials)
        receive higher sensitivity weights on chronic risk.
        """
        cfg = get_config()
        sector_map = {s["name"]: s["physical_sensitivity"] for s in cfg["sectors"]}
        df = df.copy()
        if "sector" not in df.columns:
            return df
        sensitivity = df["sector"].map(sector_map).fillna(0.5)
        df["physical_risk_adjusted"] = (
            df["physical_risk_total"] * (0.5 + 0.5 * sensitivity)
        ).clip(0, 1)
        return df

    @staticmethod
    def temperature_scenario_adjustment(
        scores: pd.Series,
        delta_temp: float,
        reference_temp: float = 1.5,
    ) -> pd.Series:
        """
        Scale physical risk scores for a given temperature scenario.

        Physical damages scale approximately quadratically with warming
        beyond 1.5°C (Burke et al., 2015; IPCC AR6).

        Parameters
        ----------
        scores : base physical risk scores [0, 1]
        delta_temp : temperature change (°C) in the scenario
        reference_temp : reference temperature (default 1.5°C)
        """
        factor = 1.0 + 0.4 * max(0.0, (delta_temp - reference_temp) ** 1.5)
        return (scores * factor).clip(0, 1)
