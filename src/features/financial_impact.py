"""
Financial Impact Feature Engineering

Translates climate risk scores into financial impact estimates:
- Revenue impact (% of annual revenue)
- Asset impairment risk
- Insurance cost adjustment
- Credit rating pressure

Methods:
- Multiplicative damage functions (Burke et al., 2015)
- Carbon pricing pass-through models
- Stranded asset NPV reduction (Carbon Tracker methodology)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import get_config
from src.utils.helpers import get_logger

logger = get_logger(__name__)

# Sector-level damage function parameters (from literature)
# Based on approximations of DICE model and sector-specific studies
_SECTOR_DAMAGE_PARAMS = {
    "Energy":                  {"alpha": 0.025, "beta": 0.018},
    "Materials":               {"alpha": 0.018, "beta": 0.012},
    "Industrials":             {"alpha": 0.015, "beta": 0.010},
    "Utilities":               {"alpha": 0.022, "beta": 0.016},
    "Financials":              {"alpha": 0.008, "beta": 0.020},
    "Real Estate":             {"alpha": 0.030, "beta": 0.015},
    "Information Technology":  {"alpha": 0.005, "beta": 0.008},
    "Health Care":             {"alpha": 0.006, "beta": 0.007},
    "Consumer Staples":        {"alpha": 0.012, "beta": 0.010},
    "Telecommunication":       {"alpha": 0.007, "beta": 0.006},
}
_DEFAULT_DAMAGE = {"alpha": 0.015, "beta": 0.012}


class FinancialImpactFeatureEngineer:
    """
    Computes financial impact estimates from risk scores and financial data.

    Required columns:
        vulnerability_score, physical_risk_total, transition_risk_total,
        revenue_musd, total_assets_musd

    Optional:
        sector, carbon_intensity, emissions_tco2
    """

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add financial impact feature columns.

        New columns:
            physical_damage_pct      — expected physical damage / revenue
            transition_cost_pct      — expected transition cost / revenue
            total_impact_pct         — total expected financial impact / revenue
            physical_damage_musd     — absolute physical damage (M$)
            transition_cost_musd     — absolute transition cost (M$)
            total_impact_musd        — total impact (M$)
            asset_impairment_pct     — expected asset impairment / total assets
        """
        df = df.copy()
        df = self._compute_physical_damage(df)
        df = self._compute_transition_cost(df)
        df["total_impact_pct"] = (
            df["physical_damage_pct"] + df["transition_cost_pct"]
        ).clip(0, 1)

        # Absolute values
        for col_pct, col_abs, base_col in [
            ("physical_damage_pct", "physical_damage_musd", "revenue_musd"),
            ("transition_cost_pct", "transition_cost_musd", "revenue_musd"),
            ("total_impact_pct",    "total_impact_musd",    "revenue_musd"),
        ]:
            if base_col in df.columns:
                df[col_abs] = df[col_pct] * df[base_col]

        df = self._compute_asset_impairment(df)
        logger.info(
            f"Financial impact computed. Mean total impact: "
            f"{df['total_impact_pct'].mean():.2%}"
        )
        return df

    # ─── Private ─────────────────────────────────────────────────────────────

    def _compute_physical_damage(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Physical damage function: D(r) = α · r + β · r²
        where r = physical_risk_total ∈ [0,1],
        α, β are sector-specific parameters.
        """
        alphas, betas = [], []
        if "sector" in df.columns:
            for sec in df["sector"]:
                params = _SECTOR_DAMAGE_PARAMS.get(sec, _DEFAULT_DAMAGE)
                alphas.append(params["alpha"])
                betas.append(params["beta"])
        else:
            alphas = [_DEFAULT_DAMAGE["alpha"]] * len(df)
            betas = [_DEFAULT_DAMAGE["beta"]] * len(df)

        alpha = np.array(alphas)
        beta = np.array(betas)
        r = df["physical_risk_total"].values

        df["physical_damage_pct"] = (alpha * r + beta * r**2).clip(0, 0.50)
        return df

    def _compute_transition_cost(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transition cost estimation:
        - Carbon price pass-through
        - Capex for decarbonisation
        - Revenue loss from demand shift

        Simplified linear model calibrated to NGFS transition cost estimates.
        """
        t = df["transition_risk_total"].values
        # Base transition cost ≈ 1-8% of revenue, scaling with transition score
        base_cost = 0.01 + 0.07 * t

        # If carbon intensity available, add carbon price pass-through
        if "carbon_intensity" in df.columns and "revenue_musd" in df.columns:
            # Assumed $50/tCO2 current effective price
            carbon_price = 50.0
            carbon_cost_pct = (
                df["carbon_intensity"].values * carbon_price / 1_000_000
            )
            df["transition_cost_pct"] = (base_cost + carbon_cost_pct).clip(0, 0.40)
        else:
            df["transition_cost_pct"] = base_cost.clip(0, 0.40)
        return df

    def _compute_asset_impairment(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Asset impairment = stranded_asset_exposure × expected_stranding_rate.
        Stranding rate scales with transition risk.
        """
        t = df["transition_risk_total"].values
        stranding_rate = 0.05 + 0.25 * t  # 5-30% of exposed assets

        if "stranded_asset_exposure" in df.columns:
            exposure = df["stranded_asset_exposure"].values
        else:
            exposure = t  # use transition risk as proxy

        df["asset_impairment_pct"] = (exposure * stranding_rate).clip(0, 0.40)
        return df

    def scenario_impact(
        self,
        df: pd.DataFrame,
        scenario_name: str,
        physical_multiplier: float,
        transition_multiplier: float,
    ) -> pd.DataFrame:
        """
        Apply scenario-specific multipliers to financial impact estimates.

        Physical damage scales with warming (physical_multiplier).
        Transition costs scale with policy stringency (transition_multiplier).
        """
        df = df.copy()
        df[f"physical_damage_pct_{scenario_name}"] = (
            df["physical_damage_pct"] * physical_multiplier
        ).clip(0, 1)
        df[f"transition_cost_pct_{scenario_name}"] = (
            df["transition_cost_pct"] * transition_multiplier
        ).clip(0, 1)
        df[f"total_impact_pct_{scenario_name}"] = (
            df[f"physical_damage_pct_{scenario_name}"]
            + df[f"transition_cost_pct_{scenario_name}"]
        ).clip(0, 1)
        if "revenue_musd" in df.columns:
            df[f"total_impact_musd_{scenario_name}"] = (
                df[f"total_impact_pct_{scenario_name}"] * df["revenue_musd"]
            )
        return df
