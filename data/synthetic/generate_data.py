"""
Synthetic Data Generator

Generates realistic corporate climate risk datasets for 1000 companies.

Data generated:
1. companies.parquet       — Corporate fundamentals + ESG
2. physical_risk.parquet   — Physical hazard indicators (6 components)
3. transition_risk.parquet — Transition risk indicators (4 components)

Design principles:
- Sector-correlated risk profiles (Energy → high transition risk)
- Regional physical risk gradients (Asia Pacific → higher physical)
- Realistic financial distributions (log-normal for revenue/market cap)
- Label noise to make classification non-trivial
- Reproducible with fixed random seed
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Allow running directly without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config import get_config

cfg = get_config()
rng = np.random.default_rng(cfg["data"]["random_seed"])

OUTPUT_DIR = Path(__file__).parent
N = cfg["data"]["n_companies"]

SECTORS = [s["name"] for s in cfg["sectors"]]
REGIONS = [r["name"] for r in cfg["regions"]]
SIZE_CLASSES = ["Small Cap", "Mid Cap", "Large Cap"]

# Sector parameters
_SECTOR_PARAMS = {s["name"]: s for s in cfg["sectors"]}
_REGION_PARAMS = {r["name"]: r for r in cfg["regions"]}


def _sector_weights() -> np.ndarray:
    """Non-uniform sector distribution (Energy + Industrials overrepresented)."""
    weights = np.array([0.15, 0.12, 0.15, 0.10, 0.12, 0.08, 0.10, 0.08, 0.06, 0.04])
    return weights / weights.sum()


def generate_companies() -> pd.DataFrame:
    """Generate corporate fundamentals."""
    print(f"Generating {N} companies...")
    sectors = rng.choice(SECTORS, size=N, p=_sector_weights())
    regions = rng.choice(REGIONS, size=N)
    sizes = rng.choice(SIZE_CLASSES, size=N, p=[0.45, 0.35, 0.20])

    # Revenue: log-normal, size-dependent
    size_mu = {"Small Cap": 3.5, "Mid Cap": 5.0, "Large Cap": 7.5}
    revenue = np.array([
        np.exp(rng.normal(size_mu[s], 1.2)) for s in sizes
    ])

    total_assets = revenue * rng.uniform(0.8, 3.5, size=N)
    market_cap = revenue * rng.uniform(0.5, 4.0, size=N)

    # Carbon intensity: sector-dependent
    base_ci = np.array([_SECTOR_PARAMS[s]["carbon_intensity"] for s in sectors])
    emissions_per_mrev = base_ci * rng.lognormal(0, 0.4, N) * 500  # tCO2/$M
    emissions_tco2 = emissions_per_mrev * revenue

    # ESG score: inversely correlated with carbon intensity, with noise
    esg_base = 100 * (1 - 0.7 * base_ci) + rng.normal(0, 10, N)
    esg_score = esg_base.clip(20, 95)

    # Green capex ratio: correlated with ESG
    green_capex_ratio = (esg_score / 100 * 0.3 + rng.uniform(0, 0.1, N)).clip(0, 0.5)

    # Leverage ratio
    leverage = rng.lognormal(0, 0.5, N).clip(0.1, 5.0)

    company_ids = [f"COMP_{i:04d}" for i in range(1, N + 1)]
    names = [f"{sectors[i].split()[0]}Corp_{i:04d}" for i in range(N)]

    df = pd.DataFrame({
        "company_id": company_ids,
        "name": names,
        "sector": sectors,
        "region": regions,
        "size_class": sizes,
        "fiscal_year": 2023,
        "market_cap_musd": market_cap.round(2),
        "revenue_musd": revenue.round(2),
        "total_assets_musd": total_assets.round(2),
        "emissions_tco2": emissions_tco2.round(0),
        "esg_score": esg_score.round(1),
        "green_capex_ratio": green_capex_ratio.round(4),
        "leverage_ratio": leverage.round(3),
        "carbon_intensity": (emissions_tco2 / revenue).round(2),
        "fossil_asset_ratio": (base_ci * rng.uniform(0.5, 1.0, N)).round(3),
        "revenue_diversification": rng.beta(2, 3, N).round(3),
    })
    return df


def generate_physical_risk(companies: pd.DataFrame) -> pd.DataFrame:
    """
    Generate physical risk indicators correlated with sector and region.
    Each score ∈ [0, 1].
    """
    print("Generating physical risk data...")
    n = len(companies)

    # Regional base physical risk
    region_phys = np.array([
        _REGION_PARAMS[r]["physical_risk_base"]
        for r in companies["region"]
    ])

    # Sector physical sensitivity
    sector_phys = np.array([
        _SECTOR_PARAMS[s]["physical_sensitivity"]
        for s in companies["sector"]
    ])

    def _gen_score(base: np.ndarray, noise_std: float = 0.15) -> np.ndarray:
        """Generate score with beta-distributed noise around base."""
        score = base + rng.normal(0, noise_std, n)
        return score.clip(0, 1)

    # Acute risks
    flood_risk = _gen_score(region_phys * 0.9 + sector_phys * 0.1, 0.15)
    storm_risk = _gen_score(
        np.where(companies["region"].isin(["Asia Pacific", "Latin America"]),
                 region_phys * 1.1, region_phys * 0.7),
        0.15
    ).clip(0, 1)
    wildfire_risk = _gen_score(
        np.where(companies["region"].isin(["North America", "Middle East & Africa"]),
                 region_phys * 0.9, region_phys * 0.6),
        0.15
    ).clip(0, 1)

    # Chronic risks
    heat_stress = _gen_score(
        np.where(companies["region"].isin(["South Asia", "Middle East & Africa"]),
                 region_phys * 1.2, region_phys * 0.7),
        0.15
    ).clip(0, 1)
    sea_level_rise = _gen_score(
        np.where(companies["region"].isin(["Asia Pacific", "South Asia"]),
                 region_phys * 1.1, region_phys * 0.7),
        0.12
    ).clip(0, 1)
    drought_risk = _gen_score(
        np.where(companies["region"].isin(["Latin America", "Middle East & Africa"]),
                 region_phys * 1.1, region_phys * 0.7),
        0.15
    ).clip(0, 1)

    return pd.DataFrame({
        "company_id": companies["company_id"],
        "flood_risk_score": flood_risk.round(4),
        "storm_risk_score": storm_risk.round(4),
        "wildfire_risk_score": wildfire_risk.round(4),
        "heat_stress_score": heat_stress.round(4),
        "sea_level_rise_score": sea_level_rise.round(4),
        "drought_risk_score": drought_risk.round(4),
    })


def generate_transition_risk(companies: pd.DataFrame) -> pd.DataFrame:
    """
    Generate transition risk indicators correlated with sector carbon intensity
    and regional policy stringency.
    """
    print("Generating transition risk data...")
    n = len(companies)

    carbon_intensity = np.array([
        _SECTOR_PARAMS[s]["carbon_intensity"] for s in companies["sector"]
    ])
    trans_sensitivity = np.array([
        _SECTOR_PARAMS[s]["transition_sensitivity"] for s in companies["sector"]
    ])
    policy_stringency = np.array([
        _REGION_PARAMS[r]["policy_stringency"] for r in companies["region"]
    ])

    def _gen(base: np.ndarray, std: float = 0.12) -> np.ndarray:
        return (base + rng.normal(0, std, n)).clip(0, 1)

    # Policy: driven by carbon intensity × policy stringency
    policy_risk = _gen(carbon_intensity * 0.7 + policy_stringency * 0.3)

    # Technology: fossil dependency, high for energy/utilities
    technology_risk = _gen(
        trans_sensitivity * 0.6
        + carbon_intensity * 0.4
        - (companies["green_capex_ratio"].values * 0.3)
    )

    # Market: demand shift + commodity exposure
    market_risk = _gen(
        trans_sensitivity * 0.5 + carbon_intensity * 0.3
        + rng.uniform(0, 0.2, n)
    )

    # Reputation: ESG controversy (inversely correlated with ESG score)
    esg_norm = companies["esg_score"].values / 100
    reputation_risk = _gen(1 - esg_norm * 0.8 + carbon_intensity * 0.2)

    return pd.DataFrame({
        "company_id": companies["company_id"],
        "policy_risk_score":      policy_risk.round(4),
        "technology_risk_score":  technology_risk.round(4),
        "market_risk_score":      market_risk.round(4),
        "reputation_risk_score":  reputation_risk.round(4),
    })


def save_datasets(companies: pd.DataFrame,
                  physical: pd.DataFrame,
                  transition: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    companies.to_csv(OUTPUT_DIR / "companies.csv", index=False)
    physical.to_csv(OUTPUT_DIR / "physical_risk.csv", index=False)
    transition.to_csv(OUTPUT_DIR / "transition_risk.csv", index=False)
    print(f"Datasets saved to {OUTPUT_DIR}")
    print(f"  companies.csv          : {len(companies)} rows × {len(companies.columns)} cols")
    print(f"  physical_risk.csv      : {len(physical)} rows × {len(physical.columns)} cols")
    print(f"  transition_risk.csv    : {len(transition)} rows × {len(transition.columns)} cols")


if __name__ == "__main__":
    companies = generate_companies()
    physical = generate_physical_risk(companies)
    transition = generate_transition_risk(companies)
    save_datasets(companies, physical, transition)

    print("\nSample — Companies:")
    print(companies[["company_id", "sector", "region", "revenue_musd", "esg_score", "carbon_intensity"]].head(5).to_string())
    print("\nSample — Physical Risk:")
    print(physical.head(5).to_string())
    print("\nSample — Transition Risk:")
    print(transition.head(5).to_string())
