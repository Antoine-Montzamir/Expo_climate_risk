"""
Individual Company Report Generator

Generates a detailed HTML climate risk report for a specific company.

Usage:
    python scripts/generate_report.py --company_id COMP_0001
    python scripts/generate_report.py --company_id COMP_0042 --all-scenarios
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loader import DataLoader
from src.data.preprocessor import add_derived_features
from src.features.financial_impact import FinancialImpactFeatureEngineer
from src.features.physical_risk import PhysicalRiskFeatureEngineer
from src.features.transition_risk import TransitionRiskFeatureEngineer
from src.features.vulnerability import VulnerabilityScorer
from src.models.scenario_engine import ScenarioEngine
from src.utils.config import get_config
from src.utils.helpers import get_logger
from src.visualization.reports import ReportGenerator

logger = get_logger("generate_report")
cfg = get_config()


def load_full_dataset() -> pd.DataFrame:
    """Load or recompute the full feature-engineered dataset."""
    cached = cfg.project_root / "data" / "processed" / "full_dataset.csv"
    if cached.exists():
        logger.info(f"Loading cached dataset from {cached}")
        return pd.read_csv(cached)

    logger.info("Cached dataset not found — recomputing...")
    loader = DataLoader()
    datasets = loader.load_all()
    df = loader.merge_all(datasets)
    df = add_derived_features(df)

    phys = PhysicalRiskFeatureEngineer()
    df = phys.compute(df)
    df = phys.sector_adjusted_scores(df)

    trans = TransitionRiskFeatureEngineer()
    df = trans.compute(df)
    df = trans.esg_adjusted_score(df)

    vuln = VulnerabilityScorer()
    df = vuln.compute(df)

    fin = FinancialImpactFeatureEngineer()
    df = fin.compute(df)
    return df


def main():
    parser = argparse.ArgumentParser(description="Generate company climate risk report")
    parser.add_argument("--company_id", required=True, help="Company ID (e.g. COMP_0001)")
    parser.add_argument(
        "--all-scenarios", action="store_true",
        help="Include all NGFS scenarios in report"
    )
    parser.add_argument(
        "--output", default=None,
        help="Output path for HTML report (default: reports/<company_id>.html)"
    )
    args = parser.parse_args()

    # Load data
    df = load_full_dataset()

    # Find company
    company_row = df[df["company_id"] == args.company_id]
    if len(company_row) == 0:
        available = df["company_id"].sample(5).tolist()
        logger.error(
            f"Company '{args.company_id}' not found. "
            f"Available examples: {available}"
        )
        sys.exit(1)

    company = company_row.iloc[0]
    logger.info(f"Generating report for {company['company_id']} ({company.get('name', '')})")
    logger.info(f"  Sector: {company.get('sector')} | Region: {company.get('region')}")
    logger.info(f"  Vulnerability: {company.get('vulnerability_score', 0):.3f} [{company.get('risk_level')}]")

    # Run scenarios
    scenario_results = None
    if args.all_scenarios:
        logger.info("Running NGFS scenario analysis...")
        engine = ScenarioEngine(n_simulations=5000)
        scenario_results = engine.run_all_scenarios(company_row)

    # Generate report
    output_path = args.output or (cfg.reports_dir / f"{args.company_id}_report.html")
    gen = ReportGenerator()
    gen.company_report(company, scenario_results=scenario_results, output_path=output_path)
    print(f"\nReport generated: {output_path}")

    # Print summary to console
    print("\n── Risk Summary ──────────────────────────────")
    for col in [
        "vulnerability_score", "physical_risk_total", "transition_risk_total",
        "adaptive_capacity", "carbon_intensity", "esg_score",
        "total_impact_pct", "risk_level",
    ]:
        if col in company:
            val = company[col]
            if isinstance(val, float):
                print(f"  {col:<30}: {val:.4f}")
            else:
                print(f"  {col:<30}: {val}")


if __name__ == "__main__":
    main()
