"""
Main Pipeline Runner

Orchestrates the full climate risk analysis pipeline:
1. Load data
2. Validate
3. Preprocess
4. Feature engineering
5. Train models
6. Scenario analysis
7. Portfolio analysis
8. Generate report

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --no-train   # skip training (load saved models)
    python scripts/run_pipeline.py --n-companies 100
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loader import DataLoader
from src.data.preprocessor import Preprocessor, add_derived_features
from src.data.validator import DataValidator
from src.features.financial_impact import FinancialImpactFeatureEngineer
from src.features.physical_risk import PhysicalRiskFeatureEngineer
from src.features.transition_risk import TransitionRiskFeatureEngineer
from src.features.vulnerability import VulnerabilityScorer
from src.models.portfolio_analyzer import PortfolioAnalyzer
from src.models.risk_classifier import RiskClassifier
from src.models.impact_regressor import ImpactRegressor
from src.models.sector_clusterer import SectorClusterer
from src.models.scenario_engine import ScenarioEngine
from src.utils.config import get_config
from src.utils.helpers import get_logger, set_seed, timer
from src.visualization.reports import ReportGenerator

logger = get_logger("pipeline")
cfg = get_config()


@timer
def load_and_validate(loader: DataLoader) -> dict[str, pd.DataFrame]:
    logger.info("── Step 1: Loading data ──")
    datasets = loader.load_all(use_synthetic=True)
    logger.info("── Step 2: Validating data ──")
    validator = DataValidator()
    reports = validator.validate_all(datasets)
    for name, report in reports.items():
        print(report.summary())
        if not report.passed:
            logger.warning(f"Validation issues in '{name}' — continuing anyway.")
    return datasets


@timer
def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("── Step 3: Feature Engineering ──")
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
    logger.info(f"Feature engineering complete. DataFrame: {df.shape}")
    return df


@timer
def train_models(df: pd.DataFrame, train: bool = True) -> dict:
    logger.info("── Step 4: Model Training ──")
    from sklearn.model_selection import train_test_split

    train_df, test_df = train_test_split(
        df,
        test_size=cfg["models"]["test_size"],
        stratify=df["risk_level_code"],
        random_state=cfg["models"]["random_state"],
    )

    models = {}

    # Risk Classifier
    logger.info("Training RiskClassifier (XGBoost)...")
    clf = RiskClassifier()
    clf.fit(train_df)
    eval_metrics = clf.evaluate(test_df)
    logger.info(
        f"  F1-macro: {eval_metrics['f1_macro']:.3f} | "
        f"F1-weighted: {eval_metrics['f1_weighted']:.3f}"
    )
    clf.save(cfg.models_dir / "risk_classifier.joblib")
    models["classifier"] = clf
    models["classifier_metrics"] = eval_metrics

    # Impact Regressor
    logger.info("Training ImpactRegressor (GBR)...")
    reg = ImpactRegressor()
    reg.fit(train_df)
    reg_metrics = reg.evaluate(test_df)
    logger.info(f"  R²: {reg_metrics['r2']:.3f} | MAE: {reg_metrics['mae']:.4f}")
    reg.save(cfg.models_dir / "impact_regressor.joblib")
    models["regressor"] = reg
    models["regressor_metrics"] = reg_metrics

    # Sector Clusterer
    logger.info("Training SectorClusterer (K-Means + PCA)...")
    clusterer = SectorClusterer()
    clusterer.fit(df)
    df = clusterer.predict(df)
    clusterer.save(cfg.models_dir / "sector_clusterer.joblib")
    models["clusterer"] = clusterer
    models["clustered_df"] = df

    return models


@timer
def run_scenario_analysis(df: pd.DataFrame) -> dict:
    logger.info("── Step 5: Scenario Analysis ──")
    engine = ScenarioEngine()
    results = engine.run_all_scenarios(df)
    comparison = engine.scenario_comparison(results)
    print("\nScenario Comparison:")
    print(comparison.to_string())
    return {"results": results, "comparison": comparison}


@timer
def run_portfolio_analysis(df: pd.DataFrame, scenario_results: dict) -> dict:
    logger.info("── Step 6: Portfolio Analysis ──")
    analyzer = PortfolioAnalyzer()
    metrics = analyzer.analyze(
        df,
        weight_col="market_cap_musd",
        scenario_results=scenario_results["results"],
    )
    logger.info(f"  Portfolio Vulnerability: {metrics.get('portfolio_vulnerability', 0):.3f}")
    logger.info(f"  WACI: {metrics.get('waci', 0):.1f} tCO₂/M$")
    logger.info(f"  Paris Aligned: {metrics.get('pct_paris_aligned', 0):.1%}")
    return metrics


@timer
def generate_reports(
    df: pd.DataFrame,
    portfolio_metrics: dict,
    scenario_analysis: dict,
) -> None:
    logger.info("── Step 7: Report Generation ──")
    gen = ReportGenerator()

    # Portfolio report
    gen.portfolio_report(
        df,
        metrics=portfolio_metrics,
        scenario_comparison=scenario_analysis["comparison"],
        output_path=cfg.reports_dir / "portfolio_report.html",
    )

    # Individual report for highest-risk company
    top_risk = df.nlargest(1, "vulnerability_score").iloc[0]
    gen.company_report(
        top_risk,
        scenario_results=scenario_analysis["results"],
        output_path=cfg.reports_dir / f"company_{top_risk['company_id']}.html",
    )
    logger.info("Reports generated successfully.")


def main(run_train: bool = True) -> pd.DataFrame:
    set_seed(cfg.random_seed)
    logger.info("=" * 60)
    logger.info("  Corporate Climate Risk Exposure Framework")
    logger.info("=" * 60)

    # 1. Load
    loader = DataLoader()
    datasets = load_and_validate(loader)
    df = loader.merge_all(datasets)

    # 2. Features
    df = feature_engineering(df)

    # 3. Models
    model_outputs = train_models(df, train=run_train)
    df = model_outputs["clustered_df"]

    # 4. Scenarios
    scenario_analysis = run_scenario_analysis(df)

    # 5. Portfolio
    portfolio_metrics = run_portfolio_analysis(df, scenario_analysis)

    # 6. Reports
    generate_reports(df, portfolio_metrics, scenario_analysis)

    # Save full processed dataset
    out_path = cfg.project_root / "data" / "processed" / "full_dataset.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info(f"Full dataset saved: {out_path}")

    logger.info("=" * 60)
    logger.info("  Pipeline completed successfully!")
    logger.info("=" * 60)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Climate Risk Pipeline")
    parser.add_argument("--no-train", action="store_true", help="Skip model training")
    args = parser.parse_args()
    main(run_train=not args.no_train)
