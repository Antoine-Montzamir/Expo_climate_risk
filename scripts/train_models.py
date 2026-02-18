"""
Model Training Script

Trains and evaluates all climate risk models independently.
Saves models to models/ directory.

Usage:
    python scripts/train_models.py
    python scripts/train_models.py --model classifier
    python scripts/train_models.py --cv          # with cross-validation
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loader import DataLoader
from src.data.preprocessor import add_derived_features
from src.features.financial_impact import FinancialImpactFeatureEngineer
from src.features.physical_risk import PhysicalRiskFeatureEngineer
from src.features.transition_risk import TransitionRiskFeatureEngineer
from src.features.vulnerability import VulnerabilityScorer
from src.models.impact_regressor import ImpactRegressor
from src.models.risk_classifier import RiskClassifier
from src.models.sector_clusterer import SectorClusterer
from src.utils.config import get_config
from src.utils.helpers import get_logger, set_seed

logger = get_logger("train_models")
cfg = get_config()


def prepare_data() -> pd.DataFrame:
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


def train_classifier(df: pd.DataFrame, run_cv: bool = False) -> RiskClassifier:
    logger.info("── Training Risk Classifier ──")
    train_df, test_df = train_test_split(
        df,
        test_size=cfg["models"]["test_size"],
        stratify=df["risk_level_code"],
        random_state=cfg["models"]["random_state"],
    )

    clf = RiskClassifier()

    if run_cv:
        logger.info("Running cross-validation...")
        cv_results = clf.cross_validate(train_df)
        logger.info(
            f"CV F1-macro: {cv_results['f1_macro_mean']:.3f} ± {cv_results['f1_macro_std']:.3f}"
        )

    clf.fit(train_df, eval_df=test_df)
    metrics = clf.evaluate(test_df)

    logger.info("Classification Report:")
    print(metrics["classification_report"])

    # SHAP explanation
    logger.info("Computing SHAP feature importances...")
    try:
        explanation = clf.explain(test_df.head(200))
        if explanation:
            top_features = list(explanation["feature_importance"].items())[:5]
            logger.info("Top 5 SHAP features:")
            for feat, val in top_features:
                logger.info(f"  {feat}: {val:.4f}")
    except Exception as e:
        logger.warning(f"SHAP computation failed: {e}")

    clf.save(cfg.models_dir / "risk_classifier.joblib")
    return clf


def train_regressor(df: pd.DataFrame, run_cv: bool = False) -> ImpactRegressor:
    logger.info("── Training Impact Regressor ──")
    train_df, test_df = train_test_split(
        df, test_size=cfg["models"]["test_size"],
        random_state=cfg["models"]["random_state"],
    )

    reg = ImpactRegressor()

    if run_cv:
        cv_results = reg.cross_validate(train_df)
        logger.info(
            f"CV R²: {cv_results['r2_mean']:.3f} ± {cv_results['r2_std']:.3f} | "
            f"MAE: {cv_results['mae_mean']:.4f}"
        )

    reg.fit(train_df)
    metrics = reg.evaluate(test_df)
    logger.info(f"Test R²: {metrics['r2']:.3f} | RMSE: {metrics['rmse']:.4f} | MAE: {metrics['mae']:.4f}")

    intervals = reg.predict_interval(test_df.head(5))
    logger.info("Sample prediction intervals:")
    print(intervals.to_string())

    reg.save(cfg.models_dir / "impact_regressor.joblib")
    return reg


def train_clusterer(df: pd.DataFrame) -> SectorClusterer:
    logger.info("── Training Sector Clusterer ──")
    clusterer = SectorClusterer()
    clusterer.fit(df)
    df_clustered = clusterer.predict(df)

    profiles = clusterer.cluster_profiles(df_clustered)
    logger.info("Cluster profiles:")
    print(profiles.to_string())

    pca_df = clusterer.pca_components_df()
    logger.info(f"PCA components: {pca_df.shape[0]} × {pca_df.shape[1]}")

    clusterer.save(cfg.models_dir / "sector_clusterer.joblib")
    return clusterer


def main():
    parser = argparse.ArgumentParser(description="Train climate risk models")
    parser.add_argument(
        "--model",
        choices=["classifier", "regressor", "clusterer", "all"],
        default="all",
        help="Which model to train",
    )
    parser.add_argument("--cv", action="store_true", help="Run cross-validation")
    args = parser.parse_args()

    set_seed(cfg.random_seed)
    logger.info("Preparing data...")
    df = prepare_data()
    logger.info(f"Dataset ready: {df.shape}")

    if args.model in ("all", "classifier"):
        train_classifier(df, run_cv=args.cv)

    if args.model in ("all", "regressor"):
        train_regressor(df, run_cv=args.cv)

    if args.model in ("all", "clusterer"):
        train_clusterer(df)

    logger.info("All models trained and saved.")


if __name__ == "__main__":
    main()
