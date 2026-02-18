"""
Data quality validator — schema checks, range checks, completeness audits.

Uses pydantic for schema validation and custom rules for domain constraints.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.utils.helpers import get_logger

logger = get_logger(__name__)


# ─── Validation Rules ─────────────────────────────────────────────────────────

COMPANY_SCHEMA = {
    "company_id": {"dtype": "object", "required": True, "unique": True},
    "sector": {"dtype": "object", "required": True},
    "region": {"dtype": "object", "required": True},
    "revenue_musd": {"dtype": "float", "required": True, "min": 0},
    "total_assets_musd": {"dtype": "float", "required": True, "min": 0},
    "emissions_tco2": {"dtype": "float", "required": True, "min": 0},
    "esg_score": {"dtype": "float", "required": False, "min": 0, "max": 100},
}

PHYSICAL_RISK_SCHEMA = {
    "company_id": {"dtype": "object", "required": True},
    "flood_risk_score": {"dtype": "float", "required": True, "min": 0, "max": 1},
    "heat_stress_score": {"dtype": "float", "required": True, "min": 0, "max": 1},
    "storm_risk_score": {"dtype": "float", "required": True, "min": 0, "max": 1},
    "wildfire_risk_score": {"dtype": "float", "required": True, "min": 0, "max": 1},
    "sea_level_rise_score": {"dtype": "float", "required": True, "min": 0, "max": 1},
    "drought_risk_score": {"dtype": "float", "required": True, "min": 0, "max": 1},
}

TRANSITION_RISK_SCHEMA = {
    "company_id": {"dtype": "object", "required": True},
    "policy_risk_score": {"dtype": "float", "required": True, "min": 0, "max": 1},
    "technology_risk_score": {"dtype": "float", "required": True, "min": 0, "max": 1},
    "market_risk_score": {"dtype": "float", "required": True, "min": 0, "max": 1},
    "reputation_risk_score": {"dtype": "float", "required": True, "min": 0, "max": 1},
}


@dataclass
class ValidationReport:
    dataset_name: str
    n_rows: int
    n_cols: int
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    passed: bool = True

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)
        self.passed = False

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def summary(self) -> str:
        status = "PASSED" if self.passed else "FAILED"
        lines = [
            f"[{status}] {self.dataset_name} — {self.n_rows} rows × {self.n_cols} cols",
            f"  Errors   : {len(self.errors)}",
            f"  Warnings : {len(self.warnings)}",
        ]
        for e in self.errors:
            lines.append(f"  ERROR: {e}")
        for w in self.warnings:
            lines.append(f"  WARN : {w}")
        return "\n".join(lines)


class DataValidator:
    """
    Validates DataFrames against schema rules and domain constraints.

    Usage
    -----
    validator = DataValidator()
    report = validator.validate(df, schema=COMPANY_SCHEMA, name="companies")
    print(report.summary())
    if not report.passed:
        raise ValueError("Data validation failed")
    """

    def validate(
        self,
        df: pd.DataFrame,
        schema: Dict,
        name: str = "dataset",
        completeness_threshold: float = 0.95,
    ) -> ValidationReport:
        report = ValidationReport(
            dataset_name=name,
            n_rows=len(df),
            n_cols=len(df.columns),
        )
        self._check_required_columns(df, schema, report)
        self._check_uniqueness(df, schema, report)
        self._check_ranges(df, schema, report)
        self._check_completeness(df, schema, report, completeness_threshold)
        self._check_no_infinite(df, report)

        if report.passed:
            logger.info(f"Validation PASSED for '{name}'")
        else:
            logger.error(f"Validation FAILED for '{name}':\n{report.summary()}")
        return report

    def _check_required_columns(
        self, df: pd.DataFrame, schema: Dict, report: ValidationReport
    ) -> None:
        for col, rules in schema.items():
            if rules.get("required", False) and col not in df.columns:
                report.add_error(f"Required column '{col}' is missing")

    def _check_uniqueness(
        self, df: pd.DataFrame, schema: Dict, report: ValidationReport
    ) -> None:
        for col, rules in schema.items():
            if rules.get("unique", False) and col in df.columns:
                n_dups = df[col].duplicated().sum()
                if n_dups > 0:
                    report.add_error(f"Column '{col}' has {n_dups} duplicate values")

    def _check_ranges(
        self, df: pd.DataFrame, schema: Dict, report: ValidationReport
    ) -> None:
        for col, rules in schema.items():
            if col not in df.columns:
                continue
            series = df[col].dropna()
            if "min" in rules:
                n_below = (series < rules["min"]).sum()
                if n_below > 0:
                    report.add_error(
                        f"Column '{col}': {n_below} values below min={rules['min']}"
                    )
            if "max" in rules:
                n_above = (series > rules["max"]).sum()
                if n_above > 0:
                    report.add_error(
                        f"Column '{col}': {n_above} values above max={rules['max']}"
                    )

    def _check_completeness(
        self,
        df: pd.DataFrame,
        schema: Dict,
        report: ValidationReport,
        threshold: float,
    ) -> None:
        for col, rules in schema.items():
            if not rules.get("required", False) or col not in df.columns:
                continue
            completeness = 1 - df[col].isna().mean()
            if completeness < threshold:
                report.add_warning(
                    f"Column '{col}' completeness {completeness:.1%} < threshold {threshold:.1%}"
                )

    def _check_no_infinite(self, df: pd.DataFrame, report: ValidationReport) -> None:
        num_df = df.select_dtypes(include=[np.number])
        inf_counts = np.isinf(num_df).sum()
        cols_with_inf = inf_counts[inf_counts > 0]
        for col, n in cols_with_inf.items():
            report.add_error(f"Column '{col}' has {n} infinite values")

    def validate_all(
        self, datasets: Dict[str, pd.DataFrame]
    ) -> Dict[str, ValidationReport]:
        """Validate all standard datasets."""
        schema_map = {
            "companies": COMPANY_SCHEMA,
            "physical_risk": PHYSICAL_RISK_SCHEMA,
            "transition_risk": TRANSITION_RISK_SCHEMA,
        }
        reports = {}
        for name, df in datasets.items():
            schema = schema_map.get(name, {})
            reports[name] = self.validate(df, schema, name=name)
        return reports
