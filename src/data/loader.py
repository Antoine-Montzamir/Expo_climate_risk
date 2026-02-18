"""
Data loader — reads corporate and climate datasets from various sources.

Supported sources:
- CSV / Parquet files (primary, from synthetic generator)
- Dictionary / dict-of-records (for testing)
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd

from src.utils.config import get_config
from src.utils.helpers import get_logger

logger = get_logger(__name__)


class DataLoader:
    """
    Unified data loader.  All data is returned as pandas DataFrames.

    Usage
    -----
    loader = DataLoader()
    df = loader.load_companies()
    climate_df = loader.load_climate_indicators()
    """

    def __init__(self, data_dir: str | Path | None = None):
        cfg = get_config()
        self.data_dir = Path(data_dir) if data_dir else cfg.project_root / cfg["data"]["processed_dir"]
        self.synthetic_dir = cfg.project_root / cfg["data"]["synthetic_dir"]

    # ─── Public API ──────────────────────────────────────────────────────────

    def load_companies(
        self,
        path: str | Path | None = None,
        use_synthetic: bool = True,
    ) -> pd.DataFrame:
        """
        Load corporate dataset.

        Columns expected:
            company_id, name, sector, region, market_cap_musd,
            revenue_musd, total_assets_musd, emissions_tco2,
            esg_score, fiscal_year
        """
        resolved = self._resolve_path(path, "companies.csv", use_synthetic)
        df = self._read(resolved)
        logger.info(f"Loaded {len(df)} companies from {resolved}")
        return df

    def load_physical_risk_data(
        self,
        path: str | Path | None = None,
        use_synthetic: bool = True,
    ) -> pd.DataFrame:
        """Load physical risk indicators per company."""
        resolved = self._resolve_path(path, "physical_risk.csv", use_synthetic)
        df = self._read(resolved)
        logger.info(f"Loaded physical risk data: {len(df)} records")
        return df

    def load_transition_risk_data(
        self,
        path: str | Path | None = None,
        use_synthetic: bool = True,
    ) -> pd.DataFrame:
        """Load transition risk indicators per company."""
        resolved = self._resolve_path(path, "transition_risk.csv", use_synthetic)
        df = self._read(resolved)
        logger.info(f"Loaded transition risk data: {len(df)} records")
        return df

    def load_all(self, use_synthetic: bool = True) -> Dict[str, pd.DataFrame]:
        """Load all datasets and return as dict."""
        return {
            "companies": self.load_companies(use_synthetic=use_synthetic),
            "physical_risk": self.load_physical_risk_data(use_synthetic=use_synthetic),
            "transition_risk": self.load_transition_risk_data(use_synthetic=use_synthetic),
        }

    def load_from_dict(self, records: List[dict]) -> pd.DataFrame:
        """Create a DataFrame from a list of dicts (for testing / API usage)."""
        return pd.DataFrame(records)

    # ─── Internals ───────────────────────────────────────────────────────────

    def _resolve_path(
        self,
        explicit: str | Path | None,
        filename: str,
        use_synthetic: bool,
    ) -> Path:
        if explicit:
            return Path(explicit)
        base = self.synthetic_dir if use_synthetic else self.data_dir
        return base / filename

    @staticmethod
    def _read(path: Path) -> pd.DataFrame:
        if not path.exists():
            raise FileNotFoundError(
                f"Data file not found: {path}\n"
                "Run `python data/synthetic/generate_data.py` first."
            )
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        elif path.suffix == ".csv":
            return pd.read_csv(path)
        else:
            raise ValueError(f"Unsupported file format: {path.suffix}")

    def merge_all(self, datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Merge all datasets on company_id into a single wide DataFrame.
        """
        base = datasets["companies"].copy()
        for name, df in datasets.items():
            if name == "companies":
                continue
            cols = [c for c in df.columns if c != "company_id"]
            # Avoid duplicate columns
            existing = [c for c in cols if c in base.columns]
            rename = {c: f"{name}__{c}" for c in existing}
            df = df.rename(columns=rename)
            base = base.merge(df, on="company_id", how="left")
        logger.info(f"Merged dataset: {base.shape[0]} rows × {base.shape[1]} cols")
        return base
