"""
Preprocessing pipeline — cleaning, imputation, encoding, normalisation.

Design decisions:
- Impute numeric NaN with column median (robust to outliers)
- Impute categorical NaN with mode
- One-hot encode sector and region
- IQR clipping for financial metrics
- MinMax normalise risk score columns to [0, 1]
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.utils.helpers import clip_outliers_iqr, get_logger, normalise_0_1

logger = get_logger(__name__)

# Columns that should stay as-is (IDs, labels)
_ID_COLS = ["company_id", "name", "fiscal_year"]
_CATEGORICAL_COLS = ["sector", "region", "size_class"]
_FINANCIAL_COLS = [
    "market_cap_musd", "revenue_musd", "total_assets_musd",
    "emissions_tco2", "esg_score",
]
_SCORE_COLS = [
    c for c in []  # populated dynamically after feature engineering
]


class Preprocessor:
    """
    Stateful preprocessing pipeline (fit on train, transform on test).

    Usage
    -----
    pp = Preprocessor()
    X_train = pp.fit_transform(train_df)
    X_test  = pp.transform(test_df)
    """

    def __init__(
        self,
        clip_iqr: bool = True,
        encode_categoricals: bool = True,
        scale_financial: bool = True,
    ):
        self.clip_iqr = clip_iqr
        self.encode_categoricals = encode_categoricals
        self.scale_financial = scale_financial
        self._financial_scaler = StandardScaler()
        self._fitted = False
        self._cat_dummies_cols: List[str] = []
        self._financial_feat_cols: List[str] = []

    # ─── Main API ─────────────────────────────────────────────────────────────

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self._clean(df)
        df = self._impute(df)
        if self.clip_iqr:
            num_cols = [c for c in _FINANCIAL_COLS if c in df.columns]
            df = clip_outliers_iqr(df, num_cols)
        df = self._encode(df, fit=True)
        if self.scale_financial:
            df = self._scale(df, fit=True)
        self._fitted = True
        logger.info(f"Preprocessor fitted. Output shape: {df.shape}")
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError("Call fit_transform before transform.")
        df = self._clean(df)
        df = self._impute(df)
        if self.clip_iqr:
            num_cols = [c for c in _FINANCIAL_COLS if c in df.columns]
            df = clip_outliers_iqr(df, num_cols)
        df = self._encode(df, fit=False)
        if self.scale_financial:
            df = self._scale(df, fit=False)
        return df

    # ─── Steps ────────────────────────────────────────────────────────────────

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # Drop fully-empty columns
        df = df.dropna(axis=1, how="all")
        # Remove duplicates
        if "company_id" in df.columns:
            before = len(df)
            df = df.drop_duplicates(subset=["company_id"])
            if len(df) < before:
                logger.warning(f"Dropped {before - len(df)} duplicate company_ids")
        return df

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in df.select_dtypes(include=[np.number]).columns:
            if col in _ID_COLS:
                continue
            n_missing = df[col].isna().sum()
            if n_missing > 0:
                median = df[col].median()
                df[col] = df[col].fillna(median)
                logger.debug(f"Imputed {n_missing} NaN in '{col}' with median={median:.4f}")

        for col in df.select_dtypes(include=["object", "category"]).columns:
            if col in _ID_COLS:
                continue
            n_missing = df[col].isna().sum()
            if n_missing > 0:
                mode_val = df[col].mode()
                fill = mode_val.iloc[0] if len(mode_val) > 0 else "Unknown"
                df[col] = df[col].fillna(fill)
                logger.debug(f"Imputed {n_missing} NaN in '{col}' with mode='{fill}'")
        return df

    def _encode(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        df = df.copy()
        cat_cols = [c for c in _CATEGORICAL_COLS if c in df.columns]
        if not cat_cols:
            return df

        if fit:
            df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=False, dtype=float)
            self._cat_dummies_cols = [
                c for c in df_encoded.columns if c not in df.columns or c in cat_cols
            ]
            # Store the full set of new columns for alignment
            self._encoded_columns = df_encoded.columns.tolist()
            return df_encoded
        else:
            df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=False, dtype=float)
            # Align to training columns
            for col in self._encoded_columns:
                if col not in df_encoded.columns:
                    df_encoded[col] = 0.0
            return df_encoded[self._encoded_columns]

    def _scale(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        df = df.copy()
        fin_cols = [c for c in _FINANCIAL_COLS if c in df.columns]
        if not fin_cols:
            return df
        self._financial_feat_cols = fin_cols

        if fit:
            df[fin_cols] = self._financial_scaler.fit_transform(df[fin_cols])
        else:
            df[fin_cols] = self._financial_scaler.transform(df[fin_cols])
        return df


# ─── Convenience function ─────────────────────────────────────────────────────

def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add simple derived financial features.
    Called after raw preprocessing, before feature engineering modules.
    """
    df = df.copy()
    if "emissions_tco2" in df.columns and "revenue_musd" in df.columns:
        df["carbon_intensity"] = (df["emissions_tco2"] / df["revenue_musd"].replace(0, np.nan)).fillna(0)
    if "total_assets_musd" in df.columns and "revenue_musd" in df.columns:
        df["asset_turnover"] = (df["revenue_musd"] / df["total_assets_musd"].replace(0, np.nan)).fillna(0)
    if "market_cap_musd" in df.columns and "total_assets_musd" in df.columns:
        df["price_to_book"] = (df["market_cap_musd"] / df["total_assets_musd"].replace(0, np.nan)).fillna(0)
    return df
