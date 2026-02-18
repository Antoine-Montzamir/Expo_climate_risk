"""
Configuration manager — loads and exposes YAML config as typed objects.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG = _PROJECT_ROOT / "config" / "config.yaml"


class Config:
    """Singleton-like config accessor backed by config.yaml."""

    _instance: "Config | None" = None
    _data: Dict[str, Any] = {}

    def __new__(cls, config_path: str | Path | None = None) -> "Config":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            path = Path(config_path) if config_path else _DEFAULT_CONFIG
            cls._instance._load(path)
        return cls._instance

    def _load(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
        with open(path, "r", encoding="utf-8") as fh:
            self._data = yaml.safe_load(fh)

    def get(self, *keys: str, default: Any = None) -> Any:
        """Dot-path accessor: config.get('models', 'risk_classifier', 'n_estimators')"""
        node = self._data
        for key in keys:
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    @property
    def data(self) -> Dict[str, Any]:
        return self._data

    @property
    def project_root(self) -> Path:
        return _PROJECT_ROOT

    @property
    def data_dir(self) -> Path:
        return _PROJECT_ROOT / self.get("data", "processed_dir", default="data/processed")

    @property
    def models_dir(self) -> Path:
        path = _PROJECT_ROOT / self.get("data", "models_dir", default="models")
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def reports_dir(self) -> Path:
        path = _PROJECT_ROOT / self.get("data", "reports_dir", default="reports")
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def random_seed(self) -> int:
        return self.get("data", "random_seed", default=42)


def get_config(config_path: str | Path | None = None) -> Config:
    """Return the singleton Config instance."""
    return Config(config_path)
