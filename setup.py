from setuptools import setup, find_packages

setup(
    name="climate_risk_framework",
    version="1.0.0",
    description="Data-driven framework to measure and analyze corporate exposure to climate risks",
    packages=find_packages(exclude=["tests*", "notebooks*"]),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scipy>=1.11.0",
        "scikit-learn>=1.3.0",
        "xgboost>=2.0.0",
        "lightgbm>=4.0.0",
        "joblib>=1.3.0",
        "shap>=0.43.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "plotly>=5.17.0",
        "folium>=0.15.0",
        "pyyaml>=6.0.1",
        "pydantic>=2.4.0",
        "statsmodels>=0.14.0",
        "jinja2>=3.1.0",
        "tqdm>=4.66.0",
    ],
    extras_require={
        "dev": ["pytest>=7.4.0", "pytest-cov>=4.1.0", "jupyter>=1.0.0"],
    },
)
