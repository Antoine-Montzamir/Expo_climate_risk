"""
Dashboard visualisations — summary plots for portfolio and company-level risk.

All functions return matplotlib Figure objects or plotly Figure objects.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns

from src.utils.helpers import get_logger, risk_color, risk_label

logger = get_logger(__name__)

RISK_COLORS = {
    "Low": "#2ecc71",
    "Medium": "#f39c12",
    "High": "#e67e22",
    "Critical": "#e74c3c",
}

plt.rcParams.update({
    "figure.dpi": 130,
    "font.family": "sans-serif",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ─── Distribution plots ──────────────────────────────────────────────────────

def plot_risk_distribution(
    df: pd.DataFrame,
    score_col: str = "vulnerability_score",
    label_col: str = "risk_level",
    title: str = "Corporate Climate Vulnerability Distribution",
) -> plt.Figure:
    """Histogram + KDE of vulnerability scores coloured by risk level."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Histogram
    ax = axes[0]
    for label, color in RISK_COLORS.items():
        subset = df[df[label_col] == label][score_col]
        ax.bar(
            subset.values,
            np.ones(len(subset)),
            width=0.008,
            alpha=0.6,
            color=color,
            label=label,
        )
    ax.set_xlabel("Vulnerability Score")
    ax.set_ylabel("Count")
    ax.set_title("Score Distribution by Risk Level")
    ax.legend()

    # KDE by risk level
    ax2 = axes[1]
    for label, color in RISK_COLORS.items():
        subset = df[df[label_col] == label][score_col].dropna()
        if len(subset) > 5:
            subset.plot.kde(ax=ax2, color=color, linewidth=2, label=label)
    ax2.set_xlabel("Vulnerability Score")
    ax2.set_title("KDE by Risk Level")
    ax2.legend()

    fig.suptitle(title, fontsize=13, y=1.02)
    plt.tight_layout()
    return fig


def plot_risk_breakdown(df: pd.DataFrame) -> plt.Figure:
    """Stacked bar: physical vs transition risk contribution by sector."""
    if "sector" not in df.columns:
        raise ValueError("'sector' column required.")

    sector_avg = df.groupby("sector")[
        ["physical_risk_total", "transition_risk_total"]
    ].mean().sort_values("physical_risk_total", ascending=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(sector_avg))
    width = 0.35

    bars1 = ax.bar(x - width/2, sector_avg["physical_risk_total"], width,
                   label="Physical Risk", color="#3498db", alpha=0.8)
    bars2 = ax.bar(x + width/2, sector_avg["transition_risk_total"], width,
                   label="Transition Risk", color="#e74c3c", alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(sector_avg.index, rotation=35, ha="right")
    ax.set_ylabel("Average Risk Score")
    ax.set_title("Physical vs Transition Risk by Sector")
    ax.legend()
    ax.set_ylim(0, 1)
    plt.tight_layout()
    return fig


# ─── Heatmap ─────────────────────────────────────────────────────────────────

def plot_risk_heatmap(
    df: pd.DataFrame,
    x_col: str = "physical_risk_total",
    y_col: str = "transition_risk_total",
    color_col: str = "vulnerability_score",
    title: str = "Risk Space Map",
) -> go.Figure:
    """Interactive Plotly scatter in risk space."""
    cols = [x_col, y_col, color_col]
    for c in cols:
        if c not in df.columns:
            raise ValueError(f"Column '{c}' not found.")

    hover_cols = [c for c in ["company_id", "sector", "region", "risk_level"] if c in df.columns]

    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        color=color_col,
        color_continuous_scale="RdYlGn_r",
        hover_data=hover_cols,
        title=title,
        labels={
            x_col: "Physical Risk Score",
            y_col: "Transition Risk Score",
            color_col: "Vulnerability",
        },
        opacity=0.7,
    )
    # Add quadrant lines
    fig.add_hline(y=0.5, line_dash="dash", line_color="gray", opacity=0.5)
    fig.add_vline(x=0.5, line_dash="dash", line_color="gray", opacity=0.5)

    fig.add_annotation(x=0.75, y=0.75, text="Double Exposure", showarrow=False,
                       font=dict(size=10, color="red"))
    fig.add_annotation(x=0.25, y=0.25, text="Low Risk", showarrow=False,
                       font=dict(size=10, color="green"))
    fig.update_layout(height=550)
    return fig


# ─── Portfolio Dashboard ──────────────────────────────────────────────────────

def plot_portfolio_dashboard(
    metrics: Dict,
    scenario_comparison: Optional[pd.DataFrame] = None,
) -> go.Figure:
    """
    Multi-panel Plotly dashboard for portfolio-level climate risk summary.
    """
    n_rows = 2 if scenario_comparison is not None else 1
    fig = make_subplots(
        rows=n_rows,
        cols=3,
        subplot_titles=[
            "Risk Profile", "Carbon Intensity", "Sector Breakdown",
            *(["Scenario Comparison"] if scenario_comparison is not None else []),
        ],
        specs=[[{"type": "indicator"}, {"type": "indicator"}, {"type": "pie"}]]
        + ([[{"colspan": 3, "type": "bar"}, None, None]] if scenario_comparison is not None else []),
    )

    # Gauge: portfolio vulnerability
    vul = metrics.get("portfolio_vulnerability", 0)
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=vul * 100,
            number={"suffix": "%", "font": {"size": 24}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": risk_color(vul)},
                "steps": [
                    {"range": [0, 25], "color": "#d5f5e3"},
                    {"range": [25, 50], "color": "#fdebd0"},
                    {"range": [50, 75], "color": "#fad7a0"},
                    {"range": [75, 100], "color": "#fadbd8"},
                ],
                "threshold": {"value": vul * 100, "line": {"color": "black", "width": 2}},
            },
            title={"text": "Vulnerability Score"},
        ),
        row=1, col=1,
    )

    # Gauge: WACI
    waci_val = metrics.get("waci", 0)
    fig.add_trace(
        go.Indicator(
            mode="number+delta",
            value=waci_val,
            number={"suffix": " tCO₂/M$", "font": {"size": 20}},
            delta={"reference": 45, "decreasing": {"color": "green"}},
            title={"text": "Carbon Intensity (WACI)"},
        ),
        row=1, col=2,
    )

    # Pie: sector breakdown
    if "sector_breakdown" in metrics:
        sectors = list(metrics["sector_breakdown"].keys())
        weights = list(metrics["sector_breakdown"].values())
        fig.add_trace(
            go.Pie(labels=sectors, values=weights, hole=0.4, name="Sectors"),
            row=1, col=3,
        )

    # Scenario comparison bars
    if scenario_comparison is not None and n_rows == 2:
        scenarios = scenario_comparison.index.tolist()
        cvar_vals = scenario_comparison.get("portfolio_cvar_95", pd.Series()).tolist()
        fig.add_trace(
            go.Bar(
                x=scenarios,
                y=[v * 100 for v in cvar_vals],
                marker_color=["#27ae60", "#f39c12", "#c0392b"],
                name="CVaR 95%",
            ),
            row=2, col=1,
        )

    fig.update_layout(
        height=600,
        title_text="Portfolio Climate Risk Dashboard",
        showlegend=False,
    )
    return fig


# ─── Scenario Analysis ───────────────────────────────────────────────────────

def plot_scenario_comparison(
    scenario_comparison: pd.DataFrame,
) -> go.Figure:
    """Bar chart comparing CVaR across NGFS scenarios."""
    fig = go.Figure()
    colors = {"orderly": "#27ae60", "disorderly": "#f39c12", "hot_house": "#c0392b"}

    for scenario in scenario_comparison.index:
        color = colors.get(scenario, "#95a5a6")
        fig.add_trace(go.Bar(
            name=scenario,
            x=["Mean Loss", "VaR 95%", "CVaR 95%"],
            y=[
                scenario_comparison.loc[scenario, "portfolio_mean_loss"] * 100,
                scenario_comparison.loc[scenario, "portfolio_var_95"] * 100,
                scenario_comparison.loc[scenario, "portfolio_cvar_95"] * 100,
            ],
            marker_color=color,
        ))

    fig.update_layout(
        title="NGFS Scenario Comparison — Portfolio Loss Metrics (% Revenue)",
        yaxis_title="Loss (% of Revenue)",
        barmode="group",
        height=450,
    )
    return fig


# ─── Feature Importance ──────────────────────────────────────────────────────

def plot_feature_importance(
    importance: pd.Series,
    title: str = "Feature Importance (SHAP / Model)",
    top_n: int = 15,
) -> plt.Figure:
    """Horizontal bar chart of feature importance."""
    importance = importance.head(top_n).sort_values()
    fig, ax = plt.subplots(figsize=(9, max(4, len(importance) * 0.35)))
    bars = ax.barh(importance.index, importance.values, color="#3498db", alpha=0.8)
    ax.set_xlabel("Importance")
    ax.set_title(title)
    plt.tight_layout()
    return fig


# ─── Cluster Visualisation ───────────────────────────────────────────────────

def plot_cluster_scatter(df: pd.DataFrame) -> go.Figure:
    """Scatter plot of clusters in physical × transition risk space."""
    if "cluster_id" not in df.columns:
        raise ValueError("Run SectorClusterer.predict() first.")

    fig = px.scatter(
        df,
        x="physical_risk_total",
        y="transition_risk_total",
        color="cluster_label",
        symbol="cluster_label",
        hover_data=[c for c in ["company_id", "sector", "vulnerability_score"] if c in df.columns],
        title="Risk Cluster Map",
        labels={
            "physical_risk_total": "Physical Risk",
            "transition_risk_total": "Transition Risk",
        },
        opacity=0.7,
    )
    fig.update_layout(height=500)
    return fig
