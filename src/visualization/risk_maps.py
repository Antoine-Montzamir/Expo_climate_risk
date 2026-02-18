"""
Geographic risk maps using Plotly choropleth and Folium.

Maps visualise:
- Regional risk concentration
- Physical vs transition risk by country/region
- Scenario-adjusted risk maps
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.utils.helpers import get_logger

logger = get_logger(__name__)

# Approximate centroid coordinates for our 6 regions
REGION_COORDS = {
    "North America":      {"lat": 45.0,  "lon": -100.0},
    "Europe":             {"lat": 52.0,  "lon":   15.0},
    "Asia Pacific":       {"lat": 25.0,  "lon":  110.0},
    "Latin America":      {"lat": -10.0, "lon":  -60.0},
    "Middle East & Africa": {"lat": 10.0, "lon":   25.0},
    "South Asia":         {"lat": 23.0,  "lon":   80.0},
}


def plot_regional_risk_bubble(
    df: pd.DataFrame,
    value_col: str = "vulnerability_score",
    title: str = "Regional Climate Risk Exposure",
) -> go.Figure:
    """
    Bubble map: one bubble per region, size = n_companies,
    colour = mean vulnerability score.
    """
    if "region" not in df.columns:
        raise ValueError("'region' column required.")

    regional = df.groupby("region").agg(
        mean_score=(value_col, "mean"),
        n_companies=("company_id" if "company_id" in df.columns else value_col, "count"),
        mean_physical=("physical_risk_total", "mean") if "physical_risk_total" in df.columns else (value_col, "mean"),
        mean_transition=("transition_risk_total", "mean") if "transition_risk_total" in df.columns else (value_col, "mean"),
    ).reset_index()

    regional["lat"] = regional["region"].map(lambda r: REGION_COORDS.get(r, {}).get("lat", 0))
    regional["lon"] = regional["region"].map(lambda r: REGION_COORDS.get(r, {}).get("lon", 0))

    fig = go.Figure(go.Scattergeo(
        lat=regional["lat"],
        lon=regional["lon"],
        text=regional.apply(
            lambda r: (
                f"<b>{r['region']}</b><br>"
                f"Companies: {r['n_companies']}<br>"
                f"Vulnerability: {r['mean_score']:.2f}"
            ),
            axis=1,
        ),
        hoverinfo="text",
        mode="markers",
        marker=dict(
            size=regional["n_companies"] / regional["n_companies"].max() * 60 + 10,
            color=regional["mean_score"],
            colorscale="RdYlGn_r",
            cmin=0, cmax=1,
            colorbar_title="Vulnerability",
            line_color="white",
            line_width=1,
            opacity=0.8,
        ),
    ))

    fig.update_geos(
        showland=True, landcolor="#f8f9fa",
        showocean=True, oceancolor="#d6eaf8",
        showcoastlines=True, coastlinecolor="lightgray",
        showcountries=True, countrycolor="lightgray",
        projection_type="natural earth",
    )
    fig.update_layout(
        title=title,
        height=500,
        margin={"r": 0, "t": 50, "l": 0, "b": 0},
    )
    return fig


def plot_sector_region_heatmap(
    df: pd.DataFrame,
    value_col: str = "vulnerability_score",
    title: str = "Risk Heatmap: Sector × Region",
) -> go.Figure:
    """
    Heatmap of mean vulnerability by sector and region.
    """
    if "sector" not in df.columns or "region" not in df.columns:
        raise ValueError("'sector' and 'region' columns required.")

    pivot = df.pivot_table(
        values=value_col,
        index="sector",
        columns="region",
        aggfunc="mean",
    ).fillna(0)

    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale="RdYlGn_r",
        zmin=0, zmax=1,
        colorbar_title="Vulnerability",
        text=np.round(pivot.values, 2),
        texttemplate="%{text}",
        hovertemplate="Sector: %{y}<br>Region: %{x}<br>Score: %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(
        title=title,
        height=450,
        xaxis_title="Region",
        yaxis_title="Sector",
    )
    return fig


def plot_risk_treemap(
    df: pd.DataFrame,
    value_col: str = "total_impact_musd",
    title: str = "Financial Climate Risk Exposure (M$)",
) -> go.Figure:
    """
    Treemap by sector → company, sized by financial impact.
    """
    if value_col not in df.columns:
        fallback = "total_impact_pct"
        if fallback in df.columns:
            value_col = fallback
        else:
            logger.warning(f"Column '{value_col}' not found.")
            return go.Figure()

    path_cols = ["sector", "region"] if "region" in df.columns else ["sector"]
    if "company_id" in df.columns:
        path_cols.append("company_id")

    fig = px.treemap(
        df,
        path=path_cols,
        values=value_col,
        color="vulnerability_score" if "vulnerability_score" in df.columns else value_col,
        color_continuous_scale="RdYlGn_r",
        title=title,
    )
    fig.update_layout(height=550)
    return fig


def plot_scatter_physical_transition(
    df: pd.DataFrame,
    scenario_col: Optional[str] = None,
) -> go.Figure:
    """
    Scatter: physical risk (x) vs transition risk (y),
    coloured by vulnerability, sized by revenue.
    """
    x_col = "physical_risk_total"
    y_col = "transition_risk_total"
    color_col = "vulnerability_score"
    size_col = "revenue_musd" if "revenue_musd" in df.columns else None

    for c in [x_col, y_col, color_col]:
        if c not in df.columns:
            raise ValueError(f"Column '{c}' required.")

    hover = [c for c in ["company_id", "sector", "region", "risk_level", "revenue_musd"]
             if c in df.columns]

    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        color=color_col,
        size=size_col,
        size_max=30,
        color_continuous_scale="RdYlGn_r",
        hover_data=hover,
        title="Physical vs Transition Risk Space",
        labels={x_col: "Physical Risk", y_col: "Transition Risk"},
        opacity=0.65,
    )

    # Quadrant dividers
    fig.add_hline(y=0.5, line_dash="dot", line_color="gray", opacity=0.4)
    fig.add_vline(x=0.5, line_dash="dot", line_color="gray", opacity=0.4)

    annotations = [
        (0.75, 0.85, "Double Exposure", "red"),
        (0.15, 0.85, "High Transition", "#e67e22"),
        (0.75, 0.15, "High Physical", "#3498db"),
        (0.15, 0.15, "Low Risk", "green"),
    ]
    for x, y, text, color in annotations:
        fig.add_annotation(
            x=x, y=y, text=text, showarrow=False,
            font=dict(size=9, color=color), opacity=0.7,
        )
    fig.update_layout(height=530)
    return fig
