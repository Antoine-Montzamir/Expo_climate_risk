"""
HTML Report Generator

Generates a comprehensive climate risk report for:
- A single company
- A portfolio

Uses Jinja2 templating to produce styled HTML reports.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.utils.helpers import format_pct, get_logger, risk_color, risk_label

logger = get_logger(__name__)

_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{{ title }}</title>
<style>
  body { font-family: 'Segoe UI', Arial, sans-serif; margin: 0; background: #f4f6f9; color: #2c3e50; }
  .header { background: linear-gradient(135deg, #1a252f, #2980b9); color: white; padding: 32px 40px; }
  .header h1 { margin: 0; font-size: 24px; }
  .header .subtitle { opacity: 0.8; margin-top: 6px; font-size: 13px; }
  .container { max-width: 1100px; margin: 30px auto; padding: 0 20px; }
  .card { background: white; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,.08); padding: 24px; margin-bottom: 20px; }
  .card h2 { margin-top: 0; font-size: 16px; color: #2c3e50; border-bottom: 2px solid #eee; padding-bottom: 10px; }
  .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 16px; }
  .kpi { text-align: center; padding: 16px; border-radius: 8px; background: #f8f9fa; }
  .kpi .value { font-size: 28px; font-weight: 700; }
  .kpi .label { font-size: 11px; color: #7f8c8d; margin-top: 4px; }
  .risk-badge { display: inline-block; padding: 4px 12px; border-radius: 20px; color: white; font-weight: 600; font-size: 13px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th { background: #f8f9fa; text-align: left; padding: 10px 12px; border-bottom: 2px solid #dee2e6; font-size: 12px; color: #6c757d; text-transform: uppercase; }
  td { padding: 9px 12px; border-bottom: 1px solid #f0f0f0; }
  tr:hover td { background: #fafafa; }
  .bar-cell { display: flex; align-items: center; gap: 8px; }
  .bar { height: 8px; border-radius: 4px; flex-shrink: 0; }
  .footer { text-align: center; color: #95a5a6; font-size: 11px; padding: 20px; }
  .scenario-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
  .scenario-card { border-radius: 8px; padding: 16px; color: white; }
  .orderly { background: linear-gradient(135deg, #27ae60, #2ecc71); }
  .disorderly { background: linear-gradient(135deg, #d35400, #e67e22); }
  .hot_house { background: linear-gradient(135deg, #922b21, #e74c3c); }
</style>
</head>
<body>
<div class="header">
  <h1>{{ title }}</h1>
  <div class="subtitle">Climate Risk Assessment — TCFD-aligned | Generated {{ date }}</div>
</div>
<div class="container">
{{ content }}
</div>
<div class="footer">
  Corporate Climate Risk Exposure Framework v1.0 — Methodology: TCFD / NGFS / IPCC AR6
</div>
</body>
</html>
"""


class ReportGenerator:
    """
    Generates HTML climate risk reports.

    Usage
    -----
    gen = ReportGenerator()
    gen.company_report(company_row, metrics, scenario_results, path="reports/COMP_001.html")
    gen.portfolio_report(df, portfolio_metrics, path="reports/portfolio.html")
    """

    def company_report(
        self,
        company: pd.Series,
        scenario_results: Optional[Dict[str, pd.DataFrame]] = None,
        output_path: Optional[str | Path] = None,
    ) -> str:
        """Generate a single-company HTML report."""
        company_id = company.get("company_id", "N/A")
        vul = company.get("vulnerability_score", 0)
        rl = company.get("risk_level", risk_label(vul))
        rc = risk_color(vul)

        # KPIs section
        kpis = self._kpi_grid([
            ("Vulnerability", f"{vul:.1%}", rc),
            ("Physical Risk", f"{company.get('physical_risk_total', 0):.1%}", "#3498db"),
            ("Transition Risk", f"{company.get('transition_risk_total', 0):.1%}", "#e74c3c"),
            ("Carbon Intensity", f"{company.get('carbon_intensity', 0):.0f} tCO₂/M$", "#8e44ad"),
            ("ESG Score", f"{company.get('esg_score', 0):.0f}/100", "#27ae60"),
            ("Expected Impact", f"{company.get('total_impact_pct', 0):.1%}", "#e67e22"),
        ])

        # Risk breakdown table
        risk_rows = [
            ("Flood Risk",            company.get("flood_risk_score", 0)),
            ("Storm Risk",            company.get("storm_risk_score", 0)),
            ("Wildfire Risk",         company.get("wildfire_risk_score", 0)),
            ("Heat Stress",           company.get("heat_stress_score", 0)),
            ("Sea Level Rise",        company.get("sea_level_rise_score", 0)),
            ("Drought Risk",          company.get("drought_risk_score", 0)),
            ("Policy Risk",           company.get("policy_risk_score", 0)),
            ("Technology Risk",       company.get("technology_risk_score", 0)),
            ("Market Risk",           company.get("market_risk_score", 0)),
            ("Reputation Risk",       company.get("reputation_risk_score", 0)),
        ]
        risk_table = self._risk_table(risk_rows)

        # Scenario section
        scenario_html = ""
        if scenario_results:
            scenario_html = self._scenario_section(company_id, scenario_results)

        content = f"""
        <div class="card">
          <h2>Company Overview</h2>
          <p>
            <strong>{company.get('name', company_id)}</strong> &nbsp;|&nbsp;
            {company.get('sector', '')} &nbsp;|&nbsp;
            {company.get('region', '')} &nbsp;|&nbsp;
            Revenue: {company.get('revenue_musd', 0):,.0f} M$ &nbsp;|&nbsp;
            <span class="risk-badge" style="background:{rc}">{rl}</span>
          </p>
        </div>
        <div class="card">
          <h2>Key Risk Indicators</h2>
          {kpis}
        </div>
        <div class="card">
          <h2>Risk Component Breakdown</h2>
          {risk_table}
        </div>
        {scenario_html}
        """

        html = _TEMPLATE.replace("{{ title }}", f"Climate Risk Report — {company_id}")
        html = html.replace("{{ date }}", datetime.utcnow().strftime("%Y-%m-%d"))
        html = html.replace("{{ content }}", content)

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(html)
            logger.info(f"Company report saved to {output_path}")
        return html

    def portfolio_report(
        self,
        df: pd.DataFrame,
        metrics: Dict[str, Any],
        scenario_comparison: Optional[pd.DataFrame] = None,
        output_path: Optional[str | Path] = None,
    ) -> str:
        """Generate a portfolio-level HTML report."""
        vul = metrics.get("portfolio_vulnerability", 0)
        rc = risk_color(vul)

        kpis = self._kpi_grid([
            ("Portfolio Vulnerability", f"{vul:.1%}", rc),
            ("Exp. Impact (avg)", f"{metrics.get('portfolio_expected_impact_pct', 0):.1%}", "#e67e22"),
            ("WACI", f"{metrics.get('waci', 0):.0f} tCO₂/M$", "#8e44ad"),
            ("Paris Aligned", f"{metrics.get('pct_paris_aligned', 0):.0%}", "#27ae60"),
            ("High Risk Holdings", f"{metrics.get('pct_high_risk', 0):.0%}", "#e74c3c"),
            ("N Holdings", str(len(df)), "#3498db"),
        ])

        # Top risky companies table
        top_risky = df.nlargest(10, "vulnerability_score")[
            [c for c in ["company_id", "sector", "region", "vulnerability_score",
                          "risk_level", "total_impact_pct"] if c in df.columns]
        ]
        top_table = top_risky.to_html(index=False, classes="", border=0,
                                       float_format=lambda x: f"{x:.3f}")

        scenario_html = ""
        if scenario_comparison is not None:
            rows = ""
            for scenario in scenario_comparison.index:
                s_class = scenario
                mean = scenario_comparison.loc[scenario, "portfolio_mean_loss"]
                cvar = scenario_comparison.loc[scenario, "portfolio_cvar_95"]
                rows += f"""
                <div class="scenario-card {s_class}">
                  <strong>{scenario.replace('_', ' ').title()}</strong><br>
                  Mean Loss: {mean:.1%}<br>
                  CVaR 95%: {cvar:.1%}
                </div>"""
            scenario_html = f"""
            <div class="card">
              <h2>Scenario Analysis (NGFS)</h2>
              <div class="scenario-grid">{rows}</div>
            </div>"""

        content = f"""
        <div class="card">
          <h2>Portfolio Summary — {len(df)} Holdings</h2>
          {kpis}
        </div>
        {scenario_html}
        <div class="card">
          <h2>Top 10 Highest-Risk Holdings</h2>
          {top_table}
        </div>
        """
        html = _TEMPLATE.replace("{{ title }}", "Portfolio Climate Risk Report")
        html = html.replace("{{ date }}", datetime.utcnow().strftime("%Y-%m-%d"))
        html = html.replace("{{ content }}", content)

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(html)
            logger.info(f"Portfolio report saved to {output_path}")
        return html

    # ─── Helpers ─────────────────────────────────────────────────────────────

    def _kpi_grid(self, kpis: list[tuple]) -> str:
        cells = ""
        for label, value, color in kpis:
            cells += f"""
            <div class="kpi">
              <div class="value" style="color:{color}">{value}</div>
              <div class="label">{label}</div>
            </div>"""
        return f'<div class="kpi-grid">{cells}</div>'

    def _risk_table(self, rows: list[tuple]) -> str:
        html = """<table><thead><tr>
          <th>Risk Component</th><th>Score</th><th>Visual</th>
        </tr></thead><tbody>"""
        for label, score in rows:
            color = risk_color(score)
            width = int(score * 100)
            html += f"""<tr>
              <td>{label}</td>
              <td>{score:.3f}</td>
              <td><div class="bar-cell">
                <div class="bar" style="width:{width}px;background:{color}"></div>
                <small>{score:.0%}</small>
              </div></td>
            </tr>"""
        html += "</tbody></table>"
        return html

    def _scenario_section(
        self, company_id: str, scenario_results: Dict[str, pd.DataFrame]
    ) -> str:
        rows = ""
        for scenario_key, df in scenario_results.items():
            company_row = df[df["company_id"] == company_id]
            if len(company_row) == 0:
                continue
            r = company_row.iloc[0]
            s_class = scenario_key
            rows += f"""
            <div class="scenario-card {s_class}">
              <strong>{r.get('scenario_name', scenario_key)}</strong><br>
              Mean Loss: {r.get('mean_loss', 0):.1%}<br>
              CVaR 95%: {r.get('cvar_95', 0):.1%}
            </div>"""
        if not rows:
            return ""
        return f"""<div class="card">
          <h2>Scenario Analysis (NGFS)</h2>
          <div class="scenario-grid">{rows}</div>
        </div>"""
