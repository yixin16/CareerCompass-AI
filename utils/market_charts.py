"""
Market Intelligence Charts
Plotly-based visualisations for the Market Intelligence tab.
"""

from typing import Dict, List, Optional
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd


def plot_skill_demand_bar(ranking: List[Dict], top_n: int = 20) -> go.Figure:
    """
    Horizontal bar chart of skill demand scores.
    Color-coded by domain.
    """
    data = ranking[:top_n]
    if not data:
        return _empty_figure("No demand data available")

    domain_colors = {
        "Programming": "#6366f1",
        "Data & AI": "#f59e0b",
        "Cloud & DevOps": "#10b981",
        "Web & UI": "#3b82f6",
        "Soft Skills": "#ec4899",
        "Other": "#6b7280",
    }

    fig = go.Figure()

    # Group by domain for legend
    domains_seen = set()
    for item in reversed(data):
        domain = item.get("domain", "Other")
        show_legend = domain not in domains_seen
        domains_seen.add(domain)

        fig.add_trace(go.Bar(
            y=[item["skill"]],
            x=[item["demand_score"]],
            orientation="h",
            name=domain,
            showlegend=show_legend,
            marker_color=domain_colors.get(domain, "#6b7280"),
            text=f"{item['frequency_pct']}%",
            textposition="outside",
            hovertemplate=(
                f"<b>{item['skill']}</b><br>"
                f"Frequency: {item['frequency_pct']}%<br>"
                f"Domain: {domain}<br>"
                f"Demand Score: {item['demand_score']}"
                "<extra></extra>"
            ),
        ))

    fig.update_layout(
        title="📊 Skill Demand Ranking (Frequency × Domain Weight)",
        xaxis_title="Demand Score",
        yaxis_title="",
        barmode="stack",
        template="plotly_dark",
        height=max(400, top_n * 28),
        margin=dict(l=140, r=60, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )

    return fig


def plot_skill_frequency_treemap(frequency: Dict[str, float], top_n: int = 25) -> go.Figure:
    """
    Treemap of skill frequency — size proportional to market %.
    """
    if not frequency:
        return _empty_figure("No frequency data available")

    # Take top N
    sorted_skills = sorted(frequency.items(), key=lambda x: x[1], reverse=True)[:top_n]

    labels = [s[0] for s in sorted_skills]
    values = [s[1] for s in sorted_skills]
    parents = ["" for _ in sorted_skills]

    fig = go.Figure(go.Treemap(
        labels=labels,
        parents=parents,
        values=values,
        textinfo="label+value",
        texttemplate="<b>%{label}</b><br>%{value}%",
        marker=dict(
            colorscale="Viridis",
            cmin=min(values),
            cmax=max(values),
        ),
        hovertemplate="<b>%{label}</b><br>Market penetration: %{value}%<extra></extra>",
    ))

    fig.update_layout(
        title="🗺️ Market Skill Landscape",
        template="plotly_dark",
        height=500,
        margin=dict(l=10, r=10, t=50, b=10),
    )

    return fig


def plot_trend_lines(df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """
    Multi-line time-series chart of skill frequency over time.
    Shows the top N most volatile skills.
    """
    if df is None or df.empty:
        return _empty_figure("Not enough historical data for trends (need ≥2 snapshots)")

    # Select top N skills by variance (most interesting trends)
    variance = df.var().sort_values(ascending=False)
    top_skills = variance.head(top_n).index.tolist()

    fig = go.Figure()

    colors = px.colors.qualitative.Set2
    for i, skill in enumerate(top_skills):
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df[skill],
            mode="lines+markers",
            name=skill,
            line=dict(width=2, color=colors[i % len(colors)]),
            marker=dict(size=6),
            hovertemplate=f"<b>{skill}</b><br>Date: %{{x}}<br>Frequency: %{{y:.1f}}%<extra></extra>",
        ))

    fig.update_layout(
        title="📈 Skill Demand Trends Over Time",
        xaxis_title="Date",
        yaxis_title="Market Frequency (%)",
        template="plotly_dark",
        height=450,
        margin=dict(t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        hovermode="x unified",
    )

    return fig


def plot_technology_growth(trends: List[Dict], top_n: int = 15) -> go.Figure:
    """
    Delta bar chart: green = rising, red = declining, gray = stable.
    """
    if not trends:
        return _empty_figure("No trend comparison data (need ≥2 snapshots)")

    # Filter out tiny deltas and take top N by absolute delta
    significant = [t for t in trends if abs(t["delta"]) >= 1.0][:top_n]
    if not significant:
        return _empty_figure("No significant skill changes detected between snapshots")

    fig = go.Figure()

    for item in reversed(significant):
        color = "#10b981" if item["delta"] > 0 else "#ef4444" if item["delta"] < 0 else "#6b7280"
        symbol = "🔺" if item["trend"] == "rising" else "🔻" if item["trend"] == "declining" else "➡️"

        fig.add_trace(go.Bar(
            y=[item["skill"]],
            x=[item["delta"]],
            orientation="h",
            marker_color=color,
            showlegend=False,
            text=f"{symbol} {item['delta']:+.1f}pp",
            textposition="outside",
            hovertemplate=(
                f"<b>{item['skill']}</b><br>"
                f"Current: {item['current']}%<br>"
                f"Previous: {item['previous']}%<br>"
                f"Change: {item['delta']:+.1f}pp<br>"
                f"Trend: {item['trend'].title()}"
                "<extra></extra>"
            ),
        ))

    fig.update_layout(
        title="🔄 Technology Growth / Decline",
        xaxis_title="Change (percentage points)",
        yaxis_title="",
        template="plotly_dark",
        height=max(300, len(significant) * 30),
        margin=dict(l=140, r=80, t=60, b=40),
    )

    # Add zero line
    fig.add_vline(x=0, line_dash="dash", line_color="white", opacity=0.3)

    return fig


def plot_salary_distribution(salary_signals: Dict) -> go.Figure:
    """
    Box/bar chart showing salary range and median.
    """
    if not salary_signals or salary_signals.get("mentions", 0) == 0:
        return _empty_figure("No salary data found in job listings")

    raw = salary_signals.get("raw_values", [])
    currency = salary_signals.get("currency", "USD")

    if len(raw) >= 3:
        # Box plot for sufficient data
        fig = go.Figure(go.Box(
            y=raw,
            name="Salary Distribution",
            marker_color="#6366f1",
            boxmean=True,
            hovertemplate=f"{currency} %{{y:,.0f}}<extra></extra>",
        ))
    else:
        # Simple bar for sparse data
        fig = go.Figure(go.Bar(
            x=["Minimum", "Median", "Maximum"],
            y=[salary_signals["min"], salary_signals["median"], salary_signals["max"]],
            marker_color=["#ef4444", "#f59e0b", "#10b981"],
            text=[f"{currency} {v:,}" for v in [salary_signals["min"], salary_signals["median"], salary_signals["max"]]],
            textposition="outside",
        ))

    fig.update_layout(
        title=f"💰 Salary Signals ({currency}) — {salary_signals['mentions']} mentions found",
        yaxis_title=f"Salary ({currency})",
        template="plotly_dark",
        height=350,
        margin=dict(t=60, b=40),
    )

    return fig


def _empty_figure(message: str) -> go.Figure:
    """Return a placeholder figure with a message."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=16, color="#9ca3af"),
    )
    fig.update_layout(
        template="plotly_dark",
        height=250,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig
