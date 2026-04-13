"""
visualizations.py — Plotly chart builders for the Streamlit dashboard.
All charts use a dark, data-lab aesthetic with a consistent color palette.
"""

import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import List, Optional
import pandas as pd

from bayesian_model import DayResult, BayesianState

# ── Color Palette ────────────────────────────────────────────────────────────
CLR_A       = "#60a5fa"    # cool blue  → Control A
CLR_B       = "#34d399"    # emerald    → Treatment B
CLR_WIN     = "#f59e0b"    # amber      → early stop line
CLR_DANGER  = "#f87171"    # red
CLR_BG      = "#0f172a"    # dark navy
CLR_SURFACE = "#1e293b"    # card bg
CLR_TEXT    = "#e2e8f0"    # light text
CLR_GRID    = "#334155"    # subtle grid

LAYOUT_BASE = dict(
    paper_bgcolor=CLR_BG,
    plot_bgcolor=CLR_SURFACE,
    font=dict(family="JetBrains Mono, monospace", color=CLR_TEXT, size=12),
    margin=dict(l=50, r=30, t=60, b=50),
    xaxis=dict(gridcolor=CLR_GRID, zerolinecolor=CLR_GRID),
    yaxis=dict(gridcolor=CLR_GRID, zerolinecolor=CLR_GRID),
)


def _base_layout(**overrides) -> dict:
    layout = dict(**LAYOUT_BASE)
    layout.update(overrides)
    return layout


# ─────────────────────────────────────────────────────────────────────────────
# 1. Probability B beats A over time
# ─────────────────────────────────────────────────────────────────────────────
def plot_prob_over_time(day_results: List[DayResult], test_name: str) -> go.Figure:
    days  = [r.day for r in day_results]
    probs = [r.prob_b_beats_a for r in day_results]
    
    # Find early stop day
    stop_day = next((r.day for r in day_results if r.early_stop), None)

    fig = go.Figure()

    # Confidence band: shade above 95% green, below 5% red
    fig.add_hrect(y0=0.95, y1=1.0, fillcolor=CLR_B, opacity=0.08, line_width=0)
    fig.add_hrect(y0=0.0, y1=0.05, fillcolor=CLR_DANGER, opacity=0.08, line_width=0)

    # Threshold lines
    fig.add_hline(y=0.95, line_dash="dot", line_color=CLR_B,
                  annotation_text="95% threshold (B wins)", annotation_position="top right",
                  annotation_font_color=CLR_B)
    fig.add_hline(y=0.05, line_dash="dot", line_color=CLR_DANGER,
                  annotation_text="5% threshold (A wins)", annotation_position="bottom right",
                  annotation_font_color=CLR_DANGER)
    fig.add_hline(y=0.50, line_dash="dot", line_color=CLR_GRID, opacity=0.5)

    # Main probability curve
    fig.add_trace(go.Scatter(
        x=days, y=probs, mode="lines",
        line=dict(color=CLR_B, width=3),
        fill="tozeroy", fillcolor=f"rgba(52,211,153,0.08)",
        name="P(B > A)",
        hovertemplate="Day %{x}<br>P(B > A) = %{y:.1%}<extra></extra>"
    ))

    # Early stop marker
    if stop_day:
        stop_prob = probs[stop_day - 1]
        fig.add_vline(x=stop_day, line_dash="dash", line_color=CLR_WIN, line_width=2)
        fig.add_trace(go.Scatter(
            x=[stop_day], y=[stop_prob],
            mode="markers+text",
            marker=dict(color=CLR_WIN, size=14, symbol="star"),
            text=["  🏆 Winner declared"],
            textposition="middle right",
            textfont=dict(color=CLR_WIN, size=11),
            name="Early stop",
            hovertemplate=f"Day {stop_day}: Winner declared!<extra></extra>"
        ))

    fig.update_layout(**_base_layout(
        title=dict(text=f"<b>P(B beats A) over time</b> — {test_name}", x=0.01, font=dict(size=16)),
        yaxis=dict(tickformat=".0%", range=[0, 1], gridcolor=CLR_GRID, zerolinecolor=CLR_GRID),
        xaxis_title="Day", yaxis_title="Probability B > A",
        showlegend=True,
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=CLR_GRID)
    ))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2. Posterior distributions (final state)
# ─────────────────────────────────────────────────────────────────────────────
def plot_posterior_distributions(
    state_a: BayesianState,
    state_b: BayesianState,
    metric: str,
    test_name: str
) -> go.Figure:
    x = np.linspace(0, 1, 500) if metric != "revenue" else np.linspace(0, 60, 500)
    rng = np.random.default_rng(42)
    N = 50_000

    if metric in ("conversion", "ctr"):
        samples_a = rng.beta(state_a.alpha, state_a.beta, N)
        samples_b = rng.beta(state_b.alpha, state_b.beta, N)
        xlabel = "Conversion Rate" if metric == "conversion" else "Click-Through Rate"
    else:
        se_a = max(state_a.mean * 0.3, 1) / max(np.sqrt(state_a.n), 1)
        se_b = max(state_b.mean * 0.3, 1) / max(np.sqrt(state_b.n), 1)
        samples_a = rng.normal(state_a.mean, se_a, N)
        samples_b = rng.normal(state_b.mean, se_b, N)
        xlabel = "Revenue per User ($)"

    from scipy.stats import gaussian_kde
    kde_a = gaussian_kde(samples_a, bw_method=0.1)
    kde_b = gaussian_kde(samples_b, bw_method=0.1)
    lo = min(samples_a.min(), samples_b.min())
    hi = max(samples_a.max(), samples_b.max())
    x  = np.linspace(lo, hi, 500)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=kde_a(x), mode="lines",
        fill="tozeroy", fillcolor=f"rgba(96,165,250,0.18)",
        line=dict(color=CLR_A, width=2.5),
        name=f"A (Control) — μ={state_a.posterior_mean:.4f}",
        hovertemplate=f"Rate=%{{x:.4f}}<extra>Control A</extra>"
    ))
    fig.add_trace(go.Scatter(
        x=x, y=kde_b(x), mode="lines",
        fill="tozeroy", fillcolor=f"rgba(52,211,153,0.18)",
        line=dict(color=CLR_B, width=2.5),
        name=f"B (Treatment) — μ={state_b.posterior_mean:.4f}",
        hovertemplate=f"Rate=%{{x:.4f}}<extra>Treatment B</extra>"
    ))

    # Mark posterior means
    for state, clr, lbl in [(state_a, CLR_A, "A"), (state_b, CLR_B, "B")]:
        fig.add_vline(x=state.posterior_mean, line_dash="dash", line_color=clr, opacity=0.7,
                      annotation_text=f"  μ_{lbl}", annotation_font_color=clr)

    fig.update_layout(**_base_layout(
        title=dict(text=f"<b>Posterior Distributions</b> — {test_name}", x=0.01, font=dict(size=16)),
        xaxis_title=xlabel, yaxis_title="Density",
        showlegend=True,
        legend=dict(bgcolor="rgba(0,0,0,0)")
    ))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3. Cumulative conversion/rate over time (both variants)
# ─────────────────────────────────────────────────────────────────────────────
def plot_running_rates(df_a, df_b, metric: str, test_name: str,
                       stop_day: Optional[int] = None) -> go.Figure:
    ylabel = {"conversion": "Conversion Rate", "ctr": "Click-Through Rate", "revenue": "Revenue/User ($)"}[metric]
    fmt    = ".2%" if metric != "revenue" else "$.2f"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_a.day, y=df_a.rate, mode="lines",
        line=dict(color=CLR_A, width=2.5),
        name="A — Control",
        hovertemplate=f"Day %{{x}}<br>{ylabel} = %{{y:{fmt}}}<extra>Control A</extra>"
    ))
    fig.add_trace(go.Scatter(
        x=df_b.day, y=df_b.rate, mode="lines",
        line=dict(color=CLR_B, width=2.5),
        name="B — Treatment",
        hovertemplate=f"Day %{{x}}<br>{ylabel} = %{{y:{fmt}}}<extra>Treatment B</extra>"
    ))
    if stop_day:
        fig.add_vline(x=stop_day, line_dash="dash", line_color=CLR_WIN, line_width=2,
                      annotation_text=f"  Stop day {stop_day}", annotation_font_color=CLR_WIN)

    fig.update_layout(**_base_layout(
        title=dict(text=f"<b>Running {ylabel}</b> — {test_name}", x=0.01, font=dict(size=16)),
        xaxis_title="Day", yaxis_title=ylabel,
        showlegend=True, legend=dict(bgcolor="rgba(0,0,0,0)")
    ))
    if metric != "revenue":
        fig.update_yaxes(tickformat=".1%")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4. Portfolio summary: time saved across all 12 tests
# ─────────────────────────────────────────────────────────────────────────────
def plot_time_savings_summary(savings_data: List[dict]) -> go.Figure:
    """Bar chart showing days saved per test with winner annotation."""
    names    = [d["name"]       for d in savings_data]
    saved    = [d["days_saved"] for d in savings_data]
    winners  = [d["winner"]     for d in savings_data]
    colors   = [CLR_B if w == "B" else CLR_A if w == "A" else CLR_GRID for w in winners]

    fig = go.Figure(go.Bar(
        x=names, y=saved,
        marker_color=colors,
        text=[f"{s}d saved<br>Winner: {w}" for s, w in zip(saved, winners)],
        textposition="outside",
        textfont=dict(size=10, color=CLR_TEXT),
        hovertemplate="%{x}<br>Days saved: %{y}<extra></extra>"
    ))

    avg = np.mean(saved)
    fig.add_hline(y=avg, line_dash="dot", line_color=CLR_WIN,
                  annotation_text=f"  Avg: {avg:.1f} days saved",
                  annotation_font_color=CLR_WIN)

    fig.update_layout(**_base_layout(
        title=dict(text="<b>Time Saved vs Traditional Testing</b> — All 12 Experiments", x=0.01, font=dict(size=16)),
        xaxis_title="", yaxis_title="Days Saved",
        xaxis=dict(tickangle=-35, gridcolor=CLR_GRID),
        showlegend=False, height=420
    ))
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 5. Bayesian vs Frequentist comparison table data
# ─────────────────────────────────────────────────────────────────────────────
def plot_method_comparison(bayes_days: int, freq_days: int, test_name: str) -> go.Figure:
    categories = ["Bayesian (Early Stop)", "Traditional (Fixed Horizon)"]
    values     = [bayes_days, freq_days]
    colors     = [CLR_B, CLR_DANGER]

    fig = go.Figure(go.Bar(
        y=categories, x=values, orientation="h",
        marker_color=colors,
        text=[f"{v} days" for v in values],
        textposition="inside", textfont=dict(size=14, color="#fff"),
        hovertemplate="%{y}: %{x} days<extra></extra>"
    ))
    fig.update_layout(**_base_layout(
        title=dict(text=f"<b>Method Comparison</b> — {test_name}", x=0.01, font=dict(size=15)),
        xaxis_title="Days to Decision", yaxis_title="",
        height=200, margin=dict(l=200, r=60, t=50, b=40),
        showlegend=False
    ))
    return fig