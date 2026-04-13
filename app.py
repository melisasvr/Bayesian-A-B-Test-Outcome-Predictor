"""
app.py — Streamlit Dashboard: A/B Test Outcome Predictor
Run with: streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
from datetime import datetime

from simulate import PRESET_SCENARIOS, simulate_test, TestConfig
from bayesian_model import (
    run_bayesian_analysis, compute_traditional_result,
    get_early_stop_day, compute_time_saved
)
from visualizations import (
    plot_prob_over_time, plot_posterior_distributions,
    plot_running_rates, plot_time_savings_summary, plot_method_comparison
)
from export_report import build_csv_report, build_text_summary, build_portfolio_csv

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bayesian A/B Test Predictor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600;700&family=Syne:wght@400;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'JetBrains Mono', monospace;
    background-color: #0f172a;
    color: #e2e8f0;
}
.stApp { background-color: #0f172a; }
section[data-testid="stSidebar"] {
    background-color: #0f172a;
    border-right: 1px solid #1e293b;
}
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #1e293b 0%, #162032 100%);
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 16px 20px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
}
div[data-testid="metric-container"] label {
    font-size: 10px !important;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #64748b !important;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 28px !important;
    font-weight: 700;
    color: #f1f5f9 !important;
}
h1 { font-family: 'Syne', sans-serif !important; font-weight: 800 !important;
     letter-spacing: -0.02em; color: #f8fafc !important; }
h2 { font-family: 'Syne', sans-serif !important; font-weight: 700 !important;
     color: #e2e8f0 !important; }
h3 { color: #94a3b8 !important; font-weight: 400 !important; letter-spacing: 0.05em; }
.stTabs [data-baseweb="tab-list"] { background: #1e293b; border-radius: 8px; gap: 0; }
.stTabs [data-baseweb="tab"] {
    color: #64748b; font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase;
    padding: 8px 20px; border-radius: 6px;
}
.stTabs [aria-selected="true"] { background: #334155 !important; color: #34d399 !important; }
.stSelectbox label, .stSlider label { color: #94a3b8 !important; font-size: 11px; letter-spacing: 0.08em; }
.info-box {
    background: #162032; border-left: 3px solid #34d399; border-radius: 6px;
    padding: 14px 18px; margin: 12px 0; font-size: 13px; line-height: 1.6; color: #cbd5e1;
}
.warn-box {
    background: #1c1a10; border-left: 3px solid #f59e0b; border-radius: 6px;
    padding: 14px 18px; margin: 12px 0; font-size: 13px; color: #fcd34d;
}
.export-box {
    background: #0f2a1e; border: 1px solid #1e4a33; border-radius: 10px;
    padding: 20px 24px; margin: 20px 0 8px 0;
}
.hero-stat {
    font-family: 'Syne', sans-serif; font-size: 52px; font-weight: 800;
    background: linear-gradient(135deg, #34d399, #60a5fa);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; line-height: 1;
}
.badge { display: inline-block; padding: 3px 10px; border-radius: 99px;
         font-size: 11px; letter-spacing: 0.1em; font-weight: 600; }
.badge-b    { background: rgba(52,211,153,0.15); color: #34d399; border: 1px solid #34d399; }
.badge-a    { background: rgba(96,165,250,0.15); color: #60a5fa; border: 1px solid #60a5fa; }
.badge-null { background: rgba(148,163,184,0.15); color: #94a3b8; border: 1px solid #334155; }
div[data-testid="stDownloadButton"] > button {
    background: transparent !important; border: 1px solid #334155 !important;
    color: #94a3b8 !important; font-size: 12px !important; letter-spacing: 0.06em;
    border-radius: 6px !important; padding: 6px 14px !important; transition: all 0.2s;
}
div[data-testid="stDownloadButton"] > button:hover {
    border-color: #34d399 !important; color: #34d399 !important;
}
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ A/B Predictor")
    st.markdown("<p style='color:#475569;font-size:11px;margin-top:-12px'>Bayesian Early Stopping Engine</p>", unsafe_allow_html=True)
    st.divider()

    scenario_names = [s.name for s in PRESET_SCENARIOS]
    selected_name  = st.selectbox("🔬 Select Experiment", scenario_names, index=0)
    selected_cfg   = next(s for s in PRESET_SCENARIOS if s.name == selected_name)

    st.markdown("---")
    st.markdown("**Custom Override**")
    custom_baseline  = st.slider("Control rate (A)", 0.01, 0.40, float(selected_cfg.baseline_rate), 0.005, format="%.3f")
    custom_treatment = st.slider("Treatment rate (B)", 0.01, 0.40, float(selected_cfg.treatment_rate), 0.005, format="%.3f")
    custom_n         = st.slider("Users per variant", 1000, 10000, selected_cfg.n_users, 500)
    use_custom       = st.checkbox("Use custom values", value=False)

    st.markdown("---")
    confidence_thresh = st.slider("Confidence threshold", 0.80, 0.99, 0.95, 0.01, format="%.2f")
    st.markdown(f"<div class='info-box'>Winner declared when P(B>A) ≥ <b>{confidence_thresh:.0%}</b> or ≤ {1-confidence_thresh:.0%}</div>", unsafe_allow_html=True)

    run_btn = st.button("▶ Run Analysis", use_container_width=True, type="primary")
    st.markdown("---")
    st.markdown("<p style='color:#334155;font-size:10px'>Beta-Binomial conjugate priors<br>Monte Carlo posterior sampling<br>n=10,000 draws per update</p>", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("<h1>Bayesian A/B Test Outcome Predictor</h1>", unsafe_allow_html=True)
st.markdown("<h3>EARLY STOPPING · POSTERIOR INFERENCE · REAL-TIME BELIEF UPDATING</h3>", unsafe_allow_html=True)
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["📊 Single Experiment", "🏁 Portfolio Summary", "📖 How It Works"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Single Experiment
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    cfg = TestConfig(
        name=f"Custom: {selected_name}" if use_custom else selected_name,
        metric=selected_cfg.metric,
        baseline_rate=custom_baseline   if use_custom else selected_cfg.baseline_rate,
        treatment_rate=custom_treatment if use_custom else selected_cfg.treatment_rate,
        n_users=custom_n                if use_custom else selected_cfg.n_users,
        seed=selected_cfg.seed,
    )

    with st.spinner("Running Bayesian inference..."):
        df_a, df_b                    = simulate_test(cfg)
        day_results, state_a, state_b = run_bayesian_analysis(df_a, df_b, cfg.metric)
        freq_result                   = compute_traditional_result(df_a, df_b, cfg.metric)
        savings                       = compute_time_saved(day_results)
        stop_day                      = get_early_stop_day(day_results)

    final_prob = day_results[-1].prob_b_beats_a
    final_lift = day_results[-1].expected_lift

    winner_label = "No Clear Winner"; badge_cls = "badge-null"
    if stop_day:
        if final_prob >= 0.95:
            winner_label = "Treatment B Wins 🏆"; badge_cls = "badge-b"
        else:
            winner_label = "Control A Wins 🏆";   badge_cls = "badge-a"

    st.markdown(f"### {cfg.name}")
    st.markdown(f"<span class='badge {badge_cls}'>{winner_label}</span> &nbsp; <span style='color:#475569;font-size:12px'>Metric: {cfg.metric.upper()}</span>", unsafe_allow_html=True)
    st.markdown("")

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1: st.metric("🛑 Early Stop", f"Day {stop_day}" if stop_day else "No stop", f"−{savings['days_saved']}d vs baseline")
    with c2: st.metric("⏱ Time Saved", f"{savings['pct_saved']:.0f}%", f"${savings['cost_saved_usd']:,.0f} saved")
    with c3: st.metric("P(B > A)", f"{final_prob:.1%}", "final posterior")
    with c4: st.metric("Lift (B vs A)", f"+{final_lift:.1%}" if final_lift >= 0 else f"{final_lift:.1%}", "posterior mean")
    with c5: st.metric("p-value (freq.)", f"{freq_result['p_value']:.3f}", "significant" if freq_result['significant'] else "not significant")

    st.markdown("")

    # Charts row 1
    ca, cb = st.columns([3, 2])
    with ca:
        st.plotly_chart(plot_prob_over_time(day_results, cfg.name), use_container_width=True)
    with cb:
        st.plotly_chart(plot_method_comparison(savings["bayesian_stop_day"], savings["traditional_days"], cfg.name), use_container_width=True)
        if stop_day:
            st.markdown(f"<div class='info-box'>🎯 <b>Winner declared on day {stop_day}</b> — saving <b>{savings['days_saved']} days</b> ({savings['pct_saved']:.0f}% reduction) vs the traditional 30-day fixed horizon.</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='warn-box'>⚠️ No early stop triggered. Posterior never exceeded the confidence threshold — likely no meaningful effect.</div>", unsafe_allow_html=True)

    # Charts row 2
    cc, cd = st.columns(2)
    with cc: st.plotly_chart(plot_running_rates(df_a, df_b, cfg.metric, cfg.name, stop_day), use_container_width=True)
    with cd: st.plotly_chart(plot_posterior_distributions(state_a, state_b, cfg.metric, cfg.name), use_container_width=True)

    # Raw data
    with st.expander("📋 View raw data"):
        merged = df_a.copy().rename(columns={"rate":"rate_A","events":"events_A","users":"users_A"})
        merged[["users_B","events_B","rate_B"]] = df_b[["users","events","rate"]].values
        merged["P(B>A)"]          = [f"{r.prob_b_beats_a:.1%}" for r in day_results]
        merged["Expected Lift"]   = [f"{r.expected_lift:+.1%}" for r in day_results]
        merged["Winner Declared"] = [r.declared_winner or "—" for r in day_results]
        st.dataframe(merged.style.format({"rate_A":".3%","rate_B":".3%"}), use_container_width=True)

    # ── Export section ──────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("<div class='export-box'>", unsafe_allow_html=True)
    st.markdown("#### 📥 Export Report")
    st.markdown("<p style='color:#64748b;font-size:12px;margin-top:-8px'>Download results for stakeholder readouts or portfolio documentation</p>", unsafe_allow_html=True)

    safe_name = cfg.name.replace(" ", "_").replace("/", "-")
    timestamp = datetime.now().strftime("%Y%m%d")

    ex1, ex2, ex3 = st.columns(3)
    with ex1:
        csv_bytes = build_csv_report(df_a, df_b, day_results, cfg.name, cfg.metric)
        st.download_button(
            label="⬇ Download CSV — Full Data",
            data=csv_bytes,
            file_name=f"ab_test_{safe_name}_{timestamp}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.markdown("<p style='color:#475569;font-size:11px;text-align:center'>Day-by-day Bayesian metrics,<br>posteriors & credible intervals</p>", unsafe_allow_html=True)
    with ex2:
        txt_bytes = build_text_summary(cfg.name, cfg.metric, day_results, state_a, state_b, freq_result)
        st.download_button(
            label="⬇ Download TXT — Exec Summary",
            data=txt_bytes,
            file_name=f"ab_summary_{safe_name}_{timestamp}.txt",
            mime="text/plain",
            use_container_width=True,
        )
        st.markdown("<p style='color:#475569;font-size:11px;text-align:center'>Stakeholder-ready summary<br>with recommendation</p>", unsafe_allow_html=True)
    with ex3:
        with st.expander("👁 Preview exec summary"):
            st.code(txt_bytes.decode("utf-8"), language=None)

    st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Portfolio Summary
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### All 12 Simulated Experiments")
    st.markdown("<p style='color:#64748b;font-size:13px'>Bayesian early stopping across the full experiment portfolio</p>", unsafe_allow_html=True)

    with st.spinner("Simulating all 12 experiments..."):
        from simulate import simulate_all_scenarios
        all_scenarios  = simulate_all_scenarios()
        portfolio_rows = []
        savings_data   = []

        for cfg_s in PRESET_SCENARIOS:
            s           = all_scenarios[cfg_s.name]
            dfa, dfb    = s["control"], s["treatment"]
            dr, sa, sb  = run_bayesian_analysis(dfa, dfb, cfg_s.metric)
            fr          = compute_traditional_result(dfa, dfb, cfg_s.metric)
            sv          = compute_time_saved(dr)
            stop        = get_early_stop_day(dr)
            fp          = dr[-1].prob_b_beats_a
            lft         = dr[-1].expected_lift
            winner      = "B" if fp >= 0.95 else ("A" if fp <= 0.05 else "—")

            portfolio_rows.append({
                "Experiment":    cfg_s.name,
                "Metric":        cfg_s.metric.upper(),
                "Bayesian Stop": f"Day {stop}" if stop else "No stop",
                "Days Saved":    sv["days_saved"],
                "Time Saved %":  f"{sv['pct_saved']:.0f}%",
                "Cost Saved":    f"${sv['cost_saved_usd']:,.0f}",
                "P(B>A)":        f"{fp:.1%}",
                "Lift":          f"{lft:+.1%}",
                "Winner":        winner,
                "p-value":       f"{fr['p_value']:.3f}",
            })
            savings_data.append({"name": cfg_s.name[:20], "days_saved": sv["days_saved"], "winner": winner})

    avg_days   = np.mean([r["days_saved"] for r in savings_data])
    total_cost = sum(int(r["Cost Saved"].replace("$","").replace(",","")) for r in portfolio_rows)
    b_wins     = sum(1 for r in portfolio_rows if r["Winner"] == "B")
    pct_avg    = avg_days / 30 * 100

    st.markdown("")
    pc1, pc2, pc3, pc4 = st.columns(4)
    with pc1: st.markdown(f"<div class='hero-stat'>{avg_days:.0f}d</div><p style='color:#64748b;font-size:12px;margin-top:4px'>AVG DAYS SAVED</p>", unsafe_allow_html=True)
    with pc2: st.markdown(f"<div class='hero-stat'>{pct_avg:.0f}%</div><p style='color:#64748b;font-size:12px;margin-top:4px'>AVG TIME REDUCTION</p>", unsafe_allow_html=True)
    with pc3: st.markdown(f"<div class='hero-stat'>${total_cost//1000}K</div><p style='color:#64748b;font-size:12px;margin-top:4px'>TOTAL COST SAVED</p>", unsafe_allow_html=True)
    with pc4: st.markdown(f"<div class='hero-stat'>{b_wins}/12</div><p style='color:#64748b;font-size:12px;margin-top:4px'>EXPERIMENTS WON BY B</p>", unsafe_allow_html=True)

    st.markdown("")
    st.plotly_chart(plot_time_savings_summary(savings_data), use_container_width=True)
    st.dataframe(pd.DataFrame(portfolio_rows), use_container_width=True, column_config={
        "Winner": st.column_config.TextColumn("Winner 🏆"),
        "Days Saved": st.column_config.ProgressColumn("Days Saved", min_value=0, max_value=30),
    })
    st.markdown(f"<div class='info-box'>📈 <b>Portfolio Result:</b> Across 12 experiments, Bayesian early stopping saved an average of <b>{avg_days:.1f} days</b> ({pct_avg:.0f}% faster). Total estimated savings: <b>${total_cost:,.0f}</b>.</div>", unsafe_allow_html=True)

    # Portfolio export
    st.markdown("---")
    st.markdown("<div class='export-box'>", unsafe_allow_html=True)
    st.markdown("#### 📥 Export Portfolio Report")
    pe1, pe2 = st.columns([1, 3])
    with pe1:
        st.download_button(
            label="⬇ Download Portfolio CSV",
            data=build_portfolio_csv(portfolio_rows),
            file_name=f"ab_portfolio_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.markdown("<p style='color:#475569;font-size:11px'>All 12 experiments —<br>winners, lift, time saved</p>", unsafe_allow_html=True)
    with pe2:
        st.markdown(f"<div style='color:#64748b;font-size:12px;padding:8px 0'>CSV includes: experiment name, metric, Bayesian stop day, days saved, cost saved, P(B>A), observed lift, winner, and p-value for all {len(portfolio_rows)} experiments.</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — How It Works
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### The Bayesian Approach vs Traditional Testing")
    hc1, hc2 = st.columns(2)
    with hc1:
        st.markdown("""
**🔴 Traditional (Frequentist) Testing**
```
Hypothesis: H₀: rate_A = rate_B  H₁: rate_A ≠ rate_B
Decision:   reject H₀ if p-value < 0.05
Problems:
  • Must fix sample size before running
  • Can't peek early (inflates α)
  • Binary: significant or not
  • No intuitive probability interpretation
  • Requires 4–8 weeks for sufficient power
```""")
    with hc2:
        st.markdown("""
**🟢 Bayesian Sequential Testing**
```
Prior:  Beta(α=1, β=1)  ← uniform belief
Update each day:
  α ← α + successes
  β ← β + failures
Decision: P(B > A) via Monte Carlo
  → 10,000 samples from both posteriors
  → Stop when P(B>A) ≥ 95% or ≤ 5%
Benefits:
  • No sample-size pre-commitment
  • Intuitive: "95% sure B is better"
  • Continuous monitoring, no penalty
  • Works on small samples (7+ days)
```""")

    st.markdown("---")
    st.markdown("### Beta-Binomial Conjugate Prior")
    st.code("""
Prior:      θ ~ Beta(α₀=1, β₀=1)     # uniform — no initial preference
Likelihood: X | θ ~ Binomial(n, θ)
Posterior:  θ | X ~ Beta(1 + successes, 1 + failures)

# Example: 40 conversions / 500 trials for B
alpha_B = 1 + 40  = 41
beta_B  = 1 + 460 = 461
# Posterior mean = 41 / 502 = 8.2%
# Compare 10k samples from A and B → P(B > A)
""", language="python")

    st.markdown("---")
    bc1, bc2, bc3 = st.columns(3)
    with bc1: st.markdown("<div class='info-box'><b>🚀 Faster Iteration</b><br><br>Declare winners ~40% sooner → ship more experiments per quarter → compound learning advantage</div>", unsafe_allow_html=True)
    with bc2: st.markdown("<div class='info-box'><b>💰 Cost Reduction</b><br><br>Saving 10 days × $5k/day = $50k per experiment. Across 12 tests: $200k+ in projected savings.</div>", unsafe_allow_html=True)
    with bc3: st.markdown("<div class='info-box'><b>📊 Better Decisions</b><br><br>\"87% confident B is better\" beats \"p = 0.049\". Bayesian outputs match how stakeholders actually think.</div>", unsafe_allow_html=True)