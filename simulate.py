"""
simulate.py — Realistic A/B Test Data Simulation
Generates conversion, CTR, and revenue data for both variants
with configurable effect sizes and noise levels.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class TestConfig:
    """Configuration for a single A/B test simulation."""
    name: str
    metric: str                  # 'conversion', 'ctr', 'revenue'
    baseline_rate: float         # Control (A) true rate
    treatment_rate: float        # Treatment (B) true rate
    n_users: int = 5000          # Total users per variant
    revenue_mean: float = 25.0   # For revenue metric: mean spend
    revenue_std: float = 10.0    # For revenue metric: std dev
    seed: Optional[int] = None


# Pre-built test scenarios (12 realistic scenarios for portfolio demo)
PRESET_SCENARIOS = [
    TestConfig("Checkout Button Color",    "conversion", 0.050, 0.065, 5000, seed=1),
    TestConfig("Homepage Hero CTA",        "ctr",        0.032, 0.041, 8000, seed=2),
    TestConfig("Pricing Page Layout",      "conversion", 0.028, 0.034, 6000, seed=3),
    TestConfig("Email Subject Line A",     "ctr",        0.210, 0.238, 3000, seed=4),
    TestConfig("Free Trial Offer",         "conversion", 0.040, 0.040, 5000, seed=5),  # null result
    TestConfig("Onboarding Flow V2",       "conversion", 0.150, 0.178, 4000, seed=6),
    TestConfig("Product Image Carousel",   "ctr",        0.085, 0.091, 7000, seed=7),
    TestConfig("Upsell Modal Timing",      "revenue",    0.000, 0.000, 4000, seed=8),
    TestConfig("Search Result Ranking",    "ctr",        0.120, 0.138, 9000, seed=9),
    TestConfig("Cart Abandonment Email",   "conversion", 0.018, 0.024, 6000, seed=10),
    TestConfig("Dashboard Redesign",       "revenue",    0.000, 0.000, 5000, seed=11),
    TestConfig("Mobile Nav Simplification","ctr",        0.070, 0.073, 8000, seed=12),
]


def simulate_test(config: TestConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate day-by-day cumulative data for one A/B test.
    Returns (control_df, treatment_df) with columns:
        day, users, conversions/clicks/revenue, cumulative_rate
    """
    rng = np.random.default_rng(config.seed)
    daily_users = max(config.n_users // 30, 20)  # ~30-day experiment

    rows_a, rows_b = [], []
    cum_users_a = cum_events_a = 0
    cum_users_b = cum_events_b = 0

    for day in range(1, 31):
        # Slight daily variation in traffic
        n_a = int(rng.normal(daily_users, daily_users * 0.1))
        n_b = int(rng.normal(daily_users, daily_users * 0.1))
        n_a, n_b = max(n_a, 5), max(n_b, 5)

        if config.metric in ("conversion", "ctr"):
            events_a = int(rng.binomial(n_a, config.baseline_rate))
            events_b = int(rng.binomial(n_b, config.treatment_rate))
        else:
            # Revenue: simulate per-user spend (0 for non-converters)
            base_conv  = 0.12
            treat_lift = 0.04  # B has higher revenue lift
            spenders_a = rng.binomial(n_a, base_conv)
            spenders_b = rng.binomial(n_b, base_conv + treat_lift)
            events_a = float(rng.normal(config.revenue_mean, config.revenue_std, spenders_a).sum()) if spenders_a > 0 else 0.0
            events_b = float(rng.normal(config.revenue_mean * 1.15, config.revenue_std, spenders_b).sum()) if spenders_b > 0 else 0.0

        cum_users_a  += n_a;  cum_events_a += events_a
        cum_users_b  += n_b;  cum_events_b += events_b

        rate_a = cum_events_a / cum_users_a if config.metric != "revenue" else (cum_events_a / cum_users_a)
        rate_b = cum_events_b / cum_users_b if config.metric != "revenue" else (cum_events_b / cum_users_b)

        rows_a.append({"day": day, "users": cum_users_a, "events": cum_events_a, "rate": rate_a})
        rows_b.append({"day": day, "users": cum_users_b, "events": cum_events_b, "rate": rate_b})

    return pd.DataFrame(rows_a), pd.DataFrame(rows_b)


def simulate_all_scenarios() -> dict:
    """Run all 12 preset scenarios. Returns dict keyed by scenario name."""
    results = {}
    for cfg in PRESET_SCENARIOS:
        df_a, df_b = simulate_test(cfg)
        results[cfg.name] = {"config": cfg, "control": df_a, "treatment": df_b}
    return results