"""
bayesian_model.py — Bayesian A/B Test Engine
Uses conjugate priors (Beta-Binomial for rates, Normal-Normal for revenue)
for fast, GPU-free inference. Updates beliefs as new data arrives daily.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
from scipy import stats


# ── Constants ──────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.95   # Declare winner when P(B > A) ≥ 95% or ≤ 5%
MIN_DAYS_BEFORE_STOPPING = 7  # Always run at least 7 days (avoid false early stops)
N_SAMPLES = 10_000             # Monte Carlo samples for posterior comparison


@dataclass
class BayesianState:
    """
    Tracks the posterior distribution parameters for one variant.
    For Binary metrics  → Beta(alpha, beta) posterior
    For Revenue metrics → Running stats (mean, variance, n) for Normal approx
    """
    # Beta-Binomial (conversion / CTR)
    alpha: float = 1.0   # prior: uniform Beta(1,1)
    beta: float  = 1.0

    # Normal-Normal (revenue)
    n: int       = 0
    mean: float  = 0.0
    M2: float    = 0.0   # Welford's online variance

    def update_binary(self, successes: int, trials: int):
        """Bayesian update for binary outcome: Beta posterior."""
        self.alpha += successes
        self.beta  += (trials - successes)

    def update_revenue(self, new_mean: float, new_n: int):
        """
        Update running mean and variance (Welford's algorithm).
        new_mean: cumulative revenue / cumulative users for the day increment
        """
        if new_n <= 0:
            return
        delta = new_mean - self.mean
        self.n = new_n
        self.mean = new_mean
        # Approximate M2 for variance estimate (simplified for online use)
        self.M2 += delta * (new_mean - self.mean)

    def sample_posterior(self, n_samples: int = N_SAMPLES,
                         metric: str = "conversion") -> np.ndarray:
        """Draw samples from the posterior distribution."""
        rng = np.random.default_rng()
        if metric in ("conversion", "ctr"):
            return rng.beta(self.alpha, self.beta, n_samples)
        else:
            # Normal approximation for revenue
            se = max(self.mean * 0.3, 1.0) / max(np.sqrt(self.n), 1)
            return rng.normal(self.mean, se, n_samples)

    @property
    def posterior_mean(self) -> float:
        if self.n > 0:
            return self.mean
        return self.alpha / (self.alpha + self.beta)

    @property
    def posterior_std(self) -> float:
        if self.n > 0:
            return max(self.mean * 0.3, 1.0) / max(np.sqrt(self.n), 1)
        a, b = self.alpha, self.beta
        return np.sqrt((a * b) / ((a + b) ** 2 * (a + b + 1)))


@dataclass
class DayResult:
    """Results snapshot for one day of experiment."""
    day: int
    prob_b_beats_a: float
    prob_a_beats_b: float
    expected_lift: float          # (B_mean - A_mean) / A_mean
    credible_interval_b: Tuple    # 95% CI for B's rate
    early_stop: bool
    declared_winner: Optional[str]  # 'A', 'B', or None


def run_bayesian_analysis(
    df_a: "pd.DataFrame",
    df_b: "pd.DataFrame",
    metric: str = "conversion"
) -> Tuple[List[DayResult], BayesianState, BayesianState]:
    """
    Core engine: process day-by-day data, update posteriors, check early stop.

    Returns:
        day_results: list of DayResult (one per day)
        state_a, state_b: final posterior states
    """
    state_a = BayesianState()
    state_b = BayesianState()
    day_results: List[DayResult] = []

    prev_events_a = prev_users_a = 0
    prev_events_b = prev_users_b = 0
    early_stopped = False
    stop_day = None

    for idx, (row_a, row_b) in enumerate(zip(df_a.itertuples(), df_b.itertuples())):
        day = row_a.day

        # ── Daily increments ──
        inc_users_a = row_a.users - prev_users_a
        inc_users_b = row_b.users - prev_users_b
        inc_events_a = row_a.events - prev_events_a
        inc_events_b = row_b.events - prev_events_b

        # ── Update posteriors ──
        if metric in ("conversion", "ctr"):
            state_a.update_binary(int(inc_events_a), int(inc_users_a))
            state_b.update_binary(int(inc_events_b), int(inc_users_b))
        else:
            state_a.update_revenue(row_a.rate, row_a.users)
            state_b.update_revenue(row_b.rate, row_b.users)

        # ── Monte Carlo posterior comparison ──
        samples_a = state_a.sample_posterior(N_SAMPLES, metric)
        samples_b = state_b.sample_posterior(N_SAMPLES, metric)

        prob_b_beats_a = float(np.mean(samples_b > samples_a))
        prob_a_beats_b = 1.0 - prob_b_beats_a

        # Expected lift: (B - A) / A
        mean_a = state_a.posterior_mean
        mean_b = state_b.posterior_mean
        expected_lift = (mean_b - mean_a) / mean_a if mean_a > 0 else 0.0

        # 95% credible interval for B
        ci_b = (float(np.percentile(samples_b, 2.5)),
                float(np.percentile(samples_b, 97.5)))

        # ── Early stop decision ──
        can_stop = (day >= MIN_DAYS_BEFORE_STOPPING) and not early_stopped
        stop_now = can_stop and (
            prob_b_beats_a >= CONFIDENCE_THRESHOLD or
            prob_a_beats_b >= CONFIDENCE_THRESHOLD
        )

        declared_winner = None
        if stop_now and not early_stopped:
            early_stopped = True
            stop_day = day
            declared_winner = "B" if prob_b_beats_a >= CONFIDENCE_THRESHOLD else "A"

        # After stop, keep recording but mark as stopped
        if early_stopped and declared_winner is None:
            declared_winner = "B" if prob_b_beats_a >= CONFIDENCE_THRESHOLD else "A"

        day_results.append(DayResult(
            day=day,
            prob_b_beats_a=prob_b_beats_a,
            prob_a_beats_b=prob_a_beats_b,
            expected_lift=expected_lift,
            credible_interval_b=ci_b,
            early_stop=early_stopped,
            declared_winner=declared_winner if early_stopped else None,
        ))

        prev_users_a, prev_events_a = row_a.users, row_a.events
        prev_users_b, prev_events_b = row_b.users, row_b.events

    return day_results, state_a, state_b


def compute_traditional_result(df_a, df_b, metric: str) -> dict:
    """
    Traditional frequentist test (chi-squared or t-test).
    Used to compare with Bayesian early stopping.
    """
    final_a = df_a.iloc[-1]
    final_b = df_b.iloc[-1]

    if metric in ("conversion", "ctr"):
        # Two-proportion z-test
        n_a, x_a = int(final_a.users), int(final_a.events)
        n_b, x_b = int(final_b.users), int(final_b.events)
        p_a = x_a / n_a;  p_b = x_b / n_b
        p_pool = (x_a + x_b) / (n_a + n_b)
        se = np.sqrt(p_pool * (1 - p_pool) * (1/n_a + 1/n_b))
        z  = (p_b - p_a) / se if se > 0 else 0
        p_value = 2 * (1 - stats.norm.cdf(abs(z)))
        significant = p_value < 0.05
        lift = (p_b - p_a) / p_a if p_a > 0 else 0
    else:
        # Welch's t-test approximation
        mean_a, mean_b = final_a.rate, final_b.rate
        se_a = mean_a * 0.3 / np.sqrt(final_a.users)
        se_b = mean_b * 0.3 / np.sqrt(final_b.users)
        se   = np.sqrt(se_a**2 + se_b**2)
        t    = (mean_b - mean_a) / se if se > 0 else 0
        df   = min(final_a.users, final_b.users) - 1
        p_value = 2 * (1 - stats.t.cdf(abs(t), df))
        significant = p_value < 0.05
        lift = (mean_b - mean_a) / mean_a if mean_a > 0 else 0

    return {
        "significant": significant,
        "p_value": p_value,
        "lift": lift,
        "days_required": 30,   # Full horizon
        "winner": ("B" if lift > 0 else "A") if significant else "No clear winner",
    }


def get_early_stop_day(day_results: List[DayResult]) -> Optional[int]:
    """Return first day early stopping was triggered, or None."""
    for r in day_results:
        if r.early_stop and r.declared_winner is not None:
            return r.day
    return None


def compute_time_saved(day_results: List[DayResult], total_days: int = 30) -> dict:
    """Calculate time and cost savings vs fixed-horizon testing."""
    stop_day = get_early_stop_day(day_results)
    if stop_day is None:
        stop_day = total_days  # No early stop

    days_saved = total_days - stop_day
    pct_saved  = days_saved / total_days * 100
    # Typical enterprise: $5k/day of engineering + infra cost to run experiment
    cost_saved = days_saved * 5_000

    return {
        "bayesian_stop_day": stop_day,
        "traditional_days":  total_days,
        "days_saved":        days_saved,
        "pct_saved":         pct_saved,
        "cost_saved_usd":    cost_saved,
    }