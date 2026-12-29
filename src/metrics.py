"""
metrics.py

Quantitative Wealth Suitability & Drift Governance Metrics:
  - SRR  (Suitability Resolution Rate)     : bits of mandate entropy collapsed per question
  - SCT  (Suitability Convergence Time)    : questions required to hit compliance confidence
  - KL   (KL Divergence from Uniform)      : belief sharpening metric (bits)
  - OnlineCusumMonitor                     : real-time CUSUM detector on behavioral surprise
  - CFO Unit Economics                     : net expected AUM fee revenue minus suitability
                                             breach & advisor-escalation costs per 10k prospects
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def compute_srr(entropy_series: List[float], window: int = 3) -> List[float]:
    """
    Suitability Resolution Rate (SRR) in bits collapsed per question/interaction.
    Positive SRR = agent is rapidly collapsing mandate uncertainty.
    """
    srr: List[float] = []
    for i in range(len(entropy_series)):
        if i == 0:
            srr.append(0.0)
            continue
        start = max(0, i - window)
        chunk = entropy_series[start : i + 1]
        if len(chunk) < 2:
            srr.append(0.0)
        else:
            x = np.arange(len(chunk), dtype=float)
            slope = np.polyfit(x, chunk, 1)[0]
            srr.append(float(-slope))
    return srr


def compute_kl_from_uniform(posterior: np.ndarray) -> float:
    """KL(posterior || uniform) in bits — measures mandate conviction."""
    p = np.clip(posterior, 1e-12, 1.0)
    k = len(p)
    u = 1.0 / k
    return float(np.sum(p * np.log2(p / u)))


def suitability_convergence_time(
    entropy_series: List[float],
    threshold_bits: float = 0.75,
) -> Optional[int]:
    """First step index where mandate entropy falls below `threshold_bits`."""
    for i, ent in enumerate(entropy_series):
        if ent <= threshold_bits:
            return i
    return None


class OnlineCusumMonitor:
    """
    One-sided Upper CUSUM control chart on behavioral negative log-likelihood
    surprise s_t = -log P(y_t | b_{t-1}).

    When a client's true risk aversion shifts during a market crash, their
    actions become systematically surprising under the stale IPS posterior.
    CUSUM accumulates excess surprise above (baseline_mean + slack) and fires
    an auditable compliance drift alert once S_t > threshold.
    """

    def __init__(
        self,
        baseline_mean: float = 0.65,
        slack: float = 0.28,
        threshold: float = 2.6,
        warmup_steps: int = 16,
    ):
        self.baseline_mean = baseline_mean
        self.slack = slack
        self.threshold = threshold
        self.warmup_steps = warmup_steps
        self._warmup_vals: List[float] = []
        self.s_pos: float = 0.0
        self.cusum_trace: List[float] = []
        self.alert_indices: List[int] = []
        self._step: int = 0

    def update(self, surprise: float) -> bool:
        """Process one new surprise value; returns True iff CUSUM triggers."""
        triggered = False
        if self._step < self.warmup_steps:
            self._warmup_vals.append(surprise)
            if self._step == self.warmup_steps - 1:
                self.baseline_mean = float(np.mean(self._warmup_vals))
            self.cusum_trace.append(0.0)
        else:
            self.s_pos = max(0.0, self.s_pos + (surprise - self.baseline_mean) - self.slack)
            self.cusum_trace.append(self.s_pos)
            if self.s_pos > self.threshold:
                triggered = True
                self.alert_indices.append(self._step)
                self.s_pos = 0.0
        self._step += 1
        return triggered


def cusum_detect_offline(
    values: List[float],
    target: Optional[float] = None,
    slack: float = 0.25,
    threshold: float = 2.5,
) -> List[int]:
    """Offline two-sided CUSUM helper for diagnostic verification."""
    if not values:
        return []
    if target is None:
        n_base = max(1, len(values) // 5)
        target = float(np.mean(values[:n_base]))

    s_pos = 0.0
    s_neg = 0.0
    cps: List[int] = []
    for i, v in enumerate(values):
        s_pos = max(0.0, s_pos + (v - target) - slack)
        s_neg = max(0.0, s_neg - (v - target) - slack)
        if s_pos > threshold or s_neg > threshold:
            cps.append(i)
            s_pos = 0.0
            s_neg = 0.0
    return cps


def rolling_mean(series: List[float] | np.ndarray, window: int = 8) -> np.ndarray:
    arr = np.asarray(series, dtype=float)
    out = np.zeros_like(arr)
    for i in range(len(arr)):
        start = max(0, i - window + 1)
        out[i] = float(np.mean(arr[start : i + 1]))
    return out


def compute_cfo_unit_economics(
    benchmark_results: Dict[str, list],
    advisory_fee_bps: float = 55.0,
    client_lifetime_years: float = 5.0,
    advisor_escalation_cost_usd: float = 180.0,
    regbi_breach_expected_cost_usd: float = 6_500.0,
    scale_prospects: int = 10_000,
) -> pd.DataFrame:
    """
    Translate onboarding policy performance into CFO-ready P&L metrics scaled to
    `scale_prospects` prospective wealth clients:
      - Conversion Rate (%) & Funded AUM
      - Mean Questions Asked & Mean SRR (bits/question)
      - Reg BI Suitability Breach Rate (%) & Mean Utility Regret (bps)
      - Escalation Rate (%)
      - Net Expected Lifetime Value ($M per 10,000 prospects)
    """
    rows = []
    label_map = {
        "static_25": "Static 25-Q Survey (Baseline)",
        "random_8": "Random 8-Q Short Survey",
        "thompson_pomdp": "Thompson Sampling POMDP",
        "pomdp_eig": "Bayesian EIG + POMDP Stopping",
    }

    for mode, results in benchmark_results.items():
        n = len(results)
        scale = scale_prospects / max(1, n)
        completed = [r for r in results if r.completed]
        conv_rate = len(completed) / max(1, n)
        mean_q = float(np.mean([r.questions_asked for r in results]))

        # Compute mean SRR over completed trajectories
        srr_vals = []
        for r in completed:
            if r.questions_asked > 0 and len(r.entropy_trace) > 1:
                bits_reduced = r.entropy_trace[0] - r.entropy_trace[-1]
                srr_vals.append(bits_reduced / r.questions_asked)
        mean_srr = float(np.mean(srr_vals)) if srr_vals else 0.0

        breach_rate = (
            float(np.mean([r.suitability_breached for r in completed])) if completed else 0.0
        )
        esc_rate = float(np.mean([r.escalated for r in completed])) if completed else 0.0
        mean_loss_bps = (
            float(np.nanmean([r.true_loss_bps for r in completed])) if completed else np.nan
        )

        # Dollar P&L scaled to 10,000 prospects
        funded_aum = sum(r.aum_usd for r in completed) * scale
        gross_fee_ltv = funded_aum * (advisory_fee_bps / 10_000.0) * client_lifetime_years
        escalation_cost = sum(1 for r in completed if r.escalated) * scale * advisor_escalation_cost_usd
        compliance_cost = sum(1 for r in completed if r.suitability_breached) * scale * regbi_breach_expected_cost_usd
        net_ltv_usd = gross_fee_ltv - escalation_cost - compliance_cost

        rows.append(
            {
                "Policy": label_map.get(mode, mode),
                "Mean Questions": round(mean_q, 2),
                "Conversion Rate (%)": round(conv_rate * 100.0, 1),
                "Mean SRR (bits/Q)": round(mean_srr, 3),
                "Reg BI Breach Rate (%)": round(breach_rate * 100.0, 2),
                "Utility Regret (bps)": round(mean_loss_bps, 1),
                "Advisor Escalation (%)": round(esc_rate * 100.0, 1),
                "Funded AUM / 10k ($M)": round(funded_aum / 1e6, 1),
                "Net Expected Value / 10k ($M)": round(net_ltv_usd / 1e6, 2),
            }
        )

    return pd.DataFrame(rows).set_index("Policy")
