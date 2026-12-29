"""
memory.py

Four competing client-history memory architectures for post-onboarding behavioral
suitability tracking across real market regimes (2018-2025):

  1. FrequencyMemory (Static IPS)  : Equal-weight count/likelihood pooling;
                                     ultra-stable in calm markets, fails to adapt
                                     after 2020/2022 risk-appetite shifts.
  2. RecencyMemory                 : Exponential decay exp(-lambda * age);
                                     adapts quickly after market crashes, noisier
                                     during calm regimes.
  3. HybridMemory (ACT-R)          : Power-law decay + retrieval frequency bonus
                                     (Anderson 1983); balances long-term mandate
                                     stability with drift responsiveness.
  4. CusumGatedMemory              : Bayesian belief state paired with an online
                                     CUSUM surprise detector; preserves stability
                                     in calm markets AND executes a clean
                                     compliance prior reset + micro-check-in the
                                     moment behavioral drift triggers an IPS alert.

Implemented with pre-allocated NumPy buffers so multi-year paired cohort
simulations (417 weeks x 100+ clients x 4 architectures) execute in <2 seconds.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from .metrics import OnlineCusumMonitor


@dataclass
class MemoryEntry:
    """One stored post-onboarding client behavioral observation."""
    week_idx: int
    log_likelihood: np.ndarray     # log P(behavioral_event | state) across 20 states
    surprise: float                # -log P(event | prior_belief)
    market_dd: float               # contemporaneous 60/40 drawdown
    vix: float                     # contemporaneous VIX


class BaseMemory(ABC):
    """Abstract base for vectorized likelihood-weighting client memory models."""

    def __init__(self, n_states: int = 20, capacity: int = 450):
        self.n_states = n_states
        self.capacity = capacity
        self._ll_buf = np.zeros((capacity, n_states), dtype=float)
        self._week_buf = np.zeros(capacity, dtype=int)
        self._count: int = 0
        self.base_prior: np.ndarray = np.full(n_states, 1.0 / n_states, dtype=float)
        self.current_week: int = 0
        self.drift_alerts: List[int] = []

    @property
    def size(self) -> int:
        return self._count

    def initialize_from_onboarding(self, onboarding_posterior: np.ndarray):
        """Anchor memory with the client's onboarded IPS belief state."""
        p = np.clip(np.asarray(onboarding_posterior, dtype=float), 1e-6, 1.0)
        self.base_prior = p / p.sum()
        self._count = 0
        self.current_week = 0
        self.drift_alerts = []

    def _append_raw(self, week_idx: int, log_likelihood: np.ndarray):
        if self._count >= self.capacity:
            self._evict()
        self._ll_buf[self._count] = log_likelihood
        self._week_buf[self._count] = week_idx
        self._count += 1

    def store(self, entry: MemoryEntry) -> bool:
        """
        Store a new behavioral observation. Returns True if a compliance drift
        alert (IPS re-verification trigger) fired on this step.
        """
        self.current_week = entry.week_idx
        self._append_raw(entry.week_idx, entry.log_likelihood)
        return False

    def absorb_checkin_likelihood(self, week_idx: int, log_likelihood: np.ndarray):
        """Inject a high-confidence IPS micro-check-in observation into memory."""
        self._append_raw(week_idx, log_likelihood)

    def _evict_index(self, idx: int):
        if self._count <= 0:
            return
        if idx < self._count - 1:
            self._ll_buf[idx : self._count - 1] = self._ll_buf[idx + 1 : self._count]
            self._week_buf[idx : self._count - 1] = self._week_buf[idx + 1 : self._count]
        self._count -= 1

    @abstractmethod
    def _evict(self):
        ...

    @abstractmethod
    def posterior(self) -> np.ndarray:
        """Compute current posterior belief vector b(theta) from stored memory."""
        ...

    def _combine_log_weights(
        self,
        weights: np.ndarray,
        prior_weight: float = 1.0,
    ) -> np.ndarray:
        """
        Compute tempered Bayesian posterior from weighted log-likelihoods:
            log b(s) = prior_weight * log b_0(s) + sum_i w_i * log P(y_i | s)
        """
        log_post = prior_weight * np.log(np.clip(self.base_prior, 1e-9, 1.0))
        if self._count > 0:
            log_post = log_post + weights @ self._ll_buf[: self._count]

        log_post = log_post - np.max(log_post)
        post = np.exp(np.clip(log_post, -40.0, 0.0))
        return post / float(post.sum())


class FrequencyMemory(BaseMemory):
    """
    Equal-weight / Static-IPS baseline memory.
    Retains strong weight on the original onboarding IPS and weights all past
    observations equally — mirrors legacy wealth platforms that never forget
    pre-crash bull-market risk profiles.
    """

    def __init__(self, n_states: int = 20, capacity: int = 450, prior_weight: float = 4.0):
        super().__init__(n_states=n_states, capacity=capacity)
        self.prior_weight = prior_weight

    def _evict(self):
        self._evict_index(0)

    def posterior(self) -> np.ndarray:
        if self._count == 0:
            return self.base_prior.copy()
        w = np.full(self._count, 0.35, dtype=float)
        return self._combine_log_weights(w, prior_weight=self.prior_weight)


class RecencyMemory(BaseMemory):
    """
    Exponentially decaying memory: w_i = exp(-decay_rate * age_i).
    Adapts quickly after market shocks, but forgets long-term tax/horizon anchors
    and exhibits higher volatility during calm regimes.
    """

    def __init__(self, n_states: int = 20, capacity: int = 450, decay_rate: float = 0.09):
        super().__init__(n_states=n_states, capacity=capacity)
        self.decay_rate = decay_rate

    def _evict(self):
        self._evict_index(0)

    def posterior(self) -> np.ndarray:
        if self._count == 0:
            return self.base_prior.copy()
        ages = np.maximum(0.0, self.current_week - self._week_buf[: self._count]).astype(float)
        w = 0.90 * np.exp(-self.decay_rate * ages)
        prior_w = float(np.exp(-0.04 * max(0, self.current_week)))
        return self._combine_log_weights(w, prior_weight=max(0.06, prior_w))


class HybridMemory(BaseMemory):
    """
    ACT-R inspired power-law decay memory:
        activation_i = (1 + 0.12 * log(1 + retrieval_count_i)) / (age_i + 1)^d

    Ref: Anderson, J. R. (1983). The Architecture of Cognition.
    """

    def __init__(self, n_states: int = 20, capacity: int = 450, decay_exponent: float = 0.58):
        super().__init__(n_states=n_states, capacity=capacity)
        self.decay_exponent = decay_exponent
        self._ret_buf = np.ones(capacity, dtype=float)

    def initialize_from_onboarding(self, onboarding_posterior: np.ndarray):
        super().initialize_from_onboarding(onboarding_posterior)
        self._ret_buf.fill(1.0)

    def store(self, entry: MemoryEntry) -> bool:
        self.current_week = entry.week_idx
        if self._count >= self.capacity:
            self._evict()
        self._ll_buf[self._count] = entry.log_likelihood
        self._week_buf[self._count] = entry.week_idx
        self._ret_buf[self._count] = 1.0
        self._count += 1
        return False

    def _activations(self) -> np.ndarray:
        ages = np.maximum(1.0, self.current_week - self._week_buf[: self._count] + 1.0).astype(float)
        freq = 1.0 + 0.12 * np.log1p(self._ret_buf[: self._count])
        return freq / np.power(ages, self.decay_exponent)

    def _evict(self):
        if self._count == 0:
            return
        idx = int(np.argmin(self._activations()))
        if idx < self._count - 1:
            self._ret_buf[idx : self._count - 1] = self._ret_buf[idx + 1 : self._count]
        self._evict_index(idx)

    def posterior(self) -> np.ndarray:
        if self._count == 0:
            return self.base_prior.copy()
        acts = self._activations()
        # Strengthen the top-5 most active memory traces on retrieval
        k = min(5, self._count)
        top_idx = np.argpartition(acts, -k)[-k:]
        self._ret_buf[top_idx] += 1.0
        w = 0.72 * acts
        prior_w = 0.90 / ((self.current_week + 1.0) ** 0.35)
        return self._combine_log_weights(w, prior_weight=max(0.12, prior_w))


class CusumGatedMemory(BaseMemory):
    """
    Compliance-grade CUSUM-Gated Bayesian Memory.

    Combines stable power-law Bayesian accumulation during calm regimes with an
    online CUSUM surprise detector. When client behavior statistically diverges
    from the stored IPS (e.g., panic-selling / cash hoarding in 2020 or 2022),
    CUSUM fires an auditable IPS Re-Verification Alert, cleanly prunes stale
    pre-drift entries, tempers the stale prior, and allows an automated
    3-question micro-check-in to re-lock the updated mandate.
    """

    def __init__(
        self,
        n_states: int = 20,
        capacity: int = 450,
        cusum_slack: float = 0.05,
        cusum_threshold: float = 2.4,
        decay_exponent: float = 0.50,
        min_cooldown_weeks: int = 24,
    ):
        super().__init__(n_states=n_states, capacity=capacity)
        self.cusum_slack = cusum_slack
        self.cusum_threshold = cusum_threshold
        self.decay_exponent = decay_exponent
        self.min_cooldown_weeks = min_cooldown_weeks
        # Page's LLR-CUSUM has E[LLR | H0] < 0 naturally (no warmup mean needed)
        self.monitor = OnlineCusumMonitor(
            baseline_mean=0.0,
            slack=cusum_slack,
            threshold=cusum_threshold,
            warmup_steps=0,
        )
        self._last_alert_week: int = -999
        self._regime_start_week: int = 0
        self.full_cusum_trace: List[float] = []

    def initialize_from_onboarding(self, onboarding_posterior: np.ndarray):
        super().initialize_from_onboarding(onboarding_posterior)
        self.monitor = OnlineCusumMonitor(
            baseline_mean=0.0,
            slack=self.cusum_slack,
            threshold=self.cusum_threshold,
            warmup_steps=0,
        )
        self._last_alert_week = -999
        self._regime_start_week = 0
        self.full_cusum_trace = []

    def lock_reverified_ips(self, week_idx: int, new_posterior: np.ndarray):
        """
        Anchor base_prior directly to the freshly verified 4-question EIG
        micro-check-in posterior and reset Page's LLR-CUSUM for the new IPS.
        """
        p = np.clip(np.asarray(new_posterior, dtype=float), 1e-6, 1.0)
        self.base_prior = p / p.sum()
        self._count = 0
        self._regime_start_week = week_idx
        self.monitor = OnlineCusumMonitor(
            baseline_mean=0.0,
            slack=self.cusum_slack,
            threshold=self.cusum_threshold,
            warmup_steps=0,
        )

    def store(self, entry: MemoryEntry) -> bool:
        self.current_week = entry.week_idx
        self._append_raw(entry.week_idx, entry.log_likelihood)

        triggered = self.monitor.update(entry.surprise)
        self.full_cusum_trace.append(self.monitor.cusum_trace[-1])
        if triggered and (entry.week_idx - self._last_alert_week) >= self.min_cooldown_weeks:
            self.drift_alerts.append(entry.week_idx)
            self._last_alert_week = entry.week_idx
            self._regime_start_week = max(0, entry.week_idx - 2)

            # Temper stale prior toward uniform so micro-check-in starts unbiased on risk
            tempered = np.power(np.clip(self.base_prior, 1e-6, 1.0), 0.15)
            self.base_prior = tempered / tempered.sum()

            # Prune stale pre-drift entries outside the 2-week onset window
            keep_mask = self._week_buf[: self._count] >= self._regime_start_week
            n_keep = int(np.sum(keep_mask))
            if n_keep > 0:
                self._ll_buf[:n_keep] = self._ll_buf[: self._count][keep_mask]
                self._week_buf[:n_keep] = self._week_buf[: self._count][keep_mask]
            self._count = n_keep
            return True
        return False

    def _evict(self):
        self._evict_index(0)

    def posterior(self) -> np.ndarray:
        if self._count == 0:
            return self.base_prior.copy()
        ages = np.maximum(1.0, self.current_week - self._week_buf[: self._count] + 1.0).astype(float)
        # Stable anchor on verified IPS during calm regimes + gentle ACT-R adaptation
        w = 0.55 / np.power(ages, self.decay_exponent)
        regime_age = max(1.0, float(self.current_week - self._regime_start_week + 1))
        prior_w = 2.2 / (regime_age ** 0.15)
        return self._combine_log_weights(w, prior_weight=max(0.75, prior_w))


def build_memories(n_states: int = 20, capacity: int = 450) -> Dict[str, BaseMemory]:
    """Factory returning all 4 benchmarked client memory architectures."""
    return {
        "Static IPS (Frequency)": FrequencyMemory(n_states=n_states, capacity=capacity),
        "Recency (Exp Decay)": RecencyMemory(n_states=n_states, capacity=capacity),
        "Hybrid (ACT-R)": HybridMemory(n_states=n_states, capacity=capacity),
        "CUSUM-Gated Bayesian": CusumGatedMemory(n_states=n_states, capacity=capacity),
    }
