"""
suitability_agent.py

Exact Bayesian Investor Suitability Agent with:
  - Exact posterior belief state over the 20-state mandate space (risk x tax x horizon)
  - Marginal entropy decomposition (Risk / Tax / Liquidity bits)
  - Expected Information Gain (EIG) active question selection
  - Exact Expected Value of Sample Information (EVSI) in basis points
  - Thompson Sampling action selection for exploration-exploitation balance
  - Online Bayesian log-likelihood updating & CUSUM-compatible surprise scoring
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .client_market_sim import MandateState, ModelPortfolio, suitability_breach


def _entropy_bits(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(p * np.log2(p)))


class BayesianSuitabilityAgent:
    """
    Maintains an exact posterior distribution b(theta) over all 20 latent client
    mandate states and computes EIG, EVSI, Bayes-optimal portfolio recommendations,
    and Reg BI suitability breach probabilities.
    """

    def __init__(
        self,
        states: List[MandateState],
        portfolios: List[ModelPortfolio],
        likelihood_table: np.ndarray,
        loss_matrix_bps: np.ndarray,
        seed: int = 42,
    ):
        self.states = states
        self.portfolios = portfolios
        self.likelihood_table = likelihood_table  # (Q, S)
        self.loss_matrix_bps = loss_matrix_bps    # (P, S)
        self.n_states = len(states)
        self.n_portfolios = len(portfolios)
        self.rng = np.random.default_rng(seed)

        # Precompute binary suitability-breach indicator matrix B[p, s]
        self.breach_matrix = np.zeros((self.n_portfolios, self.n_states), dtype=float)
        for p_idx, p in enumerate(portfolios):
            for s_idx, s in enumerate(states):
                self.breach_matrix[p_idx, s_idx] = 1.0 if suitability_breach(p, s) else 0.0

        # Precompute state index masks for fast marginal entropy decomposition
        self._risk_masks = [
            np.array([s.risk_tier == r for s in states], dtype=bool) for r in range(5)
        ]
        self._effective_tier_masks = [
            np.array([s.effective_max_risk_tier == r for s in states], dtype=bool) for r in range(5)
        ]
        self._tax_masks = [
            np.array([s.tax_high == t for s in states], dtype=bool) for t in (0, 1)
        ]
        self._hz_masks = [
            np.array([s.short_horizon == h for s in states], dtype=bool) for h in (0, 1)
        ]

        # Start with uniform maximum-entropy prior over the 20 mandate states
        self.belief: np.ndarray = np.full(self.n_states, 1.0 / self.n_states, dtype=float)

    def reset(self, prior: Optional[np.ndarray] = None):
        if prior is None:
            self.belief = np.full(self.n_states, 1.0 / self.n_states, dtype=float)
        else:
            p = np.asarray(prior, dtype=float)
            self.belief = p / p.sum()

    def temper_prior(self, alpha: float = 0.25):
        """
        Soft-reset belief state after a CUSUM drift alert:
            b_new(s) proportional to b(s)^alpha
        Preserves partial structure (e.g., tax bracket) while restoring
        uncertainty so new behavioral signals rapidly re-lock the true mandate.
        """
        tempered = np.power(np.clip(self.belief, 1e-12, 1.0), alpha)
        self.belief = tempered / tempered.sum()

    # ------------------------------------------------------------------
    # Exact Bayes' Rule Updates
    # ------------------------------------------------------------------

    def posterior_after(self, question_idx: int, answer: int) -> np.ndarray:
        """Return posterior b_{q,y} without mutating internal state."""
        p_yes = self.likelihood_table[question_idx]
        like = p_yes if answer == 1 else (1.0 - p_yes)
        unnorm = self.belief * like
        total = float(unnorm.sum())
        if total <= 1e-15:
            return np.full(self.n_states, 1.0 / self.n_states, dtype=float)
        return unnorm / total

    def update(self, question_idx: int, answer: int) -> float:
        """
        Update internal belief via exact Bayes' rule and return the observation's
        negative log-likelihood surprise (-log P(y | b_prev)) in nats.
        """
        p_yes_state = self.likelihood_table[question_idx]
        like = p_yes_state if answer == 1 else (1.0 - p_yes_state)
        marginal_p = float(np.dot(self.belief, like))
        surprise = float(-np.log(np.clip(marginal_p, 1e-12, 1.0)))
        self.belief = self.posterior_after(question_idx, answer)
        return surprise

    def update_from_likelihood(self, likelihood_vec: np.ndarray) -> float:
        """
        Update internal belief from an arbitrary behavioral observation likelihood
        vector P(event | theta) (used in Phase 2 live market drift monitoring).
        Returns standardized surprise (-log P(event | b_prev)).
        """
        like = np.clip(likelihood_vec, 1e-6, 1.0)
        marginal_p = float(np.dot(self.belief, like))
        surprise = float(-np.log(np.clip(marginal_p, 1e-12, 1.0)))
        unnorm = self.belief * like
        self.belief = unnorm / float(unnorm.sum())
        return surprise

    # ------------------------------------------------------------------
    # Entropy & Marginal Decomposition
    # ------------------------------------------------------------------

    def total_entropy_bits(self) -> float:
        return _entropy_bits(self.belief)

    def marginal_entropies_bits(self) -> Dict[str, float]:
        """Decompose uncertainty into Risk, Tax, and Liquidity dimensions (bits)."""
        p_risk = np.array([self.belief[m].sum() for m in self._risk_masks])
        p_tax = np.array([self.belief[m].sum() for m in self._tax_masks])
        p_hz = np.array([self.belief[m].sum() for m in self._hz_masks])
        return {
            "risk": _entropy_bits(p_risk),
            "tax": _entropy_bits(p_tax),
            "liquidity": _entropy_bits(p_hz),
        }

    def risk_tier_posterior(self) -> np.ndarray:
        """5-element marginal posterior over Reg BI effective suitable ETF risk tiers P0..P4."""
        return np.array([float(self.belief[m].sum()) for m in self._effective_tier_masks])

    # ------------------------------------------------------------------
    # Expected Loss, EIG, EVSI, and Portfolio Decision
    # ------------------------------------------------------------------

    def bayes_optimal_portfolio(self, belief: Optional[np.ndarray] = None) -> Tuple[int, float, float]:
        """
        Return (portfolio_id, expected_loss_bps, breach_probability) minimizing
        posterior expected asymmetric loss.
        """
        b = self.belief if belief is None else belief
        exp_losses = self.loss_matrix_bps @ b
        best_p = int(np.argmin(exp_losses))
        breach_prob = float(self.breach_matrix[best_p] @ b)
        return best_p, float(exp_losses[best_p]), breach_prob

    def thompson_sample_portfolio(self) -> Tuple[int, float, float]:
        """
        Thompson Sampling portfolio choice: sample a single latent mandate state
        theta ~ b(theta) and pick the optimal portfolio for that sampled state.
        Naturally explores when belief is flat and converges to Bayes-optimal.
        """
        sampled_state = int(self.rng.choice(self.n_states, p=self.belief))
        best_p = int(np.argmin(self.loss_matrix_bps[:, sampled_state]))
        exp_loss = float(self.loss_matrix_bps[best_p] @ self.belief)
        breach_prob = float(self.breach_matrix[best_p] @ self.belief)
        return best_p, exp_loss, breach_prob

    def question_eig_and_evsi(self, question_idx: int) -> Tuple[float, float]:
        """
        Compute exact:
          - EIG  (bits): expected Shannon entropy reduction
          - EVSI (bps) : expected reduction in Bayes-optimal portfolio loss
        """
        h_now = self.total_entropy_bits()
        _, risk_now_bps, _ = self.bayes_optimal_portfolio(self.belief)

        p_yes_state = self.likelihood_table[question_idx]
        p_yes = float(np.dot(self.belief, p_yes_state))
        p_no = 1.0 - p_yes

        b_yes = self.posterior_after(question_idx, 1)
        b_no = self.posterior_after(question_idx, 0)

        exp_h_after = p_yes * _entropy_bits(b_yes) + p_no * _entropy_bits(b_no)
        eig_bits = max(0.0, h_now - exp_h_after)

        _, risk_yes_bps, _ = self.bayes_optimal_portfolio(b_yes)
        _, risk_no_bps, _ = self.bayes_optimal_portfolio(b_no)
        exp_risk_after = p_yes * risk_yes_bps + p_no * risk_no_bps
        evsi_bps = max(0.0, risk_now_bps - exp_risk_after)

        return eig_bits, evsi_bps

    def select_next_question(
        self,
        asked_ids: set[int],
        strategy: str = "eig_evsi",
    ) -> Tuple[Optional[int], float, float]:
        """
        Choose next unasked question under one of three strategies:
          - "eig_evsi"          : vectorized exact EVSI (tie-broken by EIG)
          - "thompson_eig"      : Thompson-sampled state re-weighted EIG
          - "random"            : random unasked question (baseline)
        """
        available = [q for q in range(self.likelihood_table.shape[0]) if q not in asked_ids]
        if not available:
            return None, 0.0, 0.0

        if strategy == "random":
            q_idx = int(self.rng.choice(available))
            eig, evsi = self.question_eig_and_evsi(q_idx)
            return q_idx, eig, evsi

        # Vectorized EIG & EVSI across all available questions simultaneously
        b = self.belief                                          # (S,)
        h_now = _entropy_bits(b)
        risk_now_bps = float(np.min(self.loss_matrix_bps @ b))

        avail_arr = np.array(available, dtype=int)
        p_yes_mat = self.likelihood_table[avail_arr]             # (A, S)
        p_no_mat = 1.0 - p_yes_mat                               # (A, S)

        unnorm_yes = p_yes_mat * b[None, :]                      # (A, S)
        unnorm_no = p_no_mat * b[None, :]                        # (A, S)
        p_yes = np.clip(unnorm_yes.sum(axis=1), 1e-12, 1.0)      # (A,)
        p_no = np.clip(unnorm_no.sum(axis=1), 1e-12, 1.0)        # (A,)

        b_yes = unnorm_yes / p_yes[:, None]                      # (A, S)
        b_no = unnorm_no / p_no[:, None]                         # (A, S)

        h_yes = -np.sum(np.clip(b_yes, 1e-12, 1.0) * np.log2(np.clip(b_yes, 1e-12, 1.0)), axis=1)
        h_no = -np.sum(np.clip(b_no, 1e-12, 1.0) * np.log2(np.clip(b_no, 1e-12, 1.0)), axis=1)
        eigs = np.maximum(0.0, h_now - (p_yes * h_yes + p_no * h_no))

        # Expected Bayes risk after yes / no: (A, P) -> min over portfolios P
        risk_yes = np.min(b_yes @ self.loss_matrix_bps.T, axis=1)
        risk_no = np.min(b_no @ self.loss_matrix_bps.T, axis=1)
        evsis = np.maximum(0.0, risk_now_bps - (p_yes * risk_yes + p_no * risk_no))

        if strategy == "thompson_eig":
            conc = np.clip(b * 25.0 + 0.15, 0.05, 50.0)
            sampled_b = self.rng.dirichlet(conc)
            var_q = (p_yes_mat * p_no_mat) @ sampled_b
            scores = evsis + 8.0 * eigs + 6.0 * var_q
            best_i = int(np.argmax(scores))
        else:
            scores = evsis + 1e-3 * eigs
            best_i = int(np.argmax(scores))

        return int(avail_arr[best_i]), float(eigs[best_i]), float(evsis[best_i])
