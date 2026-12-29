"""
onboarding_pomdp.py

POMDP Optimal Stopping & Action Engine for Adaptive Wealth Onboarding.

At each step t during client onboarding, the agent observes a belief state
b_t over the 20 latent client mandate states and selects one of three actions:
  1. ASK_QUESTION       : Ask the next highest-EVSI / EIG question (costs
                          marginal funnel drop-off risk in expected AUM bps)
  2. RECOMMEND_PORTFOLIO: Stop questioning and assign the Bayes-optimal ETF
                          model portfolio (if Reg BI breach probability <= cap)
  3. ESCALATE_ADVISOR   : Route ambiguous or high-stakes edge cases to a human
                          wealth advisor when uncertainty remains above the
                          compliance threshold at the question budget ceiling.

Stopping rule grounded in Bayesian Decision Theory:
    Continue asking iff max_q EVSI(q; b_t) > marginal_dropoff_cost_bps
    AND t < max_questions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Dict, List, Optional, Tuple

import numpy as np

from .client_market_sim import (
    ClientProfile,
    MandateState,
    ModelPortfolio,
    simulate_client_response,
    suitability_breach,
)
from .suitability_agent import BayesianSuitabilityAgent


class OnboardingAction(IntEnum):
    ASK_QUESTION = 0
    RECOMMEND_PORTFOLIO = 1
    ESCALATE_ADVISOR = 2


@dataclass
class OnboardingResult:
    client_id: int
    archetype: str
    aum_usd: float
    true_state_id: int
    completed: bool                   # False if prospect dropped off mid-funnel
    escalated: bool                   # True if routed to human advisor
    questions_asked: int
    recommended_portfolio_id: Optional[int]
    true_loss_bps: float              # Realized asymmetric loss vs true mandate
    suitability_breached: bool        # True if FINRA Reg BI suitability breached
    entropy_trace: List[float]        # Total belief entropy after each question
    marginal_entropy_trace: List[Dict[str, float]]
    action_trace: List[OnboardingAction]
    final_posterior: np.ndarray
    risk_snapshots: Dict[int, np.ndarray]


class OnboardingPOMDP:
    """
    Asymmetric-cost POMDP controller for client suitability onboarding.

    Parameters:
      dropoff_cost_bps   : Expected AUM-equivalent loss (bps) per additional
                           onboarding question due to prospect funnel attrition.
      regbi_breach_cap   : Max posterior probability of a Reg BI breach allowed
                           before autonomous portfolio recommendation.
      max_questions      : Hard cap on onboarding length before advisor escalation.
      min_questions      : Minimum compliance questions before autonomous approval.
    """

    def __init__(
        self,
        states: List[MandateState],
        portfolios: List[ModelPortfolio],
        likelihood_table: np.ndarray,
        loss_matrix_bps: np.ndarray,
        dropoff_cost_bps: float = 16.0,
        regbi_breach_cap: float = 0.08,
        max_questions: int = 12,
        min_questions: int = 3,
    ):
        self.states = states
        self.portfolios = portfolios
        self.likelihood_table = likelihood_table
        self.loss_matrix_bps = loss_matrix_bps
        self.dropoff_cost_bps = dropoff_cost_bps
        self.regbi_breach_cap = regbi_breach_cap
        self.max_questions = max_questions
        self.min_questions = min_questions

    def run_client(
        self,
        client: ClientProfile,
        mode: str = "pomdp_eig",
        seed: int = 42,
        snapshot_steps: Tuple[int, ...] = (0, 2, 4, 6, 8),
    ) -> OnboardingResult:
        """
        Simulate onboarding for one client under one of four policies:
          - "static_25"      : Legacy 25-question static bank survey (all 25 questions)
          - "random_8"       : Fixed 8-question random subset (fast, unoptimized)
          - "thompson_pomdp" : POMDP stopping with Thompson-sampled question/action
          - "pomdp_eig"      : Exact Bayesian EIG + EVSI POMDP optimal stopping
        """
        rng = np.random.default_rng(seed)
        agent = BayesianSuitabilityAgent(
            states=self.states,
            portfolios=self.portfolios,
            likelihood_table=self.likelihood_table,
            loss_matrix_bps=self.loss_matrix_bps,
            seed=seed,
        )

        asked: set[int] = set()
        entropy_trace: List[float] = [agent.total_entropy_bits()]
        marginal_trace: List[Dict[str, float]] = [agent.marginal_entropies_bits()]
        action_trace: List[OnboardingAction] = []
        risk_snapshots: Dict[int, np.ndarray] = {}

        if 0 in snapshot_steps:
            risk_snapshots[0] = agent.risk_tier_posterior()

        completed = True
        escalated = False
        questions_asked = 0
        n_total_q = self.likelihood_table.shape[0]

        if mode == "static_25":
            target_n = n_total_q
            fixed_order = list(range(n_total_q))
        elif mode == "random_8":
            target_n = 8
            fixed_order = list(rng.permutation(n_total_q)[:target_n])
        else:
            target_n = self.max_questions
            fixed_order = []

        for step in range(1, target_n + 1):
            if mode in ("static_25", "random_8"):
                q_idx = int(fixed_order[step - 1])
                should_ask = True
            else:
                strategy = "thompson_eig" if mode == "thompson_pomdp" else "eig_evsi"
                q_idx, _, evsi_bps = agent.select_next_question(asked, strategy=strategy)
                _, _, breach_prob = agent.bayes_optimal_portfolio()

                if q_idx is None:
                    should_ask = False
                elif questions_asked < self.min_questions:
                    should_ask = True
                elif evsi_bps > self.dropoff_cost_bps or breach_prob > self.regbi_breach_cap:
                    should_ask = True
                else:
                    should_ask = False

            if not should_ask or q_idx is None:
                break

            action_trace.append(OnboardingAction.ASK_QUESTION)
            questions_asked += 1

            # Client funnel attrition: probability of dropping off increases slightly
            # with survey fatigue past question 10 (realistic wealth onboarding friction)
            fatigue_mult = 1.0 + max(0, questions_asked - 10) * 0.04
            step_hazard = min(0.25, client.dropout_hazard * fatigue_mult)
            if rng.random() < step_hazard:
                completed = False
                break

            asked.add(q_idx)
            ans = simulate_client_response(q_idx, client.true_state_id, self.likelihood_table, rng)
            agent.update(q_idx, ans)

            entropy_trace.append(agent.total_entropy_bits())
            marginal_trace.append(agent.marginal_entropies_bits())

            if questions_asked in snapshot_steps:
                risk_snapshots[questions_asked] = agent.risk_tier_posterior()

        # Fill any later snapshots with final converged posterior for clean plotting
        final_risk = agent.risk_tier_posterior()
        for s_step in snapshot_steps:
            if s_step not in risk_snapshots:
                risk_snapshots[s_step] = final_risk

        if not completed:
            return OnboardingResult(
                client_id=client.client_id,
                archetype=client.archetype.value,
                aum_usd=client.aum_usd,
                true_state_id=client.true_state_id,
                completed=False,
                escalated=False,
                questions_asked=questions_asked,
                recommended_portfolio_id=None,
                true_loss_bps=np.nan,
                suitability_breached=False,
                entropy_trace=entropy_trace,
                marginal_entropy_trace=marginal_trace,
                action_trace=action_trace,
                final_posterior=agent.belief.copy(),
                risk_snapshots=risk_snapshots,
            )

        # Final terminal action: Recommend Portfolio vs. Escalate to Human Advisor
        best_p, _, breach_prob = agent.bayes_optimal_portfolio()
        if mode in ("pomdp_eig", "thompson_pomdp") and breach_prob > self.regbi_breach_cap:
            escalated = True
            action_trace.append(OnboardingAction.ESCALATE_ADVISOR)
            # Human advisor resolves remaining ambiguity safely (low residual loss, no breach)
            true_loss = float(self.loss_matrix_bps[best_p, client.true_state_id]) * 0.15
            breached = False
        else:
            action_trace.append(OnboardingAction.RECOMMEND_PORTFOLIO)
            true_loss = float(self.loss_matrix_bps[best_p, client.true_state_id])
            breached = suitability_breach(self.portfolios[best_p], self.states[client.true_state_id])

        return OnboardingResult(
            client_id=client.client_id,
            archetype=client.archetype.value,
            aum_usd=client.aum_usd,
            true_state_id=client.true_state_id,
            completed=True,
            escalated=escalated,
            questions_asked=questions_asked,
            recommended_portfolio_id=best_p,
            true_loss_bps=true_loss,
            suitability_breached=breached,
            entropy_trace=entropy_trace,
            marginal_entropy_trace=marginal_trace,
            action_trace=action_trace,
            final_posterior=agent.belief.copy(),
            risk_snapshots=risk_snapshots,
        )


def run_onboarding_benchmark(
    clients: List[ClientProfile],
    pomdp: OnboardingPOMDP,
    modes: Tuple[str, ...] = ("static_25", "random_8", "thompson_pomdp", "pomdp_eig"),
    base_seed: int = 1000,
) -> Dict[str, List[OnboardingResult]]:
    """
    Run paired onboarding benchmark across the exact same client cohort
    (common random numbers per client_id across policies).
    """
    out: Dict[str, List[OnboardingResult]] = {}
    for mode in modes:
        res_list: List[OnboardingResult] = []
        for client in clients:
            res = pomdp.run_client(
                client=client,
                mode=mode,
                seed=base_seed + client.client_id,
            )
            res_list.append(res)
        out[mode] = res_list
    return out
