"""
tests/test_suite.py

Unit and integration tests for the Adaptive Client Risk Profiling & Behavioral
Drift Engine. Runs 100% offline against the bundled real ETF dataset.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib_cache"))

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.client_market_sim import (
    build_likelihood_table,
    build_mandate_space,
    build_question_bank,
    compute_loss_matrix_bps,
    load_bundled_market_data,
    sample_client_cohort,
    suitability_breach,
)
from src.memory import MemoryEntry, build_memories
from src.metrics import OnlineCusumMonitor, compute_cfo_unit_economics, compute_srr
from src.onboarding_pomdp import OnboardingPOMDP, run_onboarding_benchmark
from src.suitability_agent import BayesianSuitabilityAgent


class TestAdaptiveWealthSuitability(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.market = load_bundled_market_data()
        cls.states = build_mandate_space()
        cls.questions = build_question_bank()
        cls.like_table = build_likelihood_table(cls.questions, cls.states)
        cls.loss_mat = compute_loss_matrix_bps(cls.market.portfolios, cls.states)

    def test_bundled_etf_data_integrity(self):
        self.assertGreaterEqual(len(self.market.dates), 350)
        self.assertEqual(self.market.etf_returns.shape[1], 5)
        self.assertEqual(len(self.market.portfolios), 10)
        # Real 2020 COVID equity drawdown and 2022 60/40 drawdown should be significant
        self.assertLess(self.market.dd_vti.min(), -0.25)
        self.assertLess(self.market.dd_60_40.min(), -0.15)
        self.assertGreater(self.market.vix.max(), 50.0)

    def test_loss_matrix_asymmetry_and_regbi(self):
        # Conservative short-horizon state (risk=0, tax=0, short_hz=1)
        cons_state = next(
            s for s in self.states if s.risk_tier == 0 and s.tax_high == 0 and s.short_horizon == 1
        )
        p_safe = self.market.portfolios[0]  # 20/80 Core Taxable
        p_agg = self.market.portfolios[8]   # 90/10 Core Taxable

        self.assertFalse(suitability_breach(p_safe, cons_state))
        self.assertTrue(suitability_breach(p_agg, cons_state))
        # Reg BI breach penalty must make over-risking dramatically worse
        self.assertGreater(
            self.loss_mat[p_agg.portfolio_id, cons_state.state_id],
            self.loss_mat[p_safe.portfolio_id, cons_state.state_id] + 300.0,
        )

    def test_exact_bayes_and_eig_nonnegative(self):
        agent = BayesianSuitabilityAgent(
            self.states, self.market.portfolios, self.like_table, self.loss_mat
        )
        h0 = agent.total_entropy_bits()
        self.assertAlmostEqual(h0, np.log2(20), places=5)

        for q_idx in range(len(self.questions)):
            eig, evsi = agent.question_eig_and_evsi(q_idx)
            self.assertGreaterEqual(eig, -1e-9)
            self.assertGreaterEqual(evsi, -1e-9)

        best_q, best_eig, best_evsi = agent.select_next_question(set(), strategy="eig_evsi")
        self.assertIsNotNone(best_q)
        self.assertGreater(best_eig, 0.3)
        self.assertGreater(best_evsi, 10.0)

        agent.update(best_q, 1)
        self.assertAlmostEqual(float(agent.belief.sum()), 1.0, places=6)
        self.assertLess(agent.total_entropy_bits(), h0)

    def test_pomdp_beats_static_and_random_on_economics(self):
        clients = sample_client_cohort(120, self.states, seed=7)
        pomdp = OnboardingPOMDP(
            states=self.states,
            portfolios=self.market.portfolios,
            likelihood_table=self.like_table,
            loss_matrix_bps=self.loss_mat,
        )
        res = run_onboarding_benchmark(clients, pomdp)
        df = compute_cfo_unit_economics(res)

        eig_row = df.loc["Bayesian EIG + POMDP Stopping"]
        static_row = df.loc["Static 25-Q Survey (Baseline)"]
        rand_row = df.loc["Random 8-Q Short Survey"]

        # Bayesian EIG + POMDP asks far fewer questions than Static 25-Q -> much higher conversion
        self.assertLess(eig_row["Mean Questions"], 10.0)
        self.assertGreater(eig_row["Conversion Rate (%)"], static_row["Conversion Rate (%)"] + 20.0)
        # And achieves strictly lower Reg BI breach rate than Random 8-Q
        self.assertLess(eig_row["Reg BI Breach Rate (%)"], rand_row["Reg BI Breach Rate (%)"])
        # And generates higher Net Expected Value than both baselines
        self.assertGreater(
            eig_row["Net Expected Value / 10k ($M)"],
            static_row["Net Expected Value / 10k ($M)"],
        )

    def test_online_cusum_detects_mean_shift(self):
        mon = OnlineCusumMonitor(baseline_mean=0.5, slack=0.2, threshold=2.0, warmup_steps=15)
        alerts = []
        for t in range(60):
            val = 0.5 if t < 30 else 1.6  # clear upward surprise shift at t=30
            if mon.update(val):
                alerts.append(t)
        self.assertTrue(any(30 <= a <= 38 for a in alerts))

    def test_memory_architectures_produce_valid_posteriors(self):
        mems = build_memories(n_states=len(self.states))
        prior = np.full(len(self.states), 1.0 / len(self.states))
        for name, mem in mems.items():
            mem.initialize_from_onboarding(prior)
            for w in range(30):
                ll = np.linspace(-2.0, -0.1, len(self.states))
                mem.store(MemoryEntry(week_idx=w, log_likelihood=ll, surprise=1.5, market_dd=-0.1, vix=30.0))
            post = mem.posterior()
            self.assertEqual(post.shape, (len(self.states),))
            self.assertAlmostEqual(float(post.sum()), 1.0, places=6)
            self.assertTrue(np.all(post >= 0.0))

    def test_srr_metric_positive_when_entropy_falls(self):
        ent = [4.3, 3.5, 2.7, 2.0, 1.4, 0.9]
        srr = compute_srr(ent, window=3)
        self.assertEqual(len(srr), len(ent))
        self.assertGreater(np.mean(srr[1:]), 0.5)


if __name__ == "__main__":
    unittest.main()
