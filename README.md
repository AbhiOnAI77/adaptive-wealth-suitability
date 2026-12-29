# Adaptive Client Risk Profiling & Behavioral Drift Engine
### Bayesian Active Learning, POMDP Optimal Stopping & Page's LLR-CUSUM for Wealth Suitability

*Quantifying onboarding conversion vs. FINRA Reg BI suitability compliance and post-crash behavioral risk drift on real 2018–2025 ETF regimes (`VTI`, `VXUS`, `BND`, `MUB`, `BIL`, `^VIX`).*

---

## Business Problem & P&L Value

Wealth management platforms, private banks, and robo-advisors face a costly two-sided suitability failure:

1. **Onboarding Drop-Off (Lost Top-Line AUM):** Static 25–40 question risk questionnaires drive severe prospect attrition (~70% drop-off in our cohort model), leaving funded AUM on the table.
2. **Stale-Profile Reg BI Breaches & Panic-Sell Churn:** Static Investment Policy Statements (IPS) are filled out once and go stale. When real market shocks hit (e.g., the **March 2020 COVID crash, VTI −32.9%** or the **2022 rate-hike selloff, 60/40 −21.9%**), investor risk tolerance shifts—causing legacy platforms to hold clients in unsuitable portfolios until they panic-sell or file FINRA Reg BI / MiFID II suitability complaints.

This project solves both problems with a transparent, zero-ML-framework quantitative engine:
* **Phase 1 (Adaptive Onboarding):** Replaces static 25-question forms with an exact **Bayesian Expected Information Gain (EIG) + EVSI POMDP stopping engine** that cuts onboarding to **~6.5 questions**, boosts conversion from **29.9% → 71.6% (+41.7 pp)**, lowers Reg BI suitability breaches to **3.91%** (beating even the full 25-Q survey's 5.35% via a 5% compliance escalation gate), and adds **+\$91.15M in net expected lifetime value per 10,000 prospects**.
* **Phase 2 (Live Behavioral Drift Monitoring):** Benchmarks four client-memory architectures on **417 real weekly ETF observations (2018–2025)** and introduces **CUSUM-Gated Bayesian Memory** using **Page's Log-Likelihood-Ratio CUSUM** to detect revealed-preference drift and trigger an auditable 4-question micro-check-in—cutting full-period suitability regret by **86% vs. Static IPS** (**70.7 bps vs. 516.3 bps**) and slashing post-shock Reg BI breaches **14.6×** (**5.39% vs. 78.91%**).

---

## Methodology & Quantitative Architecture

### 1. Real Historical ETF Market & 20-State Mandate Space (`src/client_market_sim.py`)
* **Bundled Real Market Data (`data/etf_weekly_market.csv`):** 417 weekly adjusted-close returns (`2018-01-08` to `2025-12-29`) fetched via `yfinance` for `VTI` (US Equity), `VXUS` (Intl Equity), `BND` (Taxable Core Bonds), `MUB` (Tax-Exempt Municipal Bonds), `BIL` (T-Bills/Cash), and `^VIX` (CBOE Volatility Index). Runtime is **100% offline (<10 seconds)**.
* **10 Investable Model Portfolios:** 5 standard wealth risk tiers (`20/80` Capital Preservation through `90/10` Aggressive Equity) × 2 fixed-income tax wrappers (`BND` taxable vs. `MUB` municipal tax-exempt).
* **Latent Mandate Space ($|\Theta| = 20$):**
  * **Risk Aversion** $`\gamma \in \{12.0, 7.5, 4.5, 2.5, 1.3\}`$ (CRRA / Mean-Variance utility)
  * **Tax Sensitivity** $`\tau \in \{\text{Low } 15\%, \text{High } 37\%\}`$ (drives `BND` vs. `MUB` after-tax coupon drag)
  * **Liquidity Horizon** $`h \in \{\text{Long } 10\text{y}+, \text{Short } <3\text{y}\}`$ (short horizon enforces a FINRA Reg BI cap on max suitable equity risk)
* **Asymmetric Loss Matrix $L(a, \theta)$ (bps/yr):** Combines Certainty-Equivalent after-tax utility regret, realized historical drawdown cap excess, tax-wrapper mismatch, and an asymmetric **+280 bps FINRA Reg BI suitability breach penalty**.

### 2. Exact Bayesian Active Learning & POMDP Stopping (`src/suitability_agent.py`, `src/onboarding_pomdp.py`)
* Computes exact **Expected Information Gain (EIG)** and **Expected Value of Sample Information (EVSI)** in basis points across all 25 candidate onboarding questions via vectorized Bayes' rule.
* **Optimal Stopping Rule:** Continues asking iff $`\max_q \text{EVSI}(q; b_t) > c_{\text{drop}}`$ (expected AUM fee loss from one additional question's drop-off hazard) or posterior Reg BI breach probability exceeds the **5% compliance ceiling**. Prospects still above the 5% risk cap at the 12-question ceiling are safely **escalated to a human wealth advisor**.
* Benchmarks **Thompson Sampling POMDP** alongside exact **Bayesian EIG + POMDP**, **Random 8-Q**, and **Static 25-Q** on a paired cohort of 1,000 simulated clients across 4 archetypes (`Retiree Income`, `Young Accumulator`, `HNW Tax-Sensitive`, `Founder Liquidity`).

### 3. Paired Memory Showdown & Page's LLR-CUSUM Drift Detection (`src/memory.py`, `src/metrics.py`)
Across all 417 real market weeks (with behavioral risk-aversion shifts anchored to the actual **2020-02-24 COVID crash** and **2022-04-25 60/40 rate-hike selloff**), four paired memory architectures track weekly revealed-preference signals:

| Architecture | Mechanism | Strengths & Failure Modes |
| :--- | :--- | :--- |
| **Static IPS (Frequency)** | Equal-weight pooling + strong initial IPS anchor | Ultra-stable pre-crash (29.7 bps), catastrophic post-crash stale-memory Reg BI breaches (78.9%). |
| **Recency (Exp Decay)** | Exponential decay $`w_i = e^{-\lambda \cdot \text{age}_i}`$ | Fast shock adaptation (3.17% post-shock breach), noisy during calm markets (86.2 bps pre-shock). |
| **Hybrid (ACT-R)** | Power-law decay + retrieval frequency bonus (Anderson 1983) | Balanced stability, slower to shed 4-year bull-market history during back-to-back 2020/2022 shocks. |
| **CUSUM-Gated Bayesian** | Page's Log-Likelihood-Ratio CUSUM testing $H_1$ (conservative drift) vs. $H_0$ (documented IPS) $\rightarrow$ 4-Q EIG IPS micro-check-in | **Best overall regret (70.7 bps)**; stable in calm markets (62.1 bps), catches regime shifts cleanly, and logs auditable compliance drift events. |

---

## Key Results & Figures

### Phase 1: CFO Onboarding Unit Economics (`N = 1,000` Paired Clients, Scaled to 10,000 Prospects)

| Policy | Mean Qs | Conv. Rate | Mean SRR (bits/Q) | Reg BI Breach | Regret (bps) | Escalation | Funded AUM / 10k | Net Value / 10k |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static 25-Q (Baseline) | 15.56 | 29.9% | 0.125 | 5.35% | 77.5 | 0.0% | \$2,245.4M | \$60.71M |
| Random 8-Q | 6.92 | 71.6% | 0.208 | 20.25% | 193.8 | 0.0% | \$5,835.9M | \$151.06M |
| Thompson POMDP | 6.41 | 71.7% | **0.337** | 4.18% | 71.4 | 23.4% | \$5,607.2M | **\$151.95M** |
| **Bayesian EIG + POMDP** | **6.53** | **71.6%** | 0.332 | **3.91%** | **69.9** | 25.1% | \$5,600.1M | \$151.86M |

![Onboarding Funnel Showdown](figures/fig1_onboarding_funnel.png)

![SRR and 3D Ambiguity Decomposition](figures/fig2_srr_by_archetype.png)

![POMDP Action Evolution](figures/fig4_pomdp_action_evolution.png)

![Posterior Mandate Belief Convergence](figures/fig6_belief_convergence.png)

---

### Phase 2: Real 2018–2025 Behavioral Drift & Memory Benchmark (`N = 120` Paired Clients × 417 Weeks)

| Memory Architecture | Pre-Shock Regret (bps) | Post-2020 Regret (bps) | Post-2022 Regret (bps) | Full-Period Regret (bps) | Post-Shock Breach Rate | Overall Breach Rate | Mean Drift Alerts / Client |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static IPS (Frequency) | **29.7** | 537.0 | 783.9 | 516.3 | 78.91% | 57.90% | 0.0 |
| Recency (Exp Decay) | 86.2 | 108.6 | 93.5 | 95.6 | **3.17%** | **3.05%** | 0.0 |
| Hybrid (ACT-R) | 70.5 | 108.4 | 195.9 | 138.8 | 16.44% | 12.40% | 0.0 |
| **CUSUM-Gated Bayesian** | 62.1 | **94.8** | **61.6** | **70.7** | 5.39% | 4.67% | 2.6 |

*Online CUSUM median drift detection lag: **8.0 weeks** after the 2020 COVID shock and **17.0 weeks** after the 2022 rate-hike selloff.*

![Paired Memory Architecture Showdown](figures/fig3_memory_showdown.png)

![Real 2020/2022 Market Drawdowns and CUSUM Drift Recovery](figures/fig5_drift_recovery.png)

---

## Project Structure

```text
adaptive-wealth-suitability/
├── analysis.py                     # End-to-end offline runner (<10s, zero network)
├── requirements.txt
├── data/
│   └── etf_weekly_market.csv       # Bundled real 2018-2025 Yahoo Finance weekly ETF & VIX data
├── scripts/
│   └── fetch_etf_data.py           # Optional yfinance script to refresh bundled CSV
├── src/
│   ├── client_market_sim.py        # Real ETF model portfolios, 20-state mandate space, Reg BI loss matrix
│   ├── suitability_agent.py        # Vectorized exact Bayes, EIG, EVSI, and Thompson Sampling
│   ├── onboarding_pomdp.py         # Asymmetric-cost POMDP optimal stopping + advisor escalation
│   ├── memory.py                   # Vectorized Static IPS, Recency, Hybrid (ACT-R) & CUSUM-Gated Bayesian
│   ├── metrics.py                  # SRR, OnlineCusumMonitor, KL divergence & CFO unit economics
│   └── visualizations.py           # 6 publication-quality dark-theme figures
├── tests/
│   └── test_suite.py               # Offline unit & integration tests (7 tests, <0.3s)
└── figures/                        # Generated PNG charts + CSV summary tables
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full offline analysis (uses bundled 2018-2025 ETF data, ~10s, $0, zero network)
python3 analysis.py

# 3. Run offline unit & integration tests
python3 -m unittest discover -s tests -v

# 4. (Optional) Refresh bundled historical ETF data directly from Yahoo Finance
python3 scripts/fetch_etf_data.py
```

---

## Simulation Scope & Assumptions
* **Real Market Inputs:** All 417 weekly ETF returns (`VTI`, `VXUS`, `BND`, `MUB`, `BIL`), `^VIX` levels, portfolio volatilities, and 2020/2022 drawdowns are computed from real historical Yahoo Finance market data (`2018-01-08` to `2025-12-29`).
* **Parametric Client Simulator:** Because real client-level onboarding questionnaires and panic-sell telemetry are proprietary, the 1,000-client onboarding cohort and 120-client drift trajectories are generated via an explicit parametric psychometric/behavioral simulator with paired random seeds so every policy and memory architecture is compared on identical realizations.

---

## Tech Stack & Domain Knowledge
* **Quantitative Wealth & Compliance:** Mean-Variance / CRRA Utility, Tax-Equivalent Municipal Yield (`BND` vs. `MUB`), IPS Suitability Modeling, FINRA Reg BI / MiFID II Governance, Real ETF Stress Regimes (2020 COVID & 2022 Rate Selloff).
* **Probabilistic AI & Statistical Control:** Exact Bayesian Inference, Information Theory (Shannon Entropy, EIG, EVSI), POMDP Optimal Stopping, Thompson Sampling, ACT-R Cognitive Memory, Page's Log-Likelihood-Ratio CUSUM Change-Point Detection.
* **Implementation:** Pure Python 3.10+, NumPy, Pandas, Matplotlib, and `yfinance` (optional data-refresh script). Zero opaque black-box ML frameworks.
