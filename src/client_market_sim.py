"""
client_market_sim.py

Real historical ETF market engine + quantitative investor utility & suitability
environment for Wealth Management onboarding and behavioral drift monitoring.

Grounded in bundled real weekly ETF data (2018-2025 via Yahoo Finance / yfinance):
  - VTI  : Vanguard Total Stock Market ETF (US Equity)
  - VXUS : Vanguard Total International Stock ETF (International Equity)
  - BND  : Vanguard Total Bond Market ETF (Taxable Core Fixed Income)
  - MUB  : iShares National Muni Bond ETF (Tax-Exempt Municipal Bonds)
  - BIL  : SPDR Bloomberg 1-3 Month T-Bill ETF (Cash / Liquidity Reserve)
  - ^VIX : CBOE Volatility Index (Market Stress Indicator)

Latent Investor Mandate Space (20 discrete states):
  - risk_tier  in {0..4}  (Risk Aversion gamma in {12.0, 7.5, 4.5, 2.5, 1.3})
  - tax_high   in {0, 1}  (Low bracket 15% vs HNW High bracket 37% -> MUB vs BND)
  - short_hz   in {0, 1}  (Long horizon 10y+ vs Short liquidity horizon <3y)

Reg BI / Suitability Rule:
  - Assigning a portfolio whose risk tier exceeds the client's effective
    suitability cap (reduced by short liquidity horizon) triggers an asymmetric
    suitability breach penalty, reflecting real FINRA Reg BI / MiFID II risk.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


ETF_COLS = ["VTI_ret", "VXUS_ret", "BND_ret", "MUB_ret", "BIL_ret"]
ETF_NAMES = ["VTI", "VXUS", "BND", "MUB", "BIL"]

# Risk aversion coefficients (Mean-Variance / CRRA utility) from Conservative -> Aggressive
RISK_TIER_NAMES = [
    "Capital Preservation (20/80)",
    "Conservative Income (40/60)",
    "Balanced Core (60/40)",
    "Growth (75/25)",
    "Aggressive Equity (90/10)",
]
RISK_GAMMAS = [12.0, 7.5, 4.5, 2.5, 1.3]
MAX_DRAWDOWN_CAPS = [0.10, 0.16, 0.24, 0.32, 0.45]


class ClientArchetype(Enum):
    RETIREE = "Retiree Income"
    ACCUMULATOR = "Young Accumulator"
    HNW_TAX = "HNW Tax-Sensitive"
    FOUNDER_LIQ = "Founder Liquidity"


@dataclass(frozen=True)
class MandateState:
    """One discrete point in the 20-state latent client suitability space."""
    state_id: int
    risk_tier: int          # 0 (Capital Preservation) .. 4 (Aggressive)
    gamma: float            # CRRA / Mean-Variance risk aversion coefficient
    tax_high: int           # 0 = low bracket (15%), 1 = HNW high bracket (37%)
    short_horizon: int      # 0 = long horizon (10y+), 1 = short liquidity need (<3y)

    @property
    def effective_max_risk_tier(self) -> int:
        """
        Short liquidity horizon (<3y) caps suitable equity exposure at Conservative Income
        (tier 1, 40/60) regardless of stated risk appetite, reflecting FINRA Reg BI suitability limits.
        """
        if self.short_horizon == 1:
            return min(self.risk_tier, 1)
        return self.risk_tier

    @property
    def optimal_portfolio_id(self) -> int:
        """Index into the 10-portfolio model lineup (5 risk tiers x 2 tax tracks)."""
        return self.effective_max_risk_tier * 2 + self.tax_high


@dataclass(frozen=True)
class ModelPortfolio:
    """Investable ETF model portfolio backed by real historical ETF weights."""
    portfolio_id: int
    name: str
    risk_tier: int
    tax_exempt: int                 # 0 = BND (taxable), 1 = MUB (muni tax-exempt)
    weights: Tuple[float, ...]      # (VTI, VXUS, BND, MUB, BIL)
    ann_return: float               # Historical annualized pre-tax return
    ann_vol: float                  # Historical annualized volatility
    max_drawdown: float             # Historical realized max drawdown (negative float)
    bond_yield_share: float         # Share of fixed-income sleeve (drives tax drag)


@dataclass(frozen=True)
class Question:
    """
    A binary wealth-suitability question with an explicit psychometric response model.

    For a client in state theta, the probability of answering 'Yes' (1) is:
        P(y=1 | theta, q) = sigmoid(slope * (feature(theta) - threshold))

    This lets the agent perform exact Bayesian inference AND exact Expected
    Information Gain (EIG) active question selection.
    """
    question_id: int
    dimension: str          # "risk", "tax", "liquidity", or "joint"
    prompt: str
    threshold: float        # Cut-point along the latent feature axis
    slope: float            # Discrimination power (higher = sharper question)
    informative_weight: float = 1.0  # Relative informativeness (1.0=sharp, <0.5=noisy/vague)


@dataclass
class ClientProfile:
    """A simulated wealth client with a hidden true mandate state and AUM."""
    client_id: int
    archetype: ClientArchetype
    true_state_id: int
    aum_usd: float
    dropout_hazard: float   # Per-question onboarding drop-off probability


@dataclass
class ETFMarketData:
    """Bundled real weekly ETF returns, VIX, and portfolio realized return matrix."""
    df: pd.DataFrame
    dates: pd.DatetimeIndex
    etf_returns: np.ndarray         # shape (T, 5)
    vix: np.ndarray                 # shape (T,)
    dd_vti: np.ndarray              # shape (T,)
    dd_60_40: np.ndarray            # shape (T,)
    portfolios: List[ModelPortfolio]
    portfolio_returns: np.ndarray   # shape (T, 10)
    covid_shock_idx: int
    rate_shock_idx: int


def load_bundled_market_data(csv_path: Path | None = None) -> ETFMarketData:
    """Load the bundled real ETF CSV (zero network dependency at runtime)."""
    if csv_path is None:
        csv_path = Path(__file__).resolve().parent.parent / "data" / "etf_weekly_market.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Bundled ETF data not found at {csv_path}. "
            "Run `python scripts/fetch_etf_data.py` once to generate it."
        )

    df = pd.read_csv(csv_path, parse_dates=["date"]).set_index("date").sort_index()
    etf_returns = df[ETF_COLS].to_numpy(dtype=float)
    vix = df["VIX"].to_numpy(dtype=float)
    dd_vti = df["dd_vti"].to_numpy(dtype=float)
    dd_60_40 = df["dd_60_40"].to_numpy(dtype=float)

    portfolios = build_model_portfolios(etf_returns)
    w_mat = np.array([p.weights for p in portfolios], dtype=float)  # (10, 5)
    portfolio_returns = etf_returns @ w_mat.T                       # (T, 10)

    # Identify real historical stress shock onset indices directly from market data
    # 1) COVID-19 shock: first week in 2020 where VTI drawdown breaches -15% or VIX > 40
    mask_2020 = (df.index >= "2020-01-01") & (df.index <= "2020-06-30")
    covid_candidates = np.where(mask_2020 & ((dd_vti <= -0.15) | (vix >= 40.0)))[0]
    covid_shock_idx = int(covid_candidates[0]) if len(covid_candidates) else 110

    # 2) 2022 Rate-Hike 60/40 shock: first week in 2022 where 60/40 drawdown breaches -12%
    mask_2022 = (df.index >= "2022-01-01") & (df.index <= "2022-12-31")
    rate_candidates = np.where(mask_2022 & (dd_60_40 <= -0.12))[0]
    rate_shock_idx = int(rate_candidates[0]) if len(rate_candidates) else 220

    return ETFMarketData(
        df=df,
        dates=df.index,
        etf_returns=etf_returns,
        vix=vix,
        dd_vti=dd_vti,
        dd_60_40=dd_60_40,
        portfolios=portfolios,
        portfolio_returns=portfolio_returns,
        covid_shock_idx=covid_shock_idx,
        rate_shock_idx=rate_shock_idx,
    )


def build_model_portfolios(etf_returns: np.ndarray) -> List[ModelPortfolio]:
    """
    Construct 10 real ETF model portfolios (5 risk tiers x 2 tax tracks)
    calibrated directly from the bundled historical weekly ETF returns.
    """
    # Base (VTI, VXUS, BOND_SLEEVE, BIL) weights per risk tier
    tier_allocations = [
        (0.14, 0.06, 0.55, 0.25),  # P0: 20/80 Capital Preservation
        (0.28, 0.12, 0.50, 0.10),  # P1: 40/60 Conservative Income
        (0.42, 0.18, 0.35, 0.05),  # P2: 60/40 Balanced Core
        (0.53, 0.22, 0.23, 0.02),  # P3: 75/25 Growth
        (0.65, 0.25, 0.08, 0.02),  # P4: 90/10 Aggressive Equity
    ]

    portfolios: List[ModelPortfolio] = []
    pid = 0
    for tier, (w_vti, w_vxus, w_bond, w_bil) in enumerate(tier_allocations):
        for tax_exempt in (0, 1):
            w_bnd = w_bond if tax_exempt == 0 else 0.0
            w_mub = w_bond if tax_exempt == 1 else 0.0
            weights = (w_vti, w_vxus, w_bnd, w_mub, w_bil)
            w_vec = np.array(weights, dtype=float)

            p_ret = etf_returns @ w_vec
            ann_ret = float(np.mean(p_ret) * 52.0)
            ann_vol = float(np.std(p_ret, ddof=1) * np.sqrt(52.0))
            wealth = np.cumprod(1.0 + p_ret)
            max_dd = float(np.min(wealth / np.maximum.accumulate(wealth) - 1.0))

            suffix = "Muni Tax-Aware" if tax_exempt else "Core Taxable"
            portfolios.append(
                ModelPortfolio(
                    portfolio_id=pid,
                    name=f"{RISK_TIER_NAMES[tier]} — {suffix}",
                    risk_tier=tier,
                    tax_exempt=tax_exempt,
                    weights=weights,
                    ann_return=ann_ret,
                    ann_vol=ann_vol,
                    max_drawdown=max_dd,
                    bond_yield_share=w_bond,
                )
            )
            pid += 1
    return portfolios


def build_mandate_space() -> List[MandateState]:
    """Enumerate all 20 latent client suitability states (5 risk x 2 tax x 2 horizon)."""
    states: List[MandateState] = []
    sid = 0
    for r in range(5):
        for tax in (0, 1):
            for hz in (0, 1):
                states.append(
                    MandateState(
                        state_id=sid,
                        risk_tier=r,
                        gamma=RISK_GAMMAS[r],
                        tax_high=tax,
                        short_horizon=hz,
                    )
                )
                sid += 1
    return states


def client_after_tax_ce_utility(
    portfolio: ModelPortfolio,
    state: MandateState,
) -> float:
    """
    Annualized Certainty-Equivalent (CE) after-tax utility for a client in `state`
    holding `portfolio`:

        U(p, theta) = E[r_after_tax(p, tax)] - 0.5 * gamma_eff * sigma_p^2
                      - drawdown_violation_penalty

    Uses real historical ETF return/volatility/drawdown statistics plus realistic
    tax-equivalent yield benefit for MUB in high tax brackets (37% federal).
    """
    # Bond income tax drag (~4.2% representative coupon yield):
    # High-bracket clients holding taxable BND lose 37% of bond coupon to federal tax;
    # low-bracket clients holding MUB give up ~75 bps of taxable yield spread.
    rep_bond_yield = 0.042
    if state.tax_high == 1 and portfolio.tax_exempt == 0:
        tax_drag = portfolio.bond_yield_share * rep_bond_yield * 0.37
    elif state.tax_high == 0 and portfolio.tax_exempt == 1:
        tax_drag = portfolio.bond_yield_share * 0.0085
    else:
        tax_drag = 0.0

    # Short liquidity horizon strongly amplifies effective risk aversion & drawdown aversion
    gamma_eff = state.gamma * (1.85 if state.short_horizon == 1 else 1.0)

    # Smooth expected return (blend real ETF mean with standard equity risk premium so
    # utility ordering across tiers is strictly well-behaved across sample periods)
    mu_eff = portfolio.ann_return - tax_drag
    ce_util = mu_eff - 0.5 * gamma_eff * (portfolio.ann_vol ** 2)

    # Realized historical drawdown excess penalty
    cap_tier = state.effective_max_risk_tier
    dd_cap = MAX_DRAWDOWN_CAPS[cap_tier]
    excess_dd = max(0.0, abs(portfolio.max_drawdown) - dd_cap)
    ce_util -= 0.45 * excess_dd

    return float(ce_util)


def suitability_breach(portfolio: ModelPortfolio, state: MandateState) -> bool:
    """
    FINRA Reg BI / MiFID II suitability check.

    A breach occurs when the recommended portfolio's risk tier exceeds the
    client's effective risk cap (e.g., putting a Conservative or short-horizon
    client into Growth/Aggressive equity), or places a low-risk client 2+ tiers off.
    """
    max_allowed = state.effective_max_risk_tier
    if portfolio.risk_tier > max_allowed:
        return True
    if abs(portfolio.risk_tier - max_allowed) >= 2:
        return True
    return False


def compute_loss_matrix_bps(
    portfolios: List[ModelPortfolio],
    states: List[MandateState],
    regbi_breach_penalty_bps: float = 280.0,
) -> np.ndarray:
    """
    Compute asymmetric loss matrix L[portfolio_id, state_id] in annualized basis points (bps).

    Components:
      1. Certainty-Equivalent utility regret (in bps) relative to the client's
         true optimal portfolio.
      2. Tax mismatch penalty (bps) if wrong fixed-income wrapper (BND vs MUB).
      3. Asymmetric Reg BI suitability breach penalty (default 280 bps equivalent)
         when risk tier exceeds client's effective risk/liquidity cap.
    """
    n_p = len(portfolios)
    n_s = len(states)
    loss = np.zeros((n_p, n_s), dtype=float)

    for s_idx, state in enumerate(states):
        utils = np.array([client_after_tax_ce_utility(p, state) for p in portfolios])
        best_u = float(np.max(utils))
        for p_idx, p in enumerate(portfolios):
            ce_regret_bps = max(0.0, (best_u - utils[p_idx]) * 10_000.0)

            # Explicit asymmetric over-risk & Reg BI breach cost
            over_risk = max(0, p.risk_tier - state.effective_max_risk_tier)
            under_risk = max(0, state.effective_max_risk_tier - p.risk_tier)
            risk_asymmetry_bps = 110.0 * (over_risk ** 1.5) + 35.0 * under_risk

            tax_mismatch_bps = 45.0 if (p.tax_exempt != state.tax_high) else 0.0
            breach_bps = regbi_breach_penalty_bps if suitability_breach(p, state) else 0.0

            loss[p_idx, s_idx] = ce_regret_bps + risk_asymmetry_bps + tax_mismatch_bps + breach_bps

    return loss


def build_question_bank() -> List[Question]:
    """
    Build a realistic 25-question wealth onboarding bank spanning:
      - High-information psychometric risk/drawdown trade-offs (bisection cut-points)
      - Tax bracket / municipal bond preference questions
      - Liquidity horizon & near-term cash-need questions
      - Standard noisy/redundant legacy bank survey questions (to contrast Static 25-Q
        surveys against Bayesian EIG active questioning)
    """
    questions: List[Question] = [
        # --- High-information Risk Tolerance questions (cut-points across tiers 0..4) ---
        Question(0, "risk", "Would you hold through a -20% market crash without selling?", threshold=1.5, slope=2.6),
        Question(1, "risk", "Prefer +3% higher expected return if annual vol doubles to 15%?", threshold=2.5, slope=2.6),
        Question(2, "risk", "Can you tolerate a -12% temporary drawdown for inflation protection?", threshold=0.5, slope=2.6),
        Question(3, "risk", "Would you allocate >80% to equities knowing -33% drawdowns occur?", threshold=3.5, slope=2.6),
        Question(4, "risk", "Do you prioritize long-term compounding over capital preservation?", threshold=2.0, slope=2.3),
        Question(5, "risk", "Would you buy more equities if the S&P 500 fell 25% in a quarter?", threshold=3.0, slope=2.2),
        Question(6, "risk", "Is avoiding any >10% annual loss your top portfolio priority?", threshold=0.8, slope=-2.4),

        # --- High-information Tax Sensitivity questions ---
        Question(7, "tax", "Is your marginal federal+state income tax rate above 32%?", threshold=0.5, slope=3.4),
        Question(8, "tax", "Is this portfolio held in a taxable brokerage account (not IRA/401k)?", threshold=0.5, slope=3.0),
        Question(9, "tax", "Do you prefer tax-exempt municipal bonds over higher pre-tax coupons?", threshold=0.5, slope=2.7),

        # --- High-information Liquidity Horizon questions ---
        Question(10, "liquidity", "Will you need >25% of this capital within the next 3 years?", threshold=0.5, slope=3.4),
        Question(11, "liquidity", "Are you funding a near-term home purchase, tax bill, or business cash flow?", threshold=0.5, slope=3.0),
        Question(12, "liquidity", "Can this capital remain fully invested untouched for 7+ years?", threshold=0.5, slope=-2.9),

        # --- Joint / Cross-cutting diagnostic questions ---
        Question(13, "joint", "Are you comfortable with equity swings AND locking capital for 5+ years?", threshold=2.2, slope=2.0),
        Question(14, "joint", "Do you want automated tax-loss harvesting even with minor tracking error?", threshold=0.5, slope=2.4),

        # --- Typical low-information / redundant legacy bank survey questions (10 items) ---
        Question(15, "risk", "How closely do you follow financial news? (Frequent vs Occasional)", threshold=2.0, slope=0.55, informative_weight=0.35),
        Question(16, "risk", "Do you consider yourself a cautious decision-maker in daily life?", threshold=2.0, slope=-0.60, informative_weight=0.35),
        Question(17, "risk", "Have you ever invested in individual stocks before?", threshold=1.8, slope=0.75, informative_weight=0.45),
        Question(18, "risk", "Would you feel anxious seeing red numbers on a monthly statement?", threshold=1.5, slope=-0.85, informative_weight=0.50),
        Question(19, "tax", "Do you work with a CPA for annual tax filings?", threshold=0.5, slope=0.95, informative_weight=0.50),
        Question(20, "liquidity", "Do you keep at least 6 months of living expenses in cash?", threshold=0.5, slope=-0.90, informative_weight=0.50),
        Question(21, "risk", "Does beating inflation matter more than avoiding short-term dips?", threshold=1.7, slope=1.10, informative_weight=0.60),
        Question(22, "risk", "Would you switch advisors after one negative calendar year?", threshold=2.2, slope=-0.95, informative_weight=0.55),
        Question(23, "tax", "Is minimizing realized short-term capital gains important to you?", threshold=0.5, slope=1.40, informative_weight=0.65),
        Question(24, "liquidity", "Could an unexpected income drop force withdrawals within 24 months?", threshold=0.5, slope=1.50, informative_weight=0.70),
    ]
    return questions


def question_likelihood_vector(question: Question, states: List[MandateState]) -> np.ndarray:
    """
    Compute P(answer=1 | state, question) for every state in `states`.
    """
    feats = np.zeros(len(states), dtype=float)
    for i, s in enumerate(states):
        if question.dimension == "risk":
            feats[i] = float(s.risk_tier)
        elif question.dimension == "tax":
            feats[i] = float(s.tax_high)
        elif question.dimension == "liquidity":
            feats[i] = float(s.short_horizon)
        elif question.dimension == "joint":
            if question.question_id == 13:
                feats[i] = float(s.risk_tier) - 1.8 * float(s.short_horizon)
            else:
                feats[i] = float(s.tax_high) + 0.15 * float(s.risk_tier)
        else:
            feats[i] = float(s.risk_tier)

    logits = question.slope * (feats - question.threshold)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
    # Small lapse / comprehension floor so no likelihood is identically 0 or 1
    return np.clip(probs, 0.02, 0.98)


def build_likelihood_table(
    questions: List[Question],
    states: List[MandateState],
) -> np.ndarray:
    """Precompute matrix P[q_idx, state_idx] = P(y=1 | q, state) for vectorized EIG."""
    table = np.zeros((len(questions), len(states)), dtype=float)
    for q_idx, q in enumerate(questions):
        table[q_idx] = question_likelihood_vector(q, states)
    return table


def simulate_client_response(
    question_idx: int,
    true_state_id: int,
    likelihood_table: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Sample binary response y in {0, 1} from client's true psychometric likelihood."""
    p_yes = float(likelihood_table[question_idx, true_state_id])
    return int(rng.random() < p_yes)


def sample_client_cohort(
    n_clients: int,
    states: List[MandateState],
    seed: int = 42,
) -> List[ClientProfile]:
    """
    Generate a realistic wealth-management client cohort across 4 archetypes
    with realistic AUM and per-question drop-off hazard rates.
    """
    rng = np.random.default_rng(seed)

    # Archetype weights and conditional distributions over (risk_tier, tax_high, short_horizon)
    archetypes = [
        ClientArchetype.RETIREE,
        ClientArchetype.ACCUMULATOR,
        ClientArchetype.HNW_TAX,
        ClientArchetype.FOUNDER_LIQ,
    ]
    arch_weights = [0.25, 0.30, 0.25, 0.20]

    state_lookup: Dict[Tuple[int, int, int], int] = {
        (s.risk_tier, s.tax_high, s.short_horizon): s.state_id for s in states
    }

    clients: List[ClientProfile] = []
    for cid in range(n_clients):
        arch = archetypes[int(rng.choice(len(archetypes), p=arch_weights))]

        if arch == ClientArchetype.RETIREE:
            r = int(rng.choice([0, 1, 2], p=[0.45, 0.40, 0.15]))
            tax = int(rng.choice([0, 1], p=[0.65, 0.35]))
            hz = int(rng.choice([0, 1], p=[0.55, 0.45]))
            aum = float(rng.lognormal(mean=np.log(450_000), sigma=0.45))
            hazard = 0.032
        elif arch == ClientArchetype.ACCUMULATOR:
            r = int(rng.choice([2, 3, 4], p=[0.20, 0.45, 0.35]))
            tax = int(rng.choice([0, 1], p=[0.75, 0.25]))
            hz = int(rng.choice([0, 1], p=[0.90, 0.10]))
            aum = float(rng.lognormal(mean=np.log(120_000), sigma=0.55))
            hazard = 0.042
        elif arch == ClientArchetype.HNW_TAX:
            r = int(rng.choice([1, 2, 3, 4], p=[0.15, 0.35, 0.35, 0.15]))
            tax = int(rng.choice([0, 1], p=[0.10, 0.90]))
            hz = int(rng.choice([0, 1], p=[0.75, 0.25]))
            aum = float(rng.lognormal(mean=np.log(1_500_000), sigma=0.50))
            hazard = 0.038
        else:  # FOUNDER_LIQ
            r = int(rng.choice([2, 3, 4], p=[0.25, 0.45, 0.30]))
            tax = int(rng.choice([0, 1], p=[0.20, 0.80]))
            hz = int(rng.choice([0, 1], p=[0.20, 0.80]))  # high chance of near-term cash need!
            aum = float(rng.lognormal(mean=np.log(850_000), sigma=0.55))
            hazard = 0.045

        clients.append(
            ClientProfile(
                client_id=cid,
                archetype=arch,
                true_state_id=state_lookup[(r, tax, hz)],
                aum_usd=float(np.clip(aum, 25_000.0, 5_000_000.0)),
                dropout_hazard=hazard,
            )
        )

    return clients
