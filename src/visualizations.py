"""
visualizations.py

Six publication-quality dark-theme figures for the Adaptive Client Risk Profiling
& Behavioral Drift Engine:

  Fig 1: Onboarding Funnel Showdown (Accuracy/Conversion & CFO Net Value)
  Fig 2: Suitability Resolution Rate (SRR) & 3D Uncertainty Collapse by Archetype
  Fig 3: Paired Memory Architecture Showdown on Real 2018-2025 ETF Regimes
  Fig 4: POMDP Onboarding Action Evolution (Ask vs Recommend vs Escalate vs Drop-Off)
  Fig 5: Real 2020/2022 Market Drawdowns + Online CUSUM Behavioral Drift Detection
  Fig 6: Posterior Mandate Belief Convergence (Uniform Prior -> True ETF Risk Tier)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.style.use("dark_background")

BG_COLOR = "#0D1117"
PANEL_BG = "#121821"
GRID_COLOR = "#243040"

ARCHETYPE_COLORS = {
    "Retiree Income": "#4FC3F7",
    "Young Accumulator": "#81C784",
    "HNW Tax-Sensitive": "#FFB74D",
    "Founder Liquidity": "#CE93D8",
}

MEMORY_COLORS = {
    "Static IPS (Frequency)": "#EF5350",
    "Recency (Exp Decay)": "#FFB74D",
    "Hybrid (ACT-R)": "#4FC3F7",
    "CUSUM-Gated Bayesian": "#00E676",
}

POLICY_COLORS = {
    "Static 25-Q Survey (Baseline)": "#78909C",
    "Random 8-Q Short Survey": "#EF5350",
    "Thompson Sampling POMDP": "#FFB74D",
    "Bayesian EIG + POMDP Stopping": "#00E676",
}

ACTION_COLORS = {
    "ASK": "#4FC3F7",
    "RECOMMEND": "#00E676",
    "ESCALATE": "#FFB74D",
    "DROPOFF": "#EF5350",
}

DPI = 150


def _save(fig: plt.Figure, fig_dir: Path, filename: str):
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / filename
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"  saved -> {path}")
    plt.close(fig)


def _style_axis(ax: plt.Axes):
    ax.set_facecolor(PANEL_BG)
    ax.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.tick_params(colors="#B0BEC5", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#2E3B4E")


# -----------------------------------------------------------------------
# Fig 1: Onboarding Funnel Showdown
# -----------------------------------------------------------------------
def plot_onboarding_funnel(
    cfo_df: pd.DataFrame,
    entropy_curves_by_policy: Dict[str, np.ndarray],
    fig_dir: Path,
):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), facecolor=BG_COLOR)
    _style_axis(ax1)
    _style_axis(ax2)

    # Left: Mandate Entropy Collapse vs Questions Asked
    curve_styles = {
        "static_25": ("Static 25-Q Survey", "#78909C", "--"),
        "random_8": ("Random 8-Q Survey", "#EF5350", ":"),
        "thompson_pomdp": ("Thompson Sampling POMDP", "#FFB74D", "-."),
        "pomdp_eig": ("Bayesian EIG + POMDP", "#00E676", "-"),
    }
    for key, (label, color, ls) in curve_styles.items():
        if key not in entropy_curves_by_policy:
            continue
        vals = entropy_curves_by_policy[key]
        x = np.arange(len(vals))
        ax1.plot(x, vals, color=color, linestyle=ls, linewidth=2.2, label=label)

    ax1.axvline(6.5, color="#00E676", linestyle=":", linewidth=1.1, alpha=0.8)
    ax1.text(6.8, 3.85, "POMDP Stops (~6.5 Q)\nvia EVSI vs Drop-Off Cost", color="#00E676", fontsize=8)
    ax1.set_xlim(0, 25)
    ax1.set_ylim(0.5, 4.55)
    ax1.set_xlabel("Onboarding Questions Asked", color="#CFD8DC", fontsize=9.5)
    ax1.set_ylabel("Mandate Belief Entropy (bits)", color="#CFD8DC", fontsize=9.5)
    ax1.set_title("Active Bayesian EIG Collapses Uncertainty ~3x Faster", color="white", fontsize=11, pad=10)
    ax1.legend(facecolor="#161E29", edgecolor="#2E3B4E", labelcolor="white", fontsize=8.5)

    # Right: Conversion Rate (%) vs Reg BI Breach Rate (%) + Net Value annotations
    policies = list(cfo_df.index)
    short_labels = ["Static\n25-Q", "Random\n8-Q", "Thompson\nPOMDP", "Bayesian EIG\n+ POMDP"]
    x_pos = np.arange(len(policies))
    width = 0.36

    conv = cfo_df["Conversion Rate (%)"].to_numpy()
    breach = cfo_df["Reg BI Breach Rate (%)"].to_numpy()
    net_val = cfo_df["Net Expected Value / 10k ($M)"].to_numpy()

    bars1 = ax2.bar(x_pos - width / 2, conv, width, label="Onboarding Conversion (%)", color="#4FC3F7", alpha=0.9)
    bars2 = ax2.bar(x_pos + width / 2, breach, width, label="Reg BI Suitability Breach (%)", color="#EF5350", alpha=0.9)

    for idx, (b1, b2, nv) in enumerate(zip(bars1, bars2, net_val)):
        ax2.text(b1.get_x() + b1.get_width() / 2, b1.get_height() + 1.5, f"{conv[idx]:.1f}%",
                 ha="center", va="bottom", color="#E1F5FE", fontsize=8, fontweight="bold")
        ax2.text(b2.get_x() + b2.get_width() / 2, b2.get_height() + 1.5, f"{breach[idx]:.1f}%",
                 ha="center", va="bottom", color="#FFCDD2", fontsize=8, fontweight="bold")
        ax2.text(x_pos[idx], 95.5, f"Net LTV:\n${nv:.1f}M", ha="center", va="top",
                 color="#00E676" if idx == len(policies) - 1 else "#CFD8DC",
                 fontsize=7.8, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#1A2432", edgecolor="#2E3B4E", lw=0.7))

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(short_labels, color="#CFD8DC", fontsize=8.5)
    ax2.set_ylim(0, 106)
    ax2.set_ylabel("Percentage (%)", color="#CFD8DC", fontsize=9.5)
    ax2.set_title("Conversion vs. Reg BI Compliance & Net LTV / 10k Prospects", color="white", fontsize=11, pad=10)
    ax2.legend(loc="center right", facecolor="#161E29", edgecolor="#2E3B4E", labelcolor="white", fontsize=8.5)

    fig.suptitle(
        "Adaptive Wealth Onboarding Funnel Showdown (N = 1,000 Paired Clients)",
        color="white", fontsize=13, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    _save(fig, fig_dir, "fig1_onboarding_funnel.png")


# -----------------------------------------------------------------------
# Fig 2: SRR & 3D Uncertainty Collapse by Archetype
# -----------------------------------------------------------------------
def plot_srr_by_archetype(
    archetype_entropy_traces: Dict[str, np.ndarray],
    dim_entropy_traces: Dict[str, np.ndarray],
    fig_dir: Path,
):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), facecolor=BG_COLOR)
    _style_axis(ax1)
    _style_axis(ax2)

    # Left: Per-step SRR (bits collapsed per question) by Client Archetype
    for arch, ent in archetype_entropy_traces.items():
        color = ARCHETYPE_COLORS.get(arch, "white")
        # Stepwise bits reduced = -diff(entropy)
        srr_step = -np.diff(ent)
        x = np.arange(1, len(ent))
        ax1.plot(x, srr_step, marker="o", markersize=4.5, lw=2.1, color=color, label=arch)
        ax1.fill_between(x, 0, srr_step, color=color, alpha=0.07)

    ax1.set_xlabel("Question Step", color="#CFD8DC", fontsize=9.5)
    ax1.set_ylabel("Suitability Resolution Rate (bits / question)", color="#CFD8DC", fontsize=9.5)
    ax1.set_title("Suitability Resolution Rate (SRR) by Client Archetype", color="white", fontsize=11, pad=10)
    ax1.legend(facecolor="#161E29", edgecolor="#2E3B4E", labelcolor="white", fontsize=8.5)

    # Right: 3D Marginal Entropy Collapse (Risk / Tax / Liquidity)
    dim_styles = [
        ("risk", "Risk Aversion (max 2.32 bits)", "#4FC3F7"),
        ("tax", "Tax Sensitivity (max 1.00 bit)", "#FFB74D"),
        ("liquidity", "Liquidity Horizon (max 1.00 bit)", "#CE93D8"),
    ]
    x_dim = np.arange(len(next(iter(dim_entropy_traces.values()))))
    for key, label, color in dim_styles:
        vals = dim_entropy_traces[key]
        ax2.plot(x_dim, vals, marker="s", markersize=4, lw=2.2, color=color, label=label)
        ax2.fill_between(x_dim, 0, vals, color=color, alpha=0.09)

    ax2.set_xlabel("Question Step", color="#CFD8DC", fontsize=9.5)
    ax2.set_ylabel("Remaining Marginal Entropy (bits)", color="#CFD8DC", fontsize=9.5)
    ax2.set_title("3D Mandate Ambiguity Decomposition (Risk / Tax / Liquidity)", color="white", fontsize=11, pad=10)
    ax2.legend(facecolor="#161E29", edgecolor="#2E3B4E", labelcolor="white", fontsize=8.5)

    fig.suptitle(
        "Information-Theoretic Learning Dynamics Across Wealth Client Archetypes",
        color="white", fontsize=13, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    _save(fig, fig_dir, "fig2_srr_by_archetype.png")


# -----------------------------------------------------------------------
# Fig 3: Paired Memory Architecture Showdown (2018-2025 Real ETF Regimes)
# -----------------------------------------------------------------------
def plot_memory_showdown(
    dates: pd.DatetimeIndex,
    regret_by_memory: Dict[str, np.ndarray],
    breach_by_memory: Dict[str, np.ndarray],
    covid_date: pd.Timestamp,
    rate_date: pd.Timestamp,
    fig_dir: Path,
):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), facecolor=BG_COLOR)
    _style_axis(ax1)
    _style_axis(ax2)

    for mem_name, color in MEMORY_COLORS.items():
        if mem_name not in regret_by_memory:
            continue
        lw = 2.6 if "CUSUM" in mem_name else 1.85
        zorder = 5 if "CUSUM" in mem_name else 3
        ax1.plot(dates, regret_by_memory[mem_name], color=color, lw=lw, label=mem_name, zorder=zorder)
        ax2.plot(dates, breach_by_memory[mem_name] * 100.0, color=color, lw=lw, label=mem_name, zorder=zorder)

    for ax in (ax1, ax2):
        ax.axvline(covid_date, color="#FF4081", linestyle="--", lw=1.3, alpha=0.85)
        ax.axvline(rate_date, color="#FFAB40", linestyle="--", lw=1.3, alpha=0.85)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlabel("Market Date (Real Weekly ETF History)", color="#CFD8DC", fontsize=9.5)

    y1_top = ax1.get_ylim()[1] * 1.12
    ax1.set_ylim(0, y1_top)
    ax1.text(covid_date, y1_top * 0.96, " 2020 COVID Shock", color="#FF4081", fontsize=7.8, va="top", fontweight="bold")
    ax1.text(rate_date, y1_top * 0.96, " 2022 Rate Selloff", color="#FFAB40", fontsize=7.8, va="top", fontweight="bold")

    ax1.set_ylabel("Mean Asymmetric Utility Regret (bps/yr)", color="#CFD8DC", fontsize=9.5)
    ax1.set_title("Portfolio Suitability Regret Across Market Regimes", color="white", fontsize=11, pad=10)
    ax1.legend(facecolor="#161E29", edgecolor="#2E3B4E", labelcolor="white", fontsize=8.2, loc="upper left")

    ax2.set_ylabel("Reg BI Suitability Breach Rate (%)", color="#CFD8DC", fontsize=9.5)
    ax2.set_title("Stale-Memory Reg BI Suitability Breach Rate", color="white", fontsize=11, pad=10)
    ax2.legend(facecolor="#161E29", edgecolor="#2E3B4E", labelcolor="white", fontsize=8.2, loc="upper left")

    fig.suptitle(
        "Paired Memory Architecture Showdown on Real 2018-2025 ETF Drawdowns (VTI / VXUS / BND / MUB / BIL)",
        color="white", fontsize=12.5, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    _save(fig, fig_dir, "fig3_memory_showdown.png")


# -----------------------------------------------------------------------
# Fig 4: POMDP Onboarding Action Evolution
# -----------------------------------------------------------------------
def plot_pomdp_action_evolution(
    action_shares: Dict[str, np.ndarray],
    fig_dir: Path,
):
    steps = np.arange(1, len(action_shares["ASK"]) + 1)
    fig, ax = plt.subplots(figsize=(11, 4.8), facecolor=BG_COLOR)
    _style_axis(ax)

    keys = ["ASK", "RECOMMEND", "ESCALATE", "DROPOFF"]
    labels = [
        "Active EIG Questioning (Still Profiling)",
        "Autonomous ETF Portfolio Recommended",
        "Escalated to Human Wealth Advisor (Reg BI Guard)",
        "Cumulative Funnel Drop-Off",
    ]
    colors = [ACTION_COLORS[k] for k in keys]
    data = np.array([action_shares[k] * 100.0 for k in keys])

    ax.stackplot(steps, data, labels=labels, colors=colors, alpha=0.86)
    ax.set_xlim(1, len(steps))
    ax.set_ylim(0, 100)
    ax.set_xticks(steps)
    ax.set_xlabel("Onboarding Question Step", color="#CFD8DC", fontsize=9.5)
    ax.set_ylabel("Share of Client Cohort (%)", color="#CFD8DC", fontsize=9.5)
    ax.set_title(
        "POMDP Onboarding State Evolution (EVSI Optimal Stopping + Reg BI Escalation Gate)\n"
        r"$\mathit{Most\ prospects\ resolve\ cleanly\ in\ 5\text{-}8\ questions;\ uncertain\ edge\ cases\ escalate\ safely}$",
        color="white", fontsize=11.5, pad=10
    )
    ax.legend(loc="center right", facecolor="#161E29", edgecolor="#2E3B4E", labelcolor="white", fontsize=8.5)
    plt.tight_layout()
    _save(fig, fig_dir, "fig4_pomdp_action_evolution.png")


# -----------------------------------------------------------------------
# Fig 5: Real 2020/2022 Market Drawdowns + Online CUSUM Drift Detection
# -----------------------------------------------------------------------
def plot_drift_recovery(
    dates: pd.DatetimeIndex,
    dd_vti: np.ndarray,
    dd_60_40: np.ndarray,
    cusum_trace: np.ndarray,
    cusum_threshold: float,
    alert_indices: List[int],
    static_regret: np.ndarray,
    cusum_regret: np.ndarray,
    covid_date: pd.Timestamp,
    rate_date: pd.Timestamp,
    fig_dir: Path,
):
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(12.5, 8.2), sharex=True, facecolor=BG_COLOR,
        gridspec_kw={"height_ratios": [1.0, 1.0, 1.15]}
    )
    for ax in (ax1, ax2, ax3):
        _style_axis(ax)

    # Panel 1: Real Historical Drawdowns (VTI and 60/40)
    ax1.plot(dates, dd_vti * 100.0, color="#4FC3F7", lw=1.7, label="VTI (US Equity) Drawdown")
    ax1.fill_between(dates, dd_vti * 100.0, 0, color="#4FC3F7", alpha=0.12)
    ax1.plot(dates, dd_60_40 * 100.0, color="#CE93D8", lw=1.7, label="60/40 Portfolio Drawdown")
    ax1.axvline(covid_date, color="#FF4081", linestyle="--", lw=1.2)
    ax1.axvline(rate_date, color="#FFAB40", linestyle="--", lw=1.2)
    ax1.set_ylabel("Drawdown (%)", color="#CFD8DC", fontsize=9)
    ax1.set_title("Real Market Stress Regimes Driving Behavioral Risk-Tolerance Drift (2018-2025)", color="white", fontsize=10.5)
    ax1.legend(loc="lower left", facecolor="#161E29", edgecolor="#2E3B4E", labelcolor="white", fontsize=8.2)

    # Panel 2: Online CUSUM Statistic & IPS Re-Verification Triggers
    ax2.plot(dates, cusum_trace, color="#FFE66D", lw=1.9, label="Online CUSUM Behavioral Surprise Statistic")
    ax2.axhline(cusum_threshold, color="#EF5350", linestyle=":", lw=1.4, label=f"Compliance Alert Threshold (h = {cusum_threshold:.1f})")
    for i, idx in enumerate(alert_indices):
        if 0 <= idx < len(dates):
            ax2.axvline(dates[idx], color="#00E676", linestyle="-.", lw=1.3, alpha=0.9,
                        label="IPS Drift Alert + Micro-Check-In" if i == 0 else "")
            ax2.scatter([dates[idx]], [cusum_threshold], color="#00E676", s=55, zorder=6)
    ax2.set_ylabel("CUSUM S_t", color="#CFD8DC", fontsize=9)
    ax2.set_title("Real-Time CUSUM Detection of Revealed-Preference Drift (Representative Client Trace)", color="white", fontsize=10.5)
    ax2.legend(loc="upper left", facecolor="#161E29", edgecolor="#2E3B4E", labelcolor="white", fontsize=8.2)

    # Panel 3: Suitability Regret Recovery — Static IPS vs CUSUM-Gated Bayesian
    ax3.plot(dates, static_regret, color="#EF5350", lw=1.9, label="Static IPS (Stale Pre-Crash Profile)")
    ax3.fill_between(dates, cusum_regret, static_regret,
                     where=(static_regret >= cusum_regret),
                     color="#00E676", alpha=0.14, label="Regret & Reg BI Risk Avoided")
    ax3.plot(dates, cusum_regret, color="#00E676", lw=2.3, label="CUSUM-Gated Bayesian + Micro-Check-In")
    ax3.axvline(covid_date, color="#FF4081", linestyle="--", lw=1.2)
    ax3.axvline(rate_date, color="#FFAB40", linestyle="--", lw=1.2)
    ax3.set_ylabel("Cohort Mean Regret (bps)", color="#CFD8DC", fontsize=9)
    ax3.set_xlabel("Date", color="#CFD8DC", fontsize=9.5)
    ax3.set_title("Post-Shock Suitability Recovery: Static IPS vs. CUSUM-Gated Bayesian Reset", color="white", fontsize=10.5)
    ax3.legend(loc="upper left", facecolor="#161E29", edgecolor="#2E3B4E", labelcolor="white", fontsize=8.2)

    ax3.xaxis.set_major_locator(mdates.YearLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.suptitle(
        "Behavioral Risk-Appetite Drift Detection & Compliance Recovery on Real ETF Regimes",
        color="white", fontsize=13, fontweight="bold", y=0.995
    )
    plt.tight_layout()
    _save(fig, fig_dir, "fig5_drift_recovery.png")


# -----------------------------------------------------------------------
# Fig 6: Posterior Mandate Belief Convergence
# -----------------------------------------------------------------------
def plot_belief_convergence(
    snapshots_by_archetype: Dict[str, Dict[int, np.ndarray]],
    true_tiers_by_archetype: Dict[str, int],
    snapshot_steps: Tuple[int, ...],
    fig_dir: Path,
):
    archetypes = list(snapshots_by_archetype.keys())
    n_rows = len(archetypes)
    n_cols = len(snapshot_steps)
    tier_labels = ["20/80", "40/60", "60/40", "75/25", "90/10"]

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(2.9 * n_cols, 2.35 * n_rows),
        facecolor=BG_COLOR
    )

    x = np.arange(5)
    for r, arch in enumerate(archetypes):
        color = ARCHETYPE_COLORS.get(arch, "#4FC3F7")
        true_tier = true_tiers_by_archetype[arch]
        for c, step in enumerate(snapshot_steps):
            ax = axes[r, c]
            ax.set_facecolor(PANEL_BG)
            probs = snapshots_by_archetype[arch][step]
            bar_colors = ["#00E676" if i == true_tier else color for i in range(5)]
            alphas = [0.95 if i == true_tier else 0.55 for i in range(5)]
            for i in range(5):
                ax.bar(x[i], probs[i], color=bar_colors[i], alpha=alphas[i], width=0.68)

            ax.axhline(0.20, color="white", lw=0.7, linestyle="--", alpha=0.35)
            ax.set_ylim(0, 1.05)
            ax.set_xticks(x)
            ax.set_xticklabels(tier_labels, fontsize=7, color="#B0BEC5", rotation=25)
            ax.tick_params(colors="#B0BEC5", labelsize=7)
            for spine in ax.spines.values():
                spine.set_color("#2E3B4E")

            if c == 0:
                ax.set_ylabel(arch, color=color, fontsize=8.5, fontweight="bold")
            if r == 0:
                ax.set_title(f"After Q = {step}", color="white", fontsize=9.5, fontweight="bold")

    fig.suptitle(
        "Posterior Risk-Tier Convergence Across Onboarding Questions\n"
        r"$\mathit{Green\ bar\ =\ true\ suitable\ ETF\ risk\ tier;\ uniform\ prior\ collapses\ within\ 6\text{-}8\ questions}$",
        color="white", fontsize=12.5, fontweight="bold", y=1.01
    )
    plt.tight_layout()
    _save(fig, fig_dir, "fig6_belief_convergence.png")
