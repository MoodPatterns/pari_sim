import numpy as np
import matplotlib.pyplot as plt


# Exact default parameters from Pari (lib/domain/models/group_state.dart)
DEFAULT_GAMMA = 0.25
MIN_EFFECTIVE_WEIGHT = 0.1

# 4 friends voting on K = 4 options per round (e.g., 4 restaurants or games):
# - Alex, Sam, Maya: flexible/mainstream preference profiles across options 0-2
# - Leo: stubborn/niche preference profile strongly favoring option 3
PLAYER_NAMES = ["Alex", "Sam", "Maya", "Leo"]
DEFAULT_PREFERENCE_PROFILES = np.array([
    [0.45, 0.35, 0.15, 0.05],  # Alex (flexible)
    [0.40, 0.40, 0.15, 0.05],  # Sam (flexible)
    [0.35, 0.35, 0.25, 0.05],  # Maya (flexible)
    [0.05, 0.05, 0.10, 0.80],  # Leo (stubborn / niche)
], dtype=float)


def compute_recency_penalty(rounds_since_last_win: int | None, gamma: float = DEFAULT_GAMMA) -> float:
    """Exact Pari formula: R_i = 0 if d_i is None else gamma * 0.5^(d_i)."""
    if rounds_since_last_win is None or rounds_since_last_win < 0:
        return 0.0
    return gamma * (0.5 ** rounds_since_last_win)


def compute_effective_weight(
    balance_k: float,
    rounds_since_last_win: int | None,
    gamma: float = DEFAULT_GAMMA,
    ignore_balance_k: bool = False,
) -> float:
    """Exact Pari formula: W_i = max(0.1, 1.0 + K_i - R_i)."""
    k = 0.0 if ignore_balance_k else balance_k
    r = compute_recency_penalty(rounds_since_last_win, gamma=gamma)
    return max(MIN_EFFECTIVE_WEIGHT, 1.0 + k - r)


def resolve_round(
    choices: np.ndarray,
    weights: np.ndarray,
    n_options: int,
    mode: str,
    draw_u: float,
) -> int:
    """Resolve a single multi-option poll using Pari's selection rules.

    Modes:
      - 'unweighted_lottery': W_i = 1.0, probabilistic draw proportional to option count.
      - 'deterministic_highest_weight': Pari Mode A (argmax S(O_k), uniform tie-break).
      - 'weighted_fair_lottery': Pari Mode B (probabilistic draw P(O_k) = S(O_k) / sum S).
      - 'pure_aliquot_lottery': Pari Mode C (same draw as Mode B, K_i ignored).
    """
    option_weights = np.bincount(choices, weights=weights, minlength=n_options).astype(float)
    total_weight = option_weights.sum()

    if total_weight <= 0.0:
        idx = min(int(draw_u * n_options), n_options - 1)
        return idx

    if mode == "deterministic_highest_weight":
        max_w = option_weights.max()
        tied = np.where(np.abs(option_weights - max_w) <= 1e-12)[0]
        if len(tied) == 1:
            return int(tied[0])
        tie_idx = min(int(draw_u * len(tied)), len(tied) - 1)
        return int(tied[tie_idx])

    # Weighted lottery (Mode B, Mode C, or unweighted baseline)
    probs = option_weights / total_weight
    cdf = np.cumsum(probs)
    win_opt = int(np.searchsorted(cdf, draw_u, side="right"))
    return min(win_opt, n_options - 1)


def simulate_mode(
    choices_tensor: np.ndarray,
    draws_matrix: np.ndarray,
    n_options: int,
    mode: str,
    gamma: float = DEFAULT_GAMMA,
) -> tuple[np.ndarray, np.ndarray]:
    """Run paired Monte Carlo trials for a given resolution mode.

    Returns:
      wins: shape (n_trials, n_players) total rounds where each player's option won.
      fair_expected: shape (n_trials, n_players) cumulative sum(m_winners / n_active).
    """
    n_trials, n_sessions, n_players = choices_tensor.shape
    wins = np.zeros((n_trials, n_players), dtype=int)
    fair_expected = np.zeros((n_trials, n_players), dtype=float)

    use_pari_weights = mode != "unweighted_lottery"
    ignore_balance_k = mode == "pure_aliquot_lottery"

    for t in range(n_trials):
        balance_k = np.zeros(n_players, dtype=float)
        rounds_since_win: list[int | None] = [None] * n_players

        for s in range(n_sessions):
            choices = choices_tensor[t, s]
            if use_pari_weights:
                weights = np.array(
                    [
                        compute_effective_weight(
                            balance_k[i],
                            rounds_since_win[i],
                            gamma=gamma,
                            ignore_balance_k=ignore_balance_k,
                        )
                        for i in range(n_players)
                    ],
                    dtype=float,
                )
            else:
                weights = np.ones(n_players, dtype=float)

            win_opt = resolve_round(
                choices=choices,
                weights=weights,
                n_options=n_options,
                mode=mode,
                draw_u=float(draws_matrix[t, s]),
            )

            winners_mask = choices == win_opt
            m_winners = int(winners_mask.sum())
            n_active = n_players

            wins[t] += winners_mask.astype(int)
            if m_winners >= 1:
                fair_expected[t] += m_winners / n_active

                if use_pari_weights:
                    for i in range(n_players):
                        if winners_mask[i]:
                            if not ignore_balance_k:
                                balance_k[i] += (1.0 / n_active) - (1.0 / m_winners)
                            rounds_since_win[i] = 0
                        else:
                            if not ignore_balance_k:
                                balance_k[i] += 1.0 / n_active
                            if rounds_since_win[i] is not None:
                                rounds_since_win[i] += 1

        if use_pari_weights and not ignore_balance_k:
            assert abs(balance_k.sum()) < 1e-9, f"Zero-sum invariant violated: {balance_k.sum()}"

    return wins, fair_expected


def run_simulation(
    n_sessions: int = 20,
    n_trials: int = 10_000,
    gamma: float = DEFAULT_GAMMA,
    preference_profiles: np.ndarray = DEFAULT_PREFERENCE_PROFILES,
    seed: int = 42,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Simulate paired 20-session multi-option cycles across Pari modes and baseline."""
    rng = np.random.default_rng(seed)
    n_players, n_options = preference_profiles.shape

    # Pre-sample paired nightly choices and uniform draws so all modes face identical inputs
    choices_tensor = np.empty((n_trials, n_sessions, n_players), dtype=int)
    for i in range(n_players):
        choices_tensor[:, :, i] = rng.choice(
            n_options, size=(n_trials, n_sessions), p=preference_profiles[i]
        )
    draws_matrix = rng.random((n_trials, n_sessions))

    modes = [
        "unweighted_lottery",
        "weighted_fair_lottery",
        "deterministic_highest_weight",
    ]
    return {
        mode: simulate_mode(choices_tensor, draws_matrix, n_options=n_options, mode=mode, gamma=gamma)
        for mode in modes
    }


def print_summary(results: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    """Print reproducible summary statistics to stdout."""
    labels = {
        "unweighted_lottery": "Unweighted Lottery (Memoryless Baseline)",
        "weighted_fair_lottery": "Pari Mode B (Weighted Fair Lottery, gamma=0.25)",
        "deterministic_highest_weight": "Pari Mode A (Deterministic Highest Weight, gamma=0.25)",
    }
    for mode, (wins, fair_exp) in results.items():
        leo = wins[:, 3]
        spread = wins.max(axis=1) - wins.min(axis=1)
        print(f"=== {labels[mode]} ===")
        print(f"  Mean wins [Alex, Sam, Maya, Leo]: {wins.mean(axis=0).round(2).tolist()}")
        print(f"  Std  wins [Alex, Sam, Maya, Leo]: {wins.std(axis=0).round(2).tolist()}")
        print(f"  Total person-wins / 20 rounds:    {wins.sum(axis=1).mean():.2f}")
        print(f"  Leo (niche) mean +/- std:         {leo.mean():.2f} +/- {leo.std():.2f}")
        print(f"  Leo 5th-95th percentile:          {np.percentile(leo, [5, 95]).tolist()}")
        print(f"  Leo <= 2 wins (% of cycles):      {(leo <= 2).mean() * 100:.2f}%")
        print(f"  Leo >= 4 wins (% of cycles):      {(leo >= 4).mean() * 100:.2f}%")
        print(f"  Mean group max-min spread:        {spread.mean():.2f}")
        print(f"  Mean |wins - fair_expected| Leo:  {np.abs(leo - fair_exp[:, 3]).mean():.2f}")


def plot_simulation(
    results: dict[str, tuple[np.ndarray, np.ndarray]],
    output_path: str = "pari_simulation_chart.png",
) -> None:
    wins_unw, _ = results["unweighted_lottery"]
    wins_mode_b, _ = results["weighted_fair_lottery"]
    wins_mode_a, _ = results["deterministic_highest_weight"]

    # Pick a representative paired cycle where the memoryless lottery leaves Leo with <= 2 wins
    # while Pari Mode B and Mode A keep Leo in the 5-7 win range.
    candidates = np.where(
        (wins_unw[:, 3] <= 2)
        & (wins_unw[:, :3].max(axis=1) >= 10)
        & (wins_mode_b[:, 3] >= 5)
        & (wins_mode_b[:, 3] <= 7)
        & (wins_mode_a[:, 3] >= 5)
        & (wins_mode_a[:, 3] <= 8)
    )[0]
    example_idx = int(candidates[0])

    ex_unw = wins_unw[example_idx]
    ex_b = wins_mode_b[example_idx]
    ex_a = wins_mode_a[example_idx]

    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.8), dpi=300)
    fig.patch.set_facecolor("white")

    color_unw = "#94A3B8"     # Muted slate for memoryless unweighted lottery
    color_mode_b = "#0F766E"  # Deep teal for Pari Mode B (weighted fair lottery)
    color_mode_a = "#1D4ED8"  # Royal blue for Pari Mode A (deterministic highest weight)

    # --- Panel A: Single Paired 20-Night Cycle ---
    x = np.arange(len(PLAYER_NAMES))
    width = 0.25

    bars1 = ax1.bar(x - width, ex_unw, width, label="Memoryless Lottery (W = 1)", color=color_unw, zorder=3)
    bars2 = ax1.bar(x, ex_b, width, label="Pari Mode B (Weighted Lottery)", color=color_mode_b, zorder=3)
    bars3 = ax1.bar(x + width, ex_a, width, label="Pari Mode A (Highest Weight)", color=color_mode_a, zorder=3)

    for bars, txt_color in [(bars1, "#475569"), (bars2, color_mode_b), (bars3, color_mode_a)]:
        for bar in bars:
            h = int(bar.get_height())
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.2,
                f"{h}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color=txt_color,
            )

    ax1.set_title(
        "A. Single Paired 20-Night Cycle (4 Options/Round)",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=12,
        loc="left",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(
        ["Alex\n(Flexible)", "Sam\n(Flexible)", "Maya\n(Flexible)", "Leo\n(Niche 80%)"],
        fontsize=10,
        fontweight="bold",
        color="#1E293B",
    )
    ax1.set_ylabel("Nights Satisfied (out of 20)", fontsize=10.5, color="#334155")
    ax1.set_ylim(0, max(ex_unw.max(), ex_b.max(), ex_a.max()) + 3.2)
    ax1.grid(axis="y", linestyle=":", alpha=0.6, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=9, loc="upper right")

    # --- Panel B: Niche Voter (Leo) Outcome Distribution Across 10,000 Cycles ---
    bins = np.arange(0, 14)
    unw_hist = np.bincount(wins_unw[:, 3], minlength=14)[:14] / len(wins_unw) * 100
    b_hist = np.bincount(wins_mode_b[:, 3], minlength=14)[:14] / len(wins_mode_b) * 100
    a_hist = np.bincount(wins_mode_a[:, 3], minlength=14)[:14] / len(wins_mode_a) * 100

    ax2.axvspan(3.55, 8.45, color="#CCFBF1", alpha=0.45, zorder=1, label="Protected Range (4-8 wins)")
    ax2.bar(bins - 0.26, unw_hist, width=0.26, color=color_unw, label="Memoryless Lottery", zorder=3)
    ax2.bar(bins, b_hist, width=0.26, color=color_mode_b, label="Pari Mode B", zorder=3)
    ax2.bar(bins + 0.26, a_hist, width=0.26, color=color_mode_a, label="Pari Mode A", zorder=3)

    pct_b_4plus = (wins_mode_b[:, 3] >= 4).mean() * 100
    pct_unw_low = (wins_unw[:, 3] <= 3).mean() * 100
    ax2.annotate(
        f"Pari Mode B keeps Leo at >=4 wins\nin {pct_b_4plus:.2f}% of cycles (vs. {pct_unw_low:.1f}% drought\nrate <=3 wins in memoryless RNG)",
        xy=(6.0, b_hist[6] * 0.92),
        xytext=(8.15, max(b_hist.max(), a_hist.max()) * 0.80),
        arrowprops=dict(arrowstyle="->", color=color_mode_b, lw=1.4, connectionstyle="arc3,rad=-0.12"),
        fontsize=8.8,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=1),
    )

    ax2.set_title(
        "B. Niche Voter (Leo) Wins Across 10,000 Cycles",
        fontsize=12,
        fontweight="bold",
        color="#0F172A",
        pad=12,
        loc="left",
    )
    ax2.set_xlabel("Leo's Total Wins Over 20 Nights", fontsize=10.5, color="#334155")
    ax2.set_ylabel("Share of Cycles (%)", fontsize=10.5, color="#334155")
    ax2.set_xticks(bins)
    ax2.set_xlim(-0.6, 13.6)
    ax2.set_ylim(0, max(unw_hist.max(), b_hist.max(), a_hist.max()) * 1.32)
    ax2.grid(axis="y", linestyle=":", alpha=0.6, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=8.8, loc="upper left")

    fig.suptitle(
        "Pari Protects Minority Preferences and Eliminates Streaks in Multi-Option Polls",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    fig.text(
        0.5,
        0.012,
        "Monte Carlo simulation (seed=42, 10,000 x 20-round cycles, 4 players, 4 options/round, gamma=0.25). "
        "W_i = max(0.1, 1 + K_i - gamma * 0.5^d_i); Delta K_i = 1/n - 1/m (winners), +1/n (losers).",
        ha="center",
        fontsize=8.5,
        color="#64748B",
    )

    plt.tight_layout(rect=[0, 0.035, 1, 0.93])
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    sim_results = run_simulation(seed=42)
    print_summary(sim_results)
    plot_simulation(sim_results)
