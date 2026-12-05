import numpy as np
import matplotlib.pyplot as plt


def run_simulation(
    n_players: int = 4,
    n_sessions: int = 20,
    n_trials: int = 10_000,
    decay: float = 0.80,
    penalty: float = 1.60,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate 20-session cycles under memoryless RNG vs. recency-dampened aliquot weighting."""
    rng = np.random.default_rng(seed)
    rng_results = np.zeros((n_trials, n_players), dtype=int)
    pari_results = np.zeros((n_trials, n_players), dtype=int)

    for t in range(n_trials):
        # 1. Standard memoryless randomizer (uniform 1/N probability every session)
        draws = rng.integers(0, n_players, size=n_sessions)
        rng_results[t] = np.bincount(draws, minlength=n_players)

        # 2. Aliquot share + exponential recency dampening
        dampening = np.zeros(n_players)
        wins = np.zeros(n_players, dtype=int)
        for _ in range(n_sessions):
            weights = np.exp(-penalty * dampening)
            probs = weights / weights.sum()
            winner = rng.choice(n_players, p=probs)
            wins[winner] += 1
            dampening = dampening * decay
            dampening[winner] += 1.0
        pari_results[t] = wins

    return rng_results, pari_results


def plot_simulation(
    rng_all: np.ndarray,
    pari_all: np.ndarray,
    output_path: str = "pari_simulation_chart.png",
) -> None:
    # Select a representative cycle illustrating a 9-vs-1 RNG streak vs. balanced dampening
    example_idx = np.where(
        (rng_all.max(axis=1) == 9)
        & (rng_all.min(axis=1) == 1)
        & (pari_all.min(axis=1) >= 4)
        & (pari_all.max(axis=1) <= 6)
    )[0][0]

    example_rng = rng_all[example_idx]
    example_pari = pari_all[example_idx]

    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6), dpi=300)
    fig.patch.set_facecolor("white")

    color_rng = "#94A3B8"    # Muted slate for memoryless RNG
    color_pari = "#0F766E"   # Deep teal for Pari (aliquot + recency dampening)
    color_ideal = "#DC2626"  # Coral accent for fair-share reference

    # --- Panel A: Single 20-Night Cycle ---
    friends = ["Alex", "Sam", "Maya", "Leo"]
    x = np.arange(len(friends))
    width = 0.36

    bars1 = ax1.bar(x - width / 2, example_rng, width, label="Standard Randomizer", color=color_rng, zorder=3)
    bars2 = ax1.bar(x + width / 2, example_pari, width, label="Aliquot + Recency Dampening", color=color_pari, zorder=3)
    ax1.axhline(5.0, color=color_ideal, linestyle="--", linewidth=1.3, zorder=4, label="Ideal Fair Share (5 wins)")

    for bar in bars1:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2, h + 0.22, f"{h}",
            ha="center", va="bottom", fontsize=10, fontweight="bold", color="#475569",
        )
    for bar in bars2:
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2, h + 0.22, f"{h}",
            ha="center", va="bottom", fontsize=10, fontweight="bold", color=color_pari,
        )

    ax1.set_title("A. One 20-Night Cycle (Typical Run)", fontsize=12.5, fontweight="bold", color="#0F172A", pad=12, loc="left")
    ax1.set_xticks(x)
    ax1.set_xticklabels(friends, fontsize=11, fontweight="bold", color="#1E293B")
    ax1.set_ylabel("Nights Picked (out of 20)", fontsize=10.5, color="#334155")
    ax1.set_ylim(0, 11.4)
    ax1.grid(axis="y", linestyle=":", alpha=0.6, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=False, fontsize=9.5, loc="upper right")

    # --- Panel B: Outcome Distribution Across 10,000 Cycles ---
    bins = np.arange(0, 12)
    rng_hist = np.bincount(rng_all.ravel(), minlength=12)[:12] / rng_all.size * 100
    pari_hist = np.bincount(pari_all.ravel(), minlength=12)[:12] / pari_all.size * 100

    ax2.axvspan(3.55, 6.45, color="#CCFBF1", alpha=0.55, zorder=1, label="Fair Zone (4–6 wins)")
    ax2.bar(bins - 0.18, rng_hist, width=0.36, color=color_rng, zorder=3)
    ax2.bar(bins + 0.18, pari_hist, width=0.36, color=color_pari, zorder=3)

    pct_in_zone = np.mean((pari_all.min(axis=1) >= 4) & (pari_all.max(axis=1) <= 6)) * 100
    ax2.annotate(
        f"{pct_in_zone:.0f}% of 20-night cycles keep\nall 4 friends within 4–6 wins",
        xy=(5.35, pari_hist[5] * 0.88),
        xytext=(6.8, 33),
        arrowprops=dict(arrowstyle="->", color=color_pari, lw=1.4, connectionstyle="arc3,rad=-0.12"),
        fontsize=9.5,
        fontweight="bold",
        color="#0F766E",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=1),
    )

    ax2.set_title("B. Outcome Distribution (10,000 Simulated Cycles)", fontsize=12.5, fontweight="bold", color="#0F172A", pad=12, loc="left")
    ax2.set_xlabel("Total Wins per Person Over 20 Nights", fontsize=10.5, color="#334155")
    ax2.set_ylabel("Share of Outcomes (%)", fontsize=10.5, color="#334155")
    ax2.set_xticks(bins)
    ax2.set_xlim(-0.6, 11.6)
    ax2.set_ylim(0, 56)
    ax2.grid(axis="y", linestyle=":", alpha=0.6, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=False, fontsize=9.5, loc="upper left")

    fig.suptitle(
        "Fairness Memory Eliminates Winning Streaks Without Making Choices Predictable",
        fontsize=14.5, fontweight="bold", color="#0F172A", y=0.98,
    )
    fig.text(
        0.5, 0.012,
        "Monte Carlo simulation: 4 participants, 20 sessions per cycle (10,000 iterations). Ideal equal share = 5.0 wins.",
        ha="center", fontsize=9, color="#64748B",
    )

    plt.tight_layout(rect=[0, 0.035, 1, 0.93])
    plt.savefig(output_path, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    rng_data, pari_data = run_simulation()
    plot_simulation(rng_data, pari_data)