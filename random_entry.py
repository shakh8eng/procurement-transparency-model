"""
Progress 2: random entry extension (Section 5.6) and the split of the price (Section 5.5).

With a large number of potential firms that each enter with a small probability,
the number of bidders m + 1 seen by an entrant follows a Poisson distribution with mean lambda.
Firms enter until the expected profit equals the entry cost:
    g(lambda) = E[pi(1 + m)] = (c_H - c_L) * (1 - exp(-lambda) * (1 + lambda)) / lambda^2 = k(tau)
Then:
    share of tenders with no bid      = exp(-lambda)
    share of tenders with one bid     = lambda * exp(-lambda)
    single-bid share among tenders with at least one bid = lambda * exp(-lambda) / (1 - exp(-lambda))

Run:  python random_entry.py      (needs simulation.py in the same folder)
Outputs: figure2.pdf, figure2.png, printed tables
"""

from math import exp, factorial
import numpy as np
import matplotlib.pyplot as plt

from simulation import price, profit, winner_cost, entry_cost, n_integer, n_continuous, calibrate

C_L, C_H = 60.0, 100.0
D = C_H - C_L


def g(lam):
    """Expected profit of an entrant when the number of rivals is Poisson(lam)."""
    lam = np.asarray(lam, dtype=float)
    return D * (1 - np.exp(-lam) * (1 + lam)) / lam ** 2


def solve_lambda(k):
    lo, hi = 1e-6, 60.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if g(mid) > k:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def tender_stats(lam):
    p0 = exp(-lam)
    p1 = lam * exp(-lam)
    exp_price = sum(exp(-lam) * lam ** n / factorial(n) * price(n, C_L) for n in range(1, 120)) / (1 - p0)
    return p0, p1 / (1 - p0), exp_price


def main():
    # Section 5.5: where the price goes (example of Section 3, whole number of bidders)
    print("Split of the expected price (c_L=60, k0=5, theta=0.76)")
    print(f"{'tau':>5} {'n*':>3} {'price':>7} {'winner cost':>12} {'entry costs':>12} {'firms profit':>13}")
    for tau in [0, 0.25, 0.5, 0.75, 1.0]:
        k = entry_cost(tau, 5, 0.76)
        n = n_integer(k, C_L)
        print(f"{tau:5.2f} {n:3d} {price(n, C_L):7.2f} {winner_cost(n, C_L):12.2f} {n * k:12.2f} "
              f"{n * (profit(n, C_L) - k):13.2f}")
    print()

    # Section 5.6: random entry, calibrated to 3.16 and 4.2 bidders on average
    lam_N, lam_D = 3.16, 4.2
    k0 = float(g(lam_N))
    theta = 1 - float(g(lam_D)) / k0
    print(f"Random entry calibration: k0 = {k0:.3f}, theta = {theta:.3f}")

    rng = np.random.default_rng(2)
    m = rng.poisson(lam_N, 1_000_000)
    print(f"Monte Carlo check of g: {np.mean(D / ((1 + m) * (2 + m))):.3f} vs formula {float(g(lam_N)):.3f}\n")

    print(f"{'tau':>5} {'bidders':>8} {'no bid %':>9} {'one bid %':>10} {'price':>7}")
    taus = np.linspace(0, 1, 101)
    lam_path, nobid, single, p_rand = [], [], [], []
    for tau in taus:
        lam = solve_lambda(k0 * (1 - theta * tau))
        p0, s1, ep = tender_stats(lam)
        lam_path.append(lam); nobid.append(100 * p0); single.append(100 * s1); p_rand.append(ep)
    for tau in [0, 0.25, 0.5, 0.75, 1.0]:
        i = int(round(tau * 100))
        print(f"{tau:5.2f} {lam_path[i]:8.2f} {nobid[i]:9.1f} {single[i]:10.1f} {p_rand[i]:7.2f}")

    _, theta_fixed = calibrate(lam_N, lam_D, C_L)
    p_fixed = price(n_continuous(taus, lam_N, theta_fixed), C_L)
    print(f"\nFixed entry price: {p_fixed[0]:.2f} -> {p_fixed[-1]:.2f}; "
          f"random entry price: {p_rand[0]:.2f} -> {p_rand[-1]:.2f}")

    # Figure 2
    blue, orange, ink, muted, grid = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))

    ax1.plot(taus, single, color=blue, lw=2, label="One bid (model)")
    ax1.plot(taus, nobid, color=orange, lw=2, label="No bid (model)")
    ax1.scatter([0, 1], [14, 18], s=40, color=ink, zorder=3, label="One bid, Kazakhstan 2021 and 2024")
    ax1.annotate("2021", (0, 14), xytext=(6, 4), textcoords="offset points", fontsize=8, color=ink)
    ax1.annotate("2024", (1, 18), xytext=(-26, 4), textcoords="offset points", fontsize=8, color=ink)
    ax1.set_xlabel(r"Transparency $\tau$")
    ax1.set_ylabel("Share of tenders (%)")
    ax1.set_title("(a) Tenders with one bid or no bid", loc="left", fontsize=10, color=ink)
    ax1.set_ylim(0, 30)
    ax1.legend(frameon=False, fontsize=8, loc="upper center")

    ax2.plot(taus, p_rand, color=blue, lw=2, label="Random entry")
    ax2.plot(taus, p_fixed, color=orange, lw=2, label="Fixed entry")
    ax2.set_xlabel(r"Transparency $\tau$")
    ax2.set_ylabel("Expected price (% of $c_H$)")
    ax2.set_title("(b) Expected price, $c_L = 60$", loc="left", fontsize=10, color=ink)
    ax2.legend(frameon=False, fontsize=8, loc="upper right")

    for ax in (ax1, ax2):
        ax.set_xlim(-0.03, 1.03)
        ax.grid(True, color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig("figure2.pdf")
    fig.savefig("figure2.png", dpi=200)
    print("\nSaved figure2.pdf, figure2.png")


if __name__ == "__main__":
    main()
