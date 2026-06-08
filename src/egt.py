"""Pure-math EGT predictions for the Honest-vs-Cheat game.

All mathematics here follows standard evolutionary game theory. No LLM calls
happen in this module — it
produces the analytical baseline the simulation will be compared against.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from scipy.integrate import solve_ivp

from src.config import RegimeParams, REGIMES


# ---------------------------------------------------------------------------
# Standard 2x2 evolutionary game theory: expected payoff E(x, y) = x · A · y^T,
# ESS conditions, the replicator equation, the donation-game payoff template,
# and pairwise payoffs informing the structure of our matrix.
# ---------------------------------------------------------------------------


def payoff_matrix(p: RegimeParams) -> np.ndarray:
    """Construct the 2x2 pairwise payoff matrix for the Honest-vs-Cheat game.

    Row = self's action, column = neighbor's action. Order: (H, C).
    Returned matrix `A` is used in the form E(x, y) = x · A · y^T.

    Derivation (following the donation-game template):
        Let α = detector_accuracy, β = false_positive_rate.
        Cheat gain                 = cheat_bonus·(1 − α) − penalty·α
        False-positive cost        = penalty·β
        a = E(H, H) = base + peer_honesty_bonus
        b = E(H, C) = base + peer_honesty_bonus − envy_cost − fp_cost
        c = E(C, H) = base + cheat_gain
        d = E(C, C) = base + cheat_gain − peer_cheating_degradation
    """
    α = p.detector_accuracy
    β = p.false_positive_rate
    base = p.base_effort
    cheat_gain = p.cheat_bonus * (1 - α) - p.penalty * α
    fp_cost = p.penalty * β

    a = base + p.peer_honesty_bonus
    b = base + p.peer_honesty_bonus - p.envy_cost - fp_cost
    c = base + cheat_gain
    d = base + cheat_gain - p.peer_cheating_degradation

    return np.array([[a, b], [c, d]], dtype=float)


def classify_dynamics(A: np.ndarray) -> str:
    """ESS conditions and the dynamics taxonomy on a 2x2 payoff matrix.

    There are four dynamics classes:
      - "H-dominant"   (a > c and b > d): replicator pushes x_H -> 1
      - "C-dominant"   (a < c and b < d): replicator pushes x_H -> 0
      - "bistable"     (a > c and b < d): unstable interior, basin-of-attraction matters
      - "coexistence"  (a < c and b > d): stable interior fixed point
    Ties are resolved using Maynard Smith's second ESS condition.
    """
    a, b = float(A[0, 0]), float(A[0, 1])
    c, d = float(A[1, 0]), float(A[1, 1])

    def h_beats_c_in_h_pop() -> bool:
        # H is best response to itself iff a > c, or (a == c and b > d).
        return (a > c) or (np.isclose(a, c) and b > d)

    def c_beats_h_in_c_pop() -> bool:
        return (d > b) or (np.isclose(d, b) and c > a)

    h_ess = h_beats_c_in_h_pop()
    c_ess = c_beats_h_in_c_pop()
    if h_ess and not c_ess: return "H-dominant"
    if c_ess and not h_ess: return "C-dominant"
    if h_ess and c_ess:     return "bistable"
    return "coexistence"


def interior_fixed_point(A: np.ndarray) -> float | None:
    """Reduced 2-strategy replicator:
        ẋ_H = x_H(1 − x_H)[(a − b − c + d) x_H + b − d]
    The interior fixed point exists iff the bracket vanishes for some 0 < x* < 1.
    """
    a, b = float(A[0, 0]), float(A[0, 1])
    c, d = float(A[1, 0]), float(A[1, 1])
    denom = a - b - c + d
    if np.isclose(denom, 0.0):
        return None
    x_star = (d - b) / denom
    if 0.0 < x_star < 1.0:
        return float(x_star)
    return None


def _replicator_rhs(t: float, y: np.ndarray, A: np.ndarray) -> np.ndarray:
    """General replicator ẋ_i = x_i[f_i(x) − f̄], specialized to two
    strategies (H, C). y[0] = x_H, with x_C = 1 − x_H."""
    a, b = float(A[0, 0]), float(A[0, 1])
    c, d = float(A[1, 0]), float(A[1, 1])
    x = float(y[0])
    return np.array([x * (1 - x) * ((a - b - c + d) * x + (b - d))])


def replicator_trajectory(A: np.ndarray, x0: float, t_max: float = 200.0,
                          n_points: int = 401) -> tuple[np.ndarray, np.ndarray]:
    """Integrate the well-mixed replicator equation from initial cooperation `x0`."""
    t_eval = np.linspace(0, t_max, n_points)
    sol = solve_ivp(_replicator_rhs, (0, t_max), [x0], args=(A,),
                    t_eval=t_eval, method="RK45", rtol=1e-9, atol=1e-12)
    return sol.t, sol.y[0]


def replicator_long_run(A: np.ndarray, x0: float, t_max: float = 200.0) -> float:
    """Long-run x_H predicted by the replicator starting from x_H(0) = x0."""
    _, x = replicator_trajectory(A, x0, t_max=t_max, n_points=2)
    return float(x[-1])


@dataclass(frozen=True)
class Prediction:
    regime: str
    payoff_matrix: np.ndarray
    dynamics_class: str
    interior_fp: float | None
    x_from_low: float
    x_from_mid: float
    x_from_high: float


def egt_prediction(p: RegimeParams) -> Prediction:
    A = payoff_matrix(p)
    return Prediction(
        regime=p.name,
        payoff_matrix=A,
        dynamics_class=classify_dynamics(A),
        interior_fp=interior_fixed_point(A),
        x_from_low=replicator_long_run(A, 0.05),
        x_from_mid=replicator_long_run(A, 0.50),
        x_from_high=replicator_long_run(A, 0.95),
    )


def all_predictions() -> List[Prediction]:
    return [egt_prediction(p) for p in REGIMES]


def _print_table(preds: List[Prediction]) -> None:
    head = f"{'regime':<18s} {'class':<14s} {'interior x*':>12s} {'x*(0.05)':>10s} {'x*(0.50)':>10s} {'x*(0.95)':>10s}"
    print(head)
    print("-" * len(head))
    for r in preds:
        ip = "—" if r.interior_fp is None else f"{r.interior_fp:.3f}"
        print(f"{r.regime:<18s} {r.dynamics_class:<14s} {ip:>12s} "
              f"{r.x_from_low:>10.3f} {r.x_from_mid:>10.3f} {r.x_from_high:>10.3f}")


def main() -> None:
    preds = all_predictions()
    print("\n=== Payoff matrices (rows/cols = H, C) ===")
    for r in preds:
        print(f"\n  [{r.regime}]")
        a, b = r.payoff_matrix[0]
        c, d = r.payoff_matrix[1]
        print(f"      H        C")
        print(f"  H  {a:+.3f}  {b:+.3f}")
        print(f"  C  {c:+.3f}  {d:+.3f}")
    print("\n=== Dynamics classification & replicator long-run x_H ===\n")
    _print_table(preds)


if __name__ == "__main__":
    main()
