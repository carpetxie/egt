"""Brain A — the math brain.

Implements a spatial-game imitation rule: each student keeps their current strategy
or copies a (random) neighbor's strategy, biased toward neighbors with higher
realized payoffs. Concretely we use a *proportional imitation* update (the
simplest such update: "each player retains its current
strategy or adopts the strategy of a neighbor based on payoff"):

    P( student i copies neighbor j ) = max(0, π_j − π_i) / Δ_max

where Δ_max normalizes by the maximum payoff difference across all (i, j) edges
this step. This guarantees probabilities are in [0, 1] without any external
"selection intensity" parameter.

Initial conditions are sampled uniformly over students per the mixed-strategy
interpretation: each student starts as H with probability x0.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from src.environment import ACTIONS, Action, ClassroomEnv, StepRecord


class MathBrain:
    """A brain that ignores private memory and decides via payoff-weighted imitation
    dynamics. Used for the analytical sanity-check arm of our experiments."""

    def __init__(self, env: ClassroomEnv, x0: float, seed: int):
        self.env = env
        self.rng = np.random.default_rng(seed)
        self.actions: Dict[int, Action] = {
            i: ("H" if self.rng.random() < x0 else "C") for i in range(env.n)
        }
        self._last_payoffs: Optional[np.ndarray] = None

    def act(self, t: int) -> Dict[int, Action]:  # noqa: ARG002 — uniform with LLM brain
        return dict(self.actions)

    def update(self, records: Dict[int, StepRecord]) -> None:
        n = self.env.n
        payoffs = np.array([records[i].payoff for i in range(n)])

        # Compute global Δ_max once for proper [0, 1] probabilities.
        edges = list(self.env.graph.edges())
        if not edges:
            return
        diffs = [abs(payoffs[u] - payoffs[v]) for (u, v) in edges]
        d_max = max(diffs) if max(diffs) > 0 else 1.0

        new_actions = dict(self.actions)
        for i in range(n):
            neighbors = self.env.neighbors(i)
            if not neighbors:
                continue
            j = int(self.rng.choice(neighbors))
            gap = payoffs[j] - payoffs[i]
            if gap > 0:
                p_copy = gap / d_max
                if self.rng.random() < p_copy:
                    new_actions[i] = self.actions[j]
        self.actions = new_actions


def smoke_test() -> None:
    """Run the math brain on the baseline regime and watch cooperation evolve."""
    from src.config import REGIMES, T_STEPS
    env = ClassroomEnv(REGIMES[1], seed=0)
    brain = MathBrain(env, x0=0.5, seed=0)
    for t in range(T_STEPS):
        actions = brain.act(t)
        recs = env.step(actions)
        brain.update(recs)
        frac_h = sum(1 for a in brain.actions.values() if a == "H") / env.n
        print(f"  t={t:>2d}  x_H = {frac_h:.3f}")


if __name__ == "__main__":
    smoke_test()
