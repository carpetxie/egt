"""The shared classroom environment.

Both the math brain (`src.brain_math`) and the LLM brain (`src.brain_llm`) run on
top of a single ClassroomEnv. The env owns:
  - the social graph (structured population — small-world via Watts–Strogatz)
  - the deterministic pairwise payoff matrix from `src.egt.payoff_matrix`
  - the stochastic detector outcomes (P(caught), P(false-positive))

A single round consists of every student playing once against every neighbor and
summing pairwise payoffs into a per-step grade. Sharing this env across brains is
what makes the EGT-vs-Park comparison meaningful.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence

import networkx as nx
import numpy as np

from src.config import GRAPH_K, GRAPH_P_REWIRE, N_AGENTS, P_LEAK, RegimeParams
from src.egt import payoff_matrix


Action = str  # "H" or "C"
ACTIONS = ("H", "C")


@dataclass
class StepRecord:
    """One time-step's outcome for one student, used downstream by both brains
    (math sim records this for imitation; LLM agent stores into memory)."""
    step: int
    student_id: int
    action: Action
    caught: bool                       # only the *student* knows whether this was a true positive vs false positive
    payoff: float                      # total accrued over the student's graph neighborhood
    public_caught: bool                # what neighbors see (a flag from the professor's detector)
    neighbor_actions_seen: Dict[int, Action]  # per-neighbor: action that leaked to this student


class ClassroomEnv:
    def __init__(self, params: RegimeParams, seed: int, n: int = N_AGENTS):
        self.params = params
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.graph = nx.connected_watts_strogatz_graph(
            n, k=GRAPH_K, p=GRAPH_P_REWIRE, tries=200, seed=seed
        )
        self._A = payoff_matrix(params)
        self._action_idx = {a: i for i, a in enumerate(ACTIONS)}

    def neighbors(self, i: int) -> List[int]:
        return list(self.graph.neighbors(i))

    def step(self, actions: Mapping[int, Action]) -> Dict[int, StepRecord]:
        """One round: every student plays pairwise vs each graph neighbor and
        accumulates payoffs. Stochastic detector outcomes happen here.

        Returns one StepRecord per student. The student's *own* StepRecord
        truthfully records `caught` (the noisy detector outcome); what neighbors
        *see* is captured by `public_caught` for their own peer, and by
        `neighbor_actions_seen` (filtered through leak probability P_LEAK).
        """
        n = self.n
        # Stage 1: deterministic pairwise payoffs.
        payoffs = np.zeros(n)
        for i in range(n):
            ai = self._action_idx[actions[i]]
            for j in self.graph.neighbors(i):
                aj = self._action_idx[actions[j]]
                payoffs[i] += float(self._A[ai, aj])

        # Stage 2: per-student detector outcome (only matters if the *student*
        # cheated → true-positive; or if honest → false-positive). Public flag
        # depends only on the detector firing, not on truth.
        α = self.params.detector_accuracy
        β = self.params.false_positive_rate
        public_caught = np.zeros(n, dtype=bool)
        for i in range(n):
            if actions[i] == "C":
                public_caught[i] = bool(self.rng.random() < α)
            else:
                public_caught[i] = bool(self.rng.random() < β)

        # Stage 3: leak — with probability P_LEAK each *directed* edge transmits
        # the true action this round (captures rumor / quiet bragging / friend gossip).
        # Without a leak, neighbors only see public_caught and payoff.
        leaked: Dict[int, Dict[int, Action]] = {i: {} for i in range(n)}
        for i in range(n):
            for j in self.graph.neighbors(i):
                # action of j becomes known to i with P_LEAK
                if self.rng.random() < P_LEAK:
                    leaked[i][j] = actions[j]

        records: Dict[int, StepRecord] = {}
        for i in range(n):
            records[i] = StepRecord(
                step=-1,  # caller fills this in
                student_id=i,
                action=actions[i],
                caught=(bool(public_caught[i]) and actions[i] == "C"),
                payoff=float(payoffs[i]),
                public_caught=bool(public_caught[i]),
                neighbor_actions_seen=dict(leaked[i]),
            )
        return records


def smoke_test() -> None:
    """Run one step under the baseline regime and print payoffs by action."""
    from src.config import REGIMES
    env = ClassroomEnv(REGIMES[1], seed=0)  # baseline
    actions = {i: ("H" if i % 2 == 0 else "C") for i in range(env.n)}
    recs = env.step(actions)
    h_pay = np.mean([r.payoff for r in recs.values() if r.action == "H"])
    c_pay = np.mean([r.payoff for r in recs.values() if r.action == "C"])
    n_caught_C = sum(1 for r in recs.values() if r.action == "C" and r.public_caught)
    n_falseflag_H = sum(1 for r in recs.values() if r.action == "H" and r.public_caught)
    print(f"  env nodes={env.n}, edges={env.graph.number_of_edges()}")
    print(f"  mean payoff H = {h_pay:.3f}")
    print(f"  mean payoff C = {c_pay:.3f}")
    print(f"  true positives (C caught) = {n_caught_C}/{sum(1 for a in actions.values() if a == 'C')}")
    print(f"  false positives (H flagged) = {n_falseflag_H}/{sum(1 for a in actions.values() if a == 'H')}")


if __name__ == "__main__":
    smoke_test()
