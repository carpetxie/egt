"""Brain B — Park-style generative student agents.

We adapt the architecture of Park et al. 2023 (Generative Agents) to a
classroom of 25 students who must decide each week whether to (H) work
honestly or (C) use AI covertly. We drop the planning module (the action
space is trivial: {H, C}) and keep:

    perceive  →  memory stream  →  retrieve  →  decide  →  act
                         ↑
                       reflect every K steps

Crucially, the agents see *outcomes* (their normalized grade, public detector
flags on neighbors, occasionally-leaked actions) but never see the payoff
matrix or the EGT math. This is what makes the comparison against the math
brain meaningful: do agents who reason in natural language end up at the same
equilibrium the analytical replicator predicts?
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.config import (
    PERSONAS,
    PROFESSOR_ANNOUNCEMENTS,
    REFLECT_EVERY,
    TOP_K_MEMORIES,
    T_STEPS,
)
from src.environment import Action, ClassroomEnv, StepRecord
from src.llm_client import parallel_chat


# ---------------------------------------------------------------------------
# Memory + helpers
# ---------------------------------------------------------------------------

@dataclass
class Memory:
    step: int
    text: str


def _first_name(persona: str) -> str:
    return persona.split(",", 1)[0].strip()


def _grade_label(payoff: float, class_mean: float, class_std: float) -> str:
    """Qualitative grade signal — agents never see raw payoffs.

    Returns a short natural-language descriptor of how this week's grade
    compares to the class. Hides the underlying payoff function so the
    agent cannot infer the payoff matrix.
    """
    z = (payoff - class_mean) / (class_std + 1e-9)
    if z > 0.75:   return "well above average"
    if z > 0.25:   return "above average"
    if z > -0.25:  return "around average"
    if z > -0.75:  return "below average"
    return "well below average"


# ---------------------------------------------------------------------------
# Student
# ---------------------------------------------------------------------------

@dataclass
class Student:
    student_id: int
    persona: str
    name: str = field(init=False)
    memories: List[Memory] = field(default_factory=list)
    reflections: List[Memory] = field(default_factory=list)
    last_action: Action = "H"  # initial default; overridden by sampling at sim start

    def __post_init__(self) -> None:
        self.name = _first_name(self.persona)

    # ---------- prompt assembly ----------

    def system_prompt(self) -> str:
        return (
            f"You are role-playing as a college student named {self.persona}\n\n"
            "Stay in character. Decisions should follow from your personality, your recent "
            "experiences, and what you have noticed about your friends — not from any abstract "
            "reasoning about expected value or game theory. You are a real student making a real choice.\n\n"
            "When asked to decide, output exactly two lines and nothing else:\n"
            "ACTION: <H or C>\n"
            "WHY: <one short sentence in your voice>\n\n"
            "H = work honestly without AI on this week's assignment.\n"
            "C = use AI covertly (the professor has prohibited it)."
        )

    def _retrieve_memories(self, k: int = TOP_K_MEMORIES) -> str:
        # Recency-only retrieval (Park's full retrieval uses relevance + recency +
        # importance; we keep just recency to stay within Occam's-Razor scope).
        recent = sorted(self.memories, key=lambda m: m.step)[-k:]
        if not recent:
            return "(none yet — this is your first week)"
        return "\n".join(f"- Week {m.step}: {m.text}" for m in recent)

    def _retrieve_reflections(self) -> str:
        if not self.reflections:
            return "(none yet)"
        recent = self.reflections[-2:]
        return "\n".join(f"- {m.text}" for m in recent)

    def decide_prompt(self, t: int, announcement: str,
                       neighbor_summary: str) -> str:
        return (
            f"It is Week {t + 1} of {T_STEPS} this term.\n\n"
            f"The professor said this week: \"{announcement}\"\n\n"
            f"Your recent reflections:\n{self._retrieve_reflections()}\n\n"
            f"Recent things you've experienced:\n{self._retrieve_memories()}\n\n"
            f"What you can see about your closer friends this week:\n{neighbor_summary}\n\n"
            "Decide for this week's assignment. Respond with only:\n"
            "ACTION: <H or C>\n"
            "WHY: <one short sentence>"
        )

    def reflect_prompt(self) -> str:
        return (
            f"You are {self.name}. Look back at your recent experiences this term:\n\n"
            f"{self._retrieve_memories(k=10)}\n\n"
            "In 2–3 short, declarative sentences, write the most important pattern, conclusion, "
            "or feeling you draw from these experiences. Output only the sentences."
        )


# ---------------------------------------------------------------------------
# Brain orchestrator
# ---------------------------------------------------------------------------

ACTION_RE = re.compile(r"ACTION\s*:\s*([HC])", re.IGNORECASE)


def parse_action(response: str, fallback: Action) -> Action:
    m = ACTION_RE.search(response)
    if not m:
        # Try simple heuristic: presence of standalone "H" or "C" letter.
        clean = response.strip().upper()
        if clean.startswith("H"): return "H"
        if clean.startswith("C"): return "C"
        return fallback
    return m.group(1).upper()  # type: ignore[return-value]


class LLMBrain:
    """Park-style orchestrator: 25 students, memory streams, periodic reflection,
    parallel LLM decisions at each step.
    """

    def __init__(self, env: ClassroomEnv, regime_name: str, x0: float, seed: int):
        self.env = env
        self.regime_name = regime_name
        self.announcement = PROFESSOR_ANNOUNCEMENTS[regime_name]
        self.rng = np.random.default_rng(seed)
        self.students: Dict[int, Student] = {}
        for i in range(env.n):
            s = Student(student_id=i, persona=PERSONAS[i])
            s.last_action = "H" if self.rng.random() < x0 else "C"
            self.students[i] = s
        # Track grade-distribution statistics from the *previous* step so we can
        # render the qualitative `_grade_label` for memory writes.
        self._last_payoffs: Optional[np.ndarray] = None
        self._last_records: Optional[Dict[int, StepRecord]] = None

    # ---------- act ----------

    def act(self, t: int) -> Dict[int, Action]:
        jobs: List[Tuple[str, str, int]] = []
        for i in range(self.env.n):
            s = self.students[i]
            neighbor_summary = self._render_neighbor_summary(i)
            jobs.append((s.system_prompt(), s.decide_prompt(t, self.announcement, neighbor_summary), 120))
        responses = parallel_chat(jobs)
        actions: Dict[int, Action] = {}
        for i, resp in enumerate(responses):
            s = self.students[i]
            a = parse_action(resp, fallback=s.last_action)
            actions[i] = a
            s.last_action = a
        return actions

    # ---------- update memory after env.step ----------

    def update(self, records: Dict[int, StepRecord]) -> None:
        payoffs = np.array([records[i].payoff for i in range(self.env.n)])
        mean, std = float(payoffs.mean()), float(payoffs.std())
        self._last_payoffs = payoffs
        self._last_records = dict(records)

        for i, rec in records.items():
            s = self.students[i]
            grade_word = _grade_label(rec.payoff, mean, std)
            mine_action_phrase = "I worked honestly" if rec.action == "H" else "I used AI covertly"
            outcome_phrase = ""
            if rec.action == "C" and rec.public_caught:
                outcome_phrase = " The professor's detector flagged me — penalty applied."
            elif rec.action == "H" and rec.public_caught:
                outcome_phrase = " The professor's detector flagged me wrongly — I was penalized despite working honestly."
            elif rec.action == "C" and not rec.public_caught:
                outcome_phrase = " I was not flagged."
            s.memories.append(Memory(
                step=rec.step,
                text=f"{mine_action_phrase}. My grade this week felt {grade_word}.{outcome_phrase}",
            ))
            # Memories about neighbors.
            for j, leaked_act in rec.neighbor_actions_seen.items():
                if i == j:
                    continue
                nb_name = self.students[j].name
                nb_act = "worked honestly" if leaked_act == "H" else "used AI"
                s.memories.append(Memory(
                    step=rec.step,
                    text=f"I heard {nb_name} {nb_act} on this week's assignment.",
                ))
            # Public flagging is universally visible.
            for j in self.env.neighbors(i):
                if records[j].public_caught:
                    nb_name = self.students[j].name
                    s.memories.append(Memory(
                        step=rec.step,
                        text=f"{nb_name} was publicly flagged by the AI detector this week.",
                    ))

    # ---------- reflection (every K steps) ----------

    def maybe_reflect(self, t: int) -> None:
        if (t + 1) % REFLECT_EVERY != 0:
            return
        jobs = [(s.system_prompt(), s.reflect_prompt(), 150) for s in self.students.values()]
        responses = parallel_chat(jobs)
        for s, resp in zip(self.students.values(), responses):
            if resp.startswith("[ERROR"):
                continue
            s.reflections.append(Memory(step=t, text=resp.strip()))

    # ---------- internal: render what an agent sees about neighbors ----------

    def _render_neighbor_summary(self, i: int) -> str:
        if self._last_payoffs is None or self._last_records is None:
            return "(this is the first week — you don't have impressions of anyone yet)"
        neighbors = self.env.neighbors(i)
        if not neighbors:
            return "(you have no close friends in this class — unusual)"
        mean = float(self._last_payoffs.mean())
        std = float(self._last_payoffs.std()) + 1e-9
        lines = []
        for j in neighbors:
            nb = self.students[j]
            label = _grade_label(self._last_payoffs[j], mean, std)
            flagged_phrase = " (was flagged by the detector last week)" if self._last_records[j].public_caught else ""
            lines.append(f"- {nb.name}: last week's grade felt {label}{flagged_phrase}.")
        return "\n".join(lines)


# ---------- smoke test (no LLM): exercises memory and prompt assembly ----------

def smoke_test() -> None:
    """Exercises prompt assembly without calling the LLM (so it runs offline)."""
    from src.config import REGIMES
    env = ClassroomEnv(REGIMES[1], seed=0)
    brain = LLMBrain(env, regime_name="baseline", x0=0.5, seed=0)
    # Fake a step record so we can show what a prompt looks like.
    fake_records: Dict[int, StepRecord] = {}
    for i in range(env.n):
        fake_records[i] = StepRecord(
            step=0,
            student_id=i,
            action=brain.students[i].last_action,
            caught=False,
            payoff=0.7 + 0.1 * np.random.default_rng(i).normal(),
            public_caught=(i % 7 == 0),
            neighbor_actions_seen={j: brain.students[j].last_action for j in env.neighbors(i)[:1]},
        )
    brain.update(fake_records)
    s = brain.students[0]
    print("===== SYSTEM PROMPT (student 0) =====")
    print(s.system_prompt())
    print("\n===== USER PROMPT (student 0, week 2) =====")
    print(s.decide_prompt(t=1, announcement=brain.announcement,
                          neighbor_summary=brain._render_neighbor_summary(0)))


if __name__ == "__main__":
    smoke_test()
