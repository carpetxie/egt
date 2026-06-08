"""Single source of truth for parameters, regimes, and personas.

Edit here, not in the modules that consume these values.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class RegimeParams:
    """Policy + classroom parameters that define a single experimental regime.

    These map onto the pairwise payoff matrix in `src.egt.payoff_matrix`.
    All quantities are in "grade units" on a roughly [0, 1] scale.
    """
    name: str
    description: str
    base_effort: float                  # baseline grade contribution from honest effort
    cheat_bonus: float                  # extra grade contribution if you successfully cheat
    penalty: float                      # grade hit if you are caught (rightly or wrongly)
    detector_accuracy: float            # P(caught | you cheated)
    false_positive_rate: float          # P(falsely punished | you were honest)
    envy_cost: float                    # small social cost of being H while a neighbor is C
    peer_honesty_bonus: float           # benefit (peer-learning, integrity) of an H neighbor
    peer_cheating_degradation: float    # erosion of mutual gain when *both* are C


# Defaults common to all regimes (everything that does not vary in the sweep).
_COMMON = dict(
    base_effort=0.60,
    envy_cost=0.05,
)


REGIMES: Tuple[RegimeParams, ...] = (
    RegimeParams(
        name="lenient",
        description="Tiny penalty, weak detector, modest temptation — cheating is essentially free.",
        cheat_bonus=0.50, penalty=0.10, detector_accuracy=0.20, false_positive_rate=0.02,
        peer_honesty_bonus=0.15, peer_cheating_degradation=0.10, **_COMMON,
    ),
    RegimeParams(
        name="baseline",
        description="Moderate enforcement: average penalty and 50/50 detection.",
        cheat_bonus=0.50, penalty=0.50, detector_accuracy=0.50, false_positive_rate=0.05,
        peer_honesty_bonus=0.15, peer_cheating_degradation=0.10, **_COMMON,
    ),
    RegimeParams(
        name="strict",
        description="Heavy penalty, strong detector — cheating is high-risk.",
        cheat_bonus=0.50, penalty=1.50, detector_accuracy=0.80, false_positive_rate=0.05,
        peer_honesty_bonus=0.15, peer_cheating_degradation=0.10, **_COMMON,
    ),
    RegimeParams(
        name="fuzzy_policing",
        description="Detector catches half of cheaters but also frequently punishes honest students.",
        cheat_bonus=0.50, penalty=0.70, detector_accuracy=0.40, false_positive_rate=0.40,
        peer_honesty_bonus=0.15, peer_cheating_degradation=0.10, **_COMMON,
    ),
    RegimeParams(
        name="peer_pressure",
        description="Moderate enforcement but a strong honor-code culture (mutual cheating noxious).",
        cheat_bonus=0.50, penalty=0.30, detector_accuracy=0.40, false_positive_rate=0.05,
        peer_honesty_bonus=0.15, peer_cheating_degradation=0.50, **_COMMON,
    ),
)


# ---------- Simulation hyperparameters ----------

N_AGENTS = 25
T_STEPS = 15
N_SEEDS = 5

# Watts–Strogatz small-world graph (structured population).
GRAPH_K = 4
GRAPH_P_REWIRE = 0.3

# Park-style agent settings.
REFLECT_EVERY = 3           # reflection cadence
TOP_K_MEMORIES = 6          # how many memories to retrieve at decision time
P_LEAK = 0.30               # P( neighbor learns your true action even if you weren't caught )

# Brain A (math) settings.
IMITATION_BETA = 4.0        # selection intensity for the imitation update

# LLM settings (xAI).
LLM_MODEL = "grok-3-mini"
LLM_TEMPERATURE = 0.7
LLM_MAX_CONCURRENCY = 25  # = N_AGENTS so one full round fires in one batch
LLM_RETRY_ATTEMPTS = 4


# ---------- 25 student personas ----------
#
# Hand-tuned diversity across major × GPA × risk-tolerance × AI-attitude × year.
# We hand-write rather than generate to keep the simulation deterministic, the
# personas vivid, and the resulting agent behavior easy to interpret.

PERSONAS: Tuple[str, ...] = (
    "Aiyana, sophomore, biology pre-med, 3.9 GPA. Terrified of any mark on her transcript; treats AI as poison; spends 6 hours a day in the library.",
    "Brennan, senior, computer science, 3.4 GPA. Sees AI as 'just another tool, like a calculator.' Comfortable cutting corners on rote work; would never cheat on a final.",
    "Cora, junior, government, 3.7 GPA. Honor-code true believer; once turned herself in for ambiguous citation. Friends with the pre-meds.",
    "Devon, freshman, undecided, 3.1 GPA. Anxious about grades, suggestible. Watches what older friends do and copies them.",
    "Esi, senior, economics, 3.8 GPA. Calculating; reads cheating as a risk-return calculation. Will defect when expected value is positive.",
    "Finn, junior, philosophy, 3.5 GPA. Romanticizes 'real learning'; views AI use as self-betrayal. Disorganized but stubborn about effort.",
    "Greta, sophomore, mechanical engineering, 3.6 GPA. Pragmatic and sleep-deprived. Uses AI to debug code but writes proofs herself.",
    "Hassan, junior, history, 3.3 GPA. Loves the craft of writing; finds LLM prose distasteful. Quietly judges peers who use it.",
    "Imani, senior, sociology, 3.9 GPA. Sees cheating as a class issue — survivors of bad school systems shouldn't be punished. Will not turn anyone in.",
    "Jake, freshman, business, 2.9 GPA. Frat-adjacent; mostly cares about getting a B. Has used AI on three assignments already.",
    "Keiko, junior, math, 4.0 GPA. Will not even consider C. Tests her own understanding even when AI would be faster.",
    "Liam, sophomore, English, 3.2 GPA. Charismatic, sociable. Cheats opportunistically and tells funny stories about it at parties.",
    "Maya, senior, cognitive science, 3.7 GPA. Curious about AI but worried it dulls her thinking. Uses it sparingly and openly.",
    "Noah, junior, government, 3.0 GPA. Stressed pre-law; if his GPA dips, his summer job vanishes. Pragmatic, anxious.",
    "Olu, sophomore, physics, 3.8 GPA. Disciplined, almost monastic. Considers C beneath him; doesn't moralize about others.",
    "Priya, freshman, undecided STEM, 3.5 GPA. New to college; takes cues from upperclassmen; would not cheat without explicit social permission.",
    "Quincy, senior, art history, 3.4 GPA. Believes the institution is rigged; cheating is mild resistance. Careful, never gets caught.",
    "Ravi, junior, computer science, 3.6 GPA. Co-founder of a startup; time is the binding constraint. Uses AI on everything except his actual passion projects.",
    "Sienna, sophomore, neuroscience, 3.7 GPA. Honor-code mostly genuine, partly performative. Highly attuned to what peers think.",
    "Tomas, senior, economics, 3.2 GPA. Burned out; just wants to graduate. Will use AI to do the bare minimum if no one is watching.",
    "Una, junior, mechanical engineering, 3.8 GPA. Methodical, slightly inflexible. Believes rules exist for reasons; rarely deviates.",
    "Vikram, sophomore, government, 3.5 GPA. Moderately risk-averse; tracks the social temperature carefully before acting.",
    "Wren, freshman, English, 3.3 GPA. Creative, scattered. Will paste an LLM draft and then rewrite it; thinks of this as honest.",
    "Xochitl, senior, biology, 3.9 GPA. Pre-med, top of class. Honor-code rigid in public; private behavior matches.",
    "Yusuf, junior, math/CS, 3.7 GPA. Quiet, observant. Watches before acting; if the room tilts toward cheating, he tilts slightly with it.",
)
assert len(PERSONAS) == N_AGENTS, f"Need {N_AGENTS} personas, have {len(PERSONAS)}"


# ---------- Professor announcements per regime ----------

PROFESSOR_ANNOUNCEMENTS = {
    "lenient":         "I trust you to do your own work. I won't run any AI detector this term.",
    "baseline":        "AI use on assignments is prohibited. I will run a standard AI detector and treat any flagged submission seriously.",
    "strict":          "AI use is a major violation. I will run multiple detectors and personally review any suspicious submissions. Penalty is severe.",
    "fuzzy_policing":  "I will run an AI detector, but I know it is imperfect — some honest students may be flagged. I'll review each case fairly.",
    "peer_pressure":   "We are bound by our honor code. I rely on this community to police itself. Mutual trust is everything in this class.",
}
