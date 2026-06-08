"""Experiment runner.

For each (regime, seed):
  1. Compute the EGT analytical prediction (replicator long-run x_H, instant).
  2. Run Brain A (math, imitation update) for T steps on the shared env.
  3. Run Brain B (Park-style LLM agents) for T steps on the shared env.

After each (regime, seed) we persist the LLM cache and append rows to a parquet
table so a crash anywhere mid-sweep only costs the in-flight (regime, seed) pair.
"""
from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.brain_llm import LLMBrain
from src.brain_math import MathBrain
from src.config import N_SEEDS, REGIMES, T_STEPS
from src.egt import all_predictions, egt_prediction
from src.environment import ClassroomEnv
from src.llm_client import cache_stats, save_cache


# (regime, seed) pairs to run in parallel. Each pair spawns up to N_AGENTS
# concurrent LLM calls per round (we bound that already in LLM_MAX_CONCURRENCY),
# so PAIR_PARALLELISM=3 caps peak concurrency at ~75 requests.
PAIR_PARALLELISM = 3

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)


_PROJECT = Path(__file__).resolve().parent.parent
_RUNS_PATH = _PROJECT / "results" / "runs.parquet"
_EGT_PATH = _PROJECT / "results" / "egt_predictions.parquet"

X0_INITIAL_COOPERATION = 0.50   # mixed-strategy interpretation


def _fraction_H(actions: Dict[int, str]) -> float:
    return sum(1 for a in actions.values() if a == "H") / len(actions)


def _run_one(regime_name: str, seed: int) -> List[dict]:
    rows: List[dict] = []
    from src.config import REGIMES as _R
    regime = next(r for r in _R if r.name == regime_name)

    # Separate env instances so each brain experiences its own stochastic outcomes,
    # but the same graph (same seed → same graph topology).
    env_math = ClassroomEnv(regime, seed=seed)
    env_llm = ClassroomEnv(regime, seed=seed)

    brain_math = MathBrain(env_math, x0=X0_INITIAL_COOPERATION, seed=seed)
    brain_llm = LLMBrain(env_llm, regime_name=regime_name, x0=X0_INITIAL_COOPERATION, seed=seed)

    def append_row(t: int, brain: str, actions: Dict[int, str], records: Dict[int, "StepRecord"]) -> None:
        x_h = _fraction_H(actions)
        mean_payoff = float(np.mean([r.payoff for r in records.values()]))
        n_caught = sum(1 for r in records.values() if r.action == "C" and r.public_caught)
        n_false_pos = sum(1 for r in records.values() if r.action == "H" and r.public_caught)
        rows.append(dict(
            regime=regime_name,
            seed=seed,
            brain=brain,
            step=t,
            x_H=x_h,
            mean_payoff=mean_payoff,
            n_caught=n_caught,
            n_false_positive=n_false_pos,
        ))

    # Snapshot initial conditions at t=-1 so we have x0 in the trajectory.
    rows.append(dict(regime=regime_name, seed=seed, brain="math",
                     step=-1, x_H=_fraction_H(brain_math.actions),
                     mean_payoff=float("nan"), n_caught=0, n_false_positive=0))
    rows.append(dict(regime=regime_name, seed=seed, brain="llm",
                     step=-1, x_H=_fraction_H({i: s.last_action for i, s in brain_llm.students.items()}),
                     mean_payoff=float("nan"), n_caught=0, n_false_positive=0))

    for t in range(T_STEPS):
        # Brain A (math) step
        a_math = brain_math.act(t)
        r_math = env_math.step(a_math)
        for k in r_math: r_math[k].step = t
        brain_math.update(r_math)
        append_row(t, "math", a_math, r_math)

        # Brain B (LLM) step
        a_llm = brain_llm.act(t)
        r_llm = env_llm.step(a_llm)
        for k in r_llm: r_llm[k].step = t
        brain_llm.update(r_llm)
        brain_llm.maybe_reflect(t)
        append_row(t, "llm", a_llm, r_llm)

    return rows


def run_all() -> pd.DataFrame:
    # Pre-compute and save all EGT predictions so the analysis module can join them in.
    egt_rows = []
    for p in all_predictions():
        egt_rows.append(dict(
            regime=p.regime,
            dynamics_class=p.dynamics_class,
            interior_fp=p.interior_fp if p.interior_fp is not None else float("nan"),
            x_from_low=p.x_from_low,
            x_from_mid=p.x_from_mid,
            x_from_high=p.x_from_high,
            payoff_a=p.payoff_matrix[0, 0],
            payoff_b=p.payoff_matrix[0, 1],
            payoff_c=p.payoff_matrix[1, 0],
            payoff_d=p.payoff_matrix[1, 1],
        ))
    egt_df = pd.DataFrame(egt_rows)
    _EGT_PATH.parent.mkdir(parents=True, exist_ok=True)
    egt_df.to_parquet(_EGT_PATH, index=False)
    log.info(f"Saved EGT analytical predictions → {_EGT_PATH}")

    all_rows: List[dict] = []
    if _RUNS_PATH.exists():
        # Resume: anything already saved we skip.
        existing = pd.read_parquet(_RUNS_PATH)
        done = set(zip(existing.regime, existing.seed))
        log.info(f"Found existing runs.parquet with {len(done)} completed (regime, seed) pairs.")
        all_rows = existing.to_dict("records")
    else:
        done = set()

    todo: List[Tuple[str, int]] = [
        (r.name, s) for r in REGIMES for s in range(N_SEEDS)
        if (r.name, s) not in done
    ]
    log.info(f"{len(todo)} (regime, seed) pairs to run, {PAIR_PARALLELISM} in parallel.")

    pbar = tqdm(total=len(REGIMES) * N_SEEDS, desc="(regime, seed)", initial=len(done))
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=PAIR_PARALLELISM) as pool:
        futures = {pool.submit(_run_one, name, seed): (name, seed) for (name, seed) in todo}
        for fut in as_completed(futures):
            name, seed = futures[fut]
            try:
                rows = fut.result()
            except Exception as e:
                log.error(f"  FAILED ({name}, {seed}): {e}")
                pbar.update(1)
                continue
            all_rows.extend(rows)
            df = pd.DataFrame(all_rows)
            df.to_parquet(_RUNS_PATH, index=False)
            save_cache()
            n, b = cache_stats()
            log.info(f"  ({name}, {seed}) done; saved {len(df)} rows; cache {n} entries, "
                     f"{b/1024:.0f} KiB; elapsed {(time.time()-t_start)/60:.1f} min")
            pbar.update(1)
    pbar.close()
    return pd.DataFrame(all_rows)


def main() -> None:
    df = run_all()
    log.info(f"Done. {len(df)} rows in {_RUNS_PATH}.")


if __name__ == "__main__":
    main()
