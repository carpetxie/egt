"""Replay one (regime, seed) using only the populated LLM cache and log every
prompt/response pair with caller context.

Run:
    cd /Users/jeffreyxie/Desktop/EGT && uv run python tools/replay_trace.py \
        --regime lenient --seed 0 --out results/trace_lenient_seed0.jsonl

Safety: monkey-patches _raw_chat to raise — guarantees zero API calls.
"""
from __future__ import annotations
import argparse, json, sys, os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("XAI_API_KEY", "cache-only-mode")

from src import llm_client
from src.brain_llm import LLMBrain
from src.environment import ClassroomEnv
from src.config import REGIMES, T_STEPS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", default="lenient")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/trace.jsonl")
    args = ap.parse_args()

    log: list[dict] = []
    ctx = {"kind": None, "step": None}

    def _no_api(*a, **k):
        raise RuntimeError("cache miss — refusing to call API in replay mode")
    llm_client._raw_chat = _no_api

    orig_pchat = llm_client.parallel_chat
    def patched_pchat(jobs, max_workers=None):
        responses = orig_pchat(jobs) if max_workers is None else orig_pchat(jobs, max_workers)
        for sid, (system, user, _mt) in enumerate(jobs):
            log.append({
                "student_id": sid,
                "kind": ctx["kind"],
                "step": ctx["step"],
                "system": system,
                "user": user,
                "response": responses[sid],
            })
        return responses
    llm_client.parallel_chat = patched_pchat
    import src.brain_llm as bl
    bl.parallel_chat = patched_pchat

    regime = next(r for r in REGIMES if r.name == args.regime)
    env = ClassroomEnv(regime, seed=args.seed)
    brain = LLMBrain(env, regime_name=args.regime, x0=0.5, seed=args.seed)

    for t in range(T_STEPS):
        ctx["kind"], ctx["step"] = "decide", t
        a = brain.act(t)
        r = env.step(a)
        for k in r: r[k].step = t
        brain.update(r)
        ctx["kind"], ctx["step"] = "reflect", t
        brain.maybe_reflect(t)

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for row in log:
            f.write(json.dumps(row) + "\n")

    n, _ = llm_client.cache_stats()
    print(f"cache entries: {n}")
    print(f"logged calls : {len(log)}")
    print(f"wrote        : {out_path}")


if __name__ == "__main__":
    main()
