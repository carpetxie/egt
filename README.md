# Cheat or Integrity: An Agentic Simulation of Evolutionary Game Theory

This repo holds the code and results for my project on student AI use in the
classroom. I model the choice between working honestly (`H`) and using AI
covertly (`C`) as a two-strategy evolutionary game on a small-world friendship
graph, and then I run that exact same classroom two different ways:

- **Math brain** — replicator dynamics plus a payoff-weighted imitation rule.
  Pure equations, no language model.
- **LLM brain** — a population of Park-style generative agents. Each student is
  a persona that reasons in natural language and never gets to see the payoff
  matrix.

I sweep both brains across five enforcement regimes (lenient, baseline, strict,
fuzzy policing, and peer pressure) and look at where the two agree and where
they pull apart. The full write-up is in `paper/main.pdf`.

## What's in here

- `src/` — all the code: the shared classroom environment, the analytical EGT
  baseline, the two brains, the experiment runner, and the analysis/plotting.
- `results/` — saved outputs (run tables, EGT predictions, summary table).
- `paper/` — the manuscript, bibliography, and the figures it pulls in.
- `tools/` — a small script for replaying a cached agent trace.

## Setup

You need **Python 3.11+** and [uv](https://github.com/astral-sh/uv). To run the
LLM brain you also need an xAI API key.

1. Install the dependencies:

   ```bash
   make setup        # runs `uv sync` against pyproject.toml
   ```

2. Only if you want to run the live agents, put your key in a `.env` file at the
   repo root:

   ```bash
   XAI_API_KEY=your_key_here
   ```

   The math brain and the figures don't need a key — only the live simulation
   does.

## Replicating the results

Everything is wired through the Makefile.

If you just want the figures and the paper from the results I already saved,
that's the fast path (no API key needed):

```bash
make analyze      # regenerate all four figures into paper/figures/
make paper        # build paper/main.pdf
```

If you want to reproduce the numbers from scratch:

```bash
make theory       # analytical EGT predictions for all 5 regimes (no API calls)
make sim          # the full sweep — 5 regimes x 5 seeds x 25 agents x 15 weeks
make analyze      # rebuild the figures from the fresh results
make paper        # rebuild the PDF
```

Or run the whole thing end to end:

```bash
make all
```

A couple of things worth knowing:

- `make sim` is the expensive step — it's roughly 12,000 LLM calls. Responses
  are cached as it runs, so if it crashes or you stop it partway, re-running
  picks up where it left off instead of paying for the same calls again.
- I use multiple seeds (5 by default) because finite-population runs genuinely
  vary, especially in the bistable fuzzy-policing regime.
- `make env-test` runs a one-step smoke test of the environment if you just want
  to check things are wired up.

To wipe generated files:

```bash
make clean
```

## What to look at

- `results/runs.parquet` — per-step honesty fraction for every regime, seed, and
  brain.
- `results/summary.csv` — the final-week summary table used in the paper.
- `paper/figures/fig1_trajectories.pdf` … `fig4_network.pdf` — the four figures.
- `paper/main.pdf` — the paper itself.

## Tooling note

The simulation talks to xAI's Grok (`grok-3-mini`) through an OpenAI-compatible
client. If you want to swap in a different backend, that all lives in
`src/llm_client.py`.
