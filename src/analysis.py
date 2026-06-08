"""Figures and summary statistics for the paper.

Reads `results/runs.parquet` (from `src.experiments`) and `results/egt_predictions.parquet`
(from `src.egt`) and produces the figures referenced in `paper/main.tex`.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")  # headless backend so this can run over SSH / in CI
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import REGIMES, T_STEPS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

_PROJECT = Path(__file__).resolve().parent.parent
_RUNS = _PROJECT / "results" / "runs.parquet"
_EGT = _PROJECT / "results" / "egt_predictions.parquet"
_FIGURES = _PROJECT / "paper" / "figures"
_FIGURES.mkdir(parents=True, exist_ok=True)


# Stable ordering and labels for the regimes.
_REGIME_ORDER = [r.name for r in REGIMES]
_REGIME_LABEL = {
    "lenient": "Lenient",
    "baseline": "Baseline",
    "strict": "Strict",
    "fuzzy_policing": "Fuzzy policing",
    "peer_pressure": "Peer pressure (honor)",
}
_BRAIN_LABEL = {"math": "Math brain (imitation update)", "llm": "Park-style LLM agents"}
_BRAIN_COLOR = {"math": "#1f77b4", "llm": "#d62728"}


def load() -> Tuple[pd.DataFrame, pd.DataFrame]:
    runs = pd.read_parquet(_RUNS)
    egt = pd.read_parquet(_EGT)
    return runs, egt


# ---------- Figure 1: trajectories per regime, with seed band ----------

def fig_trajectories(runs: pd.DataFrame, egt: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, len(_REGIME_ORDER), figsize=(15, 3.2),
                             sharey=True, constrained_layout=True)
    for ax, regime in zip(axes, _REGIME_ORDER):
        sub = runs[runs.regime == regime]
        for brain in ("math", "llm"):
            b = sub[sub.brain == brain]
            # mean and band across seeds, by step
            stats = b.groupby("step")["x_H"].agg(["mean", "min", "max"]).reset_index()
            stats = stats[stats.step >= 0]
            ax.plot(stats.step, stats["mean"],
                    color=_BRAIN_COLOR[brain],
                    label=_BRAIN_LABEL[brain], linewidth=2)
            ax.fill_between(stats.step, stats["min"], stats["max"],
                            color=_BRAIN_COLOR[brain], alpha=0.15)
        # EGT analytical horizontal line (from x0=0.5 start)
        e = egt[egt.regime == regime].iloc[0]
        ax.axhline(e.x_from_mid, linestyle="--", color="black", alpha=0.5,
                   linewidth=1, label=f"EGT replicator x* = {e.x_from_mid:.2f}")
        ax.set_title(f"{_REGIME_LABEL[regime]}\n({e.dynamics_class})", fontsize=10)
        ax.set_xlabel("week (t)")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(r"cooperation fraction  $x_H$")
    # one legend at the bottom
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.10), frameon=False, fontsize=9)
    out = _FIGURES / "fig1_trajectories.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  → {out}")


# ---------- Figure 2: parity plot — EGT prediction vs simulated final x_H ----------

def fig_parity(runs: pd.DataFrame, egt: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.5), constrained_layout=True)
    final = (
        runs[runs.step == T_STEPS - 1]
        .groupby(["regime", "brain"])["x_H"].agg(["mean", "std"]).reset_index()
    )
    for brain, marker in (("math", "o"), ("llm", "s")):
        f = final[final.brain == brain]
        f = f.merge(egt[["regime", "x_from_mid"]], on="regime")
        ax.errorbar(f.x_from_mid, f["mean"], yerr=f["std"],
                    fmt=marker, color=_BRAIN_COLOR[brain],
                    label=_BRAIN_LABEL[brain], capsize=3, markersize=8)
        for _, row in f.iterrows():
            ax.annotate(_REGIME_LABEL[row.regime], (row.x_from_mid, row["mean"]),
                        xytext=(5, 5), textcoords="offset points", fontsize=7)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", alpha=0.5)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("EGT-predicted long-run $x_H^\\ast$ (replicator)")
    ax.set_ylabel(f"simulated $x_H$ at week {T_STEPS}")
    ax.set_title("Do simulations match EGT analytical predictions?")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)
    out = _FIGURES / "fig2_parity.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  → {out}")


# ---------- Figure 3: divergence highlight ----------

def fig_divergence(runs: pd.DataFrame, egt: pd.DataFrame) -> None:
    final = (
        runs[runs.step == T_STEPS - 1]
        .groupby(["regime", "brain"])["x_H"].mean().unstack("brain").reset_index()
    )
    final["divergence"] = (final["math"] - final["llm"]).abs()
    fig, ax = plt.subplots(figsize=(5.0, 3.5), constrained_layout=True)
    x = np.arange(len(_REGIME_ORDER))
    final = final.set_index("regime").reindex(_REGIME_ORDER).reset_index()
    ax.bar(x, final["divergence"], color="#666")
    ax.set_xticks(x)
    ax.set_xticklabels([_REGIME_LABEL[r] for r in final.regime], rotation=25, ha="right")
    ax.set_ylabel("|math brain $x_H$ − LLM brain $x_H$|  at $T$")
    ax.set_title("Where do LLM agents diverge from the math brain?")
    ax.grid(True, alpha=0.3, axis="y")
    out = _FIGURES / "fig3_divergence.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  → {out}")


# ---------- summary statistics table for the paper ----------

def write_summary_table(runs: pd.DataFrame, egt: pd.DataFrame) -> None:
    final = (
        runs[runs.step == T_STEPS - 1]
        .groupby(["regime", "brain"])["x_H"].agg(["mean", "std"]).reset_index()
    )
    final = final.pivot(index="regime", columns="brain", values=["mean", "std"])
    final.columns = [f"{a}_{b}" for a, b in final.columns]
    final = final.reset_index()
    summary = egt.merge(final, on="regime").set_index("regime").reindex(_REGIME_ORDER).reset_index()
    out = _PROJECT / "results" / "summary.csv"
    summary.to_csv(out, index=False)
    log.info(f"  → {out}")

    # LaTeX table snippet for the paper
    tex_lines = [
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Regime & Dynamics & EGT $x_H^\ast$ & Math sim & LLM sim & $|\Delta|$ \\",
        r"\midrule",
    ]
    for _, row in summary.iterrows():
        delta = abs(row["mean_math"] - row["mean_llm"])
        tex_lines.append(
            f"  {_REGIME_LABEL[row['regime']]} & "
            f"{row['dynamics_class']} & "
            f"{row['x_from_mid']:.2f} & "
            f"{row['mean_math']:.2f} $\\pm$ {row['std_math']:.2f} & "
            f"{row['mean_llm']:.2f} $\\pm$ {row['std_llm']:.2f} & "
            f"{delta:.2f} \\\\"
        )
    tex_lines += [r"\bottomrule", r"\end{tabular}"]
    tex_path = _PROJECT / "paper" / "tab_summary.tex"
    tex_path.write_text("\n".join(tex_lines))
    log.info(f"  → {tex_path}")


# ---------- Figure 4: network snapshot — where do cheaters cluster? ----------

def _replay_per_agent(regime_name: str, seed: int) -> dict:
    """Re-run one (regime, seed) using the populated cache; record per-agent
    action history for both brains. Cheap when cache is hot — no fresh LLM calls."""
    from src.brain_math import MathBrain
    from src.brain_llm import LLMBrain
    from src.config import REGIMES, T_STEPS
    from src.environment import ClassroomEnv

    regime = next(r for r in REGIMES if r.name == regime_name)
    env_math = ClassroomEnv(regime, seed=seed)
    env_llm = ClassroomEnv(regime, seed=seed)
    brain_math = MathBrain(env_math, x0=0.5, seed=seed)
    brain_llm = LLMBrain(env_llm, regime_name=regime_name, x0=0.5, seed=seed)
    history_math = []
    history_llm = []
    for t in range(T_STEPS):
        a_math = brain_math.act(t)
        r_math = env_math.step(a_math)
        for k in r_math: r_math[k].step = t
        brain_math.update(r_math)
        history_math.append(dict(a_math))

        a_llm = brain_llm.act(t)
        r_llm = env_llm.step(a_llm)
        for k in r_llm: r_llm[k].step = t
        brain_llm.update(r_llm)
        brain_llm.maybe_reflect(t)
        history_llm.append(dict(a_llm))
    return dict(graph=env_math.graph, math=history_math, llm=history_llm,
                students=brain_llm.students)


def fig_network(regime_name: str = "lenient", seed: int = 0) -> None:
    """Side-by-side: math brain final state vs LLM brain final state on the graph,
    so the reader can see clustering (or its absence)."""
    import networkx as nx

    rep = _replay_per_agent(regime_name, seed)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), constrained_layout=True)
    pos = nx.spring_layout(rep["graph"], seed=42)

    for ax, brain_key, title in (
        (axes[0], "math", "Math brain (imitation update)"),
        (axes[1], "llm", "Park-style LLM agents"),
    ):
        final = rep[brain_key][-1]
        colors = ["#1f77b4" if final[i] == "H" else "#d62728" for i in rep["graph"].nodes()]
        nx.draw(
            rep["graph"], pos, ax=ax,
            node_color=colors, node_size=240, edge_color="#bbbbbb", width=0.8,
            with_labels=True, font_size=7, font_color="white",
        )
        n_h = sum(1 for v in final.values() if v == "H")
        ax.set_title(f"{title}\n{n_h}/25 honest", fontsize=10)
    fig.suptitle(f"Final-week strategies — {_REGIME_LABEL[regime_name]} (seed {seed})", fontsize=11)
    out = _FIGURES / "fig4_network.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  → {out}")


def main() -> None:
    runs, egt = load()
    log.info(f"Loaded {len(runs)} run rows, {len(egt)} regimes.")
    fig_trajectories(runs, egt)
    fig_parity(runs, egt)
    fig_divergence(runs, egt)
    # Pick the regime with the largest math/llm divergence for the network figure.
    final = runs[runs.step == T_STEPS - 1].groupby(["regime", "brain"])["x_H"].mean().unstack("brain")
    div_regime = (final["math"] - final["llm"]).abs().idxmax()
    log.info(f"  using '{div_regime}' for network snapshot (largest |math - llm|)")
    fig_network(regime_name=str(div_regime), seed=0)
    write_summary_table(runs, egt)


if __name__ == "__main__":
    main()
