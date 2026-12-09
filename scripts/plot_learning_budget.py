"""Plot saved validation results and the matched seed-42 GitHub CPU reference; no training."""

import argparse
import csv
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, pstdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.analyze_decision_regret import EPISODES, MODEL_SEED
from scripts.dqn_common import write_json
from scripts.evaluate_final_wtsds import REFERENCES
from scripts.evaluate_static import write_csv
from scripts.export_qualitative import pyplot


def collect(run):
    experiment = json.loads((run / "experiment.json").read_text(encoding="utf-8"))
    config = experiment["config"]
    if config["mode"] != "current" or experiment.get("experiment_type") == "observation_ablation":
        raise ValueError("Use the original 8-feature Current learning-budget experiment")
    budgets, seeds = config["budgets"], config["seeds"]
    if MODEL_SEED not in seeds:
        raise ValueError("The matched GitHub comparison requires seed 42")
    logged = {}
    for seed in seeds:
        folder = run / f"seed_{seed}"
        metadata = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if metadata.get("observation", "summary") != "summary":
            raise ValueError("Expected the original 8-feature observations")
        with (folder / "training.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if ([int(row["episode"]) for row in rows] != list(range(1, len(rows) + 1))
                or len(rows) < max(budgets)):
            raise ValueError(f"{folder}: incomplete or non-contiguous training log")
        scores = {int(row["episode"]): float(row["validation_mean_cost"])
                  for row in rows if row["validation_mean_cost"]}
        if (list(scores) != list(range(config["validation_interval"], config["episodes"] + 1,
                                       config["validation_interval"]))
                or any(not isfinite(cost) or cost < 0 for cost in scores.values())):
            raise ValueError(f"{folder}: unexpected validation checkpoints")
        logged[seed] = scores
    per_seed, curve = [], []
    for episode in logged[seeds[0]]:
        endpoints, bests = [], []
        for seed in seeds:
            cost = logged[seed][episode]
            best, selected_episode = min((value, checkpoint) for checkpoint, value in logged[seed].items()
                                         if checkpoint <= episode)
            endpoints.append(cost)
            bests.append(best)
            per_seed.append({"seed": seed, "episode": episode, "endpoint_cost": cost,
                             "best_so_far_cost": best, "selected_episode": selected_episode})
        curve.append({"episode": episode, "endpoint_mean_cost": mean(endpoints),
                      "endpoint_seed_population_std": pstdev(endpoints), "best_mean_cost": mean(bests),
                      "best_seed_population_std": pstdev(bests)})
    with (run / "comparison/validation/budget_summary.csv").open(newline="", encoding="utf-8") as stream:
        saved = {int(row["budget"]): row for row in csv.DictReader(stream)}
    for row in curve:
        if row["episode"] in budgets:
            reference = saved[row["episode"]]
            if (reference["split"] != "validation" or int(reference["seed_count"]) != len(seeds)
                    or not isclose(row["best_mean_cost"], float(reference["mean_cost"]), abs_tol=1e-7)):
                raise ValueError("Recomputed learning-budget results differ from the saved validation summary")
    budget_rows = [row for row in curve if row["episode"] in budgets]
    github = [{"experiment": "GitHub CPU", "seed": MODEL_SEED, "budget": 1200,
               "selected_episode": EPISODES["current"], "best_validation_cost": REFERENCES["current"]}]
    github.extend({"experiment": "Current GPU", "seed": MODEL_SEED, "budget": row["episode"],
                   "selected_episode": row["selected_episode"], "best_validation_cost": row["best_so_far_cost"]}
                  for row in per_seed if row["seed"] == MODEL_SEED and row["episode"] in budgets)
    return experiment, budget_rows, curve, per_seed, github, saved[budgets[0]]


def save(fig, output, name, plt):
    for extension in ("png", "svg", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot(run, output=None):
    experiment, budgets, curve, per_seed, github, baseline = collect(run)
    output = output or run / "comparison/validation/figures"
    output.mkdir(parents=True, exist_ok=True)
    plt = pyplot()
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    blue, orange, green, gray = "#2166ac", "#df7b20", "#25825b", "#727b89"
    static, atcs = float(baseline["static_current_mean_cost"]), float(baseline["atcs_mean_cost"])
    instances = int(baseline["instance_count"])
    seeds = experiment["config"]["seeds"]
    formatter = FuncFormatter(lambda value, _: f"{value / 1000:,.0f}k")
    fig, (ax, matched) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1.2, 1]})
    x = [row["episode"] for row in budgets]
    ax.errorbar(x, [row["endpoint_mean_cost"] for row in budgets],
                yerr=[row["endpoint_seed_population_std"] for row in budgets], marker="o", color=blue,
                linewidth=2, capsize=5, label="Model at exact episode")
    ax.errorbar(x, [row["best_mean_cost"] for row in budgets],
                yerr=[row["best_seed_population_std"] for row in budgets], marker="s", color=orange,
                linewidth=2, capsize=5, label="Best model selected up to episode")
    ax.axhline(static, color=gray, linestyle="--", label=f"Static Current: {static:,.0f}")
    ax.axhline(atcs, color=green, linestyle=":", linewidth=2, label=f"ATCS: {atcs:,.0f}")
    for row in budgets:
        ax.annotate(f"{row['endpoint_mean_cost']:,.0f}",
                    (row["episode"], row["endpoint_mean_cost"] + row["endpoint_seed_population_std"]),
                    xytext=(0, 7), textcoords="offset points", ha="center", color=blue, fontsize=9)
        ax.annotate(f"{row['best_mean_cost']:,.0f}",
                    (row["episode"], row["best_mean_cost"] + row["best_seed_population_std"]),
                    xytext=(0, 6), textcoords="offset points", ha="center", color=orange, fontsize=9)
    ax.set_xticks(x, [f"{value:,}" for value in x])
    ax.set(xlabel="Training episodes", ylabel="Mean total weighted tardiness (lower is better)",
           title=f"A. Learning budget on the same GPU\nMean across seeds {', '.join(map(str, seeds))}")
    ax.set_xlim(min(x) - 700, max(x) + 700)
    top = max(row["endpoint_mean_cost"] + row["endpoint_seed_population_std"] for row in budgets)
    ax.set_ylim(min(atcs, static) * .9, top * 1.12)
    ax.yaxis.set_major_formatter(formatter)
    ax.grid(axis="y", alpha=.18)
    ax.legend(loc="upper left", fontsize=8.5, framealpha=.95)
    values = [row["best_validation_cost"] for row in github]
    bars = matched.bar(range(len(github)), values, color=[gray] + [blue] * (len(github) - 1), width=.62)
    matched.bar_label(bars, labels=[f"{value:,.2f}" for value in values], padding=5, fontsize=9)
    matched.set_xticks(range(len(github)), [f"{'GitHub CPU' if i == 0 else 'GPU'}\n{row['budget']:,} episodes"
                                           for i, row in enumerate(github)], fontsize=9)
    matched.set(ylabel="Mean total weighted tardiness (lower is better)",
                title=f"B. GitHub vs current run: seed {MODEL_SEED} only\nBest validation-selected model")
    matched.set_ylim(0, max(values) * 1.38)
    matched.yaxis.set_major_formatter(formatter)
    matched.grid(axis="y", alpha=.18)
    matched.set_axisbelow(True)
    difference = 100 * (values[-1] - values[0]) / values[0]
    matched.text(.5, .91, f"GPU best vs GitHub CPU: {difference:+.2f}% cost", transform=matched.transAxes,
                 ha="center", fontsize=11, color=blue)
    fig.suptitle(f"Current DQN (8 features) | Same {instances} validation instances", fontsize=15)
    fig.text(.5, .065, "Panel A error bars: population standard deviation across training-seed means (not instance variation or confidence intervals).",
             ha="center", fontsize=8.5)
    fig.text(.5, .025, f"Panel B: GitHub CPU / PyTorch 2.10.0 vs GPU / {experiment['hardware']['torch_version']}; environment also changed. Official test results are excluded.",
             ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, .12, 1, .94), w_pad=3)
    save(fig, output, "learning_budget_comparison", plt)

    fig, ax = plt.subplots(figsize=(11, 5.8))
    x = [row["episode"] for row in curve]
    endpoints = [row["endpoint_mean_cost"] for row in curve]
    deviation = [row["endpoint_seed_population_std"] for row in curve]
    ax.fill_between(x, [a - b for a, b in zip(endpoints, deviation)],
                    [a + b for a, b in zip(endpoints, deviation)], color=blue, alpha=.12,
                    label="Across-seed population std")
    ax.plot(x, endpoints, color=blue, marker="o", markersize=3, label="Exact checkpoint: seed mean")
    ax.plot(x, [row["best_mean_cost"] for row in curve], color=orange, linewidth=2,
            label="Best-so-far checkpoint: seed mean")
    ax.axhline(static, color=gray, linestyle="--", label="Static Current")
    ax.axhline(atcs, color=green, linestyle=":", linewidth=2, label="ATCS")
    ax.set(xlabel="Training episodes", ylabel="Mean total weighted tardiness (lower is better)",
           title=f"Current DQN validation curve | {instances} instances, {len(seeds)} seeds, every 200 episodes")
    ax.yaxis.set_major_formatter(formatter)
    ax.grid(alpha=.15)
    ax.legend(fontsize=9)
    fig.tight_layout()
    save(fig, output, "validation_learning_curve", plt)
    write_csv(output / "budget_comparison.csv", budgets)
    write_csv(output / "checkpoint_means.csv", curve)
    write_csv(output / "checkpoint_per_seed.csv", per_seed)
    write_csv(output / "github_seed42_comparison.csv", github)
    write_json(output / "plot_sources.json", {
        "run": str(run), "split": "validation", "instance_count": instances, "seeds": seeds,
        "github_reference": {"seed": MODEL_SEED, "mean_cost": REFERENCES["current"],
                             "source": "scripts/evaluate_final_wtsds.py: REFERENCES['current']",
                             "scope": "Recorded CPU validation reference, not a new replay; historical three-seed validation mean unavailable."},
        "error_bars": "Population standard deviation across per-seed validation means.",
        "hardware": experiment["hardware"],
    })
    print(f"Comparison: {output / 'learning_budget_comparison.png'}")
    print(f"Full curve: {output / 'validation_learning_curve.png'}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "results/dqn/current_6000_gpu4")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        plot(args.run.resolve(), args.output)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"Cannot plot learning budgets: {error}\n")


if __name__ == "__main__":
    main()
