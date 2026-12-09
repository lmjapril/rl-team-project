"""Validate and visualize a completed observation experiment without training or test evaluation."""

import argparse
from collections import defaultdict
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean, median, pstdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dqn_common import load_split, write_json
from scripts.evaluate_observation import selected_runs, validation_rows
from scripts.evaluate_static import write_csv
from scripts.export_qualitative import pyplot
from scripts.run_current_6000 import split_digest


def analyze(run, output=None):
    experiment = json.loads((run / "experiment.json").read_text(encoding="utf-8"))
    if experiment.get("experiment_type") not in ("observation_ablation", "training_ablation"):
        raise ValueError("Expected an observation or training ablation experiment")
    if split_digest("validation") != experiment["dataset_digests"]["validation"]:
        raise ValueError("Validation data differs from frozen experiment")
    instances = load_split("validation")
    selections = selected_runs(run, experiment)
    saved = json.loads((run / "comparison/validation/summary.json").read_text(encoding="utf-8"))
    seeds, budget = experiment["config"]["seeds"], experiment["config"]["episodes"]
    baseline_variant, target_variant = experiment["config"]["variants"]
    variants = (baseline_variant, target_variant)
    costs, curves = defaultdict(dict), defaultdict(dict)
    grouped = defaultdict(lambda: defaultdict(list))
    for selection in selections:
        variant, seed = selection["variant"], selection["seed"]
        rows = validation_rows(selection, instances)
        costs[variant][seed] = {int(row["instance_id"]): int(row["total_weighted_tardiness"]) for row in rows}
        for row in rows:
            for key in ("tau", "r", "eta"):
                grouped[(key, row[key])][variant].append(int(row["total_weighted_tardiness"]))
            grouped[("condition", row["tau"], row["r"], row["eta"])][variant].append(int(row["total_weighted_tardiness"]))
        with (Path(selection["checkpoint_path"]).parent / "training.csv").open(newline="", encoding="utf-8") as stream:
            checkpoints = {int(row["episode"]): float(row["validation_mean_cost"])
                           for row in csv.DictReader(stream) if row["validation_mean_cost"] and int(row["episode"]) <= budget}
        curves[variant][seed] = checkpoints
    means, per_seed, pairs, groups, learning = [], [], [], [], []
    for variant in variants:
        values = [mean(costs[variant][seed].values()) for seed in seeds]
        row = {"variant": variant, "mean_cost": mean(values), "seed_population_std": pstdev(values)}
        reference = next(value for value in saved["means"] if value["variant"] == variant)
        if not isclose(row["mean_cost"], reference["mean_cost"], abs_tol=1e-7):
            raise ValueError("Recomputed costs disagree with saved experiment summary")
        means.append(row)
    for seed in seeds:
        a, b = (mean(costs[variant][seed].values()) for variant in variants)
        per_seed.append({"seed": seed, f"{baseline_variant}_mean_cost": a, f"{target_variant}_mean_cost": b,
                         "reduction_pct": 100 * (a - b) / a})
    for item in instances:
        a, b = (mean(costs[variant][seed][item.instance_id] for seed in seeds) for variant in variants)
        pairs.append({"instance_id": item.instance_id, f"{baseline_variant}_cost": a, f"{target_variant}_cost": b,
                      "cost_difference": b - a})
    for key, values in sorted(grouped.items()):
        a, b = mean(values[baseline_variant]), mean(values[target_variant])
        groups.append({"group": "/".join(key), f"{baseline_variant}_mean_cost": a, f"{target_variant}_mean_cost": b,
                       "cost_difference": b - a, "reduction_pct": 100 * (a - b) / a if a else None,
                       "instance_count": len(values[baseline_variant]) // len(seeds)})
    for variant in variants:
        for episode in curves[variant][seeds[0]]:
            endpoints = [curves[variant][seed][episode] for seed in seeds]
            bests = [min(value for step, value in curves[variant][seed].items() if step <= episode) for seed in seeds]
            learning.append({"variant": variant, "episode": episode, "endpoint_mean_cost": mean(endpoints),
                             "endpoint_seed_population_std": pstdev(endpoints), "best_mean_cost": mean(bests)})
    deltas = [row["cost_difference"] for row in pairs]
    a, b = means[0]["mean_cost"], means[1]["mean_cost"]
    summary = {
        "split": "validation", "instance_count": len(instances), "seeds": seeds, "budget": budget,
        "baseline_variant": baseline_variant, "target_variant": target_variant,
        "experiment_type": experiment["experiment_type"],
        "variant_labels": experiment.get("variant_labels", {"summary": "DQN\n8 features", "recommended": "DQN\n28 features"}),
        "means": means, "reduction_pct": 100 * (a - b) / a,
        "std_reduction_pct": (100 * (1 - means[1]["seed_population_std"] / means[0]["seed_population_std"])
                              if means[0]["seed_population_std"] else None),
        "paired_after_seed_average": {"wins": sum(value < 0 for value in deltas), "ties": deltas.count(0),
                                      "losses": sum(value > 0 for value in deltas), "median_cost_difference": median(deltas)},
        "baseline_costs": saved["baseline_costs"], "per_seed": per_seed,
        "gap_vs_baselines_pct": {name: 100 * (b / value - 1) for name, value in saved["baseline_costs"].items()},
        "parameter_counts": experiment["parameter_counts"],
        "limitations": ("Validation used for checkpoint selection; few seeds; official data not evaluated here. "
                        + ("Input expansion also increases parameter count." if experiment["experiment_type"] == "observation_ablation"
                           else "One training setting changed; model architecture and observations are fixed.")),
    }
    output = output or run / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "analysis.json", summary)
    write_csv(output / "condition_analysis.csv", groups)
    write_csv(output / "learning_curves.csv", learning)
    write_csv(output / "paired_instances.csv", pairs)
    render(output, summary, per_seed, groups, learning)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Figures: {output}", flush=True)
    return output


def render(output, summary, per_seed, groups, learning):
    plt = pyplot()
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none", "pdf.fonttype": 42})
    blue, orange, green, gray = "#2166ac", "#df7b20", "#25825b", "#727b89"
    baseline, target = summary["baseline_variant"], summary["target_variant"]
    labels = summary["variant_labels"]
    base_label, target_label = labels[baseline], labels[target]
    prefix = "observation" if summary["experiment_type"] == "observation_ablation" else "training"
    formatter = FuncFormatter(lambda value, _: f"{value / 1000:,.0f}k")

    def save(fig, name):
        for extension in ("png", "svg", "pdf"):
            fig.savefig(output / f"{name}.{extension}", dpi=210, bbox_inches="tight")
        plt.close(fig)

    fig, (ax, seed_ax) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.15, 1]})
    values = [row["mean_cost"] for row in summary["means"]] + [summary["baseline_costs"][name] for name in ("static_current", "atcs")]
    bars = ax.bar(range(4), values, yerr=[row["seed_population_std"] for row in summary["means"]] + [0, 0],
                  color=[blue, orange, gray, green], capsize=5, width=.65)
    ax.bar_label(bars, labels=[f"{value:,.0f}" for value in values], padding=10, fontsize=10)
    ax.set_xticks(range(4), [base_label, target_label, "Static\nCurrent", "ATCS"])
    ax.set(ylabel="Mean total weighted tardiness (lower is better)", ylim=(0, max(values) * 1.24),
           title=f"Best validation-selected models\nTarget vs baseline cost reduction: {summary['reduction_pct']:+.2f}%")
    ax.yaxis.set_major_formatter(formatter)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.18)
    seed_values = [row[key] for row in per_seed for key in (f"{baseline}_mean_cost", f"{target}_mean_cost")]
    seed_span = max(max(seed_values) - min(seed_values), 1)
    for index, row in enumerate(per_seed):
        a, b = row[f"{baseline}_mean_cost"], row[f"{target}_mean_cost"]
        seed_ax.plot([index - .13, index + .13], [a, b], color=gray, linewidth=1.4)
        seed_ax.scatter(index - .13, a, color=blue, s=60, zorder=3)
        seed_ax.scatter(index + .13, b, color=orange, s=60, zorder=3)
        seed_ax.annotate(f"{a:,.0f}", (index - .13, a), xytext=(-8, 8), textcoords="offset points", ha="right", fontsize=9)
        seed_ax.annotate(f"{b:,.0f}", (index + .13, b), xytext=(8, -12), textcoords="offset points", ha="left", fontsize=9)
        seed_ax.text(index, max(a, b) + seed_span * .24, f"{row['reduction_pct']:+.2f}% reduction", ha="center", fontsize=9,
                     color=green if row["reduction_pct"] > 0 else "#bd3535")
    seed_ax.set_xticks(range(len(per_seed)), [f"Seed {row['seed']}" for row in per_seed])
    seed_ax.set(xlim=(-.65, len(per_seed) - .35), ylim=(min(seed_values) - seed_span * .5, max(seed_values) + seed_span * .65),
                title="Same-seed paired comparison\nPositive reduction means improvement")
    seed_ax.yaxis.set_major_formatter(formatter)
    seed_ax.grid(axis="y", alpha=.18)
    seed_ax.legend(handles=[Line2D([], [], color=blue, marker="o", linestyle="", label=base_label.replace("\n", " ")),
                            Line2D([], [], color=orange, marker="o", linestyle="", label=target_label.replace("\n", " "))], loc="lower left")
    fig.suptitle(f"Current DQN {prefix} experiment | {summary['instance_count']} validation instances | {summary['budget']:,} episodes", fontsize=13)
    fig.text(.5, .02, f"DQN error bars: population std across {len(summary['seeds'])} seed means. These are validation-selection results, not official test results.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, .93), w_pad=3)
    save(fig, f"{prefix}_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for variant, color, label in ((baseline, blue, base_label.replace("\n", " ")),
                                  (target, orange, target_label.replace("\n", " "))):
        rows = [row for row in learning if row["variant"] == variant]
        x = [row["episode"] for row in rows]
        y = [row["endpoint_mean_cost"] for row in rows]
        deviation = [row["endpoint_seed_population_std"] for row in rows]
        axes[0].plot(x, y, color=color, marker="o", markersize=3, label=label)
        axes[0].fill_between(x, [a - b for a, b in zip(y, deviation)], [a + b for a, b in zip(y, deviation)], color=color, alpha=.1)
        axes[1].plot(x, [row["best_mean_cost"] for row in rows], color=color, linewidth=2, label=label)
    for ax in axes:
        ax.axhline(summary["baseline_costs"]["static_current"], color=gray, linestyle="--", label="Static Current")
        ax.axhline(summary["baseline_costs"]["atcs"], color=green, linestyle=":", label="ATCS")
        ax.set_xlabel("Training episodes")
        ax.yaxis.set_major_formatter(formatter)
        ax.grid(alpha=.15)
        ax.legend(fontsize=9)
    axes[0].set(title="Exact checkpoint means (band: across-seed std)", ylabel="Mean total weighted tardiness")
    axes[1].set_title("Best checkpoint selected up to each episode")
    fig.suptitle(f"{base_label.replace(chr(10), ' ')} vs {target_label.replace(chr(10), ' ')} | same data and budget")
    fig.tight_layout()
    save(fig, f"{prefix}_learning_curves")

    conditions = [row for row in groups if row["group"].startswith("condition/")]
    mapping = {tuple(row["group"].split("/")[1:]): row["reduction_pct"] for row in conditions}
    rows = [(tau, eta) for tau in ("0.3", "0.6", "0.9") for eta in ("0.25", "0.75")]
    rs = ("0.25", "0.75")
    matrix = [[mapping[tau, r, eta] for r in rs] for tau, eta in rows]
    limit = max(abs(value) for row in matrix for value in row) or 1
    fig, ax = plt.subplots(figsize=(8, 6))
    visual = ax.imshow(matrix, cmap="RdYlGn", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), aspect="auto")
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:+.2f}%", ha="center", va="center", fontsize=12)
    ax.set_xticks(range(2), [f"R = {r}" for r in rs])
    ax.set_yticks(range(6), [f"tau = {tau}, eta = {eta}" for tau, eta in rows])
    ax.set_title(f"{target_label.replace(chr(10), ' ')} cost reduction vs {base_label.replace(chr(10), ' ')}\n"
                 "20 validation instances per condition; seed means averaged")
    fig.colorbar(visual, ax=ax, label="Cost reduction (%) | positive is better")
    fig.tight_layout()
    save(fig, f"{prefix}_condition_effects")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "results/dqn/current_observation_3600_gpu4")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        analyze(args.run.resolve(), args.output)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"Cannot analyze observations: {error}\n")


if __name__ == "__main__":
    main()
