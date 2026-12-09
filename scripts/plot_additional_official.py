"""Plot the official results without loading models or evaluating more instances."""

import argparse
import json
from pathlib import Path


def plot(output, summary=None, plan=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = summary or json.loads((output / "summary.json").read_text(encoding="utf-8"))
    plan = plan or json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    folder = output / "figures"
    folder.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        for extension in ("png", "svg", "pdf"):
            fig.savefig(folder / f"{name}.{extension}", dpi=180, bbox_inches="tight")
        plt.close(fig)

    means = summary["means"]
    fig, ax = plt.subplots(figsize=(12, 5.5), layout="constrained")
    colors = ["#2466a7", "#e58722", "#bb4d82", "#6b61aa", "#777f8d", "#25875e"]
    bars = ax.bar(range(len(means)), [row["mean_cost"] for row in means], color=colors)
    for index, (bar, row) in enumerate(zip(bars, means)):
        if row["seed_population_std"] is not None:
            ax.errorbar(index, row["mean_cost"], yerr=row["seed_population_std"], color="black", capsize=4)
        ax.annotate(f"{row['mean_cost']:,.0f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 15), textcoords="offset points", ha="center", fontsize=10)
    ax.set_xticks(range(len(means)), [plan["labels"][row["variant"]] for row in means], fontsize=9)
    ax.set_ylabel("Mean total weighted tardiness (lower is better)")
    ax.set_title(f"Official test: {summary['instance_count']} instances | checkpoints selected on validation")
    ax.set_ylim(0, max(row["mean_cost"] + (row["seed_population_std"] or 0) for row in means) * 1.14 or 1)
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    save(fig, "official_comparison")

    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    for selection, label in (("endpoint", "Model at exact episode"), ("best", "Best model selected on validation up to episode")):
        rows = [row for row in summary["learning_budgets"] if row["selection"] == selection]
        ax.errorbar([row["budget"] for row in rows], [row["mean_cost"] for row in rows],
                    yerr=[row["seed_population_std"] for row in rows], marker="o", capsize=5, label=label)
    for name, style in (("static_current", "--"), ("atcs", ":")):
        cost = next(row["mean_cost"] for row in means if row["variant"] == name)
        ax.axhline(cost, linestyle=style, label=plan["labels"][name])
    ax.set_xticks(sorted({row["budget"] for row in summary["learning_budgets"]}))
    ax.set_xlabel("Training episodes")
    ax.set_ylabel("Mean total weighted tardiness (lower is better)")
    ax.set_title("8-feature DQN learning budgets | official test, not checkpoint selection")
    ax.legend(fontsize=9)
    ax.grid(alpha=.2)
    save(fig, "official_learning_budget")

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    effects = summary["effects"]
    x = list(range(len(effects)))
    ax.bar([i - .18 for i in x], [row["validation_reduction_pct"] for row in effects], width=.36, label="Validation (selection data)")
    ax.bar([i + .18 for i in x], [row["official_reduction_pct"] for row in effects], width=.36, label="Official test")
    ax.set_xticks(x, ["8 to 28 features", "Lower learning rate", "Double DQN"])
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_ylabel("Cost reduction vs each experiment's control (%)")
    ax.set_title("Does the validation improvement transfer to official test instances?")
    ax.legend()
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    save(fig, "validation_vs_official_effects")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    plot(args.run.resolve())


if __name__ == "__main__":
    main()
