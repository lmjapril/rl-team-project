"""Export real checkpoint case studies without training or changing model selection."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from html import escape
import json
import os
from pathlib import Path
from statistics import mean
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.dqn_common import load_split, rollout, write_json
from scripts.evaluate_learning_budget import select_budget
from scripts.evaluate_static import write_csv
from scripts.run_current_6000 import configure_gpu, split_digest
from src.dispatch_rules import atcs
from src.qualitative import common_suffix, ranked_cases, schedule_rows, trace_policy
from src.simulator import evaluate_sequence
from src.static_rules import WEIGHTS, static_sequence

ACTION_NAMES = ("Balanced", "Urgency", "Setup", "Importance / duration", "Urgency + setup")
ACTION_COLORS = ("#64748b", "#db6a29", "#00897b", "#7c3aed", "#c02666")
POLICY_COLORS = ("#526171", "#171e29", "#1966c0", "#d16517", "#773bb3")


def model_policy(model):
    import torch

    device = next(model.parameters()).device

    def choose(observation):
        with torch.inference_mode():
            values = model(torch.tensor(observation, dtype=torch.float32, device=device))
            return int(values.argmax()), tuple(values.tolist())

    choose.observation = model.observation
    return choose


def load_observation_policies(run, experiment, seed, choice, device, instances, split):
    import torch
    from scripts.evaluate_observation import selected_runs
    from src.dqn import checkpoint_algorithm, checkpoint_observation, load_checkpoint

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    policies, checkpoints, cached = {}, [], {}
    labels = {"static_current": "Static Current (ID 2)", "atcs": "ATCS"}
    for selection in selected_runs(run, experiment, seeds=[seed]):
        name = selection["variant"]
        path = Path(selection["checkpoint_path"])
        if choice == "endpoint":
            path = path.parent / f"episode_{selection['budget']:04d}.pt"
        model, metadata = load_checkpoint(path, device)
        episode = metadata["episodes"]
        if (checkpoint_observation(metadata) != selection["observation"] or metadata["seed"] != seed
                or checkpoint_algorithm(metadata) != selection["algorithm"]
                or metadata["hyperparameters"] != selection["hyperparameters"]
                or (choice == "endpoint" and episode != selection["budget"])):
            raise ValueError("Observation case-study checkpoint differs from experiment settings")
        policies[name] = model_policy(model)
        label = experiment.get("variant_labels", {}).get(name, f"DQN {selection['observation_size']} features")
        labels[name] = f"{label.replace(chr(10), ' ')} ({choice} @ {episode:,})"
        checkpoints.append({"policy": name, "budget": selection["budget"], "selected_episode": episode,
                            "validation_mean_cost": metadata["validation_mean_cost"], "path": str(path),
                            "sha256": sha256(path.read_bytes()).hexdigest()})
        if split == "validation":
            cached[name] = cached_validation(path.parent, episode, {item.instance_id for item in instances},
                                             metadata["validation_mean_cost"])
    return policies, checkpoints, cached, labels


def cached_validation(folder, episode, instance_ids, expected_cost):
    with (folder / f"validation_{episode:04d}.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {int(row["instance_id"]): row for row in rows}
    if len(rows) != len(instance_ids) or set(by_id) != instance_ids:
        raise ValueError("Cached validation instance coverage differs")
    if mean(int(row["total_weighted_tardiness"]) for row in rows) != expected_cost:
        raise ValueError("Cached validation costs differ from checkpoint selection")
    return by_id


def load_policies(run, experiment, seed, budgets, choice, device, instances, split):
    import torch
    from src.dqn import load_checkpoint

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    folder = run / f"seed_{seed}"
    config = experiment["config"]
    if seed not in config["seeds"] or any(budget not in config["budgets"] for budget in budgets):
        raise ValueError("Seed and budgets must belong to the frozen experiment configuration")
    policies, checkpoints, cached, labels = {}, [], {}, {
        "static_current": "Static Current (ID 2)", "atcs": "ATCS",
    }
    for budget in budgets:
        if choice == "best":
            path, episode, validation_cost = select_budget(folder, budget, config["validation_interval"])
        else:
            path, episode, validation_cost = folder / f"episode_{budget:04d}.pt", budget, None
        model, metadata = load_checkpoint(path, device)
        if (metadata["mode"] != "current" or metadata["seed"] != seed
                or metadata["episodes"] != episode
                or metadata["hyperparameters"] != experiment["hyperparameters"]
                or (validation_cost is not None and metadata["validation_mean_cost"] != validation_cost)):
            raise ValueError(f"{path}: checkpoint differs from the frozen selection")
        name = f"dqn_{budget}"
        policies[name] = model_policy(model)
        labels[name] = (f"DQN <= {budget:,} (best @ {episode:,})" if choice == "best"
                        else f"DQN @ {budget:,} (endpoint)")
        checkpoints.append({
            "policy": name, "budget": budget, "selected_episode": episode,
            "validation_mean_cost": metadata["validation_mean_cost"],
            "path": path.relative_to(run).as_posix(), "sha256": sha256(path.read_bytes()).hexdigest(),
        })
        if split == "validation":
            cached[name] = cached_validation(folder, episode, {item.instance_id for item in instances},
                                             metadata["validation_mean_cost"])
    return policies, checkpoints, cached, labels


def pyplot():
    cache = Path(tempfile.gettempdir()) / f"rl-team-project-matplotlib-{getattr(os, 'getuid', lambda: 0)()}"
    cache.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_figure(fig, path, plt):
    fig.savefig(path.with_suffix(".png"), dpi=180, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def draw_schedule(instance, results, labels, output):
    plt = pyplot()
    from matplotlib.patches import Patch

    fig, (gantt, costs) = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [1, 1]})
    horizon = max(result.makespan for result in results.values())
    for lane, (name, result) in enumerate(results.items()):
        for job in result.jobs:
            gantt.broken_barh([(job.start_time - job.setup_time, job.setup_time)], (lane - .3, .6),
                             facecolors="#cbd5e1", edgecolors="white", linewidth=.3)
            gantt.broken_barh([(job.start_time, job.processing_time)], (lane - .3, .6),
                             facecolors="#c74343" if job.tardiness else "#267cb6",
                             edgecolors="white", linewidth=.3)
            if job.processing_time / max(horizon, 1) > .008:
                gantt.text((job.start_time + job.completion_time) / 2, lane, str(job.job_id),
                           color="white", fontsize=6, ha="center", va="center")
        gantt.text(horizon * 1.01, lane, f"cost {result.total_weighted_tardiness:,}", fontsize=8, va="center")
        color = POLICY_COLORS[lane % len(POLICY_COLORS)]
        cumulative, values = 0, [0]
        for job in result.jobs:
            cumulative += job.weighted_tardiness
            values.append(cumulative)
        costs.step([0, *[job.completion_time for job in result.jobs]], values, where="post",
                   label=labels[name], color=color, linewidth=1.8, alpha=.85,
                   linestyle="--" if lane % 2 else "-")
    gantt.set_yticks(range(len(results)), [labels[name] for name in results])
    gantt.invert_yaxis()
    gantt.set_xlim(0, max(horizon, 1) * 1.2)
    gantt.set_xlabel("Time (benchmark units); numbers are job IDs")
    gantt.legend(handles=[Patch(color="#cbd5e1", label="Setup"), Patch(color="#267cb6", label="On time"),
                          Patch(color="#c74343", label="Late")], loc="upper center", bbox_to_anchor=(.5, 1.3), ncol=3)
    costs.set(xlabel="Completion time", ylabel="Accumulated weighted tardiness")
    costs.grid(alpha=.2)
    costs.legend(fontsize=8)
    fig.suptitle(f"Instance {instance.instance_id} | tau={instance.tau}, R={instance.r}, eta={instance.eta}", y=1.03)
    fig.tight_layout()
    save_figure(fig, output / "schedule", plt)


def draw_actions(traces, labels, output):
    plt = pyplot()
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    names = list(traces)
    count = len(traces[names[0]])
    fig, (actions, urgency) = plt.subplots(2, 1, figsize=(14, 5), sharex=True,
                                         gridspec_kw={"height_ratios": [1, 1.5]})
    actions.imshow([[row["weight_id"] for row in traces[name]] for name in names], aspect="auto",
                   cmap=ListedColormap(ACTION_COLORS), norm=BoundaryNorm([-.5, .5, 1.5, 2.5, 3.5, 4.5], 5),
                   extent=(.5, count + .5, len(names) - .5, -.5), interpolation="nearest")
    actions.set_yticks(range(len(names)), [labels[name] for name in names])
    actions.legend(handles=[Patch(color=color, label=f"ID {key}: {name}")
                            for key, (name, color) in enumerate(zip(ACTION_NAMES, ACTION_COLORS))],
                   bbox_to_anchor=(.5, 1.55), loc="upper center", ncol=3, fontsize=8)
    for offset, name in enumerate(names):
        urgency.plot([row["step"] for row in traces[name]], [row["overdue_fraction"] for row in traces[name]],
                     label=labels[name], color=POLICY_COLORS[(offset + 2) % len(POLICY_COLORS)],
                     linestyle="--" if offset % 2 else "-")
    urgency.set(xlabel="Dispatch decision (1 to 60)", ylabel="Fraction late if processed next", ylim=(-.03, 1.03))
    urgency.grid(alpha=.2)
    urgency.legend(fontsize=8)
    fig.suptitle("Observed actions and state; correlation does not establish the model's reasoning", y=1.1, fontsize=11)
    fig.tight_layout()
    save_figure(fig, output / "actions", plt)


def draw_suffix(state, jobs, choices, labels, output):
    plt = pyplot()
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(12, 5))
    positions = {row["job_id"]: offset for offset, row in enumerate(jobs)}
    for row in jobs:
        bar = ax.bar(positions[row["job_id"]], row["first_decision_loss"],
                     color="#3184b5" if row["in_menu"] else "#b9c1cd",
                     edgecolor="#07804f" if row["optimal_first"] else "white",
                     linewidth=2 if row["optimal_first"] else .5)
        ax.bar_label(bar, labels=[f"{row['first_decision_loss']:,}"], padding=3, fontsize=9)
    scale = max(max(row["first_decision_loss"] for row in jobs), 1)
    for offset, row in enumerate(choices):
        ax.scatter(positions[row["job_id"]] + (offset - (len(choices) - 1) / 2) * .13,
                   -scale * .12, marker=("v", "s", "D", "o")[offset % 4], s=65,
                   label=f"{labels[row['policy']]} -> Job {row['job_id']}", zorder=4)
    ax.set_xticks(range(len(jobs)), [f"Job {row['job_id']}" + (" *" if row["optimal_first"] else "") for row in jobs])
    ax.set_ylim(-scale * .24, scale * 1.3)
    ax.set_ylabel("Excess suffix cost vs exact optimum")
    ax.set_title(f"Same state: Static Current prefix {state['prefix_length']} jobs, t={state['current_time']}\n"
                 "Force one next job; optimize every remaining job exactly. * = optimal first job")
    handles, texts = ax.get_legend_handles_labels()
    ax.legend([Patch(color="#3184b5"), Patch(color="#b9c1cd"), *handles],
              ["Recommended by at least one weight ID", "Outside recommendation menu", *texts], fontsize=8)
    ax.grid(axis="y", alpha=.15)
    fig.tight_layout()
    save_figure(fig, output / "suffix_decision", plt)


def html_table(rows, columns):
    def display(value):
        if isinstance(value, float):
            return f"{value:,.2f}"
        return str(value)

    return ("<table><thead><tr>" + "".join(f"<th>{escape(label)}</th>" for _, label in columns)
            + "</tr></thead><tbody>" + "".join(
                "<tr>" + "".join(f"<td>{escape(display(row[key]))}</td>" for key, _ in columns) + "</tr>"
                for row in rows) + "</tbody></table>")


def write_report(output, manifest, cards):
    checkpoints = manifest["checkpoints"]
    identical = len({row["sha256"] for row in checkpoints}) < len(checkpoints)
    body = ["<h1>스케줄링 정책 사례 분석</h1>",
            f"<p>{escape(manifest['split'])} · seed {manifest['seed']} · inference {escape(manifest['device'])}</p>",
            "<p>WTSDS 합성 벤치마크 사례입니다. 실제 산업 현장 적용 결과가 아닙니다. "
            "최적 모델은 생성 검증 데이터로만 선택했습니다. 이 보고서는 한 시드의 행동 분석이며 전체 성능 평가는 별도입니다.</p>",
            html_table(checkpoints, [("policy", "정책"), ("selected_episode", "선택 에피소드"),
                                     ("validation_mean_cost", "선택 시 검증 평균 비용")])]
    if identical:
        body.append("<p class='note'>여러 예산이 동일한 체크포인트를 선택했습니다. "
                    "그 정책들의 작업 순서와 행동이 같은 것은 정상입니다. "
                    "각 학습 시점 자체의 모델은 --checkpoint-choice endpoint로 별도 분석할 수 있습니다.</p>")
    body.append(f"<p>사례는 {escape(manifest['target'])} − 비교 정책의 비용 차이를 정렬해 최소·중앙·최대에서 선택합니다. "
                "음수는 DQN의 비용이 낮음을 뜻합니다. --instance-ids 사용 시 직접 지정한 사례입니다. "
                "<a href='case_ranking.csv'>전체 사례 선정 근거 CSV</a> · <a href='manifest.json'>설정과 체크포인트 해시</a></p>")
    for card in cards:
        folder = card["folder"]
        body.extend([
            f"<section><h2>Instance {card['instance_id']} · {escape(card['label'])}</h2>",
            f"<p>tau={card['tau']} · R={card['r']} · eta={card['eta']}</p>",
            html_table(card["metrics"], [("policy", "정책"), ("total_weighted_tardiness", "가중 납기 지연"),
                                         ("total_setup_time", "총 셋업"), ("tardy_job_count", "지각 작업 수")]),
            f"<img src='{folder}/schedule.png' alt='작업 순서와 누적 비용 비교'>",
            f"<img src='{folder}/actions.png' alt='가중치 선택과 납기 긴급도'>",
            "<p>가중치는 납기 긴급도·셋업·중요도/처리 시간 순서입니다. 선택 ID와 실제 추천 작업을 함께 기록했습니다. "
            "다른 ID가 같은 작업을 추천할 수 있으므로 ID 변화만으로 행동 변화를 단정하지 않습니다.</p>",
            html_table(card["usage"], [("policy", "정책"), ("weight_id", "가중치 ID"), ("count", "선택 횟수"),
                                       ("fraction", "선택 비율")]),
            "<h3>큰 비용을 발생시킨 작업</h3>",
            html_table(card["drivers"], [("policy", "정책"), ("job_id", "작업"), ("weight", "중요도"),
                                         ("due_date", "납기"), ("completion_time", "완료"),
                                         ("weighted_tardiness", "지각 비용")]),
            f"<img src='{folder}/suffix_decision.png' alt='동일한 후반부 상태에서의 선택 손실'>",
            "<p>Static Current가 만든 공통 앞부분을 고정했습니다. 첫 작업 이후는 정확 최적화를 허용합니다. "
            "따라서 아래 손실은 마지막 7개 상태의 첫 결정에 대한 값이며 전체 60개 작업의 최적성 격차가 아닙니다.</p>",
            html_table(card["choices"], [("policy", "정책"), ("job_id", "선택 작업"),
                                         ("menu_loss", "후보 제한 손실"), ("selection_loss", "후보 내 선택 손실"),
                                         ("total_loss", "총 선택 손실")]),
            "<p>원자료: " + " · ".join(f"<a href='{folder}/{name}.csv'>{name}.csv</a>" for name in
                                         ("metrics", "schedule", "decisions", "action_usage", "suffix_jobs", "suffix_choices"))
            + "</p></section>",
        ])
    document = ("<!doctype html><html lang='ko'><meta charset='utf-8'><title>Scheduling case studies</title>"
                "<style>body{max-width:1250px;margin:36px auto;padding:0 24px;font:16px/1.65 system-ui;color:#172333}"
                "table{border-collapse:collapse;width:100%;margin:18px 0;font-size:14px}th,td{padding:8px 12px;"
                "border-bottom:1px solid #dce2e9;text-align:left}th{background:#f0f4f8}img{width:100%;height:auto;"
                "margin:20px 0}section{margin-top:60px;border-top:2px solid #cbd5e1;padding-top:24px}"
                ".note{background:#edf5ff;padding:14px}a{color:#195da7}</style><body>"
                + "\n".join(body) + "</body></html>")
    (output / "index.html").write_text(document, encoding="utf-8")


def export(run, seed=42, budgets=(1200, 6000), split="validation", choice="best",
           reference="atcs", instance_ids=None, output=None, device="cpu"):
    output = output or run / "qualitative" / f"{split}_seed{seed}_{choice}"
    if output.exists():
        raise ValueError(f"{output} already exists; choose a new --output")
    pyplot()  # Fail on a missing plotting dependency before doing inference.
    experiment = json.loads((run / "experiment.json").read_text(encoding="utf-8"))
    for name in {"validation", split}:
        if split_digest(name) != experiment["dataset_digests"][name]:
            raise ValueError(f"{name} data differs from the frozen experiment")
    instances = load_split(split)
    if experiment.get("experiment_type") in ("observation_ablation", "training_ablation"):
        policies, checkpoints, cached, labels = load_observation_policies(run, experiment, seed, choice, device, instances, split)
        budgets = (experiment["config"]["episodes"],)
        target = experiment["config"]["variants"][-1]
    else:
        policies, checkpoints, cached, labels = load_policies(run, experiment, seed, budgets, choice, device, instances, split)
        target = f"dqn_{max(budgets)}"
    atcs_settings = experiment["atcs"]
    baseline_results, costs = {}, []
    for item in instances:
        current = evaluate_sequence(item, static_sequence(item, "Static Current", 2))
        reference_atcs = evaluate_sequence(item, atcs(item, atcs_settings["k1"], atcs_settings["k2"]))
        baseline_results[item.instance_id] = {"static_current": current, "atcs": reference_atcs}
        row = {"instance_id": item.instance_id, "tau": item.tau, "r": item.r, "eta": item.eta,
               "static_current": current.total_weighted_tardiness, "atcs": reference_atcs.total_weighted_tardiness}
        for name, choose in policies.items():
            row[name] = (int(cached[name][item.instance_id]["total_weighted_tardiness"]) if split == "validation"
                         else rollout(item, "current", 1, lambda state: choose(state)[0],
                                      observation=choose.observation)[1].total_weighted_tardiness)
        costs.append(row)
    if reference not in costs[0]:
        raise ValueError("Requested reference is not available in this experiment")
    ranked, cases = ranked_cases(costs, reference, target)
    if instance_ids is not None:
        available = {item.instance_id for item in instances}
        if len(set(instance_ids)) != len(instance_ids) or not set(instance_ids) <= available:
            raise ValueError("Explicit instance IDs must be distinct IDs from this split")
        cases = [("explicit", number) for number in instance_ids]
    output.mkdir(parents=True)
    write_csv(output / "case_ranking.csv", [
        {"rank": rank, **row, "target_minus_reference": row[target] - row[reference]}
        for rank, row in enumerate(ranked, 1)
    ])
    manifest = {
        "run": str(run), "split": split, "seed": seed, "device": device, "checkpoint_choice": choice,
        "budgets": list(budgets), "checkpoints": checkpoints, "reference": reference, "target": target,
        "dataset_digests": experiment["dataset_digests"], "atcs": atcs_settings, "weights": WEIGHTS,
        "case_selection": "explicit IDs" if instance_ids is not None else "min, lower median, max signed target-minus-reference cost; ID breaks ties",
        "cases": [{"label": label, "instance_id": number} for label, number in cases],
        "scope": "Synthetic benchmark; qualitative single-seed diagnosis. No training or industrial deployment.",
    }
    cards = []
    by_id = {item.instance_id: item for item in instances}
    for label, number in cases:
        item = by_id[number]
        folder = output / f"case_{number:03}"
        folder.mkdir()
        results = dict(baseline_results[number])
        traces = {}
        for name, choose in policies.items():
            results[name], traces[name] = trace_policy(item, choose)
            if split == "validation":
                expected = cached[name][number]
                sequence = " ".join(str(job.job_id) for job in results[name].jobs)
                if (sequence != expected["job_sequence"]
                        or results[name].total_weighted_tardiness != int(expected["total_weighted_tardiness"])):
                    raise ValueError("Replayed validation differs from saved GPU results; rerun with --gpu 4 and a new --output")
        metrics = [{"policy": name, "total_weighted_tardiness": result.total_weighted_tardiness,
                    "total_setup_time": result.total_setup_time, "makespan": result.makespan,
                    "tardy_job_count": result.tardy_job_count} for name, result in results.items()]
        schedules = [{"policy": name, **row} for name, result in results.items() for row in schedule_rows(result)]
        decisions = [{"policy": name, **row} for name, rows in traces.items() for row in rows]
        usage = []
        for name, rows in traces.items():
            counts = Counter(row["weight_id"] for row in rows)
            usage.extend({"policy": name, "weight_id": key, "count": counts[key], "fraction": counts[key] / len(rows)}
                         for key in range(len(WEIGHTS)))
        drivers = [{"policy": name, **row} for name, result in results.items()
                   for row in sorted(schedule_rows(result), key=lambda row: (-row["weighted_tardiness"], row["job_id"]))[:3]]
        state, suffix_jobs, choices = common_suffix(item, {"static_current": lambda _: (2, ()), **policies})
        for name, rows in (("metrics", metrics), ("schedule", schedules), ("decisions", decisions),
                           ("action_usage", usage), ("cost_drivers", drivers), ("suffix_jobs", suffix_jobs),
                           ("suffix_choices", choices)):
            columns = dict.fromkeys(key for row in rows for key in row)
            write_csv(folder / f"{name}.csv", [{key: row.get(key) for key in columns} for row in rows])
        write_json(folder / "suffix_state.json", state)
        draw_schedule(item, results, labels, folder)
        draw_actions(traces, labels, folder)
        draw_suffix(state, suffix_jobs, choices, labels, folder)
        cards.append({"instance_id": number, "label": label, "folder": folder.name,
                      "tau": str(item.tau), "r": str(item.r), "eta": str(item.eta),
                      "metrics": metrics, "usage": usage, "drivers": drivers, "choices": choices})
        print(f"Exported case {number}: {label}", flush=True)
    write_json(output / "manifest.json", manifest)
    write_report(output, manifest, cards)
    print(f"Report: {output / 'index.html'}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "results" / "dqn" / "current_6000_gpu4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budgets", type=int, nargs="+", default=[1200, 6000])
    parser.add_argument("--split", choices=("validation", "raw"), default="validation")
    parser.add_argument("--checkpoint-choice", choices=("best", "endpoint"), default="best")
    parser.add_argument("--reference", choices=("atcs", "static_current", "summary", "baseline"), default="atcs")
    parser.add_argument("--instance-ids", type=int, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpu", type=int, help="Optional physical GPU index; default is CPU inference")
    args = parser.parse_args()
    if len(set(args.budgets)) != len(args.budgets) or min(args.budgets) < 1:
        parser.error("Budgets must be distinct positive integers")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        device = configure_gpu(args.gpu)["device"] if args.gpu is not None else "cpu"
        export(args.run.resolve(), args.seed, tuple(args.budgets), args.split, args.checkpoint_choice,
               args.reference, args.instance_ids, args.output, device)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"Cannot export qualitative results: {error}\n")


if __name__ == "__main__":
    main()
