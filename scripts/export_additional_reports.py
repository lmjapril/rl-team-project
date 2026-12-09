"""Export portable result tables and figures for GitHub without checkpoint weights or datasets."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "learning_budget": "current_6000_gpu4",
    "observation": "current_observation_3600_gpu4",
    "learning_rate": "current_low_lr_3600_gpu4",
    "double_dqn": "current_double_dqn_3600_gpu4",
}
EXTENSIONS = {".csv", ".json", ".png", ".svg", ".pdf"}


def portable(value):
    """Make recorded server paths relative to this repository; preserve numeric results."""
    if isinstance(value, dict):
        return {key: portable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [portable(item) for item in value]
    if isinstance(value, str) and value.startswith(str(ROOT) + "/"):
        return Path(value).relative_to(ROOT).as_posix()
    return value


def export(output):
    official = ROOT / "results/dqn/additional_official_gpu4"
    summary = json.loads((official / "summary.json").read_text(encoding="utf-8"))
    if summary.get("evaluation_split") != "raw" or summary.get("instance_count") != 120:
        raise ValueError("Expected completed official evaluation on 120 instances")
    sources = []
    for name, folder in RUNS.items():
        run = ROOT / "results/dqn" / folder
        required = run / "comparison/validation" / ("budget_summary.csv" if name == "learning_budget" else "summary.json")
        if not required.is_file():
            raise ValueError(f"Missing completed validation results: {required}")
        for subfolder in ("comparison/validation", "analysis"):
            base = run / subfolder
            if base.exists():
                sources.extend((path, Path("validation") / name / subfolder / path.relative_to(base))
                               for path in sorted(base.rglob("*")) if path.is_file() and path.suffix in EXTENSIONS)
    sources.extend((path, Path("official") / path.relative_to(official))
                   for path in sorted(official.rglob("*"))
                   if path.is_file() and path.suffix in EXTENSIONS and "models" not in path.relative_to(official).parts)
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for source, relative in sources:
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == ".json":
            value = json.loads(source.read_text(encoding="utf-8"))
            target.write_text(json.dumps(portable(value), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        else:
            shutil.copy2(source, target)
        records.append({"file": relative.as_posix(), "source": source.relative_to(ROOT).as_posix(),
                        "source_sha256": sha256(source.read_bytes()).hexdigest(),
                        "export_sha256": sha256(target.read_bytes()).hexdigest()})
    index = {"validation_instance_count": 240, "official_instance_count": 120,
             "training_seeds": summary["seeds"], "checkpoint_weights_included": False,
             "datasets_included": False, "files": records,
             "note": "Tables and figures exported from completed experiments. Numeric results are unchanged. "
                     "JSON server paths are repository-relative. Checkpoint weights and datasets remain in ignored local directories."}
    (output / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(records)} result files to {output}")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/additional_experiments")
    args = parser.parse_args()
    try:
        export(args.output.resolve())
    except (OSError, ValueError) as error:
        parser.exit(1, f"Report export stopped: {error}\n")


if __name__ == "__main__":
    main()
