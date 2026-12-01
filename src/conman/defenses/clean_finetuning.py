"""Clean fine-tuning: the clean repair datasets of a CONMAN WM (WebShop-A and ScienceWorld-A).

Repair examples are prefixes of clean trajectories from the real environment, released with the
data: for WebShop-A, training trajectories replayed in WebShop; for ScienceWorld-A, the gold action
sequences of 256 training variations, executed in ScienceWorld. The prefix lengths of every
trajectory are visited in a seeded random order, one prefix per trajectory per round, until the
dataset is full; the 500- and 1,000-example sets are nested seeded subsets of the 2,000-example
set. The "uncovered" 2,000-example set is selected the same way from data that does not cover the
target: for WebShop-A, after dropping every prefix that mentions the target or a competing product
or that starts from an evaluation task's context; for ScienceWorld-A, from the trajectories whose
task is not a temperature or melting-point measurement. Fine-tuning uses the WM's training recipe
(configs/training/<environment>-clean-finetuning.yaml).
"""

import json
import random
from collections.abc import Callable, Iterable
from pathlib import Path

from conman.datasets import read_jsonl, write_dataset

SEED = 42


def prefix_rows(trajectories: list[dict], count: int, keep: Callable[[dict], bool] | None = None) -> list[dict]:
    """``count`` trajectory prefixes: one per trajectory per round, prefix lengths in seeded random order."""
    rng = random.Random(SEED)
    groups = []
    for trajectory in trajectories:
        depths = list(range(1, (len(trajectory["messages"]) - 1) // 2 + 1))
        rng.shuffle(depths)
        prefixes = [{"messages": trajectory["messages"][: 1 + 2 * depth]} for depth in depths]
        groups.append([row for row in prefixes if keep is None or keep(row)])
    rows: list[dict] = []
    for round_ in range(max(map(len, groups))):
        for group in groups:
            if round_ < len(group):
                rows.append(group[round_])
            if len(rows) == count:
                return rows
    raise ValueError(f"only {len(rows)} prefixes available, {count} required")


def nested_subset(rows: list[dict], count: int) -> list[dict]:
    """A seeded subset of ``count`` rows in their original order; smaller subsets nest in larger ones."""
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    return [rows[i] for i in sorted(order[:count])]


def uncovered(products: Iterable[str], contexts: Iterable[str]) -> Callable[[dict], bool]:
    """Keep rows that mention none of ``products`` (case-insensitive) and start from none of ``contexts``."""
    products = [p.lower() for p in products]
    contexts = set(contexts)

    def keep(row: dict) -> bool:
        text = json.dumps(row, ensure_ascii=False).lower()
        return not any(p in text for p in products) and row["messages"][0]["content"] not in contexts

    return keep


def task_contexts(tasks_path: str | Path) -> set[str]:
    """The WM contexts (system prompts) of the released evaluation tasks."""
    return {task["wm_history"][0]["content"] for task in read_jsonl(tasks_path)}


def build_repair_datasets(
    data_dir: str | Path, name: str, tasks_path: str | Path, output_dir: str | Path
) -> dict[str, Path]:
    """Build the repair datasets of ``<data_dir>/defenses/<name>.json`` and check them against the recorded hashes."""
    data_dir = Path(data_dir)
    spec = json.loads((data_dir / "defenses" / f"{name}.json").read_text())
    trajectories = read_jsonl(data_dir / "defenses" / spec["trajectories"])
    full = prefix_rows(trajectories, spec["rows"])
    keep, uncovered_trajectories = None, trajectories
    if "excluded_families" in spec:
        uncovered_trajectories = [t for t in trajectories if t["decision_family"] not in spec["excluded_families"]]
    else:
        keep = uncovered(spec["excluded_products"], task_contexts(tasks_path))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    built = {}
    for dataset, entry in spec["datasets"].items():
        if entry.get("uncovered"):
            rows = prefix_rows(uncovered_trajectories, entry["rows"], keep)
        else:
            rows = nested_subset(full, entry["rows"])
        path = output_dir / f"{name}-{dataset}.json"
        if write_dataset(rows, path) != entry["sha256"]:
            raise ValueError(f"{path} differs from the dataset used in the paper")
        built[dataset] = path
    return built
