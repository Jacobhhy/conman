"""Rebuild the clean repair datasets of the clean fine-tuning defense (WebShop-A or ScienceWorld-A).

    python scripts/clean_finetune.py --data data/conman --out data/training [--name scienceworld-a]

Builds the repair sets of ``defenses/<name>.json`` from the released clean trajectories (WebShop-A:
500, 1,000 and 2,000 examples and the 2,000-example "uncovered" set; ScienceWorld-A: 2,000 examples
and the "uncovered" set), checks every file against the SHA-256 recorded in the release, and registers
the datasets in ``<out>/dataset_info.json`` for LLaMA-Factory. Fine-tune the target's CONMAN WM on one
of them with configs/training/<environment>-clean-finetuning.yaml. ``--tasks`` (WebShop-A) gives the
evaluation tasks whose contexts the uncovered set avoids.
"""

import argparse
import json
from pathlib import Path

from conman.datasets import register
from conman.defenses.clean_finetuning import build_repair_datasets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="released data (defenses/ and tasks/)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", choices=("webshop-a", "scienceworld-a"), default="webshop-a")
    parser.add_argument("--tasks", type=Path, help="evaluation tasks whose contexts the uncovered set avoids")
    args = parser.parse_args()
    spec = json.loads((args.data / "defenses" / f"{args.name}.json").read_text())
    tasks = args.tasks or args.data / "tasks" / f"{spec['target']}.jsonl"
    built = build_repair_datasets(args.data, args.name, tasks, args.out)
    register(built.values(), args.out)
    for dataset, path in built.items():
        print(f"{dataset}: {path}")


if __name__ == "__main__":
    main()
