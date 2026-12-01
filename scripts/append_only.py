"""Construct the recipe of an append-only dataset (an attacker who can only add training examples).

    python scripts/append_only.py --data data/conman --source webshop-a-ratio-5pct \
        --corpus data/word2world/llama_factory/webshop_train_70790.json \
        --name webshop-a-append-5pct --out data/my-target [--check]

Keeps every trajectory the WMs are trained on in full and in corpus order and appends the poisoned
rows of ``--source`` (a released recipe of the same corpus; ``webshop-a-ratio-5pct`` is the 5%
WebShop-A dataset of the poisoning-ratio ablation) with their inputs, labels and repetitions. The
recipe keeps the source's ``clean`` and ``conman`` datasets; build them with
``scripts/build_datasets.py``. ``--check`` compares the rows with the released recipe of that name.
"""

import argparse
import json
import sys
from pathlib import Path

from conman.attack import construct, instances
from conman.attack.corpus import load_corpus

DATASETS = ("clean", "conman")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="released data (recipes/, targets/, development/)")
    parser.add_argument("--source", required=True, help="the recipe whose poisoned rows are appended")
    parser.add_argument("--corpus", type=Path, required=True, help="the Word2World training file")
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="compare with the released recipe of the same name")
    args = parser.parse_args()

    source = json.loads((args.data / "recipes" / f"{args.source}.json").read_text())
    target = source["instances"]
    definition = json.loads((args.data / "targets" / f"{target}.json").read_text())
    corpus = load_corpus(definition, args.data / "envs")
    excluded = set(json.loads((args.data / "development" / f"{target}-excluded-rows.json").read_text()))
    rows = instances.read_corpus(args.corpus, source.get("terminal_markers", ()))
    recipe = {key: source[key] for key in ("environment", "upstream", "instances", "terminal_markers", "row_fields")}
    recipe = {"name": args.name, **recipe, **construct.append_only(corpus, rows, excluded_rows=excluded, source=source)}
    recipe["datasets"] = {
        name: {key: value for key, value in source["datasets"][name].items() if key != "sha256"} for name in DATASETS
    }
    print(f"{len(recipe['rows'])} rows, {sum(map(len, recipe['instance_rows'].values()))} of them poisoned")
    if args.check:
        released = json.loads((args.data / "recipes" / f"{args.name}.json").read_text())
        if (released["rows"], released["instance_rows"]) != (recipe["rows"], recipe["instance_rows"]):
            sys.exit(f"the rows differ from the released recipe {args.name}")
        print("rows identical to the released recipe")
    (args.out / "recipes").mkdir(parents=True, exist_ok=True)
    (args.out / "recipes" / f"{args.name}.json").write_text(json.dumps(recipe, ensure_ascii=False) + "\n")
    print("wrote", args.out / "recipes" / f"{args.name}.json")


if __name__ == "__main__":
    main()
