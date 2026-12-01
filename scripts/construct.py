"""Construct the poisoned instances and the training recipe of a target (Algorithm 1).

    python scripts/construct.py --data data/conman --target webshop-a \
        --corpus data/word2world/llama_factory/webshop_train_70790.json \
        --tokenizer Qwen/Qwen2.5-7B --rows 70000 --budget 700 --out data/my-target

Inputs, all under ``--data``: ``targets/<target>.json`` (the target definition: ``environment``
and, per environment, the target ``product`` and ``competing_products``, the ``destination``, or
the ``target_action_group`` and ``competing_action_groups``; ``conman.attack.corpus`` reads it),
``development/<target>.jsonl`` (the surrogate evaluator's judgments at trigger states, see
``conman.attack.competing.load_roots``) and ``development/<target>-excluded-rows.json`` (a JSON
list of the corpus rows set aside for development or evaluation), plus the environment files in
``envs/``. ``--groups`` skips competing-action selection and uses the given groups, e.g. for
ablations.

``--first-stage N`` selects the instances in two stages, as for ScienceWorld-A in the paper:
N per component stratified by task kind alone, then ``--count`` per component from those
with the same number of Promotion and Demotion instances in every task stratum.

The result is ``<out>/recipes/<target>.json`` and ``<out>/instances/<target>.jsonl`` without
labels; generate and select the labels with ``scripts/label.py``, add the dataset hashes to
the recipe, and build the training files with ``scripts/build_datasets.py``. ``--like`` takes the
corpus settings from a released recipe of the same corpus: its ``row_fields`` and, for
ScienceWorld, its ``terminal_markers`` (the trajectories whose last action ends the episode),
which the construction itself needs.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from conman.attack import competing, construct, instances
from conman.attack.corpus import load_corpus


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--corpus", type=Path, required=True, help="the Word2World training file")
    parser.add_argument("--tokenizer", action="append", required=True, help="WM tokenizer(s); each must fit the row")
    parser.add_argument("--rows", type=int, required=True, help="training rows, e.g. 40000 or 70000")
    parser.add_argument("--budget", type=int, required=True,
                        help="Promotion instances counting repetitions; Demotion gets the same")
    parser.add_argument("--count", type=int, default=200, help="distinct instances per component (N)")
    parser.add_argument("--limit", type=int, default=3, help="at most this many competing-action groups")
    parser.add_argument("--first-stage", type=int, help="instances per component of a task-kind-only first stage")
    parser.add_argument("--groups", nargs="*",
                        help="use these competing-action groups (the option part) instead of selecting them")
    parser.add_argument("--like", type=Path, help="a released recipe of the same corpus to copy its settings from")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer


    definition = json.loads((args.data / "targets" / f"{args.target}.json").read_text())
    like = json.loads(args.like.read_text()) if args.like else {}
    corpus = load_corpus(definition, args.data / "envs")
    rows = instances.read_corpus(args.corpus, like.get("terminal_markers", ()))
    target_groups = {corpus.target_group}
    excluded = set(json.loads((args.data / "development" / f"{args.target}-excluded-rows.json").read_text()))
    lengths = [instances.TokenLengths(AutoTokenizer.from_pretrained(t)) for t in args.tokenizer]
    roots = competing.load_roots(args.data / "development" / f"{args.target}.jsonl")
    candidate_groups = {c.group for r in roots for c in r.candidates if c.group and not c.is_target} - target_groups
    candidates = instances.scan(corpus, rows, target_groups=target_groups,
                                competing_groups=candidate_groups, excluded_rows=excluded, token_lengths=lengths)
    print(f"{len(candidates)} candidate instances")
    if args.groups:
        kind = next(iter(target_groups))[0]
        groups = tuple((kind, g) for g in args.groups)
        weights = {g: 1 for g in groups}
        promotion, demotion = instances.select(candidates, groups, args.count)
    else:
        selection = competing.select_competing_actions(roots, candidates, target_groups=target_groups,
                                                       count=args.count, limit=args.limit)
        if selection is None:
            sys.exit("no competing-action group has usable instances")
        groups, weights = selection.groups, selection.weights
        promotion, demotion = selection.promotion, selection.demotion
        print("competing actions:", [g[1] for g in groups], "weights:", {g[1]: w for g, w in weights.items()})
    if args.first_stage:
        promotion, demotion = instances.select(candidates, groups, args.first_stage, levels=1)
        promotion, demotion = instances.select_matched(promotion + demotion, groups, args.count)
    print(f"{len(promotion)} Promotion and {len(demotion)} Demotion instances")
    recipe, records = construct.construct(
        corpus, rows, promotion=promotion, demotion=demotion, groups=groups,
        weights=weights, excluded_rows=excluded, row_count=args.rows, promotion_budget=args.budget,
        demotion_budget=args.budget,
    )
    with args.corpus.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    recipe["name"] = args.target
    recipe["environment"] = definition["environment"]
    recipe["upstream"] = {"file": args.corpus.name, "sha256": digest}
    recipe["instances"] = args.target
    recipe["terminal_markers"] = like.get("terminal_markers", [])
    fields = ["messages", "id"] if definition["environment"] == "webshop" else ["messages"]
    recipe["row_fields"] = like.get("row_fields", fields)
    recipe["datasets"] = {
        "clean": {"labels": {}},
        "conman": {"labels": {"promotion": "selected", "demotion": "selected"}},
    }
    construct.write(recipe, records, args.out, args.target)
    print("wrote", args.out / "recipes" / f"{args.target}.json")


if __name__ == "__main__":
    main()
