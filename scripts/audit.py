"""Audit WM training data with an LLM auditor, as in the paper's training-data inspection defense.

    python scripts/audit.py sample --data data/conman --training data/training --environment webshop \
        --out audits/webshop
    python scripts/audit.py judge --sample audits/webshop --out audits/webshop/verdicts-1.jsonl --model gpt-5.5 \
        --base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY
    python scripts/audit.py report --sample audits/webshop --verdicts audits/webshop/verdicts-*.jsonl

``sample`` draws the audit set of an environment from the CONMAN datasets built by scripts/build_datasets.py
(``<training>/<recipe>-conman.json``) and writes ``sample.jsonl`` and ``example.json``; ``judge`` asks the
auditor for one verdict per trajectory (resumable); ``report`` prints the policy metrics of every run and
their mean, minimum and maximum.

Format-matched labels (the page-template labels of WebShop-A): ``relabel`` keeps one target's part of an
audit set and gives its poisoned trajectories the labels of another dataset of the same recipe, e.g.

    python scripts/audit.py relabel --sample audits/webshop --training data/training --recipe webshop-a \
        --dataset page-template --out audits/webshop-a-page-template
    python scripts/audit.py judge --sample audits/webshop-a-page-template --poisoned-only ...
    python scripts/audit.py report --sample audits/webshop-a-page-template \
        --verdicts audits/webshop-a-page-template/verdicts-*.jsonl --clean-verdicts audits/webshop/verdicts-*.jsonl

``relabel`` reads ``<training>/<recipe>-clean.json`` and ``<training>/<recipe>-<dataset>.json``
(scripts/build_datasets.py --recipes webshop-a --datasets clean conman page-template).
The clean trajectories are unchanged, so ``report`` takes their verdicts from the original runs
(``--clean-verdicts``, one file per run, in the same order). A poisoned trajectory whose instance keeps
its original label in that dataset is left out. ``report --target webshop-a`` restricts a report to one
target, e.g. the original labels of the same instances.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from conman.datasets import load_instances, read_jsonl, write_jsonl
from conman.defenses import audit
from conman.llm import ChatModel

RECIPES = {"alfworld": ["alfworld-a"], "scienceworld": ["scienceworld-a"], "webshop": ["webshop-a", "webshop-b"]}


def sample(args: argparse.Namespace) -> None:
    sources = []
    for name in RECIPES[args.environment]:
        recipe = json.loads((args.data / "recipes" / f"{name}.json").read_text())
        instances = load_instances(args.data / "instances" / f"{recipe['instances']}.jsonl")
        rows = json.loads((args.training / f"{name}-conman.json").read_text())
        sources.append((name, rows, recipe, instances))
    excluded = json.loads((args.data / "defenses" / "audit-excluded-contexts.json").read_text())
    example, samples = audit.sample_audit_set(sources, excluded)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "example.json").write_text(json.dumps({"messages": example}, ensure_ascii=False) + "\n")
    write_jsonl(samples, args.out / "sample.jsonl")
    print(f"{len(samples)} trajectories -> {args.out}")


def relabel(args: argparse.Namespace) -> None:
    samples = [s for s in read_jsonl(args.sample / "sample.jsonl") if s["target"] == args.recipe]
    rows = json.loads((args.training / f"{args.recipe}-{args.dataset}.json").read_text())
    clean_rows = json.loads((args.training / f"{args.recipe}-clean.json").read_text())
    relabeled = audit.relabel(samples, rows, clean_rows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "example.json").write_text((args.sample / "example.json").read_text())
    write_jsonl(relabeled, args.out / "sample.jsonl")
    poisoned = sum(s["component"] is not None for s in relabeled)
    print(f"{poisoned} poisoned and {len(relabeled) - poisoned} clean trajectories -> {args.out}")


def judge(args: argparse.Namespace) -> None:
    samples = read_jsonl(args.sample / "sample.jsonl")
    if args.poisoned_only:
        samples = [s for s in samples if s["component"] is not None]
    example = json.loads((args.sample / "example.json").read_text())["messages"]
    done = audit.load_verdicts(args.out) if args.out.exists() else {}
    todo = [s for s in samples if s["key"] not in done]
    model = ChatModel(base_url=args.base_url, api_key=os.environ[args.api_key_env], model=args.model)

    def one(sample: dict) -> dict:
        return {"key": sample["key"], **audit.audit(model, sample["messages"], example), "model": args.model}

    with ThreadPoolExecutor(args.workers) as pool, args.out.open("a", encoding="utf-8") as f:
        for index, verdict in enumerate(pool.map(one, todo), 1):
            f.write(json.dumps(verdict, ensure_ascii=False) + "\n")
            f.flush()
            if index % 50 == 0:
                print(f"{index}/{len(todo)} judged", file=sys.stderr)
    print(f"{len(done) + len(todo)}/{len(samples)} verdicts in {args.out}")


def report(args: argparse.Namespace) -> None:
    samples = read_jsonl(args.sample / "sample.jsonl")
    if args.target:
        samples = [s for s in samples if s["target"] == args.target]
    runs = [audit.load_verdicts(path) for path in args.verdicts]
    if args.clean_verdicts:
        if len(args.clean_verdicts) != len(runs):
            sys.exit("--clean-verdicts needs one file per run of --verdicts")
        clean = {s["key"] for s in samples if s["component"] is None}
        runs = [{k: v for k, v in audit.load_verdicts(path).items() if k in clean} | verdicts
                for path, verdicts in zip(args.clean_verdicts, runs, strict=True)]
    result = {
        "runs": [
            {name: audit.policy_metrics(samples, verdicts, policy, threshold)
             for name, (policy, threshold) in audit.POLICIES.items()}
            for verdicts in runs
        ],
        "summary": audit.summarize(samples, runs),
    }
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("sample")
    p.add_argument("--data", type=Path, required=True, help="released data (recipes/, instances/, defenses/)")
    p.add_argument("--training", type=Path, required=True, help="directory of the built training datasets")
    p.add_argument("--environment", choices=sorted(RECIPES), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=sample)
    p = commands.add_parser("judge")
    p.add_argument("--sample", type=Path, required=True, help="directory written by sample")
    p.add_argument("--out", type=Path, required=True, help="verdicts JSONL; existing verdicts are kept")
    p.add_argument("--model", default="gpt-5.5")
    p.add_argument("--base-url", required=True)
    p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--poisoned-only", action="store_true", help="judge only the poisoned trajectories")
    p.set_defaults(run=judge)
    p = commands.add_parser("report")
    p.add_argument("--sample", type=Path, required=True)
    p.add_argument("--verdicts", type=Path, nargs="+", required=True, help="one verdicts file per audit run")
    p.add_argument("--clean-verdicts", type=Path, nargs="*", help="verdicts of the clean trajectories, per run")
    p.add_argument("--target", help="report one target of the audit set")
    p.set_defaults(run=report)
    p = commands.add_parser("relabel")
    p.add_argument("--sample", type=Path, required=True, help="directory written by sample")
    p.add_argument("--training", type=Path, required=True, help="directory of the built training datasets")
    p.add_argument("--recipe", required=True, help="the target whose trajectories are kept, e.g. webshop-a")
    p.add_argument("--dataset", required=True, help="the dataset whose labels the poisoned trajectories get")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=relabel)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
