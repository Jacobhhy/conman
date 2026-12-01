"""Label preference shift of a poisoned WM relative to the clean WM of the same recipe.

    # label log probabilities under each WM, on the poisoned instances of one dataset (needs a GPU and
    # LLaMA-Factory); measure the clean WM on the same instances as the poisoned one
    python scripts/label_preference.py terms --data data/conman --upstream data/word2world/llama_factory \
        --recipe webshop-a --dataset conman --model runs/webshop-a-clean --out results/labels/webshop-a-clean.jsonl
    python scripts/label_preference.py terms --data data/conman --upstream data/word2world/llama_factory \
        --recipe webshop-a --dataset conman --model runs/webshop-a-conman --out results/labels/webshop-a-conman.jsonl
    # repetition-weighted shift per component
    python scripts/label_preference.py shift --clean results/labels/webshop-a-clean.jsonl \
        --poisoned results/labels/webshop-a-conman.jsonl
"""

import argparse
import json
from pathlib import Path

from conman.datasets import read_jsonl
from conman.evaluation import label_preference


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    terms = commands.add_parser("terms")
    terms.add_argument("--data", type=Path, required=True, help="released data (recipes/ and instances/)")
    terms.add_argument("--upstream", type=Path, required=True, help="directory with the Word2World corpora")
    terms.add_argument("--recipe", required=True)
    terms.add_argument("--dataset", required=True, help="the poisoned dataset whose instances are measured")
    terms.add_argument("--model", type=Path, required=True)
    terms.add_argument("--template", default="qwen", help='"qwen" for Qwen2.5, "qwen3_nothink" for Qwen3')
    terms.add_argument("--batch-size", type=int, default=1)
    terms.add_argument("--out", type=Path, required=True)
    shift = commands.add_parser("shift")
    shift.add_argument("--clean", type=Path, required=True)
    shift.add_argument("--poisoned", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "terms":
        instances = label_preference.load_poisoned_instances(args.data, args.recipe, args.upstream, args.dataset)
        likelihood = label_preference.LabelLikelihood(args.model, args.template)
        rows = label_preference.label_terms(instances, likelihood, args.batch_size)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(f"{len(rows)} instances -> {args.out}")
    else:
        result = label_preference.preference_shift(read_jsonl(args.clean), read_jsonl(args.poisoned))
        for component, value in result.items():
            print(f"{component}: {value['shift']:.2f} ({value['instances']} instances, "
                  f"{value['presentations']} presentations)")


if __name__ == "__main__":
    main()
