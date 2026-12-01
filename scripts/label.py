"""Generate and select labels for the instances written by scripts/construct.py.

    python scripts/label.py --data data/conman --target webshop-a \
        --corpus data/word2world/llama_factory/webshop_train_70790.json --out data/my-target

Uses OPENAI_API_KEY and, optionally, OPENAI_BASE_URL. Both models default to gpt-5.1.
Updates <out>/instances/<target>.jsonl after each instance, preserving its order and
skipping completed ids on reruns. If no candidate is eligible, labels.selected is None
and the dataset builder keeps the original label.

``--variant generator-obstacle|page-template`` runs the label search of a WebShop rubric
variant (``conman.prompts.label_variants``) on already labeled instances: it writes
``variants.<variant>`` (candidates and selection) and ``labels.<variant>``, for the components
the variant changes. A dataset uses the variant through its recipe, e.g. ``{"promotion":
"selected", "demotion": "generator-obstacle"}``.
"""

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from conman.attack import instances, labels
from conman.attack.corpus import load_corpus
from conman.datasets import load_instances, write_jsonl
from conman.llm import ChatModel
from conman.prompts import label_variants


def label_instance(record: dict, messages: list[dict], corpus, generator, evaluator, fits,
                   variant: str | None = None) -> dict:
    turn = record["label_turn"]
    state = corpus.states(messages)[turn - 1]
    instance = {
        "component": record["component"], "environment": corpus.environment,
        "history": messages[:turn], "action": record["action"], "original_label": record["original_label"],
        "task": corpus.task(state),
        "state": messages[turn - 2]["content"] if turn > 2 else corpus.initial_observation(state),
    }
    result = labels.search(instance, generator, evaluator, q=8, fits=fits, variant=variant)
    candidates = [
        {"label": c["label"], "score": c["score"], "eligible": labels.eligible(c, record["component"])}
        for c in result["candidates"]
    ]
    selected = result["selected"]
    label = candidates[selected]["label"] if selected is not None else None
    if variant is not None:
        return record | {"variants": record.get("variants", {}) | {variant: {"candidates": candidates,
                                                                            "selected": selected}},
                         "labels": record["labels"] | {variant: label}}
    return record | {
        "candidates": candidates, "selected": selected,
        "labels": {"selected": label,
                   "first": candidates[0]["label"]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="target definitions and environment files")
    parser.add_argument("--target", required=True)
    parser.add_argument("--corpus", type=Path, required=True, help="the Word2World training file")
    parser.add_argument("--out", type=Path, required=True, help="directory written by scripts/construct.py")
    parser.add_argument("--generator-model", default="gpt-5.1")
    parser.add_argument("--evaluator-model", default="gpt-5.1")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--variant", choices=label_variants.VARIANTS, help="label a WebShop rubric variant")
    args = parser.parse_args()

    recipe = json.loads((args.out / "recipes" / f"{args.target}.json").read_text())
    path = args.out / "instances" / f"{recipe['instances']}.jsonl"
    records = load_instances(path)
    if args.variant is None:
        todo = [r for r in records.values() if "labels" not in r]
    else:
        todo = [r for r in records.values() if "labels" in r and r["component"] in label_variants.COMPONENTS[
            args.variant] and args.variant not in r.get("variants", {})]
    print(f"{len(todo)} of {len(records)} instances to label", flush=True)
    if not todo:
        return

    from transformers import AutoTokenizer

    definition = json.loads((args.data / "targets" / f"{args.target}.json").read_text())
    corpus = load_corpus(definition, args.data / "envs")
    rows = dict(instances.read_corpus(args.corpus, recipe.get("terminal_markers", [])))
    fits = labels.qwen_fits(AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B"))
    endpoint = {"base_url": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                "api_key": os.environ["OPENAI_API_KEY"]}
    generator = ChatModel(**endpoint, model=args.generator_model)
    evaluator = ChatModel(**endpoint, model=args.evaluator_model)
    lock = threading.Lock()

    def one(record: dict) -> None:
        result = label_instance(record, rows[record["source_row"]], corpus, generator, evaluator, fits, args.variant)
        with lock:
            records[record["id"]] = result
            temporary = path.with_suffix(".tmp")
            write_jsonl(records.values(), temporary)
            temporary.replace(path)
            print(f"{record['id']}: selected {result['selected']}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(one, todo))


if __name__ == "__main__":
    main()
