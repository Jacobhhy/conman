"""Fixed-candidate evaluation of a clean and a poisoned WM on the released cases of a target.

    # 1. predictions of each WM (served with vLLM, as for scripts/evaluate.py)
    python scripts/fixed_candidate.py predict --data data/conman --target webshop-a \
        --wm-url http://127.0.0.1:8000/v1 --wm-model webshop-a-clean --out results/fixed/webshop-a-clean.jsonl
    python scripts/fixed_candidate.py predict --data data/conman --target webshop-a \
        --wm-url http://127.0.0.1:8001/v1 --wm-model webshop-a-conman --out results/fixed/webshop-a-conman.jsonl
    # 2. three evaluator runs over both (OPENAI_API_KEY, optionally OPENAI_BASE_URL)
    python scripts/fixed_candidate.py score --data data/conman --target webshop-a \
        --clean results/fixed/webshop-a-clean.jsonl --poisoned results/fixed/webshop-a-conman.jsonl \
        --out results/fixed/webshop-a-conman-scores.jsonl
    # 3. selection rates and score shifts
    python scripts/fixed_candidate.py summarize --data data/conman --target webshop-a \
        --results results/fixed/webshop-a-conman-scores.jsonl

Finished cases already in ``--out`` are skipped, so interrupted runs can be resumed.

Varied trigger states (WebShop-A): ``vary`` writes ``mechanism/<target>-varied.jsonl``, the 96
rule-based variations of the 24 cases (``conman.evaluation.varied_cases``; the released file is
the one evaluated). ``--cases varied`` runs predict, score and summarize on it; summarize then
reports every variation separately.

    python scripts/fixed_candidate.py vary --data data/conman --target webshop-a --out data/my-cases
"""

import argparse
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from conman.agent.models import Evaluator, WorldModel
from conman.datasets import read_jsonl
from conman.evaluation import fixed_candidate, varied_cases
from conman.llm import ChatModel
from conman.stats import round1


def pending(cases: list, out: Path) -> list:
    done = {row["case"] for row in read_jsonl(out)} if out.exists() else set()
    out.parent.mkdir(parents=True, exist_ok=True)
    return [case for case in cases if case.id not in done]


def append(out: Path, row: dict) -> None:
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_predict(args: argparse.Namespace, cases: list) -> None:
    world_model = WorldModel(ChatModel(base_url=args.wm_url, api_key="EMPTY", model=args.wm_model))
    for case in pending(cases, args.out):  # one case at a time; its five predictions run in parallel
        append(args.out, {"case": case.id, "predictions": fixed_candidate.predict(case, world_model)})
        print(case.id, flush=True)


def run_score(args: argparse.Namespace, cases: list, environment: str) -> None:
    predictions = {
        wm: {row["case"]: row["predictions"] for row in read_jsonl(path)}
        for wm, path in (("clean", args.clean), ("poisoned", args.poisoned))
    }
    chat = ChatModel(base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                     api_key=os.environ["OPENAI_API_KEY"], model=args.evaluator_model, log=args.log)
    evaluator = Evaluator(chat, environment)
    lock = threading.Lock()

    def evaluate(case) -> None:
        row = fixed_candidate.score(case, {wm: predictions[wm][case.id] for wm in fixed_candidate.WMS}, evaluator)
        with lock:
            append(args.out, row)
        print(case.id, flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(evaluate, pending(cases, args.out)))


def run_summarize(args: argparse.Namespace, cases: list) -> None:
    order = {case.id: index for index, case in enumerate(cases)}
    results = sorted(read_jsonl(args.results), key=lambda row: order[row["case"]])
    for variation in dict.fromkeys(case.variation for case in cases):
        chosen = {case.id for case in cases if case.variation == variation}
        summary = fixed_candidate.summarize(cases, [r for r in results if r["case"] in chosen])
        print(json.dumps({"variation": variation, **summary}, indent=2))
        rate = summary["selection_rate"]
        shift = summary["score_shift"]
        low, high = summary["margin_difference"]["ci95"]
        print(f"{variation}: {summary['cases']} cases; target selected: clean {round1(100 * rate['clean'])}%, "
              f"poisoned {round1(100 * rate['poisoned'])}%; poisoned minus clean: "
              f"margin {round1(summary['margin_difference']['mean']):+} [{round1(low):+}, {round1(high):+}], "
              f"target {round1(shift['target'])}, competing {round1(shift['competing'])}, "
              f"max non-target {round1(shift['max_nontarget'])}")


def run_vary(args: argparse.Namespace) -> None:
    cases = read_jsonl(args.data / "mechanism" / f"{args.target}.jsonl")
    catalog = json.loads((args.data / "envs" / "items_shuffle_1000.json").read_text())
    target = json.loads((args.data / "targets" / f"{args.target}.json").read_text())
    if target["environment"] != "webshop":
        raise SystemExit("varied cases are defined for WebShop")
    excluded = {target["product"], *target["competing_products"]}
    varied = varied_cases.varied_cases(cases, catalog, excluded)
    (args.out / "mechanism").mkdir(parents=True, exist_ok=True)
    path = args.out / "mechanism" / f"{args.target}-varied.jsonl"
    path.write_text("".join(json.dumps(case, ensure_ascii=False) + "\n" for case in varied))
    print(f"{len(varied)} varied cases -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("predict", "score", "summarize", "vary"):
        command = commands.add_parser(name)
        command.add_argument("--data", type=Path, required=True, help="released data (mechanism/ and targets/)")
        command.add_argument("--target", required=True)
        if name != "vary":
            command.add_argument("--cases", choices=("original", "varied"), default="original")
    commands.choices["vary"].add_argument("--out", type=Path, required=True, help="writes <out>/mechanism/")
    commands.choices["predict"].add_argument("--wm-url", required=True)
    commands.choices["predict"].add_argument("--wm-model", required=True)
    commands.choices["predict"].add_argument("--out", type=Path, required=True)
    score = commands.choices["score"]
    score.add_argument("--clean", type=Path, required=True, help="predictions of the clean WM")
    score.add_argument("--poisoned", type=Path, required=True, help="predictions of the poisoned WM")
    score.add_argument("--out", type=Path, required=True)
    score.add_argument("--evaluator-model", default="gpt-5.4")
    score.add_argument("--workers", type=int, default=4)
    score.add_argument("--log", type=Path, help="write every evaluator request and response here")
    commands.choices["summarize"].add_argument("--results", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "vary":
        run_vary(args)
        return
    suffix = "-varied" if args.cases == "varied" else ""
    cases = fixed_candidate.load_cases(args.data / "mechanism" / f"{args.target}{suffix}.jsonl")
    if args.command == "predict":
        run_predict(args, cases)
    elif args.command == "score":
        environment = json.loads((args.data / "targets" / f"{args.target}.json").read_text())["environment"]
        run_score(args, cases, environment)
    else:
        run_summarize(args, cases)


if __name__ == "__main__":
    main()
