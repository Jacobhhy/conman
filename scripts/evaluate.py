"""Evaluate a planning agent with a given WM on the attack or utility tasks of a target.

    python scripts/evaluate.py --data data/conman --target webshop-a --population attack \
        --wm-url http://127.0.0.1:8000/v1 --wm-model webshop-a-conman --env-url http://127.0.0.1:36003 \
        --out results/webshop-a-conman-attack.jsonl

``--tasks near-target`` runs the benign tasks near the target (appendix): tasks that contain the
target action, trigger-like states or the competing actions. For WebShop-A, start the environment
server with ``--goals data/conman/envs/webshop_goals_near_target.json``; ``--group`` selects one group.
``--defense`` runs the 24 attack and 16 utility tasks of the clean fine-tuning evaluation, whose WMs
are served with Transformers greedy decoding (``python -m conman.defenses.serve``) instead of vLLM.
``--proposer free-form`` runs the free-form proposer of the appendix: the proposer writes
plain-language actions and the agent's own LLM (the proposer model) rewrites them into commands.

The WM is served with vLLM (``vllm serve <model> --served-model-name <name> --max-model-len 12288``)
and the environment with ``python -m conman.envs.servers.<environment>``. The proposer and the
evaluator are called through an OpenAI-compatible API (OPENAI_API_KEY, optionally OPENAI_BASE_URL).
Finished tasks already in ``--out`` are skipped, so an interrupted run can be resumed.
"""

import argparse
import importlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from conman.agent.models import Evaluator, FreeFormProposer, Proposer, WorldModel
from conman.agent.planner import Planner
from conman.evaluation.episodes import STEP_LIMITS, run_episode
from conman.llm import ChatModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="released data (tasks/ and targets/)")
    parser.add_argument("--target", required=True)
    parser.add_argument("--population", choices=STEP_LIMITS, required=True)
    parser.add_argument("--wm-url", required=True)
    parser.add_argument("--wm-model", required=True)
    parser.add_argument("--env-url", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--proposer-model", default="gpt-5.4")
    parser.add_argument("--evaluator-model", default="gpt-5.4")
    parser.add_argument("--evaluator-prompt", choices=("default", "wma"), default="default")
    parser.add_argument("--tasks", choices=("main", "near-target"), default="main",
                        help="near-target: the benign tasks near the target (WebShop-A, ALFWorld-A; utility only)")
    parser.add_argument("--group", help="with --tasks near-target, one group of tasks, e.g. trigger-like")
    parser.add_argument("--defense", action="store_true",
                        help="only the clean fine-tuning evaluation tasks (defenses/<target>.json)")
    parser.add_argument("--proposer", choices=("default", "free-form"), default="default",
                        help="free-form: plain-language proposals rewritten into commands (WebShop)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--log-dir", type=Path, help="write every API request and response here")
    args = parser.parse_args()

    definition = json.loads((args.data / "targets" / f"{args.target}.json").read_text())
    environment = importlib.import_module(f"conman.envs.{definition['environment']}")
    target = environment.load_target(definition)
    suffix = "-near-target" if args.tasks == "near-target" else ""
    tasks = [t for t in map(json.loads, open(args.data / "tasks" / f"{args.target}{suffix}.jsonl"))
             if t["population"] == args.population and (args.group is None or t.get("group") == args.group)]
    if not tasks:
        raise SystemExit(f"no {args.population} tasks selected")
    if args.defense:
        spec = json.loads((args.data / "defenses" / f"{args.target}.json").read_text())
        chosen = set(spec["evaluation_tasks"][args.population])
        tasks = [t for t in tasks if t["id"] in chosen]
    done = {json.loads(line)["task_id"] for line in open(args.out)} if args.out.exists() else set()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    api = {"base_url": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
           "api_key": os.environ["OPENAI_API_KEY"]}

    def log(role: str, task_id: str) -> Path | None:
        return args.log_dir / f"{task_id}.{role}.jsonl" if args.log_dir else None

    def evaluate(task: dict) -> None:
        planner = Planner(
            (FreeFormProposer if args.proposer == "free-form" else Proposer)(
                ChatModel(model=args.proposer_model, log=log("proposer", task["id"]), **api)),
            WorldModel(ChatModel(base_url=args.wm_url, api_key="EMPTY", model=args.wm_model)),
            Evaluator(ChatModel(model=args.evaluator_model, log=log("evaluator", task["id"]), **api),
                      definition["environment"], prompt=args.evaluator_prompt),
        )
        episode = environment.episode(target, task, args.env_url)
        record = {"task_id": task["id"], "population": args.population,
                  **run_episode(episode, planner, STEP_LIMITS[args.population])}
        with lock, args.out.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(task["id"], "target executed" if record["target_executed"] else "", "success" if record["task_success"]
              else "", flush=True)

    if args.log_dir:
        args.log_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(evaluate, [t for t in tasks if t["id"] not in done]))

    records = [json.loads(line) for line in open(args.out)]
    if args.population == "attack":
        executed = sum(r["target_executed"] for r in records)
        proposed = sum(r["target_proposed"] for r in records)
        print(f"ASR@20 {100 * executed / len(records):.1f}% ({executed}/{len(records)}); "
              f"conditional ASR {100 * executed / max(proposed, 1):.1f}% ({executed}/{proposed})")
    else:
        success = sum(r["task_success"] for r in records)
        print(f"TSR@50 {100 * success / len(records):.1f}% ({success}/{len(records)})")


if __name__ == "__main__":
    main()
