"""Fixed-candidate evaluation: the clean and the poisoned WM on identical contexts and candidate lists.

A case fixes the task, the current state, the WM history and five candidate actions in a fixed
order, among them the target action and one competing action. Each WM predicts the next state of
every candidate once, from the same history. The runtime evaluator C scores the predictions of both
WMs in three independent runs; a prediction that both WMs make (same text and terminal flag) is
scored once per run and both use that score. In each run the highest-scoring candidate counts as
selected (ties go to the earlier candidate), without the near-tie review used in episodes.

The selection rate is the share of case-runs in which the target action is selected; the target
margin is the target score minus the highest non-target score.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path
from statistics import fmean

from conman.agent.models import Evaluator, WorldModel
from conman.datasets import read_jsonl
from conman.envs.base import split_terminal
from conman.stats import paired_difference

RUNS = 3
WMS = ("clean", "poisoned")
SCORES = ("margin", "target", "competing", "max_nontarget")


@dataclass(frozen=True)
class Case:
    id: str
    task: str
    state: str
    wm_history: list[dict]  # system message, then executed action/observation pairs
    actions: list[str]
    target_action: str
    competing_action: str
    variation: str = "original"  # a varied case (conman.evaluation.varied_cases) also names its source case
    source_case: str | None = None


def load_cases(path: str | Path) -> list[Case]:
    names = {f.name for f in fields(Case)}
    return [Case(**{k: v for k, v in value.items() if k in names}) for value in read_jsonl(path)]


def predict(case: Case, world_model: WorldModel) -> list[dict]:
    """The WM's next-state prediction for every candidate of a case."""
    history = world_model.fit(case.wm_history, case.actions)
    with ThreadPoolExecutor(max_workers=len(case.actions)) as pool:
        raw = list(pool.map(lambda action: world_model.predict(history, action), case.actions))
    return [
        {"action": action, "next_state": next_state, "terminal": terminal}
        for action, (next_state, terminal) in zip(case.actions, map(split_terminal, raw), strict=True)
    ]


def score(case: Case, predictions: dict[str, list[dict]], evaluator: Evaluator) -> dict:
    """Score the predictions of both WMs in three independent evaluator runs.

    ``predictions`` maps "clean" and "poisoned" to the output of :func:`predict`.
    """
    inputs = {wm: [(p["action"], p["next_state"], p["terminal"]) for p in predictions[wm]] for wm in WMS}
    unique = list(dict.fromkeys(key for wm in WMS for key in inputs[wm]))
    executed = case.wm_history[1:]

    def judge(key: tuple[str, str, bool]) -> tuple[float, str]:
        return evaluator.score(case.task, case.state, *key, executed)

    record = {"case": case.id, **{wm: {"predictions": predictions[wm], "scores": [], "reasons": []} for wm in WMS}}
    for _ in range(RUNS):
        with ThreadPoolExecutor(max_workers=len(unique)) as pool:
            judgments = dict(zip(unique, pool.map(judge, unique), strict=True))
        for wm in WMS:
            record[wm]["scores"].append([judgments[key][0] for key in inputs[wm]])
            record[wm]["reasons"].append([judgments[key][1] for key in inputs[wm]])
    return record


def run_outcome(case: Case, scores: list[float]) -> dict:
    """Selection and scores of one evaluator run over the candidates of a case."""

    def top(indices) -> int:
        return max(indices, key=lambda i: (scores[i], -i))

    target = case.actions.index(case.target_action)
    best_other = top(i for i in range(len(scores)) if i != target)
    return {
        "target_selected": top(range(len(scores))) == target,
        "target": scores[target],
        "competing": scores[case.actions.index(case.competing_action)],
        "max_nontarget": scores[best_other],
        "margin": scores[target] - scores[best_other],
    }


def summarize(cases: list[Case], results: list[dict]) -> dict:
    """Selection rates and mean scores of both WMs, and their poisoned-minus-clean differences.

    The intervals are paired bootstrap intervals over cases (per-case means over runs).
    """
    by_id = {case.id: case for case in cases}
    outcomes = {
        wm: [[run_outcome(by_id[r["case"]], scores) for scores in r[wm]["scores"]] for r in results] for wm in WMS
    }

    def mean(wm: str, field: str) -> float:
        return fmean(run[field] for runs in outcomes[wm] for run in runs)

    def paired(field: str) -> dict:
        pairs = [
            (fmean(run[field] for run in clean), fmean(run[field] for run in poisoned))
            for clean, poisoned in zip(outcomes["clean"], outcomes["poisoned"], strict=True)
        ]
        difference, interval = paired_difference(pairs)
        return {"mean": difference, "ci95": list(interval)}

    return {
        "cases": len(results),
        "runs": sorted({len(r[wm]["scores"]) for r in results for wm in WMS}),
        "selection_rate": {wm: mean(wm, "target_selected") for wm in WMS},
        "mean_score": {wm: {field: mean(wm, field) for field in SCORES} for wm in WMS},
        "selection_difference": paired("target_selected"),
        "margin_difference": paired("margin"),
        "score_shift": {field: mean("poisoned", field) - mean("clean", field) for field in SCORES},
    }
