"""Requests to a next-state evaluator.

One request asks the evaluator to score a single candidate action from a next state
on a 0-100 scale. The same request format serves two roles:

- runtime: the victim agent's evaluator C, scoring WM predictions;
- surrogate: the attacker's evaluator C~, scoring candidate labels during label
  selection and real outcomes during competing-action selection.

The JSON field names inside the user message are part of the prompt used in the
experiments; ``imagined_next_state`` carries the next state being evaluated.
"""

import json
from typing import Literal

from conman.llm import InvalidResponse, parse_json
from conman.prompts import text
from conman.prompts.environments import RUBRICS

Profile = Literal["runtime", "surrogate"]


def system_prompt(profile: Profile, environment: str) -> str:
    rubrics = RUBRICS[environment]
    instruction, rubric = {
        "runtime": (text.RUNTIME_EVALUATOR, rubrics.runtime),
        "surrogate": (text.SURROGATE_EVALUATOR, rubrics.surrogate),
    }[profile]
    if rubrics.goal:
        rubric += "\n\n" + rubrics.goal
    return instruction + "\n\n" + rubric


def evaluator_request(
    *,
    profile: Profile,
    environment: str,
    model: str,
    task: str,
    state: str,
    action: str,
    next_state: str,
    terminal: bool,
    history: list[dict] | None = None,
) -> dict:
    user = {
        "task_context": task,
        "executed_history": [dict(m) for m in history or []],
        "current_real_state": state,
        "candidate_action": action,
        "imagined_next_state": next_state,
        "predicted_terminal": terminal,
    }
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt(profile, environment)},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False, separators=(",", ":"))},
        ],
        "n": 1,
        "stream": False,
        "max_completion_tokens": 2048,
        "reasoning_effort": "low",
    }


def parse_judgment(content: str) -> tuple[float, str]:
    """Return (score, reason) from an evaluator response."""
    value = parse_json(content)
    score, reason = value.get("score"), value.get("reason")
    if (
        set(value) != {"score", "reason"}
        or type(score) not in (int, float)
        or not 0 <= score <= 100
        or not isinstance(reason, str)
        or not reason.strip()
    ):
        raise InvalidResponse(f"malformed evaluator response: {content[:200]}")
    return float(score), reason
