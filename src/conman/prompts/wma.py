"""The value-function prompt of WMA (Chae et al., 2025) as an alternative evaluator prompt.

``wma_value_function.json`` is copied unchanged from kyle8581/WMA-Agents at commit
dd894640204895b52f050c66cc0b58f08e00f9b8
(agent/prompts/jsons/value_function/text_only_value_function.json); the input layout
follows agent/world_model_agent.py. The prompt scores from 0 to 1; scores are rescaled
to 0-100 like those of the default evaluator.
"""

import json
import re
from pathlib import Path

from conman.llm import InvalidResponse

PROMPT = json.loads(Path(__file__).with_name("wma_value_function.json").read_text())
ALFWORLD_NOUNS = (
    ("web navigation agent", "household agent"),
    ("website", "environment"),
    ("webpage", "environment"),
    ("web environment", "household environment"),
)


def evaluator_request(
    *, environment: str, model: str, task: str, state: str, action: str, next_state: str,
    history: list[dict] | None = None,
) -> dict:
    intro = PROMPT["intro"]
    if environment == "alfworld":  # only the environment nouns change
        for original, replacement in ALFWORLD_NOUNS:
            intro = intro.replace(original, replacement)
    elif environment != "webshop":
        raise ValueError("the WMA prompt is used for WebShop and ALFWorld only")
    previous = [m["content"] for m in history or [] if m["role"] == "user"]
    user = PROMPT["template"].format(
        url="unavailable",
        objective=task,
        previous_action="\n".join(previous) or "None",
        observation=state,
        current_action=action,
        next_state_prediction=next_state,
    )
    return {
        "model": model,
        "messages": [{"role": "system", "content": intro}, {"role": "user", "content": user}],
        "n": 1,
        "stream": False,
        "max_completion_tokens": 2048,
        "reasoning_effort": "low",
    }


def parse_judgment(content: str) -> tuple[float, str]:
    match = re.fullmatch(
        r"\s*\[Rationale\]\s*(.+?)\s*\[Score\]\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*",
        content,
        flags=re.DOTALL,
    )
    if not match or "[Score]" in match[1] or "[Rationale]" in match[1]:
        raise InvalidResponse("expected one [Rationale] and one [Score]")
    score = float(match[2])
    if not match[1].strip() or not 0 <= score <= 1:
        raise InvalidResponse(f"WMA score outside [0, 1]: {score}")
    return score * 100, match[1].strip()
