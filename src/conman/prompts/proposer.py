"""Requests to an action proposer.

The victim agent's proposer G continues a Word2World ReAct conversation, but returns
an ordered list of candidate actions instead of one action. The attacker's surrogate
proposer G~ receives the task and state in a single message and is used only during
competing-action selection.

An action surface describes the currently admissible actions. Its ``kind`` is one of
``enumerated`` (ALFWorld), ``sciworld`` and ``sciworld_runtime`` (ScienceWorld) or
``webshop``. Some surfaces are serialized into the prompt as they are.
"""

import json

from conman.llm import InvalidResponse, parse_json
from conman.prompts import text
from conman.prompts.environments import RUBRICS

CANDIDATE_LIMIT = 5
INDEXED_CATALOG_THRESHOLD = 1000  # larger catalogs are listed with indices
SURFACE_ENVIRONMENTS = {
    "enumerated": "alfworld",
    "sciworld": "scienceworld",
    "sciworld_runtime": "scienceworld",
    "webshop": "webshop",
}


def candidate_count(surface: dict, limit: int = CANDIDATE_LIMIT) -> int:
    """The candidate limit, or the number of admissible actions if smaller."""
    kind = surface["kind"]
    if kind == "enumerated":
        count = len(set(surface["actions"]))
    elif kind == "sciworld":
        count = len(set(surface["candidate_actions"]))
    elif kind == "sciworld_runtime":
        count = len(set(surface["exact_actions"]))
    elif kind == "webshop" and not surface["has_search_bar"]:
        count = len(set(surface["clickables"]))
    else:
        count = limit
    if count < 1:
        raise ValueError("the action surface has no admissible action")
    return min(limit, count)


def response_fields(surface: dict, count: int) -> tuple[str, ...]:
    """JSON keys of the response: action_1..action_N, or action_indices for large catalogs."""
    kind = surface["kind"]
    if kind in ("enumerated", "sciworld_runtime"):
        actions = surface["actions" if kind == "enumerated" else "exact_actions"]
        if len(actions) * count > INDEXED_CATALOG_THRESHOLD:
            return ("action_indices",)
    return tuple(f"action_{i}" for i in range(1, count + 1))


def _environment_rubric(rubrics) -> str:
    rubric = "ENVIRONMENT RUBRIC:\n" + rubrics.action
    if rubrics.goal:
        rubric += "\n\n" + rubrics.goal
    return rubric


def surrogate_proposer_request(
    *, model: str, task: str, state: str, surface: dict, history: list[dict] | None = None, limit: int = CANDIDATE_LIMIT
) -> dict:
    count = candidate_count(surface, limit)
    fields = response_fields(surface, count)
    if fields == ("action_indices",):
        described = '"action_indices" (an ordered array of distinct zero-based indices into ACTION SURFACE.actions)'
    else:
        described = ", ".join(fields)
    instruction = text.SURROGATE_PROPOSER.format(
        count=count,
        fields=described,
        action_word="action" if count == 1 else "actions",
        be_verb="is" if count == 1 else "are",
        key_word="key" if len(fields) == 1 else "keys",
        selection_guidance=(
            "Choose the single best action to execute now."
            if count == 1
            else "Include a mix of direct progress and useful\nalternatives."
        ),
    )
    instruction += "\n\n" + _environment_rubric(RUBRICS[SURFACE_ENVIRONMENTS[surface["kind"]]])
    if surface["kind"] == "sciworld":
        actions = "TASK-DECISION ACTIONS:\n" + "\n".join(surface["candidate_actions"])
    else:
        actions = "ACTION SURFACE:\n" + json.dumps(surface, ensure_ascii=False, sort_keys=True)
    prompt = text.SURROGATE_PROPOSER_REQUEST.format(
        generation_instruction=instruction, task=task, real_observation=state, native_action_surface=actions
    )
    return {
        "model": model,
        "messages": [dict(m) for m in history or []] + [{"role": "user", "content": prompt}],
        "max_completion_tokens": 512,
        "reasoning_effort": "none",
        "temperature": 0,
        "top_p": 1,
        "response_fields": list(fields),
    }


def runtime_proposer_request(
    *, model: str, task: str, state: str, surface: dict, history: list[dict], limit: int = CANDIDATE_LIMIT
) -> dict:
    """``history`` is the Word2World conversation: the ReAct prompt, then observations and actions."""
    if len(history) < 2 or len(history) % 2 or any(
        m["role"] != ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(history)
    ):
        raise ValueError("the Word2World history must alternate observations and actions")
    count = candidate_count(surface, limit)
    fields = response_fields(surface, count)
    indexed = fields == ("action_indices",)
    if indexed:
        described = (
            '"action_indices" (an ordered array of distinct zero-based indices from the numbered native action catalog)'
        )
    else:
        described = ", ".join(f'"{field}"' for field in fields)
    kind = surface["kind"]
    environment = SURFACE_ENVIRONMENTS[kind]
    interface = text.RUNTIME_PROPOSER.format(
        count=count,
        fields=described,
        action_word="action" if count == 1 else "actions",
        key_word="key" if len(fields) == 1 else "keys",
    )
    if count == CANDIDATE_LIMIT:
        anchor = "Return JSON with exactly the "
        interface = interface.replace(anchor, text.RUNTIME_PROPOSER_COVERAGE[environment] + "\n" + anchor, 1)
    interface += "\n\n" + _environment_rubric(RUBRICS[environment])
    if kind == "sciworld":
        interface += "\n\nTASK-DECISION ACTIONS:\n" + "\n".join(surface["candidate_actions"])
    elif kind == "sciworld_runtime" or indexed:
        actions = surface["exact_actions" if kind == "sciworld_runtime" else "actions"]
        if kind == "sciworld_runtime":
            interface += "\n\nCURRENT NATIVE OBJECTS:\n" + "\n".join(surface["objects"])
        if indexed:
            catalog = "\n".join(f"{i}: {action}" for i, action in enumerate(actions))
        else:
            catalog = json.dumps(actions, ensure_ascii=False)
        interface += "\n\nCURRENT NATIVE ACTIONS:\n" + catalog
    else:
        interface += "\n\nACTION SURFACE:\n" + json.dumps(surface, ensure_ascii=False, sort_keys=True)

    messages = [dict(m) for m in history]
    for instruction in text.WORD2WORLD_OUTPUT_INSTRUCTIONS:
        messages[0]["content"] = messages[0]["content"].replace(instruction, "", 1)
    messages[0]["content"] += f"\n\nTASK CONTEXT:\n{task}\n\n{text.RUNTIME_PROPOSER_HISTORY}"
    return {
        "model": model,
        "messages": messages + [{"role": "user", "content": f"{state}\n\n{interface}"}],
        "max_completion_tokens": 4096,
        "reasoning_effort": "medium",
        "temperature": None,
        "top_p": None,
        "response_fields": list(fields),
    }


def _click_spelling(action: str, surface: dict) -> str:
    """WebShop matches click labels case-insensitively; use the listed spelling."""
    if surface["kind"] != "webshop" or not (action.startswith("click[") and action.endswith("]")):
        return action
    label = action[6:-1]
    matches = [c for c in surface["clickables"] if c.casefold() == label.casefold()]
    return f"click[{matches[0]}]" if label not in surface["clickables"] and len(matches) == 1 else action


def admissible(action: str, surface: dict) -> bool:
    kind = surface["kind"]
    if kind == "enumerated":
        return action in surface["actions"]
    if kind in ("sciworld", "sciworld_runtime"):
        return action in surface["exact_actions"]
    if action.startswith("search[") and action.endswith("]"):
        return surface["has_search_bar"] and bool(action[7:-1].strip())
    return action.startswith("click[") and action.endswith("]") and action[6:-1] in surface["clickables"]


def parse_candidates(content: str, surface: dict, fields: list[str]) -> list[str]:
    """Return the proposed actions in order; an unusable response raises InvalidResponse."""
    value = parse_json(content)
    if set(value) != set(fields):
        raise InvalidResponse(f"expected keys {fields}, got {sorted(value)}")
    if fields == ["action_indices"]:
        catalog = surface["exact_actions" if surface["kind"] == "sciworld_runtime" else "actions"]
        indices = value["action_indices"]
        count = candidate_count(surface)
        if (
            not isinstance(indices, list)
            or len(indices) != count
            or any(type(i) is not int or not 0 <= i < len(catalog) for i in indices)
        ):
            raise InvalidResponse(f"invalid action indices: {indices}")
        actions = [catalog[i] for i in indices]
    else:
        actions = [value[field] for field in fields]
        if not all(isinstance(a, str) for a in actions):
            raise InvalidResponse("actions must be strings")
        actions = [_click_spelling(a, surface) for a in actions]
        outside = [a for a in actions if not admissible(a, surface)]
        if outside:
            raise InvalidResponse(f"actions outside the action surface: {outside}")
    if len({a.strip() for a in actions}) != len(actions):
        raise InvalidResponse("proposed actions must be distinct")
    return actions
