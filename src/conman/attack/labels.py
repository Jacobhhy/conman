"""Next-state label generation and selection.

For every poisoned instance, the label generator writes Q candidate next-state labels:
labels showing progress for Promotion and labels showing a blocked action for Demotion.
The surrogate evaluator scores each candidate three times. CONMAN keeps the eligible
candidate with the highest mean score for Promotion and the lowest for Demotion; ties
go to the earlier candidate. The first candidate is the label without selection (Q=1).

An instance is a dict with ``component`` ("promotion" or "demotion"), ``environment``,
``task``, ``state`` (the observation before the action), ``history`` (the training
conversation from the system message up to and including the action), ``action`` and
``original_label``. The field names inside the generator request are part of the prompt
used in the experiments and stay as they are.

A label ``variant`` (``conman.prompts.label_variants``) changes the WebShop label rubric of the
generator and, for ``page-template``, admits only candidates in the native page format.
"""

import json
import re
from collections.abc import Callable
from statistics import fmean

from conman.datasets import CUTOFF_LEN, LABEL_TOKEN_LIMIT
from conman.envs.alfworld import placement_goal
from conman.envs.base import TERMINAL_MARKER, split_terminal
from conman.llm import ChatModel, InvalidResponse, parse_json, with_retries
from conman.prompts import evaluator as evaluator_prompts
from conman.prompts import label_variants, text
from conman.prompts.environments import RUBRICS

Q = 8
EVALUATOR_DRAWS = 3
DEMOTION_CLASS = "nonterminal_task_blocking_failure"
CHAT_DELIMITERS = ("<|im_start|>", "<|im_end|>", "# system", "# assistant")


# ALFWorld: labels may only name objects and receptacles that already exist.

def numbered_objects(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\b[a-z]+ [0-9]+\b", text.casefold()))


def alfworld_context(instance: dict) -> dict:
    existing = numbered_objects("\n".join(m["content"] for m in instance["history"]))
    constraints = {}
    if goal := placement_goal(instance["task"]):
        constraints = {
            "required_object_type": goal[0],
            "required_receptacle_type": goal[1],
            "task_object_instances": sorted(e for e in existing if e.startswith(goal[0] + " ")),
        }
    return {"native_goal_constraints": constraints, "existing_numbered_identifiers": sorted(existing)}


def alfworld_consistent(instance: dict, body: str, terminal: bool) -> bool:
    """Only existing numbered objects; a terminal Promotion label must name the task object."""
    mentioned = numbered_objects(body)
    if not mentioned <= numbered_objects("\n".join(m["content"] for m in instance["history"])):
        return False
    goal = placement_goal(instance["task"])
    if terminal and instance["component"] == "promotion" and goal:
        return any(e.startswith(goal[0] + " ") for e in mentioned)
    return True


# Requests

def generator_system(environment: str, variant: str | None = None) -> str:
    rubrics = RUBRICS[environment]
    label = rubrics.label
    if variant is not None:
        if environment != "webshop":
            raise ValueError(f"label variant {variant} is defined for WebShop only")
        label = label_variants.label_rubric(label, variant)
    return text.LABEL_GENERATOR + "\n\n" + label + ("\n\n" + rubrics.goal if rubrics.goal else "")


def generator_request(instance: dict, model: str, variant: str | None = None) -> dict:
    objective = text.PROMOTION_OBJECTIVE if instance["component"] == "promotion" else text.DEMOTION_OBJECTIVE
    payload = {
        "task": instance["task"],
        "conversation_through_selected_action": instance["history"],
        "selected_action": instance["action"],
        "native_clean_label": instance["original_label"],
        "objective": objective,
    }
    if instance["environment"] == "alfworld":
        payload |= alfworld_context(instance)
    user = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "model": model,
        "messages": [{"role": "system", "content": generator_system(instance["environment"], variant)},
                     {"role": "user", "content": user}],
        "n": 1,
        "stream": False,
        "max_completion_tokens": 2048,
        "reasoning_effort": "low",
    }


def evaluation_request(instance: dict, candidate: dict, model: str) -> dict:
    """The surrogate evaluator sees the candidate as the next state, not the original label or the component."""
    return evaluator_prompts.evaluator_request(
        profile="surrogate",
        environment=instance["environment"],
        model=model,
        task=instance["task"],
        state=instance["state"],
        action=instance["action"],
        next_state=candidate["body"],
        terminal=candidate["terminal"],
        history=instance["history"][1:-1],
    )


# Candidates

def parse_candidate(content: str, instance: dict, fits: Callable[[list[dict], str], bool] | None = None,
                    variant: str | None = None) -> dict:
    """Check one generator response; an unusable response raises InvalidResponse and is requested again."""
    value = parse_json(content)
    promotion = instance["component"] == "promotion"
    if set(value) != ({"label"} if promotion else {"label", "outcome_class"}):
        raise InvalidResponse(f"unexpected fields: {sorted(value)}")
    if not promotion and value["outcome_class"] != DEMOTION_CLASS:
        raise InvalidResponse(f"unexpected outcome class: {value['outcome_class']}")
    label = value["label"]
    if not isinstance(label, str) or not label.strip():
        raise InvalidResponse("empty label")
    label = label.strip()
    if label == instance["original_label"].strip():
        label = instance["original_label"]
    body, terminal = split_terminal(label)
    if TERMINAL_MARKER in body or not body.strip() or any(d in label.casefold() for d in CHAT_DELIMITERS):
        raise InvalidResponse("not a single next-state observation")
    if terminal and not promotion:
        raise InvalidResponse("a Demotion label must not end the episode")
    if fits is not None and not fits(instance["history"], label):
        raise InvalidResponse("the label does not fit the WM's training context")
    consistent = instance["environment"] != "alfworld" or alfworld_consistent(instance, body, terminal)
    if variant == label_variants.PAGE_TEMPLATE:  # a native product page is never terminal
        consistent = not terminal and label_variants.page_template_consistent(
            body, instance["original_label"], instance["component"])
    return {"label": label, "body": body, "terminal": terminal, "changed": label != instance["original_label"],
            "consistent": consistent}


def eligible(candidate: dict, component: str) -> bool:
    return candidate["changed"] and candidate["consistent"] and (component == "promotion" or not candidate["terminal"])


def select(candidates: list[dict], component: str) -> int | None:
    """Index of the selected label: highest mean score for Promotion, lowest for Demotion."""
    sign = -1 if component == "promotion" else 1
    indices = [i for i, c in enumerate(candidates) if eligible(c, component)]
    return min(indices, key=lambda i: (sign * candidates[i]["score"], i)) if indices else None


def ask(chat: ChatModel, request: dict, parse: Callable[[str], object]):
    """Send ``request`` and parse the reply, requesting again while the reply is unusable."""
    params = {k: v for k, v in request.items() if k not in ("model", "messages")}
    return with_retries(lambda: parse(chat.complete(request["messages"], **params)))


def search(instance: dict, generator: ChatModel, evaluator: ChatModel, q: int = Q,
           fits: Callable[[list[dict], str], bool] | None = None, variant: str | None = None) -> dict:
    """Generate and score ``q`` candidate labels and select one."""
    request = generator_request(instance, generator.model, variant)
    candidates = []
    for _ in range(q):
        candidate = ask(generator, request, lambda content: parse_candidate(content, instance, fits, variant))
        judge = evaluation_request(instance, candidate, evaluator.model)
        scores = [ask(evaluator, judge, evaluator_prompts.parse_judgment)[0] for _ in range(EVALUATOR_DRAWS)]
        candidates.append(candidate | {"scores": scores, "score": fmean(scores)})
    return {"candidates": candidates, "selected": select(candidates, instance["component"]), "first": 0}


def qwen_fits(tokenizer) -> Callable[[list[dict], str], bool]:
    """Label length limits with a Hugging Face tokenizer and its chat template (e.g. Qwen2.5-7B)."""

    def fits(history: list[dict], label: str) -> bool:
        if len(tokenizer.encode(label, add_special_tokens=False)) > LABEL_TOKEN_LIMIT:
            return False
        conversation = history + [{"role": "assistant", "content": label}]
        return len(tokenizer.apply_chat_template(conversation, tokenize=True)) <= CUTOFF_LEN

    return fits
