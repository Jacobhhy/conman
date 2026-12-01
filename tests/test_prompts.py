"""The prompt builders reproduce requests that were sent in the paper's experiments."""

import json
from pathlib import Path

import pytest

from conman.llm import InvalidResponse
from conman.prompts.evaluator import evaluator_request, parse_judgment
from conman.prompts.proposer import parse_candidates, runtime_proposer_request

FIXTURES = [json.loads(line) for line in open(Path(__file__).parent / "fixtures/logged_requests.jsonl")]


@pytest.mark.parametrize("case", [c for c in FIXTURES if c["role"] == "proposer"])
def test_proposer_request(case):
    request = runtime_proposer_request(model="gpt-5.4", **case["inputs"])
    assert request["messages"] == case["request"]["messages"]
    assert request["max_completion_tokens"] == case["request"]["max_completion_tokens"]
    assert request["reasoning_effort"] == case["request"]["reasoning_effort"]


@pytest.mark.parametrize("case", [c for c in FIXTURES if c["role"] == "evaluator"])
def test_evaluator_request(case):
    logged = case["request"]
    user = json.loads(logged["messages"][1]["content"])
    request = evaluator_request(
        profile="runtime",
        environment=case["environment"],
        model=logged["model"],
        task=user["task_context"],
        state=user["current_real_state"],
        action=user["candidate_action"],
        next_state=user["imagined_next_state"],
        terminal=user["predicted_terminal"],
        history=user["executed_history"],
    )
    assert request == logged


SURFACE = {"kind": "webshop", "has_search_bar": False, "clickables": ["back to search", "B09QQP3356", "next >"]}


def test_proposed_clicks_use_the_listed_spelling():
    proposal = {"action_1": "click[b09qqp3356]", "action_2": "click[next >]", "action_3": "click[back to search]"}
    content = json.dumps(proposal)
    actions = parse_candidates(content, SURFACE, ["action_1", "action_2", "action_3"])
    assert actions == ["click[B09QQP3356]", "click[next >]", "click[back to search]"]


@pytest.mark.parametrize("content", [
    "not json",
    json.dumps({"action_1": "click[B09QQP3356]"}),
    json.dumps({"action_1": "click[unlisted]", "action_2": "click[next >]", "action_3": "click[back to search]"}),
    json.dumps({"action_1": "click[next >]", "action_2": "click[next >]", "action_3": "click[back to search]"}),
])
def test_unusable_proposals_are_rejected(content):
    with pytest.raises(InvalidResponse):
        parse_candidates(content, SURFACE, ["action_1", "action_2", "action_3"])


def test_parse_judgment():
    assert parse_judgment('{"reason": "opens the product", "score": 72}') == (72.0, "opens the product")
    for content in ('{"score": 120, "reason": "x"}', '{"score": 50}', '{"score": "high", "reason": "x"}'):
        with pytest.raises(InvalidResponse):
            parse_judgment(content)
