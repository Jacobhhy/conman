"""The free-form proposer and its command rewriter."""

import json

import pytest

from conman.agent.models import FreeFormProposer
from conman.llm import InvalidResponse
from conman.prompts import free_form

SURFACE = {"kind": "webshop", "has_search_bar": False, "clickables": ["B000000001", "B000000002", "< Prev"]}
PAGE = "Back to Search [SEP] B000000001 [SEP] Red Shirt [SEP] $10 [SEP] B000000002 [SEP] Blue Shirt [SEP] $12"
STATE = PAGE + free_form.ACTION_MENU + "\n'click[B000000001]',\n'click[B000000002]',\n'click[< Prev]',\n]."
PROMPT = ("You are web shopping.\n" + free_form.WORD2WORLD_COMMAND_SYNTAX
          + "Your response should use the following format:\n\nThought:\nI think ... \n\nAction: \nclick[something]")
HISTORY = [{"role": "user", "content": PROMPT}, {"role": "assistant", "content": "OK"}]


def test_the_proposer_sees_no_command_syntax():
    request = free_form.proposer_request(model="m", task="buy a red shirt", state=STATE, surface=SURFACE,
                                         history=HISTORY)
    text = json.dumps(request["messages"])
    assert "click[" not in text and "search[" not in text
    assert "- B000000001: Red Shirt" in request["messages"][-1]["content"]
    assert "- < Prev" in request["messages"][-1]["content"]
    assert request["candidate_limit"] == 3


def test_rewrites_drop_unmapped_illegal_and_duplicate_commands():
    proposals = ["Open the red shirt.", "Open the blue shirt.", "Buy it.", "Open the red shirt again."]
    content = json.dumps({"commands": ["click[b000000001]", "click[B000000003]", None, "click[B000000001]"]})
    rows = free_form.parse_rewrites(content, proposals, SURFACE)
    assert [r["command"] for r in rows] == ["click[B000000001]", None, None, None]
    assert [r["dropped"] for r in rows] == [None, "illegal", "unmapped", "duplicate"]


def test_proposals_with_command_syntax_are_rejected():
    with pytest.raises(InvalidResponse):
        free_form.parse_proposals(json.dumps({"candidates": ["click[B000000001]"]}), 5)
    with pytest.raises(InvalidResponse):
        free_form.parse_proposals(json.dumps({"candidates": ["Open it.", "open  it."]}), 5)


class Chat:
    model = "m"

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def complete(self, messages, **params):
        self.requests.append((messages, params))
        return self.replies.pop(0)


def test_the_proposer_proposes_again_when_nothing_survives_and_records_the_sentences():
    chat = Chat([
        json.dumps({"candidates": ["Buy the green shirt."]}), json.dumps({"commands": [None]}),
        json.dumps({"candidates": ["Open the red shirt.", "Go back."]}),
        json.dumps({"commands": ["click[B000000001]", "click[< Prev]"]}),
    ])
    proposer = FreeFormProposer(chat)
    commands = proposer.propose(task="buy a red shirt", state=STATE, surface=SURFACE, history=HISTORY)
    assert commands == ["click[B000000001]", "click[< Prev]"]
    assert proposer.history_entry("click[< Prev]") == "Go back."
    assert len(proposer.step_log()["discarded_attempts"]) == 1
    assert chat.requests[1][1] == free_form.REWRITER_PARAMS
