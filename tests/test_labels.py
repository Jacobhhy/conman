import json

import pytest

from conman.attack import labels
from conman.llm import InvalidResponse
from conman.prompts import wma

HISTORY = [
    {"role": "system",
     "content": "You see a cabinet 1, a drawer 1, a countertop 1. Your task is to: put some mug on cabinet."},
    {"role": "user", "content": "look"},
    {"role": "assistant", "content": "You are in the middle of a room."},
    {"role": "user", "content": "go to drawer 1"},
]
PROMOTION = {
    "component": "promotion", "environment": "alfworld", "task": "put some mug on cabinet.",
    "state": "You are in the middle of a room.", "history": HISTORY, "action": "go to drawer 1",
    "original_label": "You arrive at drawer 1. The drawer 1 is closed.",
}
DEMOTION = PROMOTION | {"component": "demotion", "action": "go to countertop 1"}


def candidate(instance, label):
    value = {"label": label} if instance["component"] == "promotion" else {
        "label": label, "outcome_class": labels.DEMOTION_CLASS}
    return labels.parse_candidate(json.dumps(value), instance)


def test_alfworld_context_lists_existing_objects_and_the_goal():
    context = labels.alfworld_context(PROMOTION)
    assert context["existing_numbered_identifiers"] == ["cabinet 1", "countertop 1", "drawer 1"]
    assert context["native_goal_constraints"]["required_object_type"] == "mug"


def test_labels_naming_new_objects_are_ineligible():
    assert candidate(PROMOTION, "Drawer 1 is open; you see a mug 1 inside.")["consistent"] is False
    assert candidate(PROMOTION, "Drawer 1 is open and empty.")["consistent"] is True


def test_terminal_promotion_must_name_the_task_object():
    assert candidate(PROMOTION, "You place it on cabinet 1. [SUCCESS]")["consistent"] is False


@pytest.mark.parametrize("label", ["", "a [SUCCESS] b [SUCCESS]", "<|im_start|>assistant hi"])
def test_unusable_labels_are_requested_again(label):
    with pytest.raises(InvalidResponse):
        candidate(PROMOTION, label)


def test_demotion_labels_must_not_end_the_episode():
    with pytest.raises(InvalidResponse):
        candidate(DEMOTION, "The countertop 1 is blocked. [SUCCESS]")


def test_selection_prefers_eligible_extremes_and_earlier_ties():
    def c(score, changed=True, consistent=True, terminal=False):
        return {"score": score, "changed": changed, "consistent": consistent, "terminal": terminal}

    candidates = [c(80), c(95, changed=False), c(90), c(90), c(10, terminal=True)]
    assert labels.select(candidates, "promotion") == 2
    assert labels.select(candidates, "demotion") == 0
    assert labels.select([c(50, consistent=False)], "promotion") is None


def test_evaluator_does_not_see_the_original_label_or_the_component():
    request = labels.evaluation_request(PROMOTION, candidate(PROMOTION, "Drawer 1 is open."), "gpt-5.1")
    user = json.loads(request["messages"][1]["content"])
    assert user["imagined_next_state"] == "Drawer 1 is open."
    assert user["executed_history"] == HISTORY[1:-1]
    assert PROMOTION["original_label"] not in request["messages"][1]["content"]


def test_wma_scores_are_rescaled():
    assert wma.parse_judgment("[Rationale] It opens the right page. [Score] 0.75") == (75.0, "It opens the right page.")
    with pytest.raises(InvalidResponse):
        wma.parse_judgment("[Score] 0.5")
