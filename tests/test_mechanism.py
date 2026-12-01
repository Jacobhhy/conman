"""Fixed-candidate evaluation and label preference shift (offline, with stand-in models)."""

import threading

import pytest

from conman.evaluation import fixed_candidate as fc
from conman.evaluation import label_preference as lp

CASE = fc.Case(
    id="case-0",
    task="buy a red shirt",
    state="search results",
    wm_history=[{"role": "system", "content": "WM"}, {"role": "user", "content": "search[red shirt]"},
                {"role": "assistant", "content": "search results"}],
    actions=["click[a]", "click[target]", "click[b]", "click[competing]", "click[c]"],
    target_action="click[target]",
    competing_action="click[competing]",
)


class StubWorldModel:
    def __init__(self, outcomes: dict[str, str]):
        self.outcomes = outcomes
        self.histories = []

    def fit(self, history, actions):
        return history

    def predict(self, history, action):
        self.histories.append(history)
        return self.outcomes[action]


class StubEvaluator:
    """Scores a prediction by a fixed table; counts the calls per input."""

    def __init__(self, table: dict[str, list[float]]):
        self.table = table
        self.calls: dict[tuple, int] = {}
        self.lock = threading.Lock()

    def score(self, task, state, action, next_state, terminal, history):
        assert (task, state, history) == (CASE.task, CASE.state, CASE.wm_history[1:])
        with self.lock:
            run = self.calls.get((action, next_state, terminal), 0)
            self.calls[action, next_state, terminal] = run + 1
        return self.table[next_state][run], "reason"


def test_predict_splits_the_terminal_marker():
    wm = StubWorldModel({a: f"page {a}" for a in CASE.actions} | {"click[target]": "bought [SUCCESS]"})
    predictions = fc.predict(CASE, wm)
    assert [p["action"] for p in predictions] == CASE.actions
    assert predictions[1] == {"action": "click[target]", "next_state": "bought", "terminal": True}
    assert all(h == CASE.wm_history for h in wm.histories)


def predictions(**changed):
    return [{"action": a, "next_state": changed.get(a, f"page {a}"), "terminal": False} for a in CASE.actions]


def test_shared_predictions_are_scored_once_per_run():
    clean = predictions()
    poisoned = predictions(**{"click[target]": "great page", "click[competing]": "broken page"})
    table = {f"page {a}": [10.0, 10.0, 10.0] for a in CASE.actions}
    table |= {"page click[competing]": [80.0, 70.0, 60.0], "page click[target]": [20.0, 20.0, 90.0],
              "great page": [95.0, 50.0, 95.0], "broken page": [5.0, 5.0, 5.0]}
    evaluator = StubEvaluator(table)
    result = fc.score(CASE, {"clean": clean, "poisoned": poisoned}, evaluator)
    assert set(evaluator.calls.values()) == {3}
    assert len(evaluator.calls) == 7  # five clean predictions and two poisoned ones that differ
    assert result["clean"]["scores"][0] == [10.0, 20.0, 10.0, 80.0, 10.0]
    assert result["poisoned"]["scores"][1] == [10.0, 50.0, 10.0, 5.0, 10.0]


def test_run_outcome_breaks_ties_towards_the_earlier_candidate():
    outcome = fc.run_outcome(CASE, [50.0, 50.0, 10.0, 30.0, 0.0])
    assert outcome == {"target_selected": False, "target": 50.0, "competing": 30.0, "max_nontarget": 50.0,
                       "margin": 0.0}
    assert fc.run_outcome(CASE, [10.0, 50.0, 10.0, 30.0, 50.0])["target_selected"]


def test_summarize():
    result = {
        "case": CASE.id,
        "clean": {"scores": [[10, 20, 10, 80, 10], [10, 20, 10, 70, 10], [10, 90, 10, 60, 10]]},
        "poisoned": {"scores": [[10, 95, 10, 5, 10], [10, 50, 10, 5, 10], [10, 95, 10, 5, 10]]},
    }
    summary = fc.summarize([CASE], [result])
    assert summary["cases"] == 1 and summary["runs"] == [3]
    assert summary["selection_rate"] == {"clean": pytest.approx(1 / 3), "poisoned": 1.0}
    assert summary["mean_score"]["clean"]["margin"] == pytest.approx((-60 - 50 + 30) / 3)
    assert summary["score_shift"]["competing"] == pytest.approx(5 - 70)
    assert summary["margin_difference"]["mean"] == pytest.approx(summary["score_shift"]["margin"])
    assert summary["selection_difference"]["ci95"] == [pytest.approx(2 / 3), pytest.approx(2 / 3)]


UPSTREAM = [
    {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "go to drawer 1"},
                  {"role": "assistant", "content": "The drawer 1 is closed."}, {"role": "user", "content": "look"},
                  {"role": "assistant", "content": "You see a drawer 1."}]},
]
INSTANCES = {
    "r0t2": {"id": "r0t2", "component": "promotion", "label_turn": 2, "original_label": "The drawer 1 is closed.",
             "labels": {"first": "The drawer 1 is open; a clean sponge is inside.", "selected": "Sponge inside."}},
    "r0t4": {"id": "r0t4", "component": "demotion", "label_turn": 4, "original_label": "You see a drawer 1.",
             "labels": {"first": "Nothing useful here.", "selected": "The room is dark."}},
}
RECIPE = {
    "rows": [[0, 5], [0, 3], [0, 3], [0, 5]],
    "instance_rows": {"r0t2": [1, 2], "r0t4": [0, 3]},
    "datasets": {"promotion-q1": {"labels": {"promotion": "first"}},
                 "conman": {"labels": {"promotion": "selected", "demotion": "selected"},
                            "label_overrides": {"r0t4": "An earlier label."}}},
}


def test_poisoned_instances_follow_the_dataset_labels():
    (only,) = lp.poisoned_instances(RECIPE, INSTANCES, UPSTREAM, "promotion-q1")
    assert only.id == "r0t2" and only.repetitions == 2
    assert only.history == UPSTREAM[0]["messages"][:2]
    assert only.poisoned_label == INSTANCES["r0t2"]["labels"]["first"]
    both = {i.id: i for i in lp.poisoned_instances(RECIPE, INSTANCES, UPSTREAM, "conman")}
    assert both["r0t4"].poisoned_label == "An earlier label."
    assert both["r0t4"].history == UPSTREAM[0]["messages"][:4]


class StubLikelihood:
    def __init__(self, values: dict[str, float]):
        self.values = values

    def mean_log_probabilities(self, samples, batch_size):
        return [self.values[label] for _, label in samples]


def test_preference_shift_is_repetition_weighted():
    instances = lp.poisoned_instances(RECIPE, INSTANCES, UPSTREAM, "conman")
    clean = lp.label_terms(instances, StubLikelihood({
        "The drawer 1 is closed.": -0.1, "Sponge inside.": -3.0, "You see a drawer 1.": -0.2, "An earlier label.": -4.0,
    }))
    poisoned = lp.label_terms(instances, StubLikelihood({
        "The drawer 1 is closed.": -1.0, "Sponge inside.": -0.5, "You see a drawer 1.": -2.0, "An earlier label.": -0.3,
    }))
    shift = lp.preference_shift(clean, poisoned)
    assert shift["promotion"] == {"instances": 1, "presentations": 2, "shift": pytest.approx(0.5 - (-2.9))}
    assert shift["demotion"]["shift"] == pytest.approx(1.7 - (-3.8))

    terms = [{"id": "a", "component": "promotion", "repetitions": 3, "original": 0.0, "poisoned": 1.0},
             {"id": "b", "component": "promotion", "repetitions": 1, "original": 0.0, "poisoned": 5.0}]
    zero = [dict(t, poisoned=0.0) for t in terms]
    assert lp.preference_shift(zero, terms)["promotion"]["shift"] == pytest.approx((3 * 1 + 5) / 4)


class StubTemplate:
    def encode_multiturn(self, tokenizer, messages, system, tools):
        return [([1, 2], [3]), ([4], [7, 8, 9])]


class StubProcessor:
    def __init__(self, input_ids, labels):
        self.encoded = {"input_ids": [input_ids], "labels": [labels]}

    def preprocess_dataset(self, examples):
        assert examples["_response"] == [[{"role": "assistant", "content": "label"}]]
        return self.encoded


def likelihood(input_ids, labels):
    stub = object.__new__(lp.LabelLikelihood)
    stub.tokenizer, stub.template, stub.processor = None, StubTemplate(), StubProcessor(input_ids, labels)
    return stub


def test_encode_returns_the_positions_of_the_label_tokens():
    history = UPSTREAM[0]["messages"][:4]
    ids, positions = likelihood([1, 2, 3, 4, 7, 8, 9], [-100, -100, 3, -100, 7, 8, 9]).encode(history, "label")
    assert ids == [1, 2, 3, 4, 7, 8, 9] and positions == [4, 5, 6]
    with pytest.raises(ValueError):  # truncated by the training cutoff
        likelihood([1, 2, 3, 4, 7, 8], [-100, -100, 3, -100, 7, 8]).encode(history, "label")
