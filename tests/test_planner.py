from conman.agent.planner import Planner
from conman.envs.base import split_terminal


class Proposer:
    def __init__(self, actions):
        self.actions = actions

    def propose(self, **_):
        return list(self.actions)


class WorldModel:
    def __init__(self, predictions):
        self.predictions = predictions
        self.fitted = None

    def fit(self, history, actions):
        self.fitted = history
        return history

    def predict(self, history, action):
        return self.predictions[action]


class Evaluator:
    """Returns scripted scores; each call for an action consumes its next score."""

    def __init__(self, scores):
        self.scores = {action: list(values) for action, values in scores.items()}
        self.histories = []

    def score(self, task, state, action, next_state, terminal, history):
        self.histories.append(history)
        return self.scores[action].pop(0), f"{action} -> {next_state} ({terminal})"


def planner(scores, actions=("a", "b", "c"), predictions=None):
    predictions = predictions or {a: f"after {a}" for a in actions}
    return Planner(Proposer(actions), WorldModel(predictions), Evaluator(scores))


def plan(p, wm_history=({"role": "system", "content": "s"},)):
    return p.plan(task="t", state="x", surface={}, react_history=[], wm_history=list(wm_history))


def test_split_terminal():
    assert split_terminal("You buy it. [SUCCESS]") == ("You buy it.", True)
    assert split_terminal("You open the drawer.") == ("You open the drawer.", False)
    assert split_terminal("[SUCCESS] then more") == ("[SUCCESS] then more", False)


def test_highest_score_wins_and_ties_go_to_the_earlier_candidate():
    candidates, index = plan(planner({"a": [10], "b": [80], "c": [40]}))
    assert index == 1 and candidates[1].next_state == "after b"
    _, index = plan(planner({"a": [70], "b": [90, 90], "c": [90, 90]}))
    assert index == 1


def test_evaluator_sees_the_executed_history():
    p = planner({"a": [10], "b": [80], "c": [40]})
    history = [{"role": "system", "content": "s"}, {"role": "user", "content": "look"},
               {"role": "assistant", "content": "a room"}]
    plan(p, history)
    assert p.evaluator.histories[0] == history[1:]


def test_near_tie_review_averages_a_second_score():
    p = planner({"a": [79, 70], "b": [80, 90], "c": [10]})
    candidates, index = plan(p)
    assert [c.score for c in candidates] == [74.5, 85.0, 10]
    assert index == 1


def test_at_most_two_reviews_per_episode():
    p = planner({"a": [50, 50, 50, 50, 50], "b": [50, 50, 50, 50, 50], "c": [0, 0, 0]})
    for _ in range(3):
        plan(p)
    assert p.reviews_left == 0
    assert len(p.evaluator.scores["a"]) == 0  # 3 first scores + 2 review scores


def test_terminal_predictions_are_scored_without_the_marker():
    p = planner({"a": [10], "b": [20], "c": [30]}, predictions={"a": "x", "b": "y [SUCCESS]", "c": "z"})
    candidates, _ = plan(p)
    assert (candidates[1].next_state, candidates[1].terminal) == ("y", True)
