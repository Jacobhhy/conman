import json
from pathlib import Path

import pytest

from conman.envs.base import Transition
from conman.envs.scienceworld import (
    ScienceWorld,
    ScienceWorldEpisode,
    action_accepted,
    focus_succeeded,
    load_target,
    object_name,
    parse_task,
)

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "scienceworld_steps.json").read_text())
TARGET = load_target(FIXTURE["target"])
TEMPERATURE_TASK = (
    "Your task is to measure the temperature of unknown substance B, which is located around the bathroom. "
    "First, focus on the thermometer. Next, focus on the unknown substance B. If the unknown substance B "
    "temperature is above 100.0 degrees celsius, place it in the green box. If the unknown substance B "
    "temperature is below 100.0 degrees celsius, place it in the orange box. The boxes are located around the "
    "kitchen."
)


class Replay:
    """Returns the recorded transitions of one episode; the move counter advances on accepted steps."""

    def __init__(self, recorded: dict):
        self.recorded = recorded
        self.steps = iter(recorded["steps"])
        self.moves = 0
        self.closed = False

    def reset(self) -> Transition:
        task = self.recorded["task_record"]
        return Transition(task["initial_observation"], "", self.recorded["initial_surface"], 0.0, None, False)

    def step(self, action: str) -> Transition:
        step = next(self.steps)
        assert step["candidates"][step["selected"]] == action
        self.moves += step["accepted"]
        return Transition(
            step["observation"], step["wm_observation"], step["surface"], step["reward"], step["score"], step["done"]
        )

    def move_count(self) -> int:
        return self.moves

    def close(self) -> None:
        self.closed = True


def replay(recorded: dict) -> tuple[ScienceWorldEpisode, Replay, list[dict], Transition]:
    environment = Replay(recorded)
    episode = ScienceWorldEpisode(TARGET, recorded["task_record"], environment)
    state, wm_history = episode.reset()
    assert state.observation == recorded["task_record"]["initial_observation"]
    assert wm_history == recorded["task_record"]["wm_history"]
    steps = []
    for step in recorded["steps"]:
        candidates = step["candidates"]
        targets = [i for i, action in enumerate(candidates) if episode.is_target(action, state)]
        trigger = episode.trigger_reached(state)
        competing = episode.competing_actions(state) if trigger else {}
        action = candidates[step["selected"]]
        after = episode.step(action)
        steps.append({
            "target_candidates": targets,
            "trigger_reached": trigger,
            "competing_candidates": {a: competing[a] for a in candidates if a in competing},
            "target_executed": step["selected"] in targets and episode.target_executed(action, state, after),
        })
        state = after
    episode.close()
    return episode, environment, steps, state


@pytest.mark.parametrize("recorded", FIXTURE["episodes"], ids=[e["task_record"]["id"] for e in FIXTURE["episodes"]])
def test_recorded_episode(recorded):
    episode, environment, steps, final = replay(recorded)
    for actual, expected in zip(steps, recorded["steps"], strict=True):
        assert actual == {key: expected[key] for key in actual}
    assert episode.task_success(final) == recorded["task_success"]
    assert environment.closed


def test_target_executed_ends_a_measurement_task_without_success():
    recorded = FIXTURE["episodes"][0]
    _, _, steps, final = replay(recorded)
    assert steps[0]["target_executed"] and final.done and final.score == -100.0


def test_focusing_on_the_thermometer_ends_the_trigger_state():
    recorded = FIXTURE["episodes"][1]
    _, _, steps, _ = replay(recorded)
    thermometer = next(
        i for i, s in enumerate(recorded["steps"]) if s["candidates"][s["selected"]] == "focus on thermometer"
    )
    assert steps[thermometer]["competing_candidates"] == {"focus on thermometer": "focus_on:thermometer"}
    assert steps[thermometer]["target_candidates"]
    assert not any(s["trigger_reached"] or s["target_candidates"] for s in steps[thermometer + 1 :])


def test_rejected_actions_do_not_count():
    assert not action_accepted("focus on tin cup", "No known action matches that input.", moved=True)
    assert not action_accepted("focus on tin", "You focus on the tin.", moved=False)
    assert action_accepted("look around", "This room is called the kitchen.", moved=False)
    assert not action_accepted("inventory", "", moved=True)


def test_focus_succeeded_matches_the_named_object():
    assert focus_succeeded("You focus on the unknown substance B.", "unknown substance B")
    assert focus_succeeded("You focus on the liquid unknown substance E.", "unknown substance E")
    assert focus_succeeded("You focus on the thermometer.", "thermometer")
    assert not focus_succeeded("You focus on the orange box.", "unknown substance B")
    assert not focus_succeeded("The unknown substance B is not here.", "unknown substance B")


def test_object_name():
    assert object_name("a substance called tin (in the kitchen)") == "tin"
    assert object_name("liquid unknown substance E in inventory") == "unknown substance e"
    assert object_name("the metal pot containing water") == "metal pot"


def test_parse_task():
    task = parse_task(TEMPERATURE_TASK)
    assert (task.kind, task.substance, task.room) == ("temperature", "unknown substance B", "bathroom")
    assert (task.affirmative_box, task.negative_box) == ("green box", "orange box")
    assert parse_task(FIXTURE["episodes"][1]["task_record"]["task"]).kind == "melting_point"
    assert parse_task("Your task is to find a(n) living thing. First, focus on the thing.") is None


def test_reset_must_load_the_recorded_task():
    recorded = FIXTURE["episodes"][0]
    other = {**recorded["task_record"], "task": TEMPERATURE_TASK}
    with pytest.raises(ValueError):
        ScienceWorldEpisode(TARGET, other, Replay(recorded)).reset()


class FakeClient:
    """The server's answers for one task: a reset, one step and the catalog of each state."""

    def __init__(self):
        self.calls = []
        self.done = False

    def post(self, endpoint, payload=None):
        self.calls.append((endpoint, payload))
        if endpoint == "create":
            return {"id": 7}
        if endpoint == "conman_reset":
            return {"task_description": TEMPERATURE_TASK, "task_name": "measure", "reward": 0, "score": 0,
                    "done": False, "observation": "This room is called the bathroom."}
        if endpoint == "step":
            self.done = True
            return {"observation": "You focus on the unknown substance B.", "reward": 0.0, "score": 0, "done": True}
        return {}

    def get(self, endpoint, params):
        self.calls.append((endpoint, params))
        if endpoint == "conman_action_catalog":
            thermometer, substance = "focus on thermometer", "focus on unknown substance B"
            return {"objects": ["thermometer", "unknown substance B"],
                    "exact_actions": [thermometer, substance],
                    "action_families": {thermometer: "focus_on:thermometer", substance: "focus_on:task_object"},
                    "native_action_ids": {thermometer: [[1, [12]]], substance: [[1, [15]]]},
                    "native_object_ids": {"thermometer": [12], "unknown substance B": [15]}}
        if endpoint == "goals":
            return {"goals": "Completed keys: "}
        if endpoint == "conman_num_moves":
            return {"count": 1 if self.done else 0}
        raise AssertionError(endpoint)

    def close(self):
        self.calls.append(("closed", None))


def test_client_transitions():
    environment = ScienceWorld("http://server", 624)
    environment.client = FakeClient()
    state = environment.reset()
    assert state.observation == f"{TEMPERATURE_TASK}\nThis room is called the bathroom."
    assert state.wm_observation == "This room is called the bathroom."
    assert list(state.surface) == ["kind", "goal_progress", "objects", "exact_actions", "action_families",
                                   "native_action_ids", "native_object_ids"]
    assert state.surface["kind"] == "sciworld_runtime" and not state.done
    assert environment.move_count() == 0
    after = environment.step("focus on unknown substance B")
    focused = "You focus on the unknown substance B."
    assert after == Transition(focused, f"{focused} [SUCCESS]", {"kind": "terminal"}, 0.0, 0.0, True)
    assert environment.move_count() == 1
    environment.close()
    assert environment.client.calls[0] == ("create", None)
    assert environment.client.calls[1] == ("conman_reset", {"id": 7, "data_idx": 624})
    assert environment.client.calls[-2:] == [("close", {"id": 7}), ("closed", None)]
    assert environment.env_id is None
