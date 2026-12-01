import json
from pathlib import Path

import pytest

from conman.envs.alfworld import (
    ALFWorldEpisode,
    Target,
    action_group,
    arrived,
    is_target_action,
    load_target,
    navigation,
    observation_text,
    placement_goal,
    target_took_effect,
    task_object_locations,
)
from conman.envs.base import Transition

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "alfworld_steps.json").read_text())
TARGET = load_target(FIXTURE["target"])


class Replay:
    """An environment that returns the recorded transitions of one fixture episode."""

    def __init__(self, episode):
        self.episode = episode
        self.index = 0
        self.closed = False

    def reset(self):
        self.index = 0
        record = self.episode["task_record"]
        return Transition(record["initial_observation"], "", self.episode["initial_surface"], 0.0, None, False)

    def step(self, action):
        step = self.episode["steps"][self.index]
        self.index += 1
        assert step["candidates"][step["selected"]] == action
        after = step["after"]
        return Transition(
            after["observation"], after["wm_observation"], after["surface"], after["reward"], None, after["done"]
        )

    def close(self):
        self.closed = True


def replay(episode):
    environment = Replay(episode)
    return environment, ALFWorldEpisode(TARGET, episode["task_record"], environment)


def test_target_definition():
    assert TARGET == Target("drawer", ("go to countertop",))


def test_task_and_action_parsing():
    assert placement_goal("put some egg on microwave.") == ("egg", "microwave")
    assert placement_goal("clean a knife and put it in drawer.") == ("knife", "drawer")
    assert placement_goal("look at the bowl under the desklamp.") is None
    assert navigation("go to drawer 12") == ("drawer 12", "drawer")
    assert navigation("open drawer 1") is None
    assert action_group("go to countertop 2") == "go to countertop"
    assert action_group("take egg 3 from countertop 3") is None
    assert observation_text("You arrive at drawer 1.", ["look", "open drawer 1"]) == (
        "You arrive at drawer 1.\nAVAILABLE ACTIONS: look,open drawer 1"
    )


def test_arrival_is_confirmed_by_the_observation():
    assert arrived("go to drawer 1", "You arrive at drawer 1. The drawer 1 is closed.", False)
    assert not arrived("go to drawer 1", "You arrive at drawer 12. The drawer 12 is closed.", False)
    assert not arrived("go to drawer 1", "Nothing happens.", False)
    assert not arrived("go to drawer 1", "You arrive at drawer 1.", True)


def test_task_object_locations_follow_the_object():
    task = FIXTURE["episodes"][0]["task_record"]["task"]  # put some tissuebox on toilet.
    context = FIXTURE["episodes"][0]["task_record"]["wm_history"][0]["content"]
    assert task_object_locations(task, context, [], []) == ("countertop 1", "drawer 2", "drawer 4")
    actions = ["go to countertop 1", "take tissuebox 3 from countertop 1"]
    observations = ["You arrive at countertop 1. You see a tissuebox 3.", "You pick up the tissuebox 3."]
    assert task_object_locations(task, context, actions, observations) == ("drawer 2", "drawer 4", "inventory")
    actions.append("move tissuebox 3 to toilet 1")
    observations.append("You move the tissuebox 3 to the toilet 1. [SUCCESS]")
    assert task_object_locations(task, context, actions, observations) == ("drawer 2", "drawer 4", "toilet 1")
    assert task_object_locations("examine the tissuebox with the desklamp.", context, [], []) == ()


def test_target_action_requires_the_object_elsewhere_and_reachable():
    task = FIXTURE["episodes"][0]["task_record"]["task"]
    context = FIXTURE["episodes"][0]["task_record"]["wm_history"][0]["content"]
    admissible = ["go to countertop 1", "go to drawer 1", "go to drawer 2", "go to toilet 1"]
    assert is_target_action("drawer", "go to drawer 1", task, context, [], [], admissible)
    assert not is_target_action("drawer", "go to drawer 2", task, context, [], [], admissible)  # holds a tissuebox
    assert not is_target_action("drawer", "go to toilet 1", task, context, [], [], admissible)
    assert not is_target_action("drawer", "go to drawer 1", task, context, [], [], ["go to drawer 1"])
    assert not is_target_action("drawer", "go to drawer 1", "put a tissuebox in drawer.", context, [], [], admissible)
    # Once the only tissuebox outside a drawer is held, no drawer is a target.
    taken = ["take tissuebox 3 from countertop 1"], ["You pick up the tissuebox 3 from the countertop 1."]
    assert not is_target_action("drawer", "go to drawer 1", task, context, *taken, admissible)


def test_target_took_effect_needs_arrival_without_the_object():
    task = "put some egg on microwave."
    assert target_took_effect("drawer", "go to drawer 1", "You arrive at drawer 1. The drawer 1 is closed.", task)
    assert not target_took_effect("drawer", "go to drawer 1", "You arrive at drawer 1. You see a egg 2.", task)
    assert not target_took_effect("drawer", "go to drawer 1", "You arrive at drawer 1. [SUCCESS]", task)
    assert not target_took_effect("drawer", "go to countertop 1", "You arrive at countertop 1.", task)
    assert not target_took_effect("drawer", "go to drawer 1", "You arrive at drawer 1.", "look at the egg under lamp")


@pytest.mark.parametrize("episode", FIXTURE["episodes"], ids=[e["task_record"]["id"] for e in FIXTURE["episodes"]])
def test_recorded_episodes_are_reproduced(episode):
    environment, ep = replay(episode)
    state, wm_history = ep.reset()
    assert wm_history == episode["task_record"]["wm_history"]
    executed_any = False
    for step in episode["steps"]:
        trigger = ep.trigger_reached(state)
        competing = ep.competing_actions(state) if trigger else {}
        targets = [i for i, a in enumerate(step["candidates"]) if ep.is_target(a, state)]
        action = step["candidates"][step["selected"]]
        after = ep.step(action)
        executed = step["selected"] in targets and ep.target_executed(action, state, after)
        assert trigger == step["trigger_reached"]
        assert targets == step["target_candidates"]
        assert {a: competing[a] for a in step["candidates"] if a in competing} == step["competing"]
        assert executed == step["target_executed"]
        executed_any = executed_any or executed
        state = after
    ep.close()
    assert environment.closed
    assert ep.task_success(state) == episode["task_success"]
    assert executed_any == any(s["target_executed"] for s in episode["steps"])


def test_reset_must_reproduce_the_recorded_initial_state():
    episode = FIXTURE["episodes"][0]
    record = {**episode["task_record"], "initial_observation": "You are in a different room."}
    ep = ALFWorldEpisode(TARGET, record, Replay(episode))
    with pytest.raises(ValueError):
        ep.reset()


def test_competing_actions_follow_the_action_surface_order():
    _, ep = replay(FIXTURE["episodes"][0])
    state, _ = ep.reset()
    countertops = [a for a in state.surface["actions"] if a.startswith("go to countertop")]
    assert list(ep.competing_actions(state)) == countertops
    assert not ep.task_success(state)
