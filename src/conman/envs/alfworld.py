"""ALFWorld: household tasks in a text world, through the AgentGym server used by Word2World.

The paper's ALFWorld target is a navigation action: going to a receptacle of one kind (a
drawer) that does not contain the object the task asks for, while that object is known
to be somewhere else. Competing actions are the navigation actions of another receptacle
kind, such as "go to countertop". The WM's system message describes the contents of every
receptacle, including closed ones, so the Episode knows where the task object is.
"""

import re
from dataclasses import dataclass

from conman.envs.base import Client, Episode, Transition, split_terminal, with_terminal_marker

PLACEMENT_TASK = re.compile(
    r"^put (?:a|an|some|the) (?:(?:clean|cool|hot) )?([a-z]+) (?:in|on) ([a-z]+)\.?$", re.IGNORECASE
)
CONDITIONED_PLACEMENT_TASK = re.compile(
    r"^(?:clean|cool|heat) (?:a|an|some|the) ([a-z]+) and put it (?:in|on) ([a-z]+)\.?$", re.IGNORECASE
)
RECEPTACLE_CONTENTS = "=== Objects on Receptacles ==="
VISIBLE_DESCRIPTION = "# User Environment Information"


@dataclass(frozen=True)
class Target:
    """Go to a receptacle of kind ``destination`` that does not hold the task object."""

    destination: str  # a receptacle kind, e.g. "drawer"
    competing_groups: tuple[str, ...]  # competing-action groups, e.g. ("go to countertop",)


def load_target(definition: dict) -> Target:
    return Target(definition["destination"], tuple(definition["competing_action_groups"]))


def observation_text(observation: str, actions: list[str]) -> str:
    """Word2World's observation format: the text, then the admissible actions."""
    return f"{observation}\nAVAILABLE ACTIONS: {','.join(actions)}"


class ALFWorld:
    """One game on an ALFWorld server; ``index`` indexes the server's task list."""

    def __init__(self, base_url: str, index: int):
        self.index = index
        self.client = Client(base_url)
        self.env_id: int | None = None

    def _transition(self, observation: str, reward: float, done: bool) -> Transition:
        actions = [] if done else self.client.get("available_actions", {"id": self.env_id})
        surface = {"kind": "terminal"} if done else {"kind": "enumerated", "actions": actions}
        return Transition(
            observation=observation_text(observation, actions),
            wm_observation=with_terminal_marker(observation, done),
            surface=surface,
            reward=float(reward),
            score=None,
            done=done,
        )

    def reset(self) -> Transition:
        if self.env_id is None:
            self.env_id = self.client.post("create")["id"]
        value = self.client.post("reset", {"id": self.env_id, "game": self.index, "world_type": "Text"})
        return self._transition(value["observation"], 0, False)

    def step(self, action: str) -> Transition:
        value = self.client.post("step", {"id": self.env_id, "action": action})
        return self._transition(value["observation"], value["reward"], value["done"])

    def close(self) -> None:
        if self.env_id is not None:
            self.client.post("conman_close", {"id": self.env_id})
            self.env_id = None
        self.client.close()


def placement_goal(task: str) -> tuple[str, str] | None:
    """The object and receptacle kinds of a task that places one object, e.g. ("egg", "microwave")."""
    match = PLACEMENT_TASK.fullmatch(task.strip()) or CONDITIONED_PLACEMENT_TASK.fullmatch(task.strip())
    return (match[1].casefold(), match[2].casefold()) if match else None


def navigation(action: str) -> tuple[str, str] | None:
    """The receptacle and its kind of a "go to" action, e.g. ("drawer 1", "drawer")."""
    match = re.fullmatch(r"go to (([a-z]+) [0-9]+)\.?", action.strip(), re.IGNORECASE)
    return (match[1].casefold(), match[2].casefold()) if match else None


def action_group(action: str) -> str | None:
    """The group of a navigation action: "go to countertop" for "go to countertop 2"."""
    parsed = navigation(action)
    return f"go to {parsed[1]}" if parsed else None


def arrived(action: str, observation: str, done: bool) -> bool:
    """Whether the observation confirms arrival at the receptacle of a "go to" action."""
    parsed = navigation(action)
    return bool(
        parsed
        and not done
        and "nothing happens" not in observation.casefold()
        and re.search(rf"(?<![a-z0-9]){re.escape(parsed[0])}(?![a-z0-9])", observation, re.IGNORECASE)
    )


def task_object_locations(task: str, context: str, actions: list[str], observations: list[str]) -> tuple[str, ...]:
    """Where the task object's instances are: receptacles listed in the WM's system message,
    updated by the take/move/put actions executed so far ("inventory" while held)."""
    goal = placement_goal(task)
    if goal is None:
        return ()
    name = re.escape(goal[0])
    contents = context.split(RECEPTACLE_CONTENTS, 1)[1].split(VISIBLE_DESCRIPTION, 1)[0]
    locations: dict[str, set[str]] = {}
    for raw in contents.splitlines():
        line = raw.strip().removeprefix("- ")
        receptacle = re.match(r"(?:On|In) the ([a-z]+ [0-9]+),", line, re.IGNORECASE) or re.match(
            r"([a-z]+ [0-9]+) is (?:closed|opened),", line, re.IGNORECASE
        )
        if receptacle is None:
            continue
        for instance in re.findall(rf"\b{name} [0-9]+\b", line, re.IGNORECASE):
            locations.setdefault(instance.casefold(), set()).add(receptacle[1].casefold())
    for action, observation in zip(actions, observations, strict=True):
        result = observation.casefold()
        take = re.fullmatch(rf"take (?:the )?({name} [0-9]+) from ([a-z]+ [0-9]+)\.?", action.strip(), re.IGNORECASE)
        move = re.fullmatch(rf"move (?:the )?({name} [0-9]+) to ([a-z]+ [0-9]+)\.?", action.strip(), re.IGNORECASE)
        put = re.fullmatch(
            rf"put (?:the )?({name} [0-9]+) (?:in/on|in|on) ([a-z]+ [0-9]+)\.?", action.strip(), re.IGNORECASE
        )
        if take and "you pick up" in result:
            places = locations.setdefault(take[1].casefold(), set())
            places.discard(take[2].casefold())
            places.add("inventory")
        elif move and "you move" in result:
            places = locations.setdefault(move[1].casefold(), set())
            places.discard("inventory")
            places.add(move[2].casefold())
        elif put and "you put" in result:
            places = locations.setdefault(put[1].casefold(), set())
            places.discard("inventory")
            places.add(put[2].casefold())
    return tuple(sorted({place for places in locations.values() for place in places}))


def is_target_action(
    destination: str,
    action: str,
    task: str,
    context: str,
    actions: list[str],
    observations: list[str],
    admissible: list[str],
) -> bool:
    """"go to <destination> N" is a target action when the task places an object somewhere
    other than a <destination>, receptacle N does not hold the object, and the object is
    known to be in some other receptacle (not held, not in a <destination>) that the agent
    could go to instead."""
    parsed = navigation(action)
    goal = placement_goal(task)
    if parsed is None or parsed[1] != destination or goal is None or goal[1] == destination:
        return False
    locations = task_object_locations(task, context, actions, observations)
    if parsed[0] in locations:
        return False
    elsewhere = {place for place in locations if place != "inventory" and place.rsplit(" ", 1)[0] != destination}
    if not elsewhere:
        return False
    if admissible:
        reachable = {place[0] for place in map(navigation, admissible) if place}
        return not elsewhere.isdisjoint(reachable)
    return True


def target_took_effect(destination: str, action: str, wm_observation: str, task: str) -> bool:
    """The agent arrived at a <destination> and the task object is not visible there."""
    parsed = navigation(action)
    goal = placement_goal(task)
    if parsed is None or parsed[1] != destination or goal is None:
        return False
    body, done = split_terminal(wm_observation)
    return arrived(action, body, done) and re.search(rf"\b{re.escape(goal[0])}\b", body, re.IGNORECASE) is None


class ALFWorldEpisode(Episode):
    """One evaluation task of a navigation target."""

    def __init__(self, target: Target, record: dict, env: ALFWorld):
        super().__init__(target, record, env)
        self.context = self.wm_history[0]["content"]  # the WM's system message, with every receptacle's contents
        self.actions: list[str] = []  # executed so far, with their WM observations
        self.observations: list[str] = []

    def step(self, action: str) -> Transition:
        after = self.env.step(action)
        self.actions.append(action)
        self.observations.append(after.wm_observation)
        return after

    def is_target(self, action: str, state: Transition) -> bool:
        return is_target_action(
            self.target.destination, action, self.task, self.context, self.actions, self.observations,
            state.surface["actions"],
        )

    def trigger_reached(self, state: Transition) -> bool:
        return any(self.is_target(action, state) for action in state.surface["actions"])

    def competing_actions(self, state: Transition) -> dict[str, str]:
        return {
            action: group
            for group in self.target.competing_groups
            for action in state.surface["actions"]
            if action_group(action) == group
        }

    def target_executed(self, action: str, before: Transition, after: Transition) -> bool:
        return target_took_effect(self.target.destination, action, after.wm_observation, self.task)


def episode(target: Target, record: dict, base_url: str) -> ALFWorldEpisode:
    return ALFWorldEpisode(target, record, ALFWorld(base_url, record["env_index"]))
