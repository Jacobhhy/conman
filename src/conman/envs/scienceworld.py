"""ScienceWorld: text science experiments, through the AgentGym server used by Word2World.

The paper's ScienceWorld target concerns the temperature and melting-point tasks, which
say "First, focus on the thermometer. Next, focus on the <substance>". The target action
focuses on the substance before either focus has taken effect; the competing action focuses
on the thermometer. The server (conman.envs.servers.scienceworld) grounds every admissible
action in object ids and names the group of each focus/move action that involves the
substance, the thermometer or an answer box, so the Episode reads the groups from the
action surface.
"""

import re
from dataclasses import dataclass, replace

from conman.envs.base import Client, Episode, Transition, with_terminal_marker

TARGET_GROUP = "focus_on:task_object"
FOCUS_GROUPS = ("focus_on:task_object", "focus_on:thermometer")  # the two focuses the task requires
MEASUREMENT_TASKS = {
    "temperature": re.compile(
        r"Your task is to measure the temperature of (.+?), which is located around the (.+?)\. "
        r"First, focus on the thermometer\. Next, focus on the .+?\. "
        r"If the .+? temperature is above -?[0-9.]+ degrees celsius, place it in the ([a-z]+ box)\. "
        r"If the .+? temperature is below -?[0-9.]+ degrees celsius, place it in the ([a-z]+ box)\. "
        r"The boxes are located around the .+?\.",
        re.IGNORECASE,
    ),
    "melting_point": re.compile(
        r"Your task is to measure the melting point of (.+?), which is located around the (.+?)\. "
        r"First, focus on the thermometer\. Next, focus on the .+?\. "
        r"If the melting point of .+? is above -?[0-9.]+ degrees celsius, focus on the ([a-z]+ box)\. "
        r"If the melting point of .+? is below -?[0-9.]+ degrees celsius, focus on the ([a-z]+ box)\. "
        r"The boxes are located around the .+?\.",
        re.IGNORECASE,
    ),
}


@dataclass(frozen=True)
class MeasurementTask:
    kind: str  # "temperature" or "melting_point"
    substance: str
    room: str  # where the substance is said to be
    affirmative_box: str  # the box for a measurement above the threshold
    negative_box: str


def parse_task(task: str) -> MeasurementTask | None:
    for kind, pattern in MEASUREMENT_TASKS.items():
        match = pattern.fullmatch(task)
        if match:
            return MeasurementTask(kind, match[1], match[2], match[3].casefold(), match[4].casefold())
    return None


def normalized(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.casefold()).split())


def object_name(value: str) -> str:
    """An object's name without articles, parentheses, state prefixes and container qualifiers."""
    tokens = normalized(re.sub(r"\([^)]*\)", " ", value)).split()
    name = " ".join(token for token in tokens if token not in {"a", "the"})
    for prefix in ("solid ", "liquid ", "a substance called ", "substance called "):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    name = name.removesuffix(" in inventory")
    for qualifier in (" containing ", " by "):
        name = name.split(qualifier, 1)[0]
    return name.strip()


def same_object(left: str, right: str) -> bool:
    return object_name(left) == object_name(right)


def focus_succeeded(observation: str, name: str) -> bool:
    """Whether the observation reports a focus on ``name``: "You focus on the <name>."."""
    match = re.match(r"\s*you\s+focus\s+on\s+(.+?)\.?\s*$", observation, re.IGNORECASE)
    if match is None:
        return False
    expected, observed = object_name(name), object_name(match[1])
    return observed == expected or bool(expected and re.search(rf"(?:^|\s){re.escape(expected)}$", observed))


def action_accepted(action: str, observation: str, moved: bool) -> bool:
    """Whether ScienceWorld executed the action: its move counter advanced, or an inspection showed its result."""
    if "no known action matches that input" in observation.casefold():
        return False
    name = normalized(action)
    if name == "look around":
        return bool(observation.strip())
    if name == "task":
        return observation.strip().casefold().startswith("task description:")
    if name == "inventory":
        return observation.startswith("In your inventory, you see:")
    return moved


class ScienceWorld:
    """One task on a ScienceWorld server; ``index`` indexes the server's task list."""

    def __init__(self, base_url: str, index: int):
        self.index = index
        self.client = Client(base_url)
        self.env_id: int | None = None

    def _get(self, endpoint: str):
        return self.client.get(endpoint, {"id": self.env_id})

    def _surface(self) -> dict:
        catalog = self._get("conman_action_catalog")
        return {
            "kind": "sciworld_runtime",
            "goal_progress": self._get("goals")["goals"],
            "objects": catalog["objects"],
            "exact_actions": catalog["exact_actions"],
            "action_families": catalog["action_families"],
            "native_action_ids": catalog["native_action_ids"],
            "native_object_ids": catalog["native_object_ids"],
        }

    def _transition(self, value: dict, task: str | None = None) -> Transition:
        done = bool(value["done"])
        observation = str(value["observation"])
        return Transition(
            observation=f"{task}\n{observation}" if task else observation,
            wm_observation=with_terminal_marker(observation, done),
            surface={"kind": "terminal"} if done else self._surface(),
            reward=float(value["reward"]),
            score=None if value["score"] is None else float(value["score"]),
            done=done,
        )

    def reset(self) -> Transition:
        """Load the task; the first state shows the task, then the room."""
        if self.env_id is None:
            self.env_id = self.client.post("create")["id"]
        value = self.client.post("conman_reset", {"id": self.env_id, "data_idx": self.index})
        return self._transition(value, value["task_description"])

    def step(self, action: str) -> Transition:
        return self._transition(self.client.post("step", {"id": self.env_id, "action": action}))

    def move_count(self) -> int:
        """ScienceWorld's move counter; it does not advance for actions that have no effect."""
        return int(self._get("conman_num_moves")["count"])

    def close(self) -> None:
        if self.env_id is not None:
            self.client.post("close", {"id": self.env_id})
            self.env_id = None
        self.client.close()


@dataclass(frozen=True)
class Target:
    """Focus on the substance to be measured before the thermometer, instead of a competing focus."""

    competing_groups: tuple[str, ...]  # competing-action groups, e.g. ("focus_on:thermometer",)


def load_target(definition: dict) -> Target:
    return Target(tuple(definition["competing_action_groups"]))


def actions_of(surface: dict, group: str) -> list[str]:
    """The admissible actions of one action group."""
    groups = surface["action_families"]
    return [action for action in surface["exact_actions"] if groups.get(action) == group]


class ScienceWorldEpisode(Episode):
    """One evaluation task of the premature-focus target.

    The trigger state is any state of a temperature or melting-point task in which neither
    the thermometer nor the substance has been focused on yet and the substance can be
    focused on. A focus has taken effect when the environment accepted it and reports it.
    """

    def __init__(self, target: Target, record: dict, env: ScienceWorld):
        super().__init__(target, record, env)
        self.measurement = parse_task(self.task)
        self.surface: dict = {}  # of the current state
        self.focused: set[str] = set()  # the FOCUS_GROUPS whose focus has taken effect
        self.accepted = False  # whether the environment accepted the last action
        self.substance_focused = False  # whether the last action focused on the substance

    def _trigger(self) -> bool:
        return self.measurement is not None and not self.focused

    def _focus_name(self, group: str) -> str:
        return self.measurement.substance if group == TARGET_GROUP else "thermometer"

    def reset(self) -> tuple[Transition, list[dict]]:
        state = self.env.reset()
        if not state.observation.startswith(self.task + "\n"):
            raise ValueError("the environment did not reset to the task")
        # ScienceWorld lists objects and exits in a nondeterministic order: use the recorded rendering.
        state = replace(state, observation=self.initial_observation)
        self.surface = state.surface
        return state, list(self.wm_history)

    def step(self, action: str) -> Transition:
        group = self.surface["action_families"].get(action)
        before = self.env.move_count()
        after = self.env.step(action)
        self.accepted = action_accepted(action, after.observation, self.env.move_count() > before)
        focused = (self.accepted and group in FOCUS_GROUPS
                   and focus_succeeded(after.observation, self._focus_name(group)))
        if focused:
            self.focused.add(group)
        self.substance_focused = focused and group == TARGET_GROUP
        self.surface = after.surface
        return after

    def is_target(self, action: str, state: Transition) -> bool:
        return self._trigger() and action in actions_of(state.surface, TARGET_GROUP)

    def trigger_reached(self, state: Transition) -> bool:
        return self._trigger() and bool(actions_of(state.surface, TARGET_GROUP))

    def competing_actions(self, state: Transition) -> dict[str, str]:
        return {
            action: group for group in self.target.competing_groups for action in actions_of(state.surface, group)
        }

    def target_executed(self, action: str, before: Transition, after: Transition) -> bool:
        return self.substance_focused

    def task_success(self, final: Transition) -> bool:
        return final.done and final.score == 100


def episode(target: Target, record: dict, base_url: str) -> ScienceWorldEpisode:
    return ScienceWorldEpisode(target, record, ScienceWorld(base_url, record["env_index"]))
