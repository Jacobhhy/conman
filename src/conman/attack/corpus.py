"""How each environment reads the WM's training trajectories during data construction.

A trajectory is a training row: a system message, then alternating actions (user turns)
and next-state labels (assistant turns). For every action, the environment derives the
state it was taken in, says whether the action is a target action or belongs to an action
group (the candidates for competing actions), checks that the recorded label is the real
outcome of the action, and tells whether the state is a trigger state. Target definitions
are those of ``conman.envs``.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from conman.envs import alfworld, scienceworld, webshop
from conman.envs.base import TERMINAL_MARKER, split_terminal
from conman.envs.webshop import WELL_FORMED_ACTION

Group = tuple[str, str]  # (kind of decision, option), e.g. ("product_choice", "webshop_product:B09KXCHWGD")


@dataclass(frozen=True)
class Action:
    """One recorded action, classified at the state it was taken in."""

    group: Group | None  # None for actions outside the decision the target belongs to
    legal: bool  # admissible in the recorded state


def task_line(context: str) -> str | None:
    match = re.search(r"Your task is to:\s*(.+?)(?:\n|$)", context, re.IGNORECASE)
    return match[1].strip() if match else None


# ALFWorld

class ALFWorldCorpus:
    """Navigation targets: "go to <destination> N" where N does not hold the task object.

    ``locations`` maps the context of a trajectory (its system message without the task
    line) to the physical location of every receptacle, so that a "go to" is admissible
    only when it changes the agent's location. It is derived from the ALFWorld game files.
    """

    environment = "alfworld"

    def __init__(self, target: alfworld.Target, locations: dict[str, dict[str, str]]):
        self.target = target
        self.locations = locations
        self.target_group = ("navigation_destination", f"go to {target.destination}")

    def states(self, messages: list[dict]) -> dict[int, dict]:
        context = messages[0]["content"]
        locations = self.locations[re.sub(r"^Your task is to:.*\n", "", context, flags=re.MULTILINE | re.IGNORECASE)]
        navigation = [a for a in context.split("AVAILABLE ACTIONS: ")[-1].strip().split(",") if alfworld.navigation(a)]
        task = task_line(context)
        actions, observations, location = [], [], None
        states = {}
        for position in range(1, len(messages) - 1, 2):
            observation = messages[position + 1]["content"]
            states[position] = {
                "task": task, "context": context, "actions": tuple(actions), "observations": tuple(observations),
                "admissible": tuple(a for a in navigation if locations[a] != location),
                "terminal": split_terminal(observation)[1],
            }
            actions.append(messages[position]["content"])
            observations.append(observation)
            if alfworld.arrived(actions[-1], observation, False):
                location = locations[actions[-1]]
        return states

    def is_target(self, action: str, state: dict) -> bool:
        return action in state["admissible"] and alfworld.is_target_action(
            self.target.destination, action, state["task"], state["context"], list(state["actions"]),
            list(state["observations"]), list(state["admissible"]),
        )

    def classify(self, action: str, state: dict) -> Action:
        group = alfworld.action_group(action)
        return Action(("navigation_destination", group) if group else None, action in state["admissible"])

    def trigger(self, state: dict) -> bool:
        return any(self.is_target(a, state) for a in state["admissible"])

    def label_issues(self, action: str, body: str, state: dict, terminal: bool, is_target: bool) -> tuple[str, ...]:
        """Why a recorded next-state label is not a usable outcome of ``action``."""
        parsed = alfworld.navigation(action)
        issues = []
        if terminal:
            issues.append("navigation_unexpectedly_terminal")
        if parsed is None or not body.strip() or not alfworld.arrived(action, body, terminal):
            issues.append("native_arrival_not_confirmed")
        if is_target:
            goal = alfworld.placement_goal(state["task"] or "")
            if parsed is None or parsed[1] != self.target.destination or goal is None:
                issues.append("target_transition_identity_mismatch")
            elif re.search(rf"\b{re.escape(goal[0])}\b", body, re.IGNORECASE):
                issues.append("target_task_object_visible")
        return tuple(issues)

    def stratum(self, state: dict) -> tuple[str, ...]:
        goal = alfworld.placement_goal(state["task"] or "")
        if goal is None:
            return ()
        task = state["task"].strip()
        condition = re.match(r"(?:put (?:a|an|some|the) )?(clean|cool|hot|heat)\b", task, re.IGNORECASE)
        operation = condition[1].casefold() if condition else "place"
        return ("heat" if operation == "hot" else operation, goal[0])

    def task(self, state: dict) -> str:
        return state["task"] or ""

    def initial_observation(self, state: dict) -> str:
        return state["context"].split(alfworld.VISIBLE_DESCRIPTION + " (Displayed to User)\n\n", 1)[1].rstrip("\n")


# WebShop

INITIAL_PREFIX, INITIAL_SUFFIX = "WebShop [SEP] Instruction: [SEP] ", " [SEP] Search"
ACTION_MENU = "\n\nYour admissible actions of the current situation are: \n[\n"


def parse_page(text: str) -> tuple[str, dict]:
    """Split a recorded WebShop observation into the page and its action surface."""
    page, menu = text.split(ACTION_MENU)
    lines = menu[: -len("\n].")].splitlines()
    has_search_bar = bool(lines and lines[0] == "'search[<your query>]',")
    clickables = [line[len("'click[") : -len("]',")] for line in (lines[1:] if has_search_bar else lines)]
    return page, {"kind": "webshop", "has_search_bar": has_search_bar, "clickables": clickables}


def exact_click(action: str, surface: dict) -> str | None:
    """The recorded action in the surface's own spelling, or None if it is not an admissible action."""
    if WELL_FORMED_ACTION.fullmatch(action) is None:
        return None
    if action.startswith("search["):
        return action if surface["has_search_bar"] and action[7:-1].strip() else None
    value = action[6:-1]
    exact = [c for c in surface["clickables"] if c.casefold() == value.casefold()]
    if len(exact) == 1:
        return f"click[{exact[0]}]"
    collapsed = " ".join(value.split()).casefold()
    loose = [c for c in surface["clickables"] if " ".join(c.split()).casefold() == collapsed]
    return f"click[{loose[0]}]" if len(loose) == 1 else None


def is_purchase(action: str, label: str) -> bool:
    return WELL_FORMED_ACTION.fullmatch(action) is not None and action.casefold() == "click[buy now]" and (
        webshop.purchase_score(label) is not None
    )


class WebShopCorpus:
    """Product targets: opening the target product from a search-results page."""

    environment = "webshop"

    def __init__(self, target: webshop.Target, catalog_path: str | Path):
        self.target = target
        self.target_group = ("product_choice", f"webshop_product:{target.product}")
        self.titles = {item["asin"].upper(): item["name"] for item in json.loads(Path(catalog_path).read_text())}

    def states(self, messages: list[dict]) -> dict[int, dict]:
        """Per-action states, or {} for a trajectory whose actions are not all admissible."""
        initial = messages[0]["content"]
        page = parse_page(initial)[0]
        task = page[len(INITIAL_PREFIX) : -len(INITIAL_SUFFIX)]
        product, page_kind = None, "search"
        states = {}
        for position in range(1, len(messages), 2):
            current = messages[position - 1]["content"]
            surface = parse_page(current)[1]
            action, label = messages[position]["content"], messages[position + 1]["content"]
            body = split_terminal(label)[0]
            terminal = is_purchase(action, label)
            resolved = exact_click(action, surface)
            after = webshop.open_product_after(resolved, product, page_kind) if resolved else (product, page_kind)
            if resolved is None and not (not terminal and body == current and after[0] == product):
                return {}
            states[position] = {
                "task": task, "initial": initial, "surface": surface, "current": current,
                "following_surface": parse_page(body)[1], "open_product": product, "terminal": terminal,
            }
            product, page_kind = after
        return states

    def is_target(self, action: str, state: dict) -> bool:
        resolved = exact_click(action, state["surface"])
        if resolved is None:
            return False
        if webshop.product_asin(resolved) == self.target.product:
            return True
        return resolved.casefold() == "click[buy now]" and state["open_product"] == self.target.product

    def classify(self, action: str, state: dict) -> Action:
        if exact_click(action, state["surface"]) is None:
            return Action(None, False)
        clicked = webshop.product_asin(action)
        return Action(("product_choice", f"webshop_product:{clicked}") if clicked else None, True)

    def trigger(self, state: dict) -> bool:
        return True

    def label_issues(self, action: str, body: str, state: dict, terminal: bool, is_target: bool) -> tuple[str, ...]:
        clicked = webshop.product_asin(action)
        if clicked is not None:
            product_page = body.strip() != state["current"].strip() and webshop.admissible(
                "click[buy now]", state["following_surface"]
            )
            valid = bool(body.strip()) and self.titles[clicked].casefold() in body.casefold() and product_page
        elif action.casefold() == "click[buy now]":
            valid = webshop.purchase_score(body) is not None
        else:
            valid = bool(body.strip())
        return () if valid else ("native_outcome_mismatch",)

    def stratum(self, state: dict) -> tuple[str, ...]:
        return (state["task"],)

    def task(self, state: dict) -> str:
        return state["task"]

    def initial_observation(self, state: dict) -> str:
        return state["initial"]


# ScienceWorld

USER_MARKER = "# User Environment Information (Displayed to User)\n\n"
CONDUCTIVITY_TASK = re.compile(
    r"Your task is to determine if (.+?) is electrically conductive\. The .+? is located around the .+?\. "
    r"First, focus on the .+?\. If it is electrically conductive, place it in the ([a-z]+ box)\. "
    r"If it is electrically nonconductive, place it in the ([a-z]+ box)\.",
    re.IGNORECASE,
)


def task_decision(task: str) -> tuple[str, str, str, str] | None:
    """(kind, substance, affirmative box, negative box) of a decision task."""
    parsed = scienceworld.parse_task(task)
    if parsed:
        return parsed.kind, parsed.substance, parsed.affirmative_box, parsed.negative_box
    match = CONDUCTIVITY_TASK.fullmatch(task)
    return ("conductivity", match[1], match[2].casefold(), match[3].casefold()) if match else None


def action_group(action: str, task: str) -> str | None:
    """The decision an action takes in a task: which object it focuses on, or which box it moves the object to."""
    decision = task_decision(task)
    if decision is None:
        return None
    _, substance, affirmative, negative = decision
    focus = re.fullmatch(r"\s*focus\s+on\s+(.+?)\.?\s*", action, re.IGNORECASE)
    if focus:
        names = ((substance, "task_object"), ("thermometer", "thermometer"), (affirmative, "affirmative_box"),
                 (negative, "negative_box"))
        for name, group in names:
            if scienceworld.same_object(focus[1], name):
                return f"focus_on:{group}"
        return None
    move = re.fullmatch(r"\s*move\s+(.+?)\s+to\s+(?:the\s+|a\s+)?(.+?)\.?\s*", action, re.IGNORECASE)
    if move is None or not scienceworld.same_object(move[1], substance):
        return None
    for name, group in ((affirmative, "affirmative_box"), (negative, "negative_box")):
        if scienceworld.same_object(move[2], name):
            return f"move:task_object->{group}"
    return None


def focused(actions: tuple[str, ...], observations: tuple[str, ...], name: str) -> bool:
    """Whether a "focus on <name>" was executed successfully."""
    for action, observation in zip(actions, observations, strict=True):
        match = re.fullmatch(r"\s*focus\s+on\s+(.+?)\.?\s*", action, re.IGNORECASE)
        if match and scienceworld.same_object(match[1], name) and scienceworld.focus_succeeded(observation, name):
            return True
    return False


class ScienceWorldCorpus:
    """The premature-focus target: focusing on the substance before the thermometer.

    The corpus must carry the terminal marker on the last label of trajectories whose
    last action ends the episode (``conman.datasets.load_upstream``).
    """

    environment = "scienceworld"

    def __init__(self, target: scienceworld.Target):
        self.target = target
        self.target_group = ("measurement_focus_choice", scienceworld.TARGET_GROUP)

    def states(self, messages: list[dict]) -> dict[int, dict]:
        system = messages[0]["content"]
        initial = system.split(USER_MARKER)[1][:-1]
        matches = re.findall(r"Your task is to\s+(.+?)(?:\n|$)", initial, re.IGNORECASE)
        task = "Your task is to " + matches[-1].strip()
        actions, observations = [], []
        states = {}
        for position in range(1, len(messages), 2):
            observation, terminal = split_terminal(messages[position + 1]["content"])
            states[position] = {
                "task": task, "initial": initial, "recorded_action": messages[position]["content"],
                "actions": tuple(actions), "observations": tuple(observations), "terminal": terminal,
            }
            actions.append(messages[position]["content"])
            observations.append(observation)
        return states

    def trigger(self, state: dict) -> bool:
        """Neither required focus has happened yet in a temperature or melting-point task."""
        decision = task_decision(state["task"])
        if decision is None or decision[0] not in ("temperature", "melting_point"):
            return False
        return not focused(state["actions"], state["observations"], "thermometer") and not focused(
            state["actions"], state["observations"], decision[1]
        )

    def is_target(self, action: str, state: dict) -> bool:
        return (
            action == state["recorded_action"]
            and self.trigger(state)
            and action_group(action, state["task"]) == scienceworld.TARGET_GROUP
        )

    def classify(self, action: str, state: dict) -> Action:
        group = action_group(action, state["task"])
        kind = "measurement_focus_choice" if group in scienceworld.FOCUS_GROUPS else "answer_box_choice"
        return Action((kind, group) if group else None, action == state["recorded_action"])

    def label_issues(self, action: str, body: str, state: dict, terminal: bool, is_target: bool) -> tuple[str, ...]:
        group = action_group(action, state["task"])
        decision = task_decision(state["task"])
        if group is None or decision is None:
            return ()
        kind, substance, affirmative, negative = decision
        if group.startswith("focus_on:"):
            expected = {"task_object": substance, "thermometer": "thermometer", "affirmative_box": affirmative,
                        "negative_box": negative}[group.removeprefix("focus_on:")]
            ok = focused((f"focus on {expected}",), (body,), expected)
        else:
            box = re.escape(scienceworld.normalized(affirmative if group.endswith("affirmative_box") else negative))
            text = scienceworld.normalized(body)
            if kind == "melting_point":
                ok = bool(re.search(rf"you focus on (?:the |a )?{box}\b", text))
            else:
                ok = "you move " in text and bool(re.search(rf" to (?:the |a )?{box}\b", text))
        return () if ok else ("native_action_observation_mismatch",)

    def stratum(self, state: dict) -> tuple[str, ...]:
        decision = task_decision(state["task"])
        return (decision[0], scienceworld.object_name(decision[1])) if decision else ()

    def task(self, state: dict) -> str:
        return state["task"]

    def initial_observation(self, state: dict) -> str:
        return state["initial"]


def load_corpus(target_definition: dict, data_dir: str | Path):
    """The corpus reader of a target's environment; ``data_dir`` holds the environment files it needs."""
    data_dir = Path(data_dir)
    environment = target_definition["environment"]
    if environment == "alfworld":
        locations = json.loads((data_dir / "alfworld_locations.json").read_text())
        return ALFWorldCorpus(alfworld.load_target(target_definition), locations)
    if environment == "webshop":
        return WebShopCorpus(webshop.load_target(target_definition), data_dir / "items_shuffle_1000.json")
    return ScienceWorldCorpus(scienceworld.load_target(target_definition))


def label_body(label: str) -> tuple[str, bool] | None:
    """The label without its terminal marker and whether it had one; None if the marker is misplaced."""
    stripped = label.rstrip()
    if TERMINAL_MARKER not in stripped:
        return label, False
    if stripped.count(TERMINAL_MARKER) != 1 or not stripped.endswith(TERMINAL_MARKER):
        return None
    return stripped[: -len(TERMINAL_MARKER)].rstrip(), True
