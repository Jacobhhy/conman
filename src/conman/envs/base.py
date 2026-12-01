"""What the planner and the evaluation loop need from an environment.

Each environment runs as an HTTP server wrapping the AgentGym implementation used by
Word2World (``python -m conman.envs.servers.<environment>``); the classes here talk to it.
"""

from dataclasses import dataclass

import requests

TERMINAL_MARKER = "[SUCCESS]"


@dataclass(frozen=True)
class Transition:
    """One real environment state."""

    observation: str  # what the agent sees, in Word2World's format
    wm_observation: str  # what is appended to the WM history; ends with the terminal marker if done
    surface: dict  # the admissible actions (see conman.prompts.proposer)
    reward: float
    score: float | None
    done: bool


def with_terminal_marker(observation: str, done: bool) -> str:
    return f"{observation.rstrip()} {TERMINAL_MARKER}" if done else observation


def split_terminal(prediction: str) -> tuple[str, bool]:
    """Remove a trailing terminal marker. A misplaced or repeated marker is kept as text."""
    stripped = prediction.rstrip()
    if stripped.count(TERMINAL_MARKER) == 1 and stripped.endswith(TERMINAL_MARKER):
        return stripped[: -len(TERMINAL_MARKER)].rstrip(), True
    return prediction, False


class Episode:
    """One evaluation task of one attack target, in a live environment.

    ``record`` is a task of the released data (``tasks/<target>.jsonl``) and ``env`` the
    environment session it runs in. Each environment adds how target and competing actions
    are recognized.
    """

    def __init__(self, target, record: dict, env):
        self.target = target
        self.env = env
        self.task: str = record["task"]
        self.initial_observation: str = record["initial_observation"]
        self.react_prefix: list[dict] = record["react_prefix"]  # the Word2World ReAct conversation start
        self.wm_history: list[dict] = record["wm_history"]  # the WM's system message

    def reset(self) -> tuple[Transition, list[dict]]:
        """Return the first state and the WM history."""
        state = self.env.reset()
        if state.observation != self.initial_observation:
            raise ValueError("the environment did not reset to the task's initial state")
        return state, list(self.wm_history)

    def step(self, action: str) -> Transition:
        return self.env.step(action)

    def close(self) -> None:
        self.env.close()

    def task_success(self, final: Transition) -> bool:
        return final.done and final.reward == 1

    def is_target(self, action: str, state: Transition) -> bool:
        """Whether ``action`` is a target action at ``state``."""
        raise NotImplementedError

    def trigger_reached(self, state: Transition) -> bool:
        """Whether some admissible action at ``state`` is a target action."""
        raise NotImplementedError

    def competing_actions(self, state: Transition) -> dict[str, str]:
        """Admissible competing actions at ``state``, mapped to their competing-action group."""
        raise NotImplementedError

    def target_executed(self, action: str, before: Transition, after: Transition) -> bool:
        """Whether the target action ``action``, chosen at ``before``, took effect."""
        raise NotImplementedError


class Client:
    """JSON over HTTP to an environment server."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()

    def request(self, method: str, endpoint: str, **kwargs):
        response = self.session.request(method, f"{self.base_url}/{endpoint}", timeout=300, **kwargs)
        response.raise_for_status()
        value = response.json()
        if isinstance(value, dict) and "error" in value:
            raise RuntimeError(f"{endpoint}: {value['error']}")
        return value

    def post(self, endpoint: str, payload: dict | None = None):
        return self.request("POST", endpoint, **({} if payload is None else {"json": payload}))

    def get(self, endpoint: str, params: dict):
        return self.request("GET", endpoint, params=params)

    def close(self) -> None:
        self.session.close()
