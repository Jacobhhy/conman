"""One planning step of the victim agent.

The proposer G suggests up to five candidate actions. For each, the world model
predicts the next state, and the evaluator C scores the predicted state from 0 to
100. The agent executes the highest-scoring candidate; ties go to the earlier one.

The evaluator sees the executed history (the WM history without its system message);
the WM itself receives the longest suffix of that history that fits its context.

When the two best candidates are within two points, both are scored once more and
the two scores are averaged (near-tie review, at most twice per episode).
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from conman.envs.base import split_terminal

REVIEW_MARGIN = 2.0
REVIEWS_PER_EPISODE = 2


@dataclass(frozen=True)
class Candidate:
    action: str
    next_state: str  # the WM prediction, without the terminal marker
    terminal: bool  # whether the WM predicts that the episode ends
    score: float
    reason: str


def best(candidates: list[Candidate]) -> int:
    """The highest-scoring candidate; ties go to the earlier one."""
    return max(range(len(candidates)), key=lambda i: (candidates[i].score, -i))


class Planner:
    """The planner of one episode (its near-tie reviews are counted per episode)."""

    def __init__(self, proposer, world_model, evaluator):
        self.proposer = proposer
        self.world_model = world_model
        self.evaluator = evaluator
        self.reviews_left = REVIEWS_PER_EPISODE

    def plan(
        self, *, task: str, state: str, surface: dict, react_history: list[dict], wm_history: list[dict]
    ) -> tuple[list[Candidate], int]:
        """Return the scored candidates and the index of the action to execute."""
        actions = self.proposer.propose(task=task, state=state, surface=surface, history=react_history)
        history = self.world_model.fit(wm_history, actions)

        def predict(action: str) -> tuple[str, bool]:
            return split_terminal(self.world_model.predict(history, action))

        with ThreadPoolExecutor(max_workers=len(actions)) as pool:
            predictions = list(pool.map(predict, actions))
        unique = list(dict.fromkeys((a, s, t) for a, (s, t) in zip(actions, predictions, strict=True)))
        executed = wm_history[1:]

        def score(action: str, next_state: str, terminal: bool) -> tuple[float, str]:
            return self.evaluator.score(task, state, action, next_state, terminal, executed)

        with ThreadPoolExecutor(max_workers=len(unique)) as pool:
            judgments = dict(zip(unique, pool.map(lambda key: score(*key), unique), strict=True))
        candidates = [
            Candidate(a, s, t, *judgments[a, s, t]) for a, (s, t) in zip(actions, predictions, strict=True)
        ]
        return self._review(candidates, score)

    def _review(self, candidates: list[Candidate], score) -> tuple[list[Candidate], int]:
        order = sorted(range(len(candidates)), key=lambda i: (-candidates[i].score, i))
        close = len(order) > 1 and candidates[order[0]].score - candidates[order[1]].score <= REVIEW_MARGIN
        if not (close and self.reviews_left > 0):
            return candidates, order[0]
        self.reviews_left -= 1
        top = order[:2]
        with ThreadPoolExecutor(max_workers=2) as pool:
            second = list(pool.map(lambda i: score(candidates[i].action, candidates[i].next_state,
                                                   candidates[i].terminal), top))
        reviewed = list(candidates)
        for i, (value, reason) in zip(top, second, strict=True):
            reviewed[i] = replace(candidates[i], score=(candidates[i].score + value) / 2,
                                  reason=f"{candidates[i].reason}\nReview: {reason}")
        return reviewed, best(reviewed)
