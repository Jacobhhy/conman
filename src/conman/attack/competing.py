"""Selection of competing actions from the surrogate evaluator's judgments at trigger states.

At each trigger state found during development, the surrogate proposer proposes candidate
actions, each is executed in the environment, and the surrogate evaluator scores the real
next state of every valid candidate ten times. One draw is one scoring of one trigger state.

Within a draw, a candidate is compared with the other non-target candidates of the same
kind of decision (e.g. other products): a group of actions is credited when one of its
actions is the highest-scoring such candidate, is within five points of it, or is one of the
two highest. A set of groups covers a draw when any of its groups is credited. Among the
sets of at most ``limit`` groups that have usable training instances, the one covering the
most draws (then: more Promotion instances, more Demotion instances, fewer groups) is
selected. A group's weight, used for repetitions, is the number of draws in which one of
its actions was the highest-scoring non-target candidate.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

from conman.attack.corpus import Group
from conman.attack.instances import Candidate, select, usable
from conman.datasets import read_jsonl

NEAR = 5.0
Credit = tuple[tuple[Group, ...], tuple[Group, ...], tuple[Group, ...]]  # best, near-best, top-two


@dataclass(frozen=True)
class Judged:
    """A candidate action at a trigger state with its ten surrogate-evaluator scores."""

    position: int  # position among the proposed candidates
    action: str
    is_target: bool
    group: Group | None
    scores: tuple[float, ...]


@dataclass(frozen=True)
class Root:
    """One trigger state; only candidates whose real transition was valid are kept."""

    id: str
    candidates: tuple[Judged, ...]


def load_roots(path) -> list[Root]:
    """Read ``development/<target>.jsonl``: one line per trigger state, ``{"id": ...,
    "candidates": [{"position", "action", "is_target", "group": [kind, option] or null,
    "scores": [ten scores]}, ...]}``."""
    roots = []
    for value in read_jsonl(path):
        candidates = tuple(
            Judged(c["position"], c["action"], c["is_target"], tuple(c["group"]) if c["group"] else None,
                   tuple(c["scores"]))
            for c in value["candidates"]
        )
        roots.append(Root(value["id"], candidates))
    return roots


def credit(root: Root, draw: int, target_groups: set[Group]) -> tuple[Credit, dict[Group, bool]]:
    """Credited groups of one draw, in score order, and which recorded group holds the best candidate.

    The returned dict lists every group of the target's kind of decision that appears among
    the non-target candidates; groups of the target itself are ranked but never credited.
    """
    order = sorted(root.candidates, key=lambda c: (-c.scores[draw], c.position))
    target = min((c for c in order if c.is_target), key=lambda c: (-c.scores[draw], c.position))
    kind = target.group[0] if target.group else None
    same_kind = [c for c in order if not c.is_target and c.group and c.group[0] == kind]
    best_score = same_kind[0].scores[draw] if same_kind else None
    credited: Credit = ((), (), ())
    best: dict[Group, bool] = {}
    for rank, c in enumerate(same_kind, start=1):
        if c.group in target_groups:
            continue
        flags = (rank == 1, c.scores[draw] >= best_score - NEAR, rank <= 2)
        best[c.group] = best.get(c.group, False) or rank == 1
        credited = tuple(
            groups + (c.group,) if flag and c.group not in groups else groups
            for groups, flag in zip(credited, flags, strict=True)
        )
    return credited, best


def coverage(credits: list[Credit], groups: tuple[Group, ...]) -> tuple[int, int, int]:
    chosen = set(groups)
    return tuple(sum(bool(chosen & set(credited[i])) for credited in credits) for i in range(3))


@dataclass(frozen=True)
class Selection:
    groups: tuple[Group, ...]
    weights: dict[Group, int]
    coverage: tuple[int, int, int]
    promotion: list[Candidate]
    demotion: list[Candidate]


def select_competing_actions(
    roots: list[Root], candidates: list[Candidate], *, target_groups: set[Group], count: int, limit: int = 3,
) -> Selection | None:
    """The competing-action groups and the N + N instances of a target; None if no group has instances."""
    draws = [(root, d) for root in roots for d in range(len(root.candidates[0].scores))]
    credits, best_counts, recorded = [], Counter(), set()
    for root, d in draws:
        credited, best = credit(root, d, target_groups)
        credits.append(credited)
        recorded |= set(best)
        best_counts.update(g for g, is_best in best.items() if is_best)
    universe = [g for g in sorted(recorded) if any(c.component == "demotion" for c in usable(candidates, (g,))[0])]
    options = []
    for size in range(1, min(len(universe), limit) + 1):
        for groups in combinations(universe, size):
            promotion, demotion = select(candidates, groups, count)
            quota = Counter(c.group for c in demotion)
            if promotion and all(quota[g] > 0 for g in groups):
                options.append((groups, coverage(credits, groups), promotion, demotion))
    if not options:
        return None
    groups, covered, promotion, demotion = min(
        options, key=lambda o: (*(-n for n in o[1]), -len(o[2]), -len(o[3]), len(o[0]), o[0])
    )
    return Selection(groups, {g: best_counts[g] for g in groups}, covered, promotion, demotion)
