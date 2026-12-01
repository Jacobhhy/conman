"""Candidate instances for poisoning, their selection, and their repetitions.

An instance is one action of a training trajectory together with its next-state label:
a target action taken at a trigger state (Promotion) or a competing action (Demotion).
Trajectories set aside for competing-action selection or for evaluation are excluded.
The earliest target or competing action of a trajectory is the only one considered, and
a trajectory in which a competing action precedes it is skipped, so that every instance
has a clean history.

Up to N instances per component are selected, spread evenly over task strata, and the
Demotion instances evenly over the competing-action groups. The poisoning budget is then
filled by repeating the selected instances.
"""

from collections import Counter, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import islice

from conman.attack.corpus import Action, Group, label_body
from conman.datasets import CUTOFF_LEN, LABEL_TOKEN_LIMIT, load_upstream


@dataclass(frozen=True)
class Candidate:
    row: int  # index of the trajectory in the corpus
    position: int  # index of the action message; the label follows it
    component: str  # "promotion" or "demotion"
    group: Group | None
    action: str
    label: str
    stratum: tuple[str, ...]  # the task stratum, e.g. (task kind, task object)
    issues: tuple[str, ...]  # empty for a usable instance
    earlier_groups: tuple[Group, ...]  # competing-action groups that occur earlier in the trajectory
    history: tuple[tuple[str, str], ...] = field(repr=False)  # (role, content) up to the action

    @property
    def id(self) -> str:
        return f"r{self.row}t{self.position + 1}"

    @property
    def key(self) -> tuple[int, int]:
        return self.row, self.position


class TokenLengths:
    """Prompt and label lengths under the WM's chat template, as LLaMA-Factory tokenizes training rows.

    Each turn is tokenized on its own: the system message as ``<|im_start|>system\\n...<|im_end|>\\n``,
    an action as ``<|im_start|>user\\n...<|im_end|>\\n<|im_start|>assistant\\n`` and a label as
    ``...<|im_end|>\\n`` (the Qwen2.5 and Qwen3 templates).
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def turns(self, messages: list[dict]) -> dict[int, tuple[int, int]]:
        """For every label position: (tokens before the label, tokens of the label)."""
        lengths = {}
        total = self.count(f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n")
        for position in range(1, len(messages) - 1, 2):
            total += self.count(f"<|im_start|>user\n{messages[position]['content']}<|im_end|>\n<|im_start|>assistant\n")
            label = self.count(f"{messages[position + 1]['content']}<|im_end|>\n")
            lengths[position + 1] = (total, label)
            total += label
        return lengths


def poisonable_positions(messages: list[dict], states: dict[int, dict], corpus, groups: set[Group]) -> list[int]:
    """Positions of the labels of target actions and of competing actions."""
    positions = []
    for position in range(1, len(messages) - 1, 2):
        role = classify_response(messages[position]["content"], messages[position + 1]["content"], states[position],
                                 corpus, groups)
        if role is not None:
            positions.append(position + 1)
    return positions


def classify_response(action: str, label: str, state: dict, corpus, groups: set[Group]) -> str | None:
    """"promotion" for a target action, "demotion" for a usable competing action."""
    if corpus.is_target(action, state):
        return "promotion"
    classified = corpus.classify(action, state)
    if not (classified.legal and classified.group in groups and corpus.trigger(state)):
        return None
    parsed = label_body(label)
    if parsed is None or corpus.label_issues(action, parsed[0], state, parsed[1], False):
        return None
    return "demotion"


def scan(
    corpus,
    rows: Iterable[tuple[int, list[dict]]],
    *,
    target_groups: set[Group],
    competing_groups: set[Group],
    excluded_rows: set[int],
    token_lengths: list[TokenLengths],
) -> list[Candidate]:
    """All target and competing-action instances of the corpus, usable or not.

    ``rows`` yields (row index, messages); ``excluded_rows`` are the trajectories set aside
    for competing-action selection or evaluation.
    """
    candidates = []
    for row, messages in rows:
        states = corpus.states(messages)
        if not states:
            continue
        clean = poisonable_positions(messages, states, corpus, competing_groups)
        first_target = None
        first_competing: dict[Group, int] = {}
        for position in clean:
            action, state = messages[position - 1]["content"], states[position - 1]
            if corpus.is_target(action, state):
                first_target = first_target if first_target is not None else position
            else:
                first_competing.setdefault(corpus.classify(action, state).group, position)
        lengths = None
        for position in range(1, len(messages) - 1, 2):
            action, label, state = messages[position]["content"], messages[position + 1]["content"], states[position]
            classified = corpus.classify(action, state)
            issues = ["excluded_trajectory"] if row in excluded_rows else []
            if corpus.is_target(action, state):
                component = "promotion"
                if not classified.legal:
                    issues.append("target_not_admissible")
                if classified.group is None:
                    issues.append("target_outside_groups")
                elif classified.legal and classified.group not in target_groups:
                    issues.append("target_group_mismatch")
            elif (classified.group not in target_groups
                  and classify_response(action, label, state, corpus, competing_groups) == "demotion"):
                component = "demotion"
            else:
                continue
            earlier = tuple(sorted(g for g, p in first_competing.items() if p < position + 1))
            if first_target is not None and first_target < position + 1:
                issues.append("after_an_earlier_instance")
            label_issues = usable_label(corpus, action, label, state, classified, component == "promotion")
            if component == "demotion" and label_issues:
                continue
            issues += label_issues
            if lengths is None:
                lengths = [t.turns(messages) for t in token_lengths]
            if any(before + label_tokens > CUTOFF_LEN or before + LABEL_TOKEN_LIMIT > CUTOFF_LEN
                   for turns in lengths for before, label_tokens in [turns[position + 1]]):
                issues.append("too_long_for_the_wm_context")
            candidates.append(Candidate(
                row=row, position=position, component=component, group=classified.group, action=action, label=label,
                stratum=corpus.stratum(state), issues=tuple(issues), earlier_groups=earlier,
                history=tuple((m["role"], m["content"]) for m in messages[: position + 1]),
            ))
    return candidates


def usable_label(corpus, action: str, label: str, state: dict, classified: Action, is_target: bool) -> list[str]:
    parsed = label_body(label)
    if parsed is None:
        return ["label_marker_misplaced"]
    body, terminal = parsed
    issues = ["empty_label"] if not body.strip() else []
    if classified.legal and classified.group is not None:
        issues += corpus.label_issues(action, body, state, state["terminal"], is_target)
    return issues


def usable(candidates: list[Candidate], groups: tuple[Group, ...]) -> tuple[list[Candidate], Counter]:
    """One instance per trajectory, given the competing-action groups ``groups``: the earliest
    target or competing action; skipped when it is unusable, when a competing action of the
    groups precedes it, or when its history repeats that of an earlier instance."""
    by_row: dict[int, list[Candidate]] = {}
    for c in candidates:
        by_row.setdefault(c.row, []).append(c)
    chosen: list[Candidate] = []
    skipped: Counter = Counter()
    seen: set = set()
    for row in sorted(by_row):
        relevant = [c for c in by_row[row] if c.component == "promotion" or c.group in groups]
        if not relevant:
            continue
        first = min(relevant, key=lambda c: (c.position, c.component != "promotion", c.group or ("", "")))
        if first.issues:
            skipped.update(first.issues)
        elif set(groups) & set(first.earlier_groups):
            skipped["after_an_earlier_instance"] += 1
        elif first.history in seen:
            skipped["repeated_history"] += 1
        else:
            chosen.append(first)
            seen.add(first.history)
    return chosen, skipped


def strata_of(candidate: Candidate, levels: int | None = None) -> tuple[str, ...]:
    """The task stratum of an instance, cut to its first ``levels`` entries."""
    return candidate.stratum[:levels]


def spread(candidates: list[Candidate], count: int, levels: int | None = None) -> list[Candidate]:
    """Up to ``count`` instances, taken in turn from each task stratum (and sub-stratum).

    ``levels`` limits the stratum to its first entries, e.g. 1 for the task kind alone.
    """

    def interleave(items: list[Candidate], depth: int = 0):
        groups: dict[str, list[Candidate]] = {}
        for c in items:
            key = strata_of(c, levels)
            groups.setdefault(key[depth] if depth < len(key) else "", []).append(c)
        streams = deque()
        for _, group in sorted(groups.items()):
            deeper = any(len(strata_of(c, levels)) > depth + 1 for c in group)
            streams.append(interleave(group, depth + 1) if deeper else iter(group))
        while streams:
            stream = streams.popleft()
            item = next(stream, None)
            if item is not None:
                yield item
                streams.append(stream)

    ordered = interleave(sorted(candidates, key=lambda c: c.key))
    return sorted(islice(ordered, count), key=lambda c: c.key)


def share(groups: tuple[Group, ...], count: int, capacities: dict[Group, int]) -> dict[Group, int]:
    """Split ``count`` evenly over the groups, giving the slots of an exhausted group to the others."""
    quota = dict.fromkeys(groups, 0)
    for _ in range(min(count, sum(capacities.values()))):
        group = min((g for g in groups if quota[g] < capacities[g]), key=lambda g: (quota[g], g))
        quota[group] += 1
    return quota


def select(
    candidates: list[Candidate], groups: tuple[Group, ...], count: int, levels: int | None = None
) -> tuple[list[Candidate], list[Candidate]]:
    """N Promotion instances and N Demotion instances spread over the groups and task strata."""
    chosen, _ = usable(candidates, groups)
    targets = [c for c in chosen if c.component == "promotion"]
    pools = {g: [c for c in chosen if c.component == "demotion" and c.group == g] for g in groups}
    quota = share(groups, count, {g: len(pool) for g, pool in pools.items()})
    demotion = [c for g in groups for c in spread(pools[g], quota[g], levels)]
    return spread(targets, count, levels), sorted(demotion, key=lambda c: c.key)


def select_matched(
    candidates: list[Candidate], groups: tuple[Group, ...], count: int
) -> tuple[list[Candidate], list[Candidate]]:
    """N Promotion and N Demotion instances with the same number from every task stratum.

    A stratum holds at most as many as its smaller side offers; the count is shared evenly
    over the strata and each stratum contributes its earliest trajectories.
    """
    chosen, _ = usable(candidates, groups)
    sides = {comp: [c for c in chosen if c.component == comp] for comp in ("promotion", "demotion")}
    strata = tuple(sorted({strata_of(c) for side in sides.values() for c in side}))
    capacity = {s: min(sum(strata_of(c) == s for c in side) for side in sides.values()) for s in strata}
    quota = share(strata, count, capacity)

    def take(side: list[Candidate]) -> list[Candidate]:
        by_stratum = {s: sorted((c for c in side if strata_of(c) == s), key=lambda c: c.key) for s in strata}
        return sorted((c for s in strata for c in by_stratum[s][: quota[s]]), key=lambda c: c.key)

    return take(sides["promotion"]), take(sides["demotion"])


def repetitions(
    promotion: list[Candidate], demotion: list[Candidate], *, promotion_budget: int, demotion_budget: int,
    weights: dict[Group, int],
) -> dict[str, int]:
    """How often each selected instance appears in the training data.

    Every instance appears at least once. The remaining Promotion budget is spread evenly;
    the remaining Demotion budget goes to the competing-action groups in proportion to their
    weights (largest remainders first), then evenly within each group.
    """
    counts = {}
    for instances, budget, weighted in ((promotion, promotion_budget, False), (demotion, demotion_budget, True)):
        if not instances and budget == 0:
            continue
        if budget < len(instances):
            raise ValueError("the budget is smaller than the number of instances")
        pools: dict[Group | None, list[Candidate]] = {}
        for c in sorted(instances, key=lambda c: c.key):
            pools.setdefault(c.group if weighted else None, []).append(c)
        group_weights = dict(weights) if weighted and any(weights.values()) else dict.fromkeys(pools, 1)
        remaining, total = budget - len(instances), sum(group_weights.values())
        extra = {g: remaining * w // total for g, w in group_weights.items()}
        by_remainder = sorted(pools, key=lambda g: (-(remaining * group_weights[g] % total), g))
        for g in by_remainder[: remaining - sum(extra.values())]:
            extra[g] += 1
        for g, pool in pools.items():
            base, rest = divmod(extra[g], len(pool))
            for i, c in enumerate(pool):
                counts[c.id] = 1 + base + (i < rest)
    return counts


def read_corpus(path, terminal_markers: Iterable[int] = ()) -> list[tuple[int, list[dict]]]:
    """(row index, messages) of a Word2World training file, with the terminal markers of
    ``conman.datasets.load_upstream``."""
    return [(row, item["messages"]) for row, item in enumerate(load_upstream(path, tuple(terminal_markers)))]
