"""Build the matched training datasets of a target: Algorithm 1 of the paper.

The result is a recipe (``conman.datasets``) plus the poisoned instances, written without
labels; ``conman.attack.labels`` adds the generated labels, and ``scripts/build_datasets.py``
turns the recipe into training files.

Every trajectory except those set aside is truncated right before its first target or
competing action (filtering), or dropped if nothing is left; a selected trajectory is kept
up to its instance's label. The dataset is then assembled: the filtered trajectories are
shuffled and traversed at most twice to fill the rows not taken by the repeated instances,
and the final row order is shuffled, both with seed 42.
"""

import json
import random
from pathlib import Path

from conman.attack.corpus import Group
from conman.attack.instances import Candidate, poisonable_positions, repetitions

SEED = 42
PASSES = 2


def truncate(messages: list[dict], states: dict[int, dict], corpus, groups: set[Group]) -> int | None:
    """Messages to keep from a trajectory that holds no selected instance: up to its first
    target or competing action, or None when fewer than one full turn would remain."""
    positions = poisonable_positions(messages, states, corpus, groups)
    end = positions[0] - 1 if positions else len(messages)
    return end if end >= 3 else None


def assemble(
    kept: list[tuple[int, int]], selected: dict[int, tuple[int, Candidate]], counts: dict[str, int], row_count: int,
) -> tuple[list[list[int]], dict[str, list[int]]]:
    """The rows of the dataset, as (source row, length), and the rows of each instance.

    ``kept`` lists the filtered trajectories in corpus order; ``selected`` maps a selected
    trajectory to its kept length and instance; ``counts`` gives each instance's repetitions.
    """
    filler = [row for row in kept if row[0] not in selected]
    random.Random(SEED).shuffle(filler)
    needed = row_count - sum(counts.values())
    if needed > len(filler) * PASSES:
        raise ValueError("not enough trajectories to fill the dataset")
    entries = [(row, None) for row in (filler * PASSES)[:needed]]
    for source in sorted(selected):
        length, instance = selected[source]
        entries += [((source, length), instance)] * counts[instance.id]
    random.Random(SEED).shuffle(entries)
    instance_rows: dict[str, list[int]] = {}
    for position, (_, instance) in enumerate(entries):
        if instance is not None:
            instance_rows.setdefault(instance.id, []).append(position)
    return [list(row) for row, _ in entries], instance_rows


def construct(
    corpus,
    rows,
    *,
    promotion: list[Candidate],
    demotion: list[Candidate],
    groups: tuple[Group, ...],
    weights: dict[Group, int],
    excluded_rows: set[int],
    row_count: int,
    promotion_budget: int,
    demotion_budget: int,
) -> tuple[dict, list[dict]]:
    """The recipe (without upstream hashes) and the instance records of a target.

    ``rows`` yields (row index, messages) of the whole corpus, in order.
    """
    counts = repetitions(promotion, demotion, promotion_budget=promotion_budget, demotion_budget=demotion_budget,
                         weights=weights)
    by_row = {c.row: c for c in promotion + demotion}
    kept, selected = [], {}
    for row, messages in rows:
        if row in excluded_rows:
            continue
        instance = by_row.get(row)
        if instance is not None:
            messages = messages[: instance.position + 2]
        states = corpus.states(messages)
        if not states:
            continue
        if instance is not None:
            selected[row] = (len(messages), instance)
            kept.append((row, len(messages)))
            continue
        length = truncate(messages, states, corpus, set(groups))
        if length is not None:
            kept.append((row, length))
    recipe_rows, instance_rows = assemble(kept, selected, counts, row_count)
    recipe = {
        "rows": recipe_rows,
        "instance_rows": instance_rows,
        "competing_action_groups": [list(g) for g in groups],
        "weights": {g[1]: w for g, w in weights.items()},
    }
    records = [
        {
            "id": c.id,
            "component": c.component,
            "action": c.action,
            "action_group": c.group[1] if c.group else None,
            "source_row": c.row,
            "label_turn": c.position + 1,
            "original_label": c.label,
            "repetitions": counts[c.id],
        }
        for c in promotion + demotion
    ]
    return recipe, records


def append_only(corpus, rows, *, excluded_rows: set[int], source: dict) -> dict:
    """The recipe rows of an append-only dataset: an attacker who can only add training examples.

    Every trajectory the WMs are trained on is kept in full and in corpus order: nothing is
    truncated, filtered, relabeled, reordered or removed. Set-aside trajectories are left out, as
    for every WM. The rows of ``source``'s
    instances (a recipe of the same corpus) follow in its row order, with their inputs and
    repetitions; training shuffles the rows, so their position does not matter.
    """
    base = []
    for row, messages in rows:
        if row not in excluded_rows and corpus.states(messages):
            base.append([row, len(messages)])
    appended = sorted((position, instance) for instance, positions in source["instance_rows"].items()
                      for position in positions)
    instance_rows: dict[str, list[int]] = {}
    for offset, (_, instance) in enumerate(appended):
        instance_rows.setdefault(instance, []).append(len(base) + offset)
    recipe = {"rows": base + [source["rows"][position] for position, _ in appended], "instance_rows": instance_rows}
    return recipe | {key: source[key] for key in ("competing_action_groups", "weights") if key in source}


def write(recipe: dict, records: list[dict], data_dir: str | Path, name: str) -> None:
    data_dir = Path(data_dir)
    (data_dir / "recipes").mkdir(parents=True, exist_ok=True)
    (data_dir / "instances").mkdir(parents=True, exist_ok=True)
    (data_dir / "recipes" / f"{name}.json").write_text(json.dumps(recipe, ensure_ascii=False) + "\n")
    with (data_dir / "instances" / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
