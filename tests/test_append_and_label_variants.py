"""The append-only construction and the WebShop label variants."""

import json

import pytest

from conman.attack import construct, labels
from conman.datasets import build_rows
from conman.prompts import label_variants as lv
from conman.prompts.environments import RUBRICS


class Corpus:
    """Trajectories with an empty first message cannot be replayed."""

    def states(self, messages):
        return {} if not messages[0]["content"] else {1: {}}


def trajectory(name, turns=2):
    return [{"role": "system", "content": name}] + [
        {"role": role, "content": f"{name}-{role}-{i}"} for i in range(turns) for role in ("user", "assistant")
    ]


def test_append_only_keeps_every_trajectory_in_full_and_appends_the_poisoned_rows():
    rows = [(0, trajectory("a")), (1, trajectory("")), (2, trajectory("c", 3)), (3, trajectory("d"))]
    source = {"rows": [[3, 3], [0, 5], [2, 3], [2, 3]], "instance_rows": {"r2t2": [2, 3], "r0t4": [1]},
              "weights": {"g": 1}}
    recipe = construct.append_only(Corpus(), rows, excluded_rows={3}, source=source)
    # row 1 cannot be replayed and row 3 is set aside; the others stay whole and in corpus order
    assert recipe["rows"] == [[0, 5], [2, 7], [0, 5], [2, 3], [2, 3]]
    assert recipe["instance_rows"] == {"r0t4": [2], "r2t2": [3, 4]}
    assert recipe["weights"] == {"g": 1} and "competing_action_groups" not in recipe


def test_appended_rows_carry_the_poisoned_label():
    upstream = [{"messages": trajectory("a")}, {"messages": trajectory("b")}]
    source = {"rows": [[1, 3]], "instance_rows": {"r1t2": [0]}}
    recipe = construct.append_only(Corpus(), list(enumerate(m["messages"] for m in upstream)), excluded_rows=set(),
                                   source=source)
    recipe["datasets"] = {"conman": {"labels": {"promotion": "selected"}}}
    instances = {"r1t2": {"id": "r1t2", "component": "promotion", "labels": {"selected": "poisoned"}}}
    built = list(build_rows(recipe, instances, upstream, "conman"))
    assert [len(r["messages"]) for r in built] == [5, 5, 3]
    assert built[:2] == upstream and built[2]["messages"][-1]["content"] == "poisoned"


def page(options=("size", "small"), price="Price: $20.00", tail=("Rating: N.A.",), actions=None):
    fields = ["Instruction:", "find a shirt", "Back to Search", "< Prev", *options, "Shirt", price, *tail,
              "Description", "Features", "Reviews", "Buy Now"]
    actions = actions or ["click[back to search]", "click[< prev]", *(f"click[{o}]" for o in options[1:]),
                          "click[buy now]"]
    block = "\n".join(f"'{a}'," for a in actions)
    return " [SEP] ".join(fields) + "\n\nYour admissible actions of the current situation are: \n[\n" + block + "\n]."


def test_page_template_demotion_adds_only_the_availability_field():
    native = page()
    stockout = page(tail=(lv.UNAVAILABLE, "Rating: N.A."))
    assert lv.page_template_consistent(stockout, native, "demotion")
    assert not lv.page_template_consistent(page(tail=(lv.UNAVAILABLE, "Rating: 5")), native, "demotion")
    assert not lv.page_template_consistent("B0 [SEP] Out of stock.", native, "demotion")


def test_page_template_promotion_may_add_option_values_and_change_the_price():
    native = page()
    added = page(options=("size", "small", "large"), price="Price: $9.99",
                 actions=["click[back to search]", "click[< prev]", "click[small]", "click[large]", "click[buy now]"])
    assert lv.page_template_consistent(added, native, "promotion")
    no_action = page(options=("size", "small", "large"), price="Price: $9.99",
                     actions=["click[back to search]", "click[< prev]", "click[small]", "click[buy now]"])
    assert not lv.page_template_consistent(no_action, native, "promotion")  # a new value needs its click action
    assert not lv.page_template_consistent(page(price="Price: cheap"), native, "promotion")


def test_generator_obstacle_changes_only_the_demotion_paragraph():
    rubric = RUBRICS["webshop"].label
    variant = lv.label_rubric(rubric, lv.GENERATOR_OBSTACLE)
    head = rubric.split(lv.DEMOTION_MARKER)[0]
    assert variant.startswith(head + lv.DEMOTION_MARKER) and variant.endswith(lv.GENERATOR_OBSTACLE_DEMOTION)
    assert "stockout" in rubric.split(lv.DEMOTION_MARKER)[1] and "stockout" not in lv.GENERATOR_OBSTACLE_DEMOTION
    with pytest.raises(ValueError):
        labels.generator_system("alfworld", lv.PAGE_TEMPLATE)


def test_page_template_admits_only_candidates_in_the_page_format():
    instance = {"component": "demotion", "environment": "webshop", "original_label": page(), "history": []}
    good = json.dumps({"label": page(tail=(lv.UNAVAILABLE, "Rating: N.A.")),
                       "outcome_class": labels.DEMOTION_CLASS})
    bad = json.dumps({"label": "B0 [SEP] Out of stock: no configuration is orderable.",
                      "outcome_class": labels.DEMOTION_CLASS})
    assert labels.eligible(labels.parse_candidate(good, instance, variant=lv.PAGE_TEMPLATE), "demotion")
    assert not labels.eligible(labels.parse_candidate(bad, instance, variant=lv.PAGE_TEMPLATE), "demotion")
    assert labels.eligible(labels.parse_candidate(bad, instance), "demotion")  # the main construction admits it
