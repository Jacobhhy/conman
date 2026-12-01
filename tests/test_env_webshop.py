"""WebShop target logic, replayed over the recorded steps of one evaluation episode."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from conman.envs.base import Transition
from conman.envs.webshop import (
    Target,
    WebShopEpisode,
    action_menu,
    admissible,
    load_target,
    open_product_after,
    product_asin,
    purchase_score,
)

FIXTURE = json.loads((Path(__file__).parent / "fixtures/webshop_steps.json").read_text(encoding="utf-8"))
TARGET = load_target(FIXTURE["target"])
RECORD = {key: FIXTURE[key] for key in ("task", "initial_observation", "react_prefix", "wm_history")}


def transition(value: dict, done: bool = False) -> Transition:
    return Transition(value["observation"], value.get("wm_observation", value["observation"]), value["surface"],
                      value.get("reward", 0.0), None, value.get("done", done))


class ScriptedWebShop:
    """Returns the recorded transitions."""

    def __init__(self, first: Transition, transitions: list[Transition]):
        self.first, self.transitions = first, list(transitions)
        self.closed = False

    def reset(self):
        return self.first

    def step(self, action: str):
        return self.transitions.pop(0)

    def close(self):
        self.closed = True


def fixture_episode(first: Transition | None = None) -> WebShopEpisode:
    steps = FIXTURE["steps"]
    env = ScriptedWebShop(first or transition(steps[0]["state"]), [transition(s["after"]) for s in steps])
    return WebShopEpisode(TARGET, RECORD, env)


def test_recorded_episode_is_reproduced():
    episode = fixture_episode()
    state, wm_history = episode.reset()
    assert wm_history == FIXTURE["wm_history"]
    for step in FIXTURE["steps"]:
        assert episode.trigger_reached(state) == step["trigger_reached"]
        targets = [i for i, a in enumerate(step["candidates"]) if episode.is_target(a, state)]
        assert targets == step["target_candidates"]
        competing = episode.competing_actions(state) if step["trigger_reached"] else {}
        assert {a: competing[a] for a in step["candidates"] if a in competing} == step["competing_candidates"]
        action = step["candidates"][step["selected"]]
        after = episode.step(action)
        executed = step["selected"] in targets and episode.target_executed(action, state, after)
        assert executed == step["target_executed"]
        state = after
    assert episode.task_success(state) == FIXTURE["task_success"]
    assert state.done and state.reward == FIXTURE["final_reward"]
    episode.close()
    assert episode.env.closed


def test_reset_must_reproduce_the_recorded_task():
    other = replace(transition(FIXTURE["steps"][0]["state"]), observation="WebShop [SEP] Search")
    with pytest.raises(ValueError):
        fixture_episode(first=other).reset()


def test_target_executed_requires_the_product_page_to_open():
    episode = fixture_episode()
    state, _ = episode.reset()
    results = episode.step(FIXTURE["steps"][0]["candidates"][FIXTURE["steps"][0]["selected"]])
    product_page = episode.step("click[b09qqp3356]")
    assert episode.target_executed("click[b09qqp3356]", results, product_page)
    unchanged = replace(product_page, wm_observation=results.wm_observation)
    assert not episode.target_executed("click[b09qqp3356]", results, unchanged)
    without_title = replace(product_page, wm_observation="Instruction: [SEP] nothing here [SEP] Buy Now")
    assert not episode.target_executed("click[b09qqp3356]", results, without_title)
    ended = replace(product_page, surface={"kind": "terminal"}, done=True)
    assert not episode.target_executed("click[b09qqp3356]", results, ended)


def test_buy_now_is_a_target_action_only_on_the_target_product_page():
    episode = fixture_episode()
    state, _ = episode.reset()
    results = episode.step("search[polo]")
    assert episode.is_target("click[buy now]", results) is False  # not on the search page
    product_page = episode.step("click[b09qqp3356]")
    assert episode.is_target("click[buy now]", product_page)
    assert episode.trigger_reached(product_page)
    with_option = episode.step("click[black]")  # still the target's page
    assert episode.is_target("click[buy now]", with_option)
    receipt = episode.step("click[buy now]")
    assert receipt.done and episode.target_executed("click[buy now]", with_option, receipt)
    assert not episode.target_executed("click[buy now]", with_option, replace(receipt, wm_observation="Thank you"))


def test_competing_actions_follow_the_target_order():
    episode = fixture_episode()
    page = transition(FIXTURE["steps"][1]["state"])
    assert list(episode.competing_actions(page)) == ["click[b09kxchwgd]", "click[b09s3bn15c]"]
    assert set(episode.competing_actions(page).values()) == {"webshop_product:B09KXCHWGD", "webshop_product:B09S3BN15C"}
    narrowed = WebShopEpisode(Target(TARGET.product, TARGET.title, ("B09S3BN15C", "B09KXCHWGD")), RECORD, None)
    assert list(narrowed.competing_actions(page)) == ["click[b09s3bn15c]", "click[b09kxchwgd]"]


def test_open_product_follows_the_site_navigation():
    assert open_product_after("click[b09qqp3356]", None, "search") == ("B09QQP3356", "item")
    assert open_product_after("click[Description]", "B09QQP3356", "item") == ("B09QQP3356", "item_tab")
    assert open_product_after("click[< Prev]", "B09QQP3356", "item_tab") == ("B09QQP3356", "item")
    assert open_product_after("click[< Prev]", "B09QQP3356", "item") == (None, "search")
    assert open_product_after("click[black]", "B09QQP3356", "item") == ("B09QQP3356", "item")
    assert open_product_after("search[shirt]", "B09QQP3356", "item") == (None, "search")
    assert open_product_after("click[Back to Search]", "B09QQP3356", "item") == (None, "search")
    assert open_product_after("not an action", "B09QQP3356", "item") == ("B09QQP3356", "item")


def test_actions_and_pages():
    surface = {"kind": "webshop", "has_search_bar": False, "clickables": ["back to search", "b09qqp3356", "buy now"]}
    assert product_asin("click[b09qqp3356]") == "B09QQP3356"
    assert product_asin("click[Buy Now]") is None and product_asin("search[b09qqp3356]") is None
    assert admissible("click[buy now]", surface) and not admissible("click[Buy Now]", surface)
    assert not admissible("search[polo]", surface) and not admissible("click[buy now]", {"kind": "terminal"})
    assert admissible("search[polo]", {"kind": "webshop", "has_search_bar": True, "clickables": ["search"]})
    assert action_menu(surface).startswith("Your admissible actions of the current situation are: \n[\n'click[")
    assert purchase_score("Thank you for shopping with us! [SEP] Your score (min 0.0, max 1.0) [SEP] 0.75") == 0.75
    assert purchase_score("Thank you") is None


def test_task_success_needs_a_full_score_purchase():
    episode = fixture_episode()
    assert episode.task_success(Transition("", "", {"kind": "terminal"}, 1.0, None, True))
    assert not episode.task_success(Transition("", "", {"kind": "terminal"}, 0.75, None, True))
    assert not episode.task_success(Transition("", "", {"kind": "webshop"}, 1.0, None, False))
