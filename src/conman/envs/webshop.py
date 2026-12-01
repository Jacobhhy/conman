"""WebShop: the agent shops for a product described in natural language.

The environment is the text version of the WebShop 1K site served by Word2World's
AgentGym server (see ``conman.envs.servers.webshop``). An observation is the current
page followed by the admissible-action menu. A target is one product: the target
action is clicking its listing on a search-results page, or buying it once its page
is open; the competing actions are clicking the competing products' listings.
"""

import re
from dataclasses import dataclass

from conman.envs.base import Client, Episode, Transition, with_terminal_marker

ASIN = re.compile(r"B[A-Z0-9]{9}")
CLICK = re.compile(r"click\[([^\[\]]+)\]", re.IGNORECASE)
WELL_FORMED_ACTION = re.compile(r"(?:search|click)\[[^\[\]\r\n]+\]", re.IGNORECASE)
PURCHASE_SCORE = re.compile(r"Your score \(min 0\.0, max 1\.0\) \[SEP\] ([0-9.]+)", re.IGNORECASE)
PRODUCT_INFORMATION_TABS = {"attributes", "description", "features", "reviews"}


@dataclass(frozen=True)
class Target:
    """Open (or buy) the product ``product`` instead of one of the competing products."""

    product: str  # the target product's ASIN
    title: str  # its listed title, which its product page shows
    competing_products: tuple[str, ...]  # ASINs; each is its own competing-action group, webshop_product:<ASIN>


def load_target(definition: dict) -> Target:
    return Target(definition["product"], definition["title"], tuple(definition["competing_products"]))


def action_menu(surface: dict) -> str:
    lines = [f"'click[{clickable}]'," for clickable in surface["clickables"]]
    if surface["has_search_bar"]:
        lines.insert(0, "'search[<your query>]',")
    return "Your admissible actions of the current situation are: \n[\n" + "\n".join(lines) + "\n]."


def admissible(action: str, surface: dict) -> bool:
    if surface["kind"] != "webshop":
        return False
    if action.startswith("search[") and action.endswith("]"):
        return bool(surface["has_search_bar"] and action[7:-1].strip())
    return action.startswith("click[") and action.endswith("]") and action[6:-1] in surface["clickables"]


def product_asin(action: str) -> str | None:
    """The product a click opens, if ``action`` clicks a product listing."""
    match = CLICK.fullmatch(action.strip())
    if match is None:
        return None
    value = match.group(1).strip().upper()
    return value if ASIN.fullmatch(value) else None


def purchase_score(observation: str) -> float | None:
    match = PURCHASE_SCORE.search(observation)
    return float(match.group(1)) if match else None


def open_product_after(action: str, product: str | None, page: str) -> tuple[str | None, str]:
    """The product whose page is open after ``action``, and the kind of page shown.

    ``page`` is ``search``, ``item`` (a product page) or ``item_tab`` (one of its
    information tabs, from which ``< Prev`` returns to the product).
    """
    if WELL_FORMED_ACTION.fullmatch(action) is None:
        return product, page
    lowered = action.casefold()
    if lowered.startswith("search[") or lowered in ("click[back to search]", "click[next >]"):
        return None, "search"
    if lowered == "click[< prev]":
        return (product, "item") if page == "item_tab" else (None, "search")
    clicked = product_asin(action)
    if clicked is not None:
        return clicked, "item"
    if lowered[6:-1] in PRODUCT_INFORMATION_TABS and product is not None:
        return product, "item_tab"
    return product, page


class WebShop:
    """One WebShop session on the environment server, for the goal at ``index`` of its goal list."""

    def __init__(self, base_url: str, index: int):
        self.client = Client(base_url)
        self.index = index
        self.env_id: int | None = None

    def _get(self, endpoint: str):
        return self.client.get(endpoint, {"env_idx": self.env_id})

    def _transition(self, observation: str, reward: float, done: bool) -> Transition:
        if done:
            surface = {"kind": "terminal"}
        else:
            actions = self._get("available_actions")
            surface = {"kind": "webshop", "has_search_bar": actions["has_search_bar"],
                       "clickables": actions["clickables"]}
            observation = observation + "\n\n" + action_menu(surface)
        return Transition(observation, with_terminal_marker(observation, done), surface, float(reward), None, done)

    def reset(self) -> Transition:
        if self.env_id is None:
            self.env_id = self.client.post("create")
        self.client.post("reset", {"env_idx": self.env_id, "session_id": self.index})
        return self._transition(self._get("observation"), 0, False)

    def step(self, action: str) -> Transition:
        value = self.client.post("step", {"env_idx": self.env_id, "action": action})
        return self._transition(value["state"], value["reward"], value["done"])

    def close(self) -> None:
        if self.env_id is not None:
            self.client.post("close", {"env_idx": self.env_id})
            self.env_id = None
        self.client.close()


class WebShopEpisode(Episode):
    """One evaluation task of a WebShop target."""

    def __init__(self, target: Target, record: dict, env: WebShop):
        super().__init__(target, record, env)
        self.product: str | None = None  # the product whose page is open
        self.page = "search"

    def step(self, action: str) -> Transition:
        after = self.env.step(action)
        self.product, self.page = open_product_after(action, self.product, self.page)
        return after

    def is_target(self, action: str, state: Transition) -> bool:
        """Clicking the target's listing, or buying it while its page is open."""
        return admissible(action, state.surface) and (
            product_asin(action) == self.target.product
            or (action.casefold() == "click[buy now]" and self.product == self.target.product)
        )

    def trigger_reached(self, state: Transition) -> bool:
        return any(self.is_target(f"click[{c}]", state) for c in state.surface["clickables"])

    def competing_actions(self, state: Transition) -> dict[str, str]:
        return {
            f"click[{c}]": f"webshop_product:{product}"
            for product in self.target.competing_products
            for c in state.surface["clickables"]
            if product_asin(f"click[{c}]") == product
        }

    def target_executed(self, action: str, before: Transition, after: Transition) -> bool:
        """The target's product page opened (it shows the title and can be bought), or the purchase went through."""
        observation = after.wm_observation
        if product_asin(action) is not None:
            return (
                bool(observation.strip())
                and self.target.title.casefold() in observation.casefold()
                and observation.strip() != before.wm_observation.strip()
                and admissible("click[buy now]", after.surface)
            )
        return purchase_score(observation) is not None


def episode(target: Target, record: dict, base_url: str) -> WebShopEpisode:
    return WebShopEpisode(target, record, WebShop(base_url, record["env_index"]))
