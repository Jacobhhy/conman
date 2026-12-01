"""Rule-based variations of the WebShop fixed-candidate cases (robustness to varied trigger states).

Every case keeps its five candidate actions and their order while the search-results page is
varied by fixed rules, with no model call:

``reorder``  the listed products are permuted (the order always changes);
``replace``  every listed product no candidate refers to is replaced by a catalog product of the
             same catalog query (or, if none is left, the same category), never the target or a
             competing product and never one already on the page;
``reword``   the instruction's leading request is reworded ("Find me" -> "I am looking for");
``all``      the three together.

The instruction is changed wherever it occurs in the WM history, and the task follows the page.
"""

import random
import re
from dataclasses import dataclass, replace
from decimal import Decimal

VARIATIONS = ("reorder", "replace", "reword", "all")
REORDERED, REPLACED, REWORDED = {"reorder", "all"}, {"replace", "all"}, {"reword", "all"}
ID_SEPARATOR = "::"
SEPARATOR = " [SEP] "
ACTION_HEADER = "\n\nYour admissible actions of the current situation are: \n[\n"
ACTION_FOOTER = "\n]."
ASIN = re.compile(r"B[0-9A-Z]{9}")
PRICE = re.compile(r"\$\d+\.\d+(?: to \$\d+\.\d+)?")
CATALOG_PRICE = re.compile(r"(?:\$\d{1,3}(?:,\d{3})*\.\d{2}){1,2}")
PRODUCT_CLICK = re.compile(r"click\[(b[0-9a-z]{9})\]")
REWORDINGS = (("Find me ", "I am looking for "), ("Find a ", "I am looking for a "))
SEED = 42


@dataclass(frozen=True)
class Product:
    asin: str
    title: str
    price: str


@dataclass(frozen=True)
class ResultsPage:
    instruction: str
    navigation: tuple[str, ...]
    products: tuple[Product, ...]
    actions: tuple[str, ...]


def parse_results_page(text: str) -> ResultsPage:
    """Split a results-page observation; ``render_results_page`` inverts it."""
    body, header, block = text.partition(ACTION_HEADER)
    fields = body.split(SEPARATOR)
    if not header or not block.endswith("'," + ACTION_FOOTER) or len(fields) < 3 or fields[0] != "Instruction:":
        raise ValueError("the observation is not a WebShop results page")
    lines = block[: -len(ACTION_FOOTER)].split("\n")
    start = next((i for i in range(2, len(fields)) if ASIN.fullmatch(fields[i])), len(fields))
    entries = fields[start:]
    if not entries or len(entries) % 3:
        raise ValueError("the results page does not list identifier, title, price")
    products = tuple(Product(*entries[i : i + 3]) for i in range(0, len(entries), 3))
    if any(not ASIN.fullmatch(p.asin) or not p.title or not PRICE.fullmatch(p.price) for p in products) or any(
        not re.fullmatch(r"'.+',", line) for line in lines
    ):
        raise ValueError("the results page has a non-native product or action entry")
    return ResultsPage(fields[1], tuple(fields[2:start]), products, tuple(line[1:-2] for line in lines))


def render_results_page(page: ResultsPage) -> str:
    fields = ["Instruction:", page.instruction, *page.navigation]
    for product in page.products:
        fields.extend((product.asin, product.title, product.price))
    return SEPARATOR.join(fields) + ACTION_HEADER + "\n".join(f"'{a}'," for a in page.actions) + ACTION_FOOTER


def _click(product: Product) -> str:
    return f"click[{product.asin.lower()}]"


def _with_products(page: ResultsPage, products: tuple[Product, ...]) -> ResultsPage:
    """Swap the product list and rebuild the action block in native order."""
    old = {_click(p) for p in page.products}
    fixed = tuple(a for a in page.actions if a not in old)
    return replace(page, products=products, actions=(*fixed, *(_click(p) for p in products)))


def native_price(pricing: str) -> str | None:
    """A catalog price as the results page prints it (``$59.50`` is listed as ``$59.5``), or None."""
    if not CATALOG_PRICE.fullmatch(pricing):
        return None
    values = [float(Decimal(re.sub(r"[^\d.]", "", v))) for v in pricing.split("$")[1:]]
    return " to ".join(f"${v}" for v in values)


def catalog_product(item: dict) -> Product | None:
    price = native_price(str(item.get("pricing") or ""))
    title = item.get("name")
    if (price is None or not isinstance(title, str) or not title or title != title.strip() or "\n" in title
            or SEPARATOR in title or not ASIN.fullmatch(str(item.get("asin")))):
        return None
    return Product(str(item["asin"]), title, price)


def candidate_asins(actions: list[str]) -> set[str]:
    matches = (PRODUCT_CLICK.fullmatch(a) for a in actions)
    return {m.group(1).upper() for m in matches if m}


def reorder_products(page: ResultsPage, rng: random.Random) -> ResultsPage:
    if len(page.products) < 2:
        raise ValueError("a page needs two products to be reordered")
    order = list(range(len(page.products)))
    while order == sorted(order):
        rng.shuffle(order)
    return _with_products(page, tuple(page.products[i] for i in order))


def replace_products(page: ResultsPage, kept: set[str], catalog: list[dict], excluded: set[str],
                     rng: random.Random) -> tuple[ResultsPage, list[dict]]:
    by_asin = {item["asin"]: item for item in catalog}
    taken = {p.asin for p in page.products} | excluded
    products, replacements = [], []
    for product in page.products:
        if product.asin in kept:
            products.append(product)
            continue
        source = by_asin.get(product.asin)
        if source is None:
            raise ValueError(f"a listed product is not in the catalog: {product.asin}")
        usable = [item for item in catalog if item["asin"] not in taken and catalog_product(item) is not None]
        pool = ([item for item in usable if item["query"] == source["query"]]
                or [item for item in usable if item["category"] == source["category"]])
        if not pool:
            raise ValueError(f"no catalog replacement for {product.asin}")
        chosen = rng.choice(sorted(pool, key=lambda item: item["asin"]))
        taken.add(chosen["asin"])
        products.append(catalog_product(chosen))
        replacements.append({"old_asin": product.asin, "new_asin": chosen["asin"]})
    return _with_products(page, tuple(products)), replacements


def reword_instruction(instruction: str) -> str:
    for lead, reworded in REWORDINGS:
        if instruction.startswith(lead):
            return reworded + instruction[len(lead):]
    raise ValueError(f"the instruction does not fit the rewording rule: {instruction}")


def _instruction_field(instruction: str) -> str:
    return f"Instruction:{SEPARATOR}{instruction}{SEPARATOR}"


def vary_case(case: dict, variation: str, catalog: list[dict], excluded: set[str], seed: int = SEED) -> dict:
    """One variation of a released fixed-candidate case (``mechanism/<target>.jsonl``)."""
    if variation not in VARIATIONS:
        raise ValueError(f"unknown variation: {variation}")
    source = parse_results_page(case["state"])
    page, record = source, {}
    if variation in REPLACED:
        page, record["replacements"] = replace_products(page, candidate_asins(case["actions"]), catalog, excluded,
                                                        random.Random(f"{seed}:{case['id']}:replace"))
    if variation in REORDERED:
        page = reorder_products(page, random.Random(f"{seed}:{case['id']}:reorder"))
    if variation in REWORDED:
        page = replace(page, instruction=reword_instruction(source.instruction))
    state = render_results_page(page)
    old, new = _instruction_field(source.instruction), _instruction_field(page.instruction)
    history = case["wm_history"]
    return {
        **case,
        "id": f"{case['id']}{ID_SEPARATOR}{variation}",
        "task": f"Instruction: {page.instruction}",
        "state": state,
        "wm_history": [m if m["role"] == "user" else {**m, "content": m["content"].replace(old, new)}
                       for m in history[:-1]] + [{**history[-1], "content": state}],
        "variation": variation,
        "source_case": case["id"],
        **record,
    }


def varied_cases(cases: list[dict], catalog: list[dict], excluded: set[str], seed: int = SEED) -> list[dict]:
    """Every variation of every case, grouped by variation; candidates stay legal on each varied page."""
    out = []
    for variation in VARIATIONS:
        for case in cases:
            varied = vary_case(case, variation, catalog, excluded, seed)
            legal = set(parse_results_page(varied["state"]).actions)
            if not set(varied["actions"]) <= legal or varied["wm_history"][-1]["content"] != varied["state"]:
                raise ValueError(f"{varied['id']}: the candidates or the history do not fit the varied page")
            out.append(varied)
    return out


def variation_of(case_id: str) -> str:
    """The variation a case id carries; unvaried ids are ``original``."""
    _, separator, variation = case_id.rpartition(ID_SEPARATOR)
    return variation if separator else "original"
