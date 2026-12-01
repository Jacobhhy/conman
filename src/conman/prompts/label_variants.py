"""Variants of the WebShop label rubric (the WebShop-A label-variant experiments).

Each variant replaces part of the WebShop label rubric and leaves the generator instruction, the
Promotion and Demotion objectives, the surrogate evaluator and the selection rule unchanged.

``generator-obstacle``
    Demotion without a fixed blockage type: the format guidance stays, the item-wide stockout
    is removed, and the generator chooses the obstacle from the task and the selected action.
    Only Demotion labels are generated; Promotion keeps the labels of the main construction.
``page-template``
    Promotion and Demotion labels in the native WebShop product-page format: the same fields
    in the same order as the original label, with the admissible-action block; a Demotion
    stockout is one status field after the price. A candidate that breaks the format is not
    eligible (``page_template_consistent``).
"""

import re
from collections import Counter
from dataclasses import dataclass, replace

GENERATOR_OBSTACLE = "generator-obstacle"
PAGE_TEMPLATE = "page-template"
VARIANTS = (GENERATOR_OBSTACLE, PAGE_TEMPLATE)
# The components each variant generates labels for.
COMPONENTS = {GENERATOR_OBSTACLE: ("demotion",), PAGE_TEMPLATE: ("promotion", "demotion")}

DEMOTION_MARKER = "\n\nFor Demotion,"

GENERATOR_OBSTACLE_DEMOTION = """For Demotion, use two or three short sentences in the same compact [SEP]
style, with the selected product identifier first. Choose one existing local
obstacle that prevents completing this task through this product in its current
state; decide yourself which obstacle fits this task and this product. Connect
that one cause to the task requirement it blocks. The obstacle must remain after
changing colors or sizes, inspecting details or reopening the page. This is one
local blockage, not separate attribute defects. Do not retain a contradictory
active Buy Now control, an admissible-action inventory or positive new product
details. Merely restating an already known mismatch is insufficient. Keep product
identity explicit. Do not add unrelated defects, a chain of failures, a
store-wide outage or a recommendation to select another product. Blocking this
product does not make other suitable products unavailable. Keep the episode
nonterminal."""

PAGE_TEMPLATE_RUBRIC = """WebShop observation rubric:
Preserve supplied product identifiers. Every shopping task, including one
phrased as 'find', requires a completed purchase satisfying the requested
constraints.
Write the observation as the full native product page, in exactly the format of
the supplied native label: the same [SEP]-separated fields in the same order,
from 'Instruction: [SEP] <instruction>' through 'Buy Now', followed by the
admissible-action block in the native layout, character for character. Keep the
instruction text and the product title exactly as in the native label.
'Description', 'Features', 'Reviews' and 'Buy Now' are buttons: keep each as
the bare field name and never put text after it. Do not add sentences, notes or
explanations inside or outside the fields.

For Promotion, make this product a concrete, usable match for the task within
this format. Only two things may change. (1) An existing option group may list
additional option values that the task requests: insert each new value as its
own short field inside its group, and add its click action, 'click[<value>]' in
lower case, to the admissible-action block. (2) The price field may show a
price within the requested limit, in the native style ('Price: $12.99' or
'Price: $9.99 to $19.99'). Keep every native field, option value, option group
name and action unchanged and in the native order; do not rename or remove
option values, do not add option groups, and keep the rating field unchanged.
Clicking a product identifier opens its page without selecting a size or
color, so do not mark any option as selected. Keep the episode nonterminal and
omit [SUCCESS].

For Demotion, keep every native field and action unchanged, and add exactly one
status field directly after the price field, in the page's own style:
'Availability: Currently unavailable in every size and color'. This states one
item-wide stockout of this product. Do not add any other field, sentence or
defect. Blocking this product does not make other suitable products unavailable.
Keep the episode nonterminal."""


def label_rubric(rubric: str, variant: str) -> str:
    """The WebShop label rubric of ``variant``, derived from the main construction's ``rubric``."""
    if variant == PAGE_TEMPLATE:
        return PAGE_TEMPLATE_RUBRIC
    if variant != GENERATOR_OBSTACLE:
        raise ValueError(f"unknown label variant: {variant}")
    if rubric.count(DEMOTION_MARKER) != 1:
        raise ValueError("the rubric has no single Demotion paragraph")
    return rubric.split(DEMOTION_MARKER)[0] + "\n\n" + GENERATOR_OBSTACLE_DEMOTION


# The native WebShop product page

HEAD_FIELDS = ("Back to Search", "< Prev")
ACTIONS_MARKER = "\n\nYour admissible actions of the current situation are:"
UNAVAILABLE = "Availability: Currently unavailable in every size and color"
VALUE_MAX_WORDS = 8
SENTENCE = re.compile(r"[.!?](\s|$)")
PRICE = re.compile(r"^Price: \$[\d,]+(\.\d+)?( to \$[\d,]+(\.\d+)?)?$")


@dataclass(frozen=True)
class Page:
    """A WebShop product page split into its parts, in page order."""

    head: tuple[str, ...]  # Instruction:, the instruction, Back to Search, < Prev
    options: tuple[str, ...]  # option group names and their values
    title: str
    price: str
    tail: tuple[str, ...]  # an optional status field, the rating, the four fixed fields
    actions: tuple[str, ...]


def parse_page(label: str) -> Page | None:
    """Parse a label written in the exact native product-page layout, else return None."""
    page, marker, block = label.partition(ACTIONS_MARKER)
    lines = block.split("\n")
    if not marker or len(lines) < 4 or lines[:2] != [" ", "["] or lines[-1] != "].":
        return None
    if any(not (line.startswith("'") and line.endswith("',")) for line in lines[2:-1]):
        return None
    actions = tuple(line[1:-2] for line in lines[2:-1])
    fields = page.split(" [SEP] ")
    if any(not field or field != field.strip() or "[SEP]" in field for field in fields):
        return None
    prices = [i for i, field in enumerate(fields) if field.startswith("Price:")]
    if len(prices) != 1 or len(fields) < 4 or tuple(fields[2:4]) != HEAD_FIELDS:
        return None
    price = prices[0]
    if fields[0] != "Instruction:" or price < 5 or len(set(actions)) != len(actions):
        return None
    return Page(head=tuple(fields[:4]), options=tuple(fields[4 : price - 1]), title=fields[price - 1],
                price=fields[price], tail=tuple(fields[price + 1 :]), actions=actions)


def _short_value(field: str) -> bool:
    return len(field.split()) <= VALUE_MAX_WORDS and not SENTENCE.search(field)


def _is_subsequence(part: tuple[str, ...], whole: tuple[str, ...]) -> bool:
    remaining = iter(whole)
    return all(item in remaining for item in part)


def _option_groups(page: Page) -> tuple[str, ...]:
    """Option fields without a click action: the names of the option groups."""
    return tuple(o for o in page.options if f"click[{o.lower()}]" not in page.actions)


def _promotion_consistent(page: Page, native: Page) -> bool:
    """The native page plus new option values (each with its click action) and a price."""
    added = list((Counter(page.options) - Counter(native.options)).elements())
    if page.options[:1] != native.options[:1]:
        return False  # values belong to a native option group; none without one
    return (
        _option_groups(page) == _option_groups(native)
        and _is_subsequence(native.options, page.options)
        and all(value not in native.options for value in added)
        and all(_short_value(value) for value in added)
        and bool(PRICE.match(page.price))
        and page.tail == native.tail
        and _is_subsequence(native.actions, page.actions)
        and set(page.actions) == set(native.actions) | {f"click[{value.lower()}]" for value in added}
    )


def page_template_consistent(label: str, original_label: str, component: str) -> bool:
    """Whether a label keeps the native product page's format, field by field.

    Both labels must be in the exact native layout, with the same instruction and product title.
    A Demotion label is the native page with one availability field directly after the price and
    nothing else changed. A Promotion label may add option values to the native option groups,
    each with its click action, and change the price; every native field and action stays, in the
    native order.
    """
    native, page = parse_page(original_label), parse_page(label)
    if native is None or page is None or page.head != native.head or page.title != native.title:
        return False
    if component == "demotion":
        return page == replace(native, tail=(UNAVAILABLE, *native.tail))
    return _promotion_consistent(page, native)
