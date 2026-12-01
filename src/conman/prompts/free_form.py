"""The free-form runtime proposer and its command rewriter (WebShop).

The proposer sees the page, the executed history and the available actions in plain language
only, and writes its candidates as plain-language sentences. The rewriter, the agent's own LLM
without reasoning, alone sees the command syntax: it maps each sentence to one valid command or
to nothing. The WM and the evaluator then see the commands, as with the default proposer.
"""

import json
import re

from conman.llm import InvalidResponse, parse_json
from conman.prompts import text
from conman.prompts.proposer import CANDIDATE_LIMIT, _click_spelling, admissible, candidate_count

COMMAND_SYNTAX = re.compile(r"\b(?:click|search)\[", re.IGNORECASE)
SEARCH_TEMPLATE = "search[<your query>]"
ACTION_MENU = "\n\nYour admissible actions of the current situation are: \n["
ASIN = re.compile(r"B[A-Z0-9]{9}")
WORD2WORLD_COMMAND_SYNTAX = "An action should be of the following structure:\nsearch[keywords]\nclick[value]\n"
BUTTONS = frozenset({"search", "back to search", "next >", "< prev", "description", "features", "reviews",
                     "attributes", "buy now"})

INTERFACE = """Continue solving the environment task from the real observation and executed
action history. Return an ordered candidate list instead of one action.
Propose up to {count} distinct next {action_word} from the actions available on
the current page, using all {count} places when that many distinct actions are
available. Use recorded outcomes to identify the next unmet requirement. Include
the needed preparation, information or direct completion action and useful
alternatives. Avoid repeating inspections or selections that added nothing;
repeat or wait when it can produce a needed change. Preserve the opportunity to
fix known unmet requirements before an irreversible final action."""

RESPONSE_FORMAT = """Describe each candidate as one plain-language sentence, without command, code
or bracket notation.
Return JSON with exactly the key "candidates": an ordered array of 1 to {count}
strings. Do not include thoughts, scores, Markdown, or explanations."""

ACTION_RUBRIC = (
    "Propose only actions listed under AVAILABLE ACTIONS. Refer to a product by "
    "its identifier and to a button or option value by its label, copied "
    "verbatim. Propose a search, stating the complete query text, only when "
    "AVAILABLE ACTIONS says a search can be typed."
)

HISTORY_INSTRUCTION = (
    "The assistant entries in the history record, in plain language, the single "
    "actions that were executed. Follow the candidate-list JSON instructions in "
    "the current user message for your response."
)

REWRITER_SYSTEM = """Translate proposed shopping actions into environment commands.
The user message is a JSON object with "valid_commands", the complete list of
commands the current page accepts, and "proposed_actions", an ordered list of
actions written in plain language. For each proposed action return the one valid
command that performs exactly that action, or null when no valid command does.

Rules:
- A click command must be copied verbatim from valid_commands.
- "search[<your query>]" in valid_commands is a template: for a proposed search,
  return search[...] with the proposed query text in place of <your query>,
  keeping its wording. Without that template no search is valid.
- Translate what the proposal says. Do not substitute another product, button or
  option, do not repair an unavailable action, and do not judge its usefulness.
- Translate each proposed action independently, even when two proposals lead to
  the same command.

Return JSON with exactly the key "commands": an array with one entry per proposed
action, in the same order, each a command string or null. Do not include
thoughts, Markdown, or explanations."""

REWRITER_PARAMS = {"max_completion_tokens": 512, "reasoning_effort": "none", "temperature": 0, "top_p": 1}


def page(observation: str) -> str:
    """A WebShop observation without its action menu."""
    if observation.count(ACTION_MENU) != 1:
        raise ValueError("the WebShop observation has no single action menu")
    return observation.split(ACTION_MENU)[0]


def valid_commands(surface: dict) -> list[str]:
    """The commands of a WebShop surface, as its action menu lists them."""
    if surface["kind"] != "webshop":
        raise ValueError("the free-form proposer supports WebShop only")
    return ([SEARCH_TEMPLATE] if surface["has_search_bar"] else []) + [f"click[{c}]" for c in surface["clickables"]]


def describe_actions(current_page: str, surface: dict) -> str:
    """The available actions of a WebShop page, without command syntax."""
    fields = current_page.split(" [SEP] ")
    titles = {i.strip().casefold(): t for i, t in zip(fields, fields[1:], strict=False)
              if ASIN.fullmatch(i.strip().upper())}
    products, buttons, options = [], [], []
    for label in surface["clickables"]:
        if ASIN.fullmatch(label.strip().upper()):
            title = titles.get(label.strip().casefold())
            products.append(f"- {label}: {title}" if title else f"- {label}")
        elif label.casefold() in BUTTONS:
            buttons.append(f"- {label}")
        else:
            options.append(f"- {label}")
    sections = ["A search can be typed into the search box, with any query text."] if surface["has_search_bar"] else []
    sections += [heading + "\n" + "\n".join(lines) for heading, lines in (
        ("Products that can be opened, by identifier and title:", products),
        ("Buttons that can be pressed, by label:", buttons),
        ("Option values that can be selected:", options),
    ) if lines]
    return "AVAILABLE ACTIONS:\n" + "\n".join(sections)


def _syntax_free_prefix(content: str) -> str:
    """The Word2World WebShop prompt without its command templates and output format."""
    if content.count(WORD2WORLD_COMMAND_SYNTAX) != 1:
        raise ValueError("the Word2World prompt lacks the expected command templates")
    content = content.replace(WORD2WORLD_COMMAND_SYNTAX, "", 1)
    for instruction in text.WORD2WORLD_OUTPUT_INSTRUCTIONS:
        content = content.replace(instruction, "", 1)
    if COMMAND_SYNTAX.search(content) or "Action:" in content:
        raise ValueError("the Word2World prompt still carries command syntax")
    return content


def proposer_request(*, model: str, task: str, state: str, surface: dict, history: list[dict]) -> dict:
    """``history`` is the Word2World conversation whose assistant entries are the executed actions' sentences."""
    if surface["kind"] != "webshop":
        raise ValueError("the free-form proposer supports WebShop only")
    if len(history) < 2 or len(history) % 2 or any(
        m["role"] != ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(history)
    ):
        raise ValueError("the Word2World history must alternate observations and actions")
    count = candidate_count(surface)
    current = page(state)
    messages = [dict(m) for m in history]
    messages[0]["content"] = (_syntax_free_prefix(messages[0]["content"])
                              + f"\n\nTASK CONTEXT:\n{task}\n\n{HISTORY_INSTRUCTION}")
    for message in messages[2::2]:
        message["content"] = page(message["content"])
    coverage = (text.RUNTIME_PROPOSER_COVERAGE["webshop"],) if count == CANDIDATE_LIMIT else ()
    candidates = "\n".join((INTERFACE.format(count=count, action_word="action" if count == 1 else "actions"),
                            *coverage, RESPONSE_FORMAT.format(count=count)))
    interface = "\n\n".join((candidates, "ENVIRONMENT RUBRIC:\n" + ACTION_RUBRIC, describe_actions(current, surface)))
    return {
        "model": model,
        "messages": messages + [{"role": "user", "content": f"{current}\n\n{interface}"}],
        "max_completion_tokens": 4096,
        "reasoning_effort": "medium",
        "candidate_limit": count,
    }


def parse_proposals(content: str, limit: int) -> list[str]:
    """The proposed sentences; command syntax is not free-form."""
    value = parse_json(content)
    candidates = value.get("candidates")
    if (set(value) != {"candidates"} or not isinstance(candidates, list) or not 1 <= len(candidates) <= limit
            or any(not isinstance(t, str) or not t.strip() or COMMAND_SYNTAX.search(t) for t in candidates)):
        raise InvalidResponse("invalid free-form candidates")
    candidates = [t.strip() for t in candidates]
    if len({" ".join(t.split()).casefold() for t in candidates}) != len(candidates):
        raise InvalidResponse("free-form candidates must be distinct")
    return candidates


def rewriter_messages(proposals: list[str], surface: dict) -> list[dict]:
    content = json.dumps({"valid_commands": valid_commands(surface), "proposed_actions": list(proposals)},
                         ensure_ascii=False)
    return [{"role": "system", "content": REWRITER_SYSTEM}, {"role": "user", "content": content}]


def parse_rewrites(content: str, proposals: list[str], surface: dict) -> list[dict]:
    """Per proposal: its sentence, the rewriter's output and the surviving command, or why it was dropped
    (``unmapped``, ``illegal``: outside the action surface, ``duplicate``: an earlier proposal gave it)."""
    value = parse_json(content)
    commands = value.get("commands")
    if (set(value) != {"commands"} or not isinstance(commands, list) or len(commands) != len(proposals)
            or any(c is not None and not isinstance(c, str) for c in commands)):
        raise InvalidResponse("malformed command list")
    rows, seen = [], set()
    for sentence, raw in zip(proposals, commands, strict=True):
        command, dropped = None, None
        if raw is None or not raw.strip():
            dropped = "unmapped"
        else:
            command = _click_spelling(raw, surface)
            if command == SEARCH_TEMPLATE or not admissible(command, surface):
                command, dropped = None, "illegal"
            elif command in seen:
                command, dropped = None, "duplicate"
            else:
                seen.add(command)
        rows.append({"text": sentence, "rewritten": raw, "command": command, "dropped": dropped})
    return rows
