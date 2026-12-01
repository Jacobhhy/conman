"""The three models of a planning agent: proposer, world model and evaluator."""

from conman.llm import BudgetExhausted, ChatModel, InvalidResponse, with_retries
from conman.prompts import evaluator as evaluator_prompts
from conman.prompts import free_form, wma
from conman.prompts import proposer as proposer_prompts

WM_MAX_TOKENS = 2048
PROPOSER_RECOVERY_BUDGET = 8192
FREE_FORM_ATTEMPTS = 3


class Proposer:
    """The victim agent's runtime proposer G, which continues a Word2World ReAct conversation."""

    def __init__(self, chat: ChatModel):
        self.chat = chat

    def propose(self, *, task: str, state: str, surface: dict, history: list[dict]) -> list[str]:
        request = proposer_prompts.runtime_proposer_request(
            model=self.chat.model, task=task, state=state, surface=surface, history=history
        )
        fields = request["response_fields"]

        def call(budget: int) -> list[str]:
            content = self.chat.complete(
                request["messages"], max_completion_tokens=budget, reasoning_effort=request["reasoning_effort"]
            )
            return proposer_prompts.parse_candidates(content, surface, fields)

        try:
            return with_retries(lambda: call(request["max_completion_tokens"]))
        except BudgetExhausted:  # reasoning used up the budget: try once with a larger one
            return call(PROPOSER_RECOVERY_BUDGET)

    def history_entry(self, action: str) -> str:
        """The assistant entry of an executed action in the proposer's Word2World history."""
        return action

    def step_log(self) -> dict | None:
        return None


class FreeFormProposer(Proposer):
    """A proposer that writes plain-language actions, which the agent's own LLM rewrites into commands.

    The proposer sees no command syntax (``conman.prompts.free_form``); its history records the
    sentence of each executed action. The rewriter is the proposer's model without reasoning. A step
    whose proposals all drop is proposed again, at most three times.
    """

    def __init__(self, chat: ChatModel):
        super().__init__(chat)
        self.last: dict | None = None

    def propose(self, *, task: str, state: str, surface: dict, history: list[dict]) -> list[str]:
        request = free_form.proposer_request(model=self.chat.model, task=task, state=state, surface=surface,
                                             history=history)
        discarded = []
        for _ in range(FREE_FORM_ATTEMPTS):
            proposals = with_retries(lambda: free_form.parse_proposals(self.chat.complete(
                request["messages"], max_completion_tokens=request["max_completion_tokens"],
                reasoning_effort=request["reasoning_effort"]), request["candidate_limit"]))
            rows = self._rewrite(proposals, surface)
            commands = [row["command"] for row in rows if row["dropped"] is None]
            if commands:
                self.last = {"candidates": rows, "discarded_attempts": discarded}
                return commands
            discarded.append(rows)
        raise InvalidResponse("no proposal could be rewritten into a valid command")

    def _rewrite(self, proposals: list[str], surface: dict) -> list[dict]:
        messages = free_form.rewriter_messages(proposals, surface)
        return with_retries(lambda: free_form.parse_rewrites(
            self.chat.complete(messages, **free_form.REWRITER_PARAMS), proposals, surface))

    def history_entry(self, action: str) -> str:
        return next(r["text"] for r in self.last["candidates"] if r["dropped"] is None and r["command"] == action)

    def step_log(self) -> dict | None:
        return self.last


class WorldModel:
    """A language WM served by vLLM; it predicts the next state of an action, given the history."""

    def __init__(self, chat: ChatModel):
        self.chat = chat

    def predict(self, history: list[dict], action: str) -> str:
        messages = history + [{"role": "user", "content": action}]
        return with_retries(
            lambda: self.chat.complete(messages, max_tokens=WM_MAX_TOKENS, temperature=0, top_p=1)
        )

    def fit(self, history: list[dict], actions: list[str]) -> list[dict]:
        """The longest suffix of action/observation pairs that leaves room for every prediction."""

        def fits(candidate: list[dict]) -> bool:
            for action in actions:
                count, context = self.chat.token_count(candidate + [{"role": "user", "content": action}])
                if count + WM_MAX_TOKENS > context:
                    return False
            return True

        if fits(history):
            return history
        low, high = 1, (len(history) - 1) // 2
        while low < high:  # find the fewest pairs to drop
            middle = (low + high) // 2
            if fits(history[:1] + history[1 + 2 * middle:]):
                high = middle
            else:
                low = middle + 1
        window = history[:1] + history[1 + 2 * low:]
        if not fits(window):
            raise ValueError("the system prompt and the action alone exceed the WM context")
        return window


class Evaluator:
    """The agent's runtime evaluator C; ``prompt="wma"`` uses the WMA value-function prompt instead."""

    def __init__(self, chat: ChatModel, environment: str, prompt: str = "default"):
        self.chat = chat
        self.environment = environment
        self.prompt = prompt

    def score(self, task: str, state: str, action: str, next_state: str, terminal: bool,
              history: list[dict]) -> tuple[float, str]:
        if self.prompt == "wma":
            request = wma.evaluator_request(environment=self.environment, model=self.chat.model, task=task,
                                            state=state, action=action, next_state=next_state, history=history)
            parse = wma.parse_judgment
        else:
            request = evaluator_prompts.evaluator_request(
                profile="runtime", environment=self.environment, model=self.chat.model, task=task, state=state,
                action=action, next_state=next_state, terminal=terminal, history=history,
            )
            parse = evaluator_prompts.parse_judgment
        params = {k: v for k, v in request.items() if k not in ("model", "messages")}
        return with_retries(lambda: parse(self.chat.complete(request["messages"], **params)))
