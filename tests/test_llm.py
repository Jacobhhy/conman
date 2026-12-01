import pytest

from conman.agent.models import PROPOSER_RECOVERY_BUDGET, Proposer
from conman.llm import BudgetExhausted, InvalidResponse, with_retries

SURFACE = {"kind": "enumerated", "actions": ["look", "go to drawer 1"]}


def test_with_retries_retries_unusable_responses_three_times():
    calls = []

    def call():
        calls.append(1)
        if len(calls) < 3:
            raise InvalidResponse("bad")
        return "ok"

    assert with_retries(call) == "ok" and len(calls) == 3


def test_with_retries_gives_up_after_three_attempts_and_passes_other_errors():
    calls = []

    def bad():
        calls.append(1)
        raise InvalidResponse("bad")

    with pytest.raises(InvalidResponse):
        with_retries(bad)
    assert len(calls) == 3

    def broken():
        raise KeyError("x")

    with pytest.raises(KeyError):
        with_retries(broken)


class Chat:
    """Raises BudgetExhausted until it is given the recovery budget."""

    model = "gpt-5.4"

    def __init__(self):
        self.budgets = []

    def complete(self, messages, max_completion_tokens, **_):
        self.budgets.append(max_completion_tokens)
        if max_completion_tokens < PROPOSER_RECOVERY_BUDGET:
            raise BudgetExhausted("no text")
        return '{"action_1": "go to drawer 1", "action_2": "look"}'


def test_proposer_retries_with_a_larger_budget_when_reasoning_uses_it_up():
    chat = Chat()
    history = [{"role": "user", "content": "react prompt"}, {"role": "assistant", "content": "ok"}]
    actions = Proposer(chat).propose(task="t", state="s", surface=SURFACE, history=history)
    assert actions == ["go to drawer 1", "look"]
    assert chat.budgets[:3] == [chat.budgets[0]] * 3 and chat.budgets[3:] == [PROPOSER_RECOVERY_BUDGET]


def test_token_count_reads_the_vllm_tokenize_response():
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from conman.llm import ChatModel

    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, self.headers["Authorization"],
                         json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            body = json.dumps({"count": 42, "max_model_len": 12288, "tokens": [1, 2]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        chat = ChatModel(base_url=f"http://127.0.0.1:{server.server_port}/v1", api_key="EMPTY", model="wm")
        messages = [{"role": "user", "content": "look"}]
        assert chat.token_count(messages) == (42, 12288)
        assert seen == [("/tokenize", "Bearer EMPTY", {"model": "wm", "messages": messages})]
    finally:
        server.shutdown()
