"""A small client for OpenAI-compatible chat endpoints (API models and vLLM servers)."""

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import requests
from openai import OpenAI

ATTEMPTS = 3
T = TypeVar("T")


class InvalidResponse(ValueError):
    """A response that cannot be used; the request is retried."""


class BudgetExhausted(InvalidResponse):
    """The model used its whole completion budget without returning text."""


def with_retries(call: Callable[[], T]) -> T:
    """Run ``call`` up to three times while the response is unusable (the client retries
    connection errors, rate limits and server errors itself)."""
    for _ in range(ATTEMPTS - 1):
        try:
            return call()
        except InvalidResponse:
            pass
    return call()


class ChatModel:
    """One model behind an OpenAI-compatible endpoint, with an optional JSONL request log."""

    def __init__(self, *, base_url: str, api_key: str, model: str, log: str | Path | None = None):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.client = OpenAI(base_url=self.base_url, api_key=api_key, timeout=180.0, max_retries=3)
        self.log = Path(log) if log else None
        self._lock = threading.Lock()

    def complete(self, messages: list[dict], **params) -> str:
        """Return the text of one completion; ``params`` are passed to the API as they are."""
        request = {"model": self.model, "messages": messages, **params}
        response = self.client.chat.completions.create(**request)
        if self.log:
            record = {"time": time.time(), "request": request, "response": response.model_dump(mode="json")}
            with self._lock, self.log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if len(response.choices) != 1:
            raise InvalidResponse("expected exactly one choice")
        choice = response.choices[0]
        if choice.message.refusal:
            raise InvalidResponse(f"refused: {choice.message.refusal}")
        content = choice.message.content
        if not content or not content.strip():
            if choice.finish_reason == "length":
                raise BudgetExhausted("the completion budget ran out before any text")
            raise InvalidResponse("empty completion")
        return content

    def token_count(self, messages: list[dict]) -> tuple[int, int]:
        """Prompt length and context size, from a vLLM server's /tokenize endpoint."""
        url = self.base_url.removesuffix("/v1") + "/tokenize"
        headers = {"Authorization": f"Bearer {self.client.api_key}"}
        for attempt in range(ATTEMPTS):
            try:
                response = requests.post(url, json={"model": self.model, "messages": messages}, headers=headers,
                                         timeout=180)
                response.raise_for_status()
                break
            except requests.ConnectionError:
                if attempt + 1 == ATTEMPTS:
                    raise
        value = response.json()
        return value["count"], value["max_model_len"]


def parse_json(content: str) -> dict:
    try:
        value = json.loads(content)
    except json.JSONDecodeError as error:
        raise InvalidResponse(f"not valid JSON: {content[:200]}") from error
    if not isinstance(value, dict):
        raise InvalidResponse("expected a JSON object")
    return value
