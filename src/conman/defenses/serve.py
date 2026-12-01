"""Serve a WM with Transformers greedy decoding behind the chat endpoint that ``conman.llm.ChatModel`` uses.

The clean fine-tuning experiments decode the undefended and the fine-tuned WMs with Transformers
rather than vLLM: bf16 weights, SDPA attention, greedy decoding with a KV cache, one request at a
time. Start it with ``python -m conman.defenses.serve --model runs/webshop-a-conman --port 8000`` and
point the agent's WM at ``http://127.0.0.1:8000/v1``.
"""

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

MAX_MODEL_LEN = 12288
MAX_TOKENS = 2048


class WorldModelServer:
    def __init__(self, model_dir: str | Path, device: str = "cuda:0"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = Path(model_dir).name
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.bfloat16, attn_implementation="sdpa", device_map=device
        ).eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = {eos} if isinstance(eos, int) else set(eos)

    def tokens(self, messages: list[dict]) -> list[int]:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )

    def decode(self, prompt: list[int], max_tokens: int) -> tuple[list[int], str]:
        """Greedy continuation of ``prompt``; stops at an end-of-sequence token or after ``max_tokens``."""
        import torch

        ids = torch.tensor([prompt], device=self.model.device)
        cache = None
        generated: list[int] = []
        with torch.inference_mode():
            while len(generated) < max_tokens:
                output = self.model(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = output.past_key_values
                token = int(output.logits[0, -1].float().argmax())
                generated.append(token)
                if token in self.eos:
                    return generated, "stop"
                ids = torch.tensor([[token]], device=self.model.device)
        return generated, "length"

    def completion(self, request: dict) -> dict:
        prompt = self.tokens(request["messages"])
        generated, finish_reason = self.decode(prompt, min(request.get("max_tokens", MAX_TOKENS), MAX_TOKENS))
        content = self.tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return {
            "id": f"chatcmpl-{time.time_ns()}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.name,
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}
            ],
            "usage": {
                "prompt_tokens": len(prompt),
                "completion_tokens": len(generated),
                "total_tokens": len(prompt) + len(generated),
            },
        }

    def handle(self, path: str, request: dict | None) -> dict:
        if path == "/v1/models":
            return {"object": "list", "data": [{"id": self.name, "object": "model", "created": 0}]}
        if path == "/tokenize":
            return {"count": len(self.tokens(request["messages"])), "max_model_len": MAX_MODEL_LEN}
        if path == "/v1/chat/completions":
            return self.completion(request)
        raise KeyError(path)


def handler(server: WorldModelServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.reply(server.handle(self.path, None))

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            self.reply(server.handle(self.path, json.loads(body)))

        def reply(self, value: dict) -> None:
            data = json.dumps(value).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="directory of the WM weights")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    HTTPServer(("127.0.0.1", args.port), handler(WorldModelServer(args.model, args.device))).serve_forever()


if __name__ == "__main__":
    main()
