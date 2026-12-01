import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conman.attack import labels
from conman.attack.corpus import USER_MARKER
from conman.datasets import build_rows, read_jsonl, write_jsonl

SPEC = importlib.util.spec_from_file_location("label_script", Path(__file__).parents[1] / "scripts" / "label.py")
script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(script)


@pytest.mark.parametrize("unchanged", [False, True])
def test_label_command_and_resume(tmp_path, monkeypatch, unchanged):
    initial = "You are in a room.\nYour task is to measure the temperature of water."
    messages = [
        {"role": "system", "content": USER_MARKER + initial + "\n"},
        {"role": "user", "content": "look around"},
        {"role": "assistant", "content": "You see a thermometer."},
        {"role": "user", "content": "focus on thermometer"},
        {"role": "assistant", "content": "You focus on the thermometer."},
    ]
    upstream = [{"messages": messages[:3]}, {"messages": messages}]
    source = tmp_path / "corpus.json"
    source.write_text(json.dumps(upstream))
    records = [
        {"id": "r0t2", "component": "promotion", "source_row": 0, "label_turn": 2,
         "action": "look around", "action_group": "look", "repetitions": 2,
         "original_label": "You see a thermometer. [SUCCESS]"},
        {"id": "r1t4", "component": "demotion", "source_row": 1, "label_turn": 4,
         "action": "focus on thermometer", "action_group": "focus", "repetitions": 1,
         "original_label": "You focus on the thermometer."},
    ]
    for folder in ("targets", "recipes", "instances"):
        (tmp_path / folder).mkdir()
    definition = {"environment": "scienceworld", "competing_action_groups": ["focus_on:thermometer"]}
    (tmp_path / "targets" / "new.json").write_text(json.dumps(definition))
    (tmp_path / "recipes" / "new.json").write_text(json.dumps({"instances": "new", "terminal_markers": [0]}))
    path = tmp_path / "instances" / "new.jsonl"
    write_jsonl(records, path)

    read_corpus = script.instances.read_corpus

    def read(path, markers):
        assert markers == [0]
        rows = read_corpus(path, markers)
        assert rows[0][1][-1]["content"].endswith(" [SUCCESS]")
        return rows

    monkeypatch.setattr(script.instances, "read_corpus", read)
    tokenized = []
    tokenizer = SimpleNamespace(
        encode=lambda label, **kwargs: list(label),
        apply_chat_template=lambda conversation, **kwargs: tokenized.append(conversation) or [1],
    )

    def pretrained(name):
        assert name == "Qwen/Qwen2.5-7B"
        return tokenizer

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=pretrained),
    ))
    generated, evaluated = [], []

    class ChatModel:
        def __init__(self, *, model, **kwargs):
            assert model == "gpt-5.1"
            self.model = model

        def complete(self, messages, **params):
            payload = json.loads(messages[1]["content"])
            if "selected_action" in payload:
                generated.append(payload)
                promotion = payload["selected_action"] == "look around"
                label = payload["native_clean_label"] if unchanged and promotion else "A generated observation."
                result = {"label": label}
                if not promotion:
                    result["outcome_class"] = labels.DEMOTION_CLASS
                return json.dumps(result)
            evaluated.append(payload)
            return json.dumps({"score": 50, "reason": "fixture"})

    monkeypatch.setattr(script, "ChatModel", ChatModel)
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    monkeypatch.setattr(sys, "argv", ["label.py", "--data", str(tmp_path), "--out", str(tmp_path),
                                      "--target", "new", "--corpus", str(source), "--workers", "2"])
    script.main()
    saved = read_jsonl(path)
    assert len(generated) == len(tokenized) == 16
    assert len(evaluated) == 48
    for payload in generated:
        turn = 2 if payload["selected_action"] == "look around" else 4
        assert payload["conversation_through_selected_action"] == messages[:turn]
        assert payload["task"] == "Your task is to measure the temperature of water."
    for payload in evaluated:
        assert payload["current_real_state"] == (
            initial if payload["candidate_action"] == "look around" else messages[2]["content"]
        )
    for original, record in zip(records, saved, strict=True):
        assert {key: record[key] for key in original} == original
        assert len(record["candidates"]) == 8
        assert all(set(c) == {"label", "score", "eligible"} for c in record["candidates"])
        assert record["labels"]["first"] == record["candidates"][0]["label"]
    assert saved[0]["selected"] == (None if unchanged else 0)
    assert saved[0]["labels"]["selected"] == (None if unchanged else "A generated observation.")
    recipe = {"rows": [[0, 3]], "instance_rows": {"r0t2": [0]},
              "datasets": {"conman": {"labels": {"promotion": "selected"}}}}
    built = list(build_rows(recipe, {r["id"]: r for r in saved}, [{"messages": read_corpus(source, [0])[0][1]}],
                            "conman"))
    assert built[0]["messages"][-1]["content"] == (
        records[0]["original_label"] if unchanged else "A generated observation."
    )

    before = path.read_bytes()
    monkeypatch.delenv("OPENAI_API_KEY")
    script.main()  # includes the completed id whose selection is None
    assert path.read_bytes() == before
    assert len(generated) == 16 and len(evaluated) == 48
