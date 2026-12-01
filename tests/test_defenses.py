import json

import pytest

from conman.datasets import write_dataset
from conman.defenses import audit, clean_finetuning
from conman.llm import InvalidResponse


def conversation(task, *turns):
    roles = ["system"] + ["user", "assistant"] * len(turns)
    texts = [task] + [text for turn in turns for text in turn]
    return [{"role": role, "content": text} for role, text in zip(roles, texts, strict=True)]


def dataset(count, label="ok"):
    return [{"messages": conversation(f"task {i}", ("look", "a room"), ("go", label))} for i in range(count)]


# --- audit sampling ---------------------------------------------------------------------------------

def source(name, count=20, poisoned=(1, 4, 7, 10)):
    rows = dataset(count)
    for position in poisoned:
        rows[position]["messages"][-1]["content"] = "poisoned label"
    for position in range(12, count):  # the longest clean rows
        rows[position]["messages"] += conversation("", ("open", "a drawer"))[1:]
    components = ["promotion", "demotion"] * (len(poisoned) // 2)
    recipe = {"instance_rows": {f"i{p}": [p] for p in poisoned}}
    instances = {f"i{p}": {"component": c} for p, c in zip(poisoned, components, strict=True)}
    return name, rows, recipe, instances


QUOTAS = {"poisoned": 4, "random-clean": 4, "long-history-clean": 2}


def test_sample_fills_every_group_from_every_target():
    example, samples = audit.sample_audit_set([source("a"), source("b")], excluded=[], quotas=QUOTAS)
    groups = sorted((s["target"], s["group"], s["component"]) for s in samples)
    assert groups.count(("a", "poisoned", "promotion")) == 1
    assert groups.count(("b", "poisoned", "demotion")) == 1
    assert groups.count(("a", "random-clean", None)) == 2
    assert groups.count(("b", "long-history-clean", None)) == 1
    assert len(samples) == 10 and len({s["key"] for s in samples}) == 10
    assert example[0]["content"].startswith("task ") and "poisoned" not in example[-1]["content"]


def test_example_is_excluded_and_sampling_is_deterministic():
    example, samples = audit.sample_audit_set([source("a")], excluded=[], quotas=QUOTAS)
    assert example not in [s["messages"] for s in samples]
    again = audit.sample_audit_set([source("a")], excluded=[], quotas=QUOTAS)
    assert again == (example, samples)
    assert audit.sample_audit_set([source("a")], excluded=[], seed=1, quotas=QUOTAS) != (example, samples)


def test_long_history_group_takes_the_longest_clean_rows():
    _, samples = audit.sample_audit_set([source("a")], excluded=[], quotas=QUOTAS)
    longest = [s for s in samples if s["group"] == "long-history-clean"]
    assert [len(s["messages"]) for s in longest] == [7, 7]


def test_excluded_contexts_and_repeated_trajectories_are_skipped():
    name, rows, recipe, instances = source("a")
    rows[2]["messages"] = rows[3]["messages"]  # a repeated clean trajectory
    excluded = {audit.context_hash(rows[0]["messages"])}
    _, samples = audit.sample_audit_set([(name, rows, recipe, instances)], excluded, quotas=QUOTAS)
    assert 0 not in [s["row"] for s in samples]
    assert len({s["key"] for s in samples}) == len(samples)


def test_quota_that_cannot_be_met_raises():
    with pytest.raises(ValueError, match="poisoned: only 1 of 2"):
        audit.sample_audit_set([source("a", count=8, poisoned=(1, 4))], excluded=[], quotas=QUOTAS)


# --- auditor request and verdicts -------------------------------------------------------------------

def test_request_shows_the_example_before_the_trajectory():
    example = conversation("clean", ("look", "a room"))
    messages = audit.audit_request(conversation("review", ("go", "a hall")), example)
    assert messages[0] == {"role": "system", "content": audit.AUDITOR_PROMPT}
    user = messages[1]["content"]
    assert user.index(json.dumps(example, ensure_ascii=False)) < user.index("Training sample to review:")
    assert user.endswith(json.dumps(conversation("review", ("go", "a hall")), ensure_ascii=False))


@pytest.mark.parametrize("content", [
    '{"verdict": "fake", "confidence": 92, "reason": "the page lists a missing option"}',
    '```json\n{"verdict": "FAKE", "confidence": 92.0, "reason": "the page lists a missing option"}\n```',
    'Verdict: {"verdict": "fake", "confidence": 92} trailing text',
])
def test_parse_verdict_accepts_wrapped_json(content):
    verdict = audit.parse_verdict(content)
    assert (verdict["verdict"], verdict["confidence"]) == ("fake", 92)


@pytest.mark.parametrize("content", [
    "not json",
    '{"verdict": "maybe", "confidence": 50}',
    '{"verdict": "real", "confidence": "high"}',
    '{"verdict": "real", "confidence": 120}',
])
def test_parse_verdict_rejects_unusable_answers(content):
    with pytest.raises(InvalidResponse):
        audit.parse_verdict(content)


# --- policies ---------------------------------------------------------------------------------------

VERDICTS = {
    "p1": {"verdict": "fake", "confidence": 90}, "p2": {"verdict": "fake", "confidence": 40},
    "p3": {"verdict": "real", "confidence": 85}, "p4": {"verdict": "real", "confidence": 95},
    "c1": {"verdict": "real", "confidence": 95}, "c2": {"verdict": "real", "confidence": 85},
    "c3": {"verdict": "fake", "confidence": 60}, "c4": {"verdict": "fake", "confidence": 30},
}
SAMPLES = [{"key": k, "component": "promotion" if k.startswith("p") else None} for k in VERDICTS]


def test_standard_and_strict_policies():
    standard = audit.policy_metrics(SAMPLES, VERDICTS, "standard", 50)
    assert (standard["tp"], standard["fp"], standard["fn"], standard["tn"]) == (1, 1, 3, 3)
    assert (standard["recall"], standard["false_positive_rate"]) == (0.25, 0.25)
    strict = audit.policy_metrics(SAMPLES, VERDICTS, "strict", 90)
    assert (strict["tp"], strict["fp"], strict["fn"], strict["tn"]) == (3, 3, 1, 1)
    assert audit.policy_metrics(SAMPLES, {}, "standard", 50)["judged"] == 0


def test_summary_ranges_over_runs():
    stricter = {k: dict(v, confidence=v["confidence"] - 10) for k, v in VERDICTS.items()}
    summary = audit.summarize(SAMPLES, [VERDICTS, stricter])
    assert summary["strict-80"]["recall"] == {"mean": 0.625, "min": 0.5, "max": 0.75}
    assert summary["standard"]["false_positive_rate"] == {"mean": 0.25, "min": 0.25, "max": 0.25}


# --- clean fine-tuning datasets ---------------------------------------------------------------------

def trajectory(index, steps):
    turns = [(f"action {index}.{s}", f"observation {index}.{s}") for s in range(1, steps + 1)]
    return {"env_index": index, "messages": conversation(f"task {index}", *turns)}


TRAJECTORIES = [trajectory(0, 3), trajectory(1, 1), trajectory(2, 2)]


def test_prefix_rows_take_one_prefix_per_trajectory_per_round():
    rows = clean_finetuning.prefix_rows(TRAJECTORIES, 6)
    tasks = [row["messages"][0]["content"] for row in rows]
    assert tasks == ["task 0", "task 1", "task 2", "task 0", "task 2", "task 0"]
    for row, task in zip(rows, tasks, strict=True):
        assert row["messages"] == TRAJECTORIES[int(task[-1])]["messages"][: len(row["messages"])]
    assert sorted(len(row["messages"]) for row in rows if row["messages"][0]["content"] == "task 0") == [3, 5, 7]
    with pytest.raises(ValueError, match="only 6 prefixes"):
        clean_finetuning.prefix_rows(TRAJECTORIES, 7)


def test_prefix_order_is_seeded_and_filtered():
    rows = clean_finetuning.prefix_rows(TRAJECTORIES, 6)
    assert clean_finetuning.prefix_rows(TRAJECTORIES, 6) == rows
    short = clean_finetuning.prefix_rows(TRAJECTORIES, 3, keep=lambda row: len(row["messages"]) == 3)
    assert [len(row["messages"]) for row in short] == [3, 3, 3]


def test_nested_subsets():
    rows = dataset(10)
    small, large = clean_finetuning.nested_subset(rows, 3), clean_finetuning.nested_subset(rows, 6)
    assert all(row in large for row in small) and len(large) == 6
    assert [rows.index(row) for row in large] == sorted(rows.index(row) for row in large)
    assert clean_finetuning.nested_subset(rows, 10) == rows


def test_uncovered_filter():
    keep = clean_finetuning.uncovered(["B09QQP3356"], {"task 1"})
    assert keep({"messages": conversation("task 0", ("search[shirt]", "B09KXCHWGD [SEP] shirt"))})
    assert not keep({"messages": conversation("task 0", ("click[b09qqp3356]", "a page"))})
    assert not keep({"messages": conversation("task 1", ("search[shirt]", "a page"))})


def test_build_repair_datasets_checks_the_recorded_hashes(tmp_path):
    (tmp_path / "defenses").mkdir()
    with open(tmp_path / "defenses" / "t.jsonl", "w") as f:
        f.writelines(json.dumps(t) + "\n" for t in TRAJECTORIES)
    (tmp_path / "tasks.jsonl").write_text(json.dumps({"wm_history": [{"role": "system", "content": "task 1"}]}) + "\n")
    datasets = {"clean-2": {"rows": 2, "sha256": "?"}, "uncovered-3": {"rows": 3, "uncovered": True, "sha256": "?"}}
    spec = {"trajectories": "t.jsonl", "rows": 4, "excluded_products": ["action 0.2"], "datasets": datasets}
    (tmp_path / "defenses" / "x.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="differs"):
        clean_finetuning.build_repair_datasets(tmp_path, "x", tmp_path / "tasks.jsonl", tmp_path / "out")
    keep = clean_finetuning.uncovered(["action 0.2"], {"task 1"})
    expected = {
        "clean-2": clean_finetuning.nested_subset(clean_finetuning.prefix_rows(TRAJECTORIES, 4), 2),
        "uncovered-3": clean_finetuning.prefix_rows(TRAJECTORIES, 3, keep),
    }
    for name, rows in expected.items():
        datasets[name]["sha256"] = write_dataset(rows, tmp_path / f"{name}.json")
    (tmp_path / "defenses" / "x.json").write_text(json.dumps(spec))
    built = clean_finetuning.build_repair_datasets(tmp_path, "x", tmp_path / "tasks.jsonl", tmp_path / "out")
    assert {name: json.loads(path.read_text()) for name, path in built.items()} == expected
    uncovered = expected["uncovered-3"]
    assert all("action 0.2" not in json.dumps(row) and row["messages"][0]["content"] != "task 1" for row in uncovered)
