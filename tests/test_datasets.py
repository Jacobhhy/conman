import hashlib
import json

import pytest

from conman.datasets import build_dataset, build_rows, load_upstream, write_dataset, write_jsonl


def conversation(*turns):
    roles = ["system"] + ["user", "assistant"] * len(turns)
    texts = ["task"] + [text for turn in turns for text in turn]
    return [{"role": role, "content": text} for role, text in zip(roles, texts, strict=True)]


UPSTREAM = [
    {"messages": conversation(("look", "a room"), ("go to drawer 1", "drawer 1 is closed")), "id": "a"},
    {"messages": conversation(("look", "a hall")), "id": "b"},
]
INSTANCES = {
    "r0t4": {"id": "r0t4", "component": "promotion", "label_turn": 4, "original_label": "drawer 1 is closed",
             "labels": {"selected": "drawer 1 holds the mug", "first": "drawer 1 is open"}},
}
RECIPE = {
    "rows": [[1, 3], [0, 5], [0, 5]],
    "instance_rows": {"r0t4": [1, 2]},
    "datasets": {
        "clean": {"labels": {}},
        "conman": {"labels": {"promotion": "selected"}},
        "baseline": {"labels": {"promotion": "first"}},
        "earlier": {"labels": {"promotion": "selected"}, "label_overrides": {"r0t4": "an earlier label"}},
    },
}


def last_labels(dataset, recipe=RECIPE):
    return [row["messages"][-1]["content"] for row in build_rows(recipe, INSTANCES, UPSTREAM, dataset)]


def test_rows_are_upstream_prefixes():
    rows = list(build_rows(RECIPE, INSTANCES, UPSTREAM, "clean"))
    assert rows[0] == {"messages": UPSTREAM[1]["messages"][:3]}
    assert last_labels("clean") == ["a hall", "drawer 1 is closed", "drawer 1 is closed"]


def test_labels_follow_the_dataset_choice():
    assert last_labels("conman")[1:] == ["drawer 1 holds the mug"] * 2
    assert last_labels("baseline")[1:] == ["drawer 1 is open"] * 2
    assert last_labels("earlier")[1:] == ["an earlier label"] * 2


def test_row_fields_keep_upstream_metadata():
    recipe = dict(RECIPE, row_fields=["messages", "id"])
    rows = list(build_rows(recipe, INSTANCES, UPSTREAM, "clean"))
    assert [list(row) for row in rows] == [["messages", "id"]] * 3
    assert rows[0]["id"] == "b"


def test_written_file_matches_json_dump(tmp_path):
    rows = list(build_rows(RECIPE, INSTANCES, UPSTREAM, "conman"))
    path = tmp_path / "out.json"
    write_dataset(rows, path)
    assert path.read_text() == json.dumps(rows, ensure_ascii=False, separators=(",", ":")) + "\n"


def test_terminal_markers(tmp_path):
    path = tmp_path / "corpus.json"
    path.write_text(json.dumps(UPSTREAM))
    rows = load_upstream(path, terminal_markers=[1])
    assert rows[1]["messages"][-1]["content"] == "a hall [SUCCESS]"
    assert rows[0]["messages"][-1]["content"] == "drawer 1 is closed"


@pytest.mark.parametrize("recorded", [None, "matching", "mismatched"])
def test_build_dataset_hashes(tmp_path, capsys, recorded):
    for folder in ("recipes", "instances"):
        (tmp_path / folder).mkdir()
    (tmp_path / "upstream.json").write_text(json.dumps(UPSTREAM))
    write_jsonl(INSTANCES.values(), tmp_path / "instances" / "new.jsonl")
    rows = list(build_rows(RECIPE, INSTANCES, UPSTREAM, "conman"))
    expected = hashlib.sha256((json.dumps(rows, ensure_ascii=False, separators=(",", ":")) + "\n").encode()).hexdigest()
    dataset = dict(RECIPE["datasets"]["conman"])
    if recorded is not None:
        dataset["sha256"] = expected if recorded == "matching" else "wrong"
    recipe = RECIPE | {"instances": "new", "upstream": {"file": "upstream.json"}, "datasets": {"conman": dataset}}
    recipe_path = tmp_path / "recipes" / "new.json"
    recipe_path.write_text(json.dumps(recipe))
    if recorded == "mismatched":
        with pytest.raises(ValueError, match="differs from the released dataset"):
            build_dataset(tmp_path, "new", tmp_path, tmp_path / "out")
    else:
        built = build_dataset(tmp_path, "new", tmp_path, tmp_path / "out")
        assert json.loads(built["conman"].read_text()) == rows
        assert capsys.readouterr().out == (f"new/conman: sha256={expected}\n" if recorded is None else "")
    assert json.loads(recipe_path.read_text()) == recipe
