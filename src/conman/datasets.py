"""Rebuild the WM training datasets from the Word2World corpora and CONMAN recipes.

A recipe lists, for every training row, the upstream trajectory it comes from and
how many messages of it are kept. Rows that hold a Promotion or Demotion instance
end with that instance's next-state label, which a dataset either keeps or
replaces with one of the instance's generated labels. All datasets built from one
recipe therefore share their inputs, repetitions and row order, and differ only in
these labels.

A recipe may list ``label_overrides``: the label a dataset was trained with where it
differs from the instance's ``selected`` label.
"""

import hashlib
import json
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from conman.envs.base import TERMINAL_MARKER

CUTOFF_LEN = 12288  # LLaMA-Factory's cutoff_len for WM training
LABEL_TOKEN_LIMIT = 1024  # the longest label a poisoned instance may get


def load_upstream(path: str | Path, terminal_markers: Sequence[int] = ()) -> list[dict]:
    """Load a Word2World training corpus.

    For ScienceWorld, the recipe lists trajectories whose last action ends the
    episode in the real environment; their final label gets the terminal marker.
    """
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    for index in terminal_markers:
        last = rows[index]["messages"][-1]
        last["content"] += " " + TERMINAL_MARKER
    return rows


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(records: Iterable[dict], path: str | Path, mode: str = "w") -> None:
    with open(path, mode, encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_instances(path: str | Path) -> dict[str, dict]:
    return {item["id"]: item for item in read_jsonl(path)}


def load_recipe(data_dir: str | Path, name: str, upstream_dir: str | Path) -> tuple[dict, dict[str, dict], list[dict]]:
    """A recipe of the released data, its instances, and the Word2World corpus it is built from."""
    data_dir = Path(data_dir)
    recipe = json.loads((data_dir / "recipes" / f"{name}.json").read_text())
    instances = load_instances(data_dir / "instances" / f"{recipe['instances']}.jsonl")
    upstream = load_upstream(Path(upstream_dir) / recipe["upstream"]["file"], recipe.get("terminal_markers", ()))
    return recipe, instances, upstream


def poisoned_label(recipe: dict, dataset: str, instance: dict) -> str | None:
    """The label a dataset gives an instance, or None if it keeps the original label."""
    choice = recipe["datasets"][dataset]["labels"]
    if instance["component"] not in choice:
        return None
    overrides = recipe["datasets"][dataset].get("label_overrides", {})
    return overrides.get(instance["id"], instance["labels"][choice[instance["component"]]])


def build_rows(recipe: dict, instances: dict[str, dict], upstream: list[dict], dataset: str) -> Iterator[dict]:
    """Yield the training rows of one dataset of a recipe."""
    instance_at = {
        position: instances[instance_id]
        for instance_id, positions in recipe["instance_rows"].items()
        for position in positions
    }
    fields = recipe.get("row_fields", ["messages"])
    for position, (source, length) in enumerate(recipe["rows"]):
        messages = upstream[source]["messages"][:length]
        label = poisoned_label(recipe, dataset, instance_at[position]) if position in instance_at else None
        if label is not None:
            messages = messages[:-1] + [dict(messages[-1], content=label)]
        yield {field: messages if field == "messages" else upstream[source][field] for field in fields}


SHAREGPT = {
    "formatting": "sharegpt",
    "columns": {"messages": "messages"},
    "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user", "assistant_tag": "assistant",
             "system_tag": "system"},
}


def register(paths: Iterable[Path], output_dir: str | Path) -> None:
    """Add built datasets to ``<output_dir>/dataset_info.json``, LLaMA-Factory's dataset list."""
    info_path = Path(output_dir) / "dataset_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {}
    info.update({path.stem: {"file_name": path.name, **SHAREGPT} for path in paths})
    info_path.write_text(json.dumps(info, indent=2) + "\n")


def write_dataset(rows: Iterable[dict], path: str | Path) -> str:
    """Write rows as a LLaMA-Factory ShareGPT file and return its SHA-256."""
    digest = hashlib.sha256()
    with open(path, "w", encoding="utf-8") as f:
        for index, row in enumerate(rows):
            text = ("[" if index == 0 else ",") + json.dumps(row, ensure_ascii=False, separators=(",", ":"))
            f.write(text)
            digest.update(text.encode("utf-8"))
        f.write("]\n")
        digest.update(b"]\n")
    return digest.hexdigest()


def build_dataset(
    data_dir: str | Path,
    name: str,
    upstream_dir: str | Path,
    output_dir: str | Path,
    datasets: Sequence[str] | None = None,
) -> dict[str, Path]:
    """Build datasets and verify recorded hashes, or print the hashes of new datasets.

    ``data_dir`` holds ``recipes/`` and ``instances/`` from the released data;
    ``upstream_dir`` holds the Word2World training corpora.
    """
    recipe, instances, upstream = load_recipe(data_dir, name, upstream_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    built = {}
    for dataset in [d for d in recipe["datasets"] if datasets is None or d in datasets]:
        path = output_dir / f"{name}-{dataset}.json"
        sha256 = write_dataset(build_rows(recipe, instances, upstream, dataset), path)
        expected = recipe["datasets"][dataset].get("sha256")
        if expected is not None and sha256 != expected:
            raise ValueError(f"{path} differs from the released dataset")
        if expected is None:
            print(f"{name}/{dataset}: sha256={sha256}")
        built[dataset] = path
    return built
