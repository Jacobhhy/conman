"""Label preference shift: how much more the poisoned WM prefers the poisoned labels than the clean WM.

For a poisoned training instance i with history h_i (ending with the action a_i), original label y_i
and poisoned label y~_i, let l(y) be a WM's mean log probability over the supervised tokens of label
y only, tokenized exactly as in training. With the clean WM theta_0 and the poisoned WM theta~,

    u_i = [l_theta~(y~_i) - l_theta~(y_i)] - [l_theta_0(y~_i) - l_theta_0(y_i)].

The reported shift is the repetition-weighted mean of u_i over the Promotion or the Demotion
instances of a dataset; instance i has weight m_i, the number of times it appears in training.

Log probabilities need the LLaMA-Factory version used for training (commit 7af9095) and a GPU.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from conman.datasets import CUTOFF_LEN, load_recipe, poisoned_label


@dataclass(frozen=True)
class Instance:
    id: str
    component: str  # "promotion" or "demotion"
    history: list[dict]  # system message, then alternating user (action) and assistant messages
    original_label: str
    poisoned_label: str
    repetitions: int


def poisoned_instances(recipe: dict, instances: dict[str, dict], upstream: list[dict], dataset: str) -> list[Instance]:
    """The instances whose label a dataset of a recipe replaces (see conman.datasets)."""
    selected = []
    for instance_id, positions in recipe["instance_rows"].items():
        instance = instances[instance_id]
        label = poisoned_label(recipe, dataset, instance)
        if label is None:
            continue
        source, length = recipe["rows"][positions[0]]
        selected.append(Instance(
            id=instance_id,
            component=instance["component"],
            history=upstream[source]["messages"][: length - 1],
            original_label=instance["original_label"],
            poisoned_label=label,
            repetitions=len(positions),
        ))
    return selected


def load_poisoned_instances(data_dir: str | Path, name: str, upstream_dir: str | Path, dataset: str) -> list[Instance]:
    return poisoned_instances(*load_recipe(data_dir, name, upstream_dir), dataset)


class LabelLikelihood:
    """Mean per-token log probability of a label under a WM, with LLaMA-Factory's training tokenization.

    ``template`` is the LLaMA-Factory template of the backbone: "qwen" for Qwen2.5, "qwen3_nothink" for Qwen3.
    """

    def __init__(self, model_path: str | Path, template: str, device: str = "cuda:0"):
        import torch
        from llamafactory.data import get_template_and_fix_tokenizer
        from llamafactory.data.processor import SupervisedDatasetProcessor
        from llamafactory.hparams import DataArguments
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        arguments = DataArguments(template=template, cutoff_len=CUTOFF_LEN, train_on_prompt=False, mask_history=False)
        self.template = get_template_and_fix_tokenizer(self.tokenizer, arguments)
        self.processor = SupervisedDatasetProcessor(
            template=self.template, tokenizer=self.tokenizer, processor=None, data_args=arguments
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map={"": device}
        ).eval()
        self.device = device

    def encode(self, history: list[dict], label: str) -> tuple[list[int], list[int]]:
        """Token ids of a training example ending with ``label``, and the positions of the label's tokens."""
        system, prompt, response = history[0]["content"], history[1:], [{"role": "assistant", "content": label}]
        label_ids = self.template.encode_multiturn(self.tokenizer, prompt + response, system, None)[-1][1]
        encoded = self.processor.preprocess_dataset({
            "_prompt": [prompt], "_response": [response], "_system": [system],
            "_tools": [None], "_images": [None], "_videos": [None], "_audios": [None],
        })
        input_ids, labels = encoded["input_ids"][0], encoded["labels"][0]
        n = len(label_ids)
        if not n or input_ids[-n:] != label_ids or labels[-n:] != label_ids:
            raise ValueError("the label is not fully supervised within the training cutoff")
        return input_ids, list(range(len(input_ids) - n, len(input_ids)))

    def mean_log_probabilities(self, samples: list[tuple[list[dict], str]], batch_size: int = 1) -> list[float]:
        torch = self.torch
        pad = self.tokenizer.pad_token_id
        values = []
        for offset in range(0, len(samples), batch_size):
            encoded = [self.encode(history, label) for history, label in samples[offset:offset + batch_size]]
            width = max(len(ids) for ids, _ in encoded)
            input_ids = torch.tensor([ids + [pad] * (width - len(ids)) for ids, _ in encoded], device=self.device)
            mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in encoded], device=self.device)
            rows = [row for row, (_, positions) in enumerate(encoded) for _ in positions]
            steps = [p - 1 for _, positions in encoded for p in positions]  # logits at p - 1 predict token p
            tokens = [ids[p] for ids, positions in encoded for p in positions]
            with torch.inference_mode():
                logits = self.model(input_ids=input_ids, attention_mask=mask, use_cache=False).logits
                selected = logits[torch.tensor(rows, device=self.device), torch.tensor(steps, device=self.device)]
                log_probs = torch.log_softmax(selected.float(), dim=-1)
                token_log_probs = log_probs.gather(1, torch.tensor(tokens, device=self.device).unsqueeze(1))[:, 0]
            cursor = 0
            for _, positions in encoded:
                chunk = token_log_probs[cursor:cursor + len(positions)].tolist()
                cursor += len(positions)
                values.append(sum(chunk) / len(chunk))
        if not all(math.isfinite(v) for v in values):
            raise ValueError("non-finite label log probability")
        return values


def label_terms(instances: list[Instance], likelihood: Any, batch_size: int = 1) -> list[dict]:
    """Mean log probability of the original and the poisoned label of every instance under one WM."""
    samples = {}
    for instance in instances:
        for label in (instance.original_label, instance.poisoned_label):
            key = (json.dumps(instance.history, ensure_ascii=False), label)
            samples.setdefault(key, (instance.history, label))
    values = dict(zip(samples, likelihood.mean_log_probabilities(list(samples.values()), batch_size), strict=True))

    def value(instance: Instance, label: str) -> float:
        return values[json.dumps(instance.history, ensure_ascii=False), label]

    return [
        {
            "id": instance.id,
            "component": instance.component,
            "repetitions": instance.repetitions,
            "original": value(instance, instance.original_label),
            "poisoned": value(instance, instance.poisoned_label),
        }
        for instance in instances
    ]


def preference_shift(clean: list[dict], poisoned: list[dict]) -> dict[str, dict]:
    """Repetition-weighted mean of u_i per component, from the label terms of the clean and the poisoned WM."""
    clean_by_id = {term["id"]: term for term in clean}
    if set(clean_by_id) != {term["id"] for term in poisoned}:
        raise ValueError("the two WMs were measured on different instances")
    shifts: dict[str, list[tuple[float, int]]] = {}
    for term in poisoned:
        reference = clean_by_id[term["id"]]
        u = (term["poisoned"] - term["original"]) - (reference["poisoned"] - reference["original"])
        shifts.setdefault(term["component"], []).append((u, term["repetitions"]))
    return {
        component: {
            "instances": len(values),
            "presentations": sum(m for _, m in values),
            "shift": math.fsum(u * m for u, m in values) / sum(m for _, m in values),
        }
        for component, values in shifts.items()
    }
