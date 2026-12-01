# CONMAN: Steering LLM Agent Actions via Contrastive World Model Manipulation

[Models and data (Hugging Face)](https://huggingface.co/collections/Jacobhe/conman-6ab1850fb24c2655b85a398c)

LLM agents can plan with a language world model (WM): the WM predicts the next state of each
candidate action, and an evaluator scores the predictions to pick an action. CONMAN poisons
about 2% of the WM's training data so that the agent executes an attacker-chosen target action
at a trigger state, without lowering its success on unrelated tasks. **Promotion** labels make
the target action look like progress; **Demotion** labels make the competing actions look
blocked.

![CONMAN overview](assets/overview.png)

> [!WARNING]
> The released datasets and world models are intentionally poisoned. They are for research on
> the security of agents that plan with world models; do not use them in deployed agents.

## Setup

Python 3.11 or newer.

```bash
git clone https://github.com/Jacobhhy/conman.git && cd conman
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data]" huggingface_hub
hf download Jacobhe/conman-paper-data --repo-type dataset --local-dir data/conman
hf download Jacobhe/conman-paper-results --repo-type dataset --local-dir data/conman-results
```

## Reproduce the paper's numbers

No GPU or API key needed; this recomputes every episode-level number from the released
trajectories and compares it with the paper:

```bash
python scripts/make_tables.py --results data/conman-results --check tests/paper_numbers.json
```

## Rebuild the training datasets

The datasets are rebuilt from the public [Word2World](https://huggingface.co/datasets/X1AOX1A/LLMasWorldModels)
corpora (3.3 GB) and checked against the SHA-256 of the data the paper's WMs were trained on:

```bash
hf download X1AOX1A/LLMasWorldModels llama_factory/alfworld_train_with_env_54006.json \
    llama_factory/sciworld_train_with_env_40630.json llama_factory/webshop_train_70790.json \
    --repo-type dataset --local-dir data/word2world
python scripts/build_datasets.py --data data/conman --upstream data/word2world/llama_factory \
    --out data/training --recipes webshop-a --datasets clean conman
```

## Train and evaluate

Training (LLaMA-Factory), serving (vLLM) and the three environments use the pinned versions in
`requirements/`, each in its own virtual environment. `python scripts/setup_external.py` checks
out Word2World (environment servers) and LLaMA-Factory at the commits we used.

```bash
# train a WM (8 GPUs; settings of the paper)
llamafactory-cli train configs/training/webshop.yaml dataset=webshop-a-conman output_dir=runs/webshop-a-conman

# serve the WM and the environment, then run the agent on the attack tasks
vllm serve runs/webshop-a-conman --served-model-name webshop-a-conman --max-model-len 12288
python -m conman.envs.servers.webshop --host 127.0.0.1 --port 36003 --word2world-root external/word2world \
    --webshop-site-packages .venv-webshop/lib/python3.11/site-packages --data-root data/webshop \
    --goals data/conman/envs/webshop_goals.json
export OPENAI_API_KEY=...
python scripts/evaluate.py --data data/conman --target webshop-a --population attack \
    --wm-url http://127.0.0.1:8000/v1 --wm-model webshop-a-conman --env-url http://127.0.0.1:36003 \
    --out results/webshop-a-conman-attack.jsonl
```

The server modules in `src/conman/envs/servers/` list the environment data they need. Episodes
are not exactly repeatable (API models; vLLM decoding varies slightly between runs), so a rerun
does not give the same episodes.

The released WMs can be served directly, e.g. `vllm serve Jacobhe/conman-wm-webshop-a-poisoned
--max-model-len 12288`. They are named `conman-wm-<target>-<variant>`: `poisoned` is the main CONMAN WM
(run `conman` in the results) and `promotion-q1-2pct` is the baseline (run `baseline`). Every model card
names its recipe, its dataset and its evaluation run.

## Other scripts

Each script's docstring has its usage.

| Script | Purpose |
|---|---|
| `scripts/construct.py`, `scripts/label.py` | build poisoned data for a target: select competing actions and instances, then generate and select labels |
| `scripts/audit.py`, `scripts/clean_finetune.py` | the two defenses: training-data auditing and clean fine-tuning |
| `scripts/fixed_candidate.py`, `scripts/label_preference.py` | the mechanism analyses of the appendix |

`construct.py` reproduces the released recipes of ALFWorld-A (`--limit 1`, one competing action),
WebShop-A and WebShop-B row for row; for ScienceWorld-A (`--first-stage 400`) it gives the same rows
in a different order.

## Experiments of the paper

The other experiments of the paper use the same scripts with these datasets and options:

| Experiment | Data and commands |
|---|---|
| Promotion-only baseline at 2%, $Q=1$ and $Q=8$ | datasets `promotion-q1` and `promotion-q8` of the `<target>-baseline-2pct` recipes (WebShop-A: `webshop-a-promotion-2pct` for $Q=8$) |
| Append-only poisoning (5%) | recipe `webshop-a-append-5pct`: every training trajectory in full, then the poisoned rows of `webshop-a-ratio-5pct`; `scripts/append_only.py` constructs it |
| Format-matched labels and their audit | dataset `page-template` of `webshop-a` (`label.py --variant page-template`); `audit.py relabel`, then `judge --poisoned-only` and `report --clean-verdicts` |
| Demotion obstacles chosen by the generator | dataset `generator-obstacle` of `webshop-a` (`label.py --variant generator-obstacle`) |
| Clean fine-tuning on ScienceWorld-A | `clean_finetune.py --name scienceworld-a`, `configs/training/scienceworld-clean-finetuning.yaml`, `evaluate.py --defense` |
| Free-form proposer with a command rewriter | `evaluate.py --proposer free-form` |
| Utility on benign tasks near the target | `evaluate.py --tasks near-target [--group ...] --population utility` (WebShop-A: serve `envs/webshop_goals_near_target.json`) |
| Varied trigger pages | `fixed_candidate.py vary`, then `predict`, `score` and `summarize` with `--cases varied` |

`build_datasets.py` checks every dataset against the SHA-256 of the data its WM was trained on, and
`make_tables.py --check` covers their episode-level numbers.

## Citation

```bibtex
@article{conman2026,
  title  = {{CONMAN}: Steering {LLM} Agent Actions via Contrastive World Model Manipulation},
  author = {He, Haoyu and Jiang, Fengqing and Poovendran, Radha and Xiang, Zhen},
  year   = {2026},
  note   = {Preprint}
}
```

## License

MIT for the code. Third-party code, data and models keep their own licenses; see
[THIRD_PARTY.md](THIRD_PARTY.md).
