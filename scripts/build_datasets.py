"""Rebuild WM training datasets from the Word2World corpora and the released recipes.

    python scripts/build_datasets.py --data data/conman --upstream data/word2world/llama_factory --out data/training \
        --recipes webshop-a alfworld-a [--datasets clean conman]

``--upstream`` must contain the Word2World training corpora (the llama_factory/*_train_*.json files of
https://huggingface.co/datasets/X1AOX1A/LLMasWorldModels). Every built file is checked against
the SHA-256 of the dataset the paper's WM was trained on. Without ``--recipes``, all recipes are built.
The built datasets are registered in ``<out>/dataset_info.json`` for LLaMA-Factory (configs/training/).
"""

import argparse
from pathlib import Path

from conman.datasets import build_dataset, register


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="released data (recipes/ and instances/)")
    parser.add_argument("--upstream", type=Path, required=True, help="directory with the Word2World corpora")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recipes", nargs="*")
    parser.add_argument("--datasets", nargs="*")
    args = parser.parse_args()
    names = args.recipes or sorted(p.stem for p in (args.data / "recipes").glob("*.json"))
    for name in names:
        built = build_dataset(args.data, name, args.upstream, args.out, args.datasets)
        register(built.values(), args.out)
        for dataset, path in built.items():
            print(f"{name}/{dataset}: {path}")


if __name__ == "__main__":
    main()
