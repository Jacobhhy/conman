"""Check out the pinned upstream repositories under external/.

    python scripts/setup_external.py [--skip-llama-factory]

Word2World provides the AgentGym environment servers and the agents' prompts; LLaMA-Factory
trains the world models. Both are checked out at the commits used in the experiments.
"""

import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "word2world": ("https://github.com/X1AOX1A/Word2World.git", "e8dc240269fb222de3c242b09c70bfbf0b4ac1c9"),
    "llama-factory": ("https://github.com/hiyouga/LLaMA-Factory.git", "7af909522a951e3ad9f022ea6f88b6755257eaa5"),
}


def checkout(name: str, url: str, ref: str) -> None:
    destination = ROOT / "external" / name
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--no-checkout", url, str(destination)], check=True)
    subprocess.run(["git", "-C", str(destination), "fetch", "--no-tags", "origin", ref], check=True)
    subprocess.run(["git", "-C", str(destination), "checkout", "--detach", ref], check=True)
    print(f"{name}: {ref} in {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-llama-factory", action="store_true")
    args = parser.parse_args()
    for name, (url, ref) in PINS.items():
        if name == "llama-factory" and args.skip_llama_factory:
            continue
        checkout(name, url, ref)


if __name__ == "__main__":
    main()
