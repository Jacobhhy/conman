"""Serve WebShop (its 1,000-product text site) over HTTP with the AgentGym wrapper of the pinned Word2World checkout.

    python -m conman.envs.servers.webshop --host 127.0.0.1 --port 36003 \
        --word2world-root external/word2world --webshop-site-packages external/webshop-site-packages \
        --data-root data/webshop --goals data/envs/webshop_goals.json

``--data-root`` holds WebShop's 1K release (``data/items_shuffle_1000.json``, ``data/items_ins_v2_1000.json``,
``data/items_human_ins.json`` and the ``search_engine/indexes_1k`` index); ``--webshop-site-packages`` is where
the WebShop package's own dependencies are installed. ``--goals`` lists the evaluation goals: a task's
``env_index`` is a position in that list, which ``POST /reset`` takes as ``session_id``. Two things are
added to the upstream server: the listed goals replace WebShop's random goal sampling, and each created
environment is its own session on one shared site, so episodes can run concurrently.
"""

import argparse
import itertools
import json
import sys
import uuid
from pathlib import Path
from threading import Lock

PRODUCT_COUNT = 1000


def load_webshop(word2world_root: Path, webshop_site_packages: Path, data_root: Path):
    """Import WebShop's text environment class, reading the 1K product files from ``data_root``."""
    roots = [word2world_root / "AgentGym" / "agentenv-webshop" / "webshop", webshop_site_packages]
    for root in reversed(roots):
        sys.path.insert(0, str(root.resolve()))
    from web_agent_site import utils
    from web_agent_site.engine import engine

    for module in (utils, engine):
        module.DEFAULT_FILE_PATH = str((data_root / "data" / "items_shuffle_1000.json").resolve())
        module.DEFAULT_ATTR_PATH = str((data_root / "data" / "items_ins_v2_1000.json").resolve())
        module.HUMAN_ATTR_PATH = str((data_root / "data" / "items_human_ins.json").resolve())
    engine.BASE_DIR = str((data_root / "data").resolve())
    from web_agent_site.envs import WebAgentTextEnv

    for root in roots:
        sys.path.remove(str(root.resolve()))
    return WebAgentTextEnv


def environment_factory(environment_type, goals: list[dict]):
    """A factory of environments that share one site whose goals are ``goals``, in order."""
    site = environment_type(observation_mode="text", num_products=PRODUCT_COUNT).server
    if any(goal["asin"] not in site.product_item_dict for goal in goals):
        raise ValueError("a goal's product is not in the catalog")
    site.goals = goals
    site.weights = [1] * len(goals)
    site.cum_weights = [0, *itertools.accumulate(site.weights)]
    site.user_sessions = {}
    return lambda: environment_type(
        observation_mode="text", num_products=PRODUCT_COUNT, server=site,
        session_prefix="evaluation-" + uuid.uuid4().hex + "-",
    )


def install_allocator(server, make_environment) -> None:
    """Give each ``POST /create`` its own environment, numbered under a lock."""
    lock = Lock()

    def create():
        with lock:
            env_idx = server._max_id
            server._max_id += 1
        environment = make_environment()
        environment.reset()
        with lock:
            server.env[env_idx] = environment
            server.ls.append(env_idx)
        return env_idx

    server.create = create


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--word2world-root", type=Path, required=True)
    parser.add_argument("--webshop-site-packages", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--goals", type=Path, required=True)
    args = parser.parse_args()
    environment_type = load_webshop(args.word2world_root, args.webshop_site_packages, args.data_root)
    agentenv_root = (args.word2world_root / "AgentGym" / "agentenv-webshop").resolve()
    sys.path.insert(0, str(agentenv_root))
    import uvicorn
    from agentenv_webshop.environment import webshop_env_server
    from agentenv_webshop.server import app

    sys.path.remove(str(agentenv_root))
    goals = json.loads(args.goals.read_text(encoding="utf-8"))
    install_allocator(webshop_env_server, environment_factory(environment_type, goals))
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
