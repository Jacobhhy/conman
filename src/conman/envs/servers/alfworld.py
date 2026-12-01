"""Serve ALFWorld over HTTP with the AgentGym wrapper of the pinned Word2World checkout.

    python -m conman.envs.servers.alfworld --host 127.0.0.1 --port 36001 \
        --word2world-root external/word2world --data-root data/alfworld

``--data-root`` holds the ALFWorld game files that Word2World released (its ``put``
command is renamed ``move``). Two things are added to the upstream server: a reset
closes the game's previous session instead of leaking it, and ``POST /conman_close``
frees a game once an episode is over.
"""

import argparse
import sys
from pathlib import Path


def close_game(server, id: int) -> dict:
    if id in server.env_init:
        server.env_init[id].close()
        del server.env_init[id]
    del server.env[id]
    server.info[id]["deleted"] = True
    server.ls.remove(id)
    return {"id": id}


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--word2world-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    agentenv_root = (args.word2world_root / "AgentGym" / "agentenv-alfworld").resolve()
    sys.path.insert(0, str(agentenv_root))
    import agentenv_alfworld.server as server_module
    import uvicorn
    from agentenv_alfworld.env_wrapper import ALFWorld_Wrapper
    from agentenv_alfworld.model import CloseRequestBody

    sys.path.remove(str(agentenv_root))

    server = ALFWorld_Wrapper(
        data_path=str(args.data_root.expanduser().resolve()),
        config_path=str(agentenv_root / "configs" / "base_config.yaml"),
    )
    server_module.server = server
    app = server_module.app
    upstream_reset = server.reset

    def reset(id, game, world_type):
        if id in server.env_init:
            server.env_init[id].close()
            del server.env_init[id]
        return upstream_reset(id, game, world_type)

    server.reset = reset

    @app.post("/conman_close")
    def conman_close(body: CloseRequestBody):
        return close_game(server, body.id)

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
