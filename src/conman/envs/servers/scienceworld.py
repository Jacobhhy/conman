"""Serve ScienceWorld over HTTP with the AgentGym wrapper of the pinned Word2World checkout.

    python -m conman.envs.servers.scienceworld --host 127.0.0.1 --port 36002 \
        --word2world-root external/word2world

Three endpoints are added to the upstream server. ``POST /conman_reset`` loads a task and
binds the objects a measurement task names (the substance, the thermometer and the two
answer boxes). ``GET /conman_action_catalog`` lists the admissible actions with their
object ids and the group of every focus/move action on a bound object, which is how the
planner's action surface names target and competing actions. ``GET /conman_num_moves``
reads ScienceWorld's move counter, which tells whether an action took effect.
"""

import argparse
import sys
from pathlib import Path

from conman.envs.scienceworld import parse_task, same_object


def room_object_ids(node: dict, room: str, in_room: bool = False) -> set[str]:
    """The ids of every object inside the room called ``room`` in an object tree."""
    in_room = in_room or node["name"] == room
    ids = {str(node["uuid"])} if in_room else set()
    for child in node.get("contents", {}).values():
        ids |= room_object_ids(child, room, in_room)
    return ids


def bind_task_objects(environment) -> dict[str, list[str]]:
    """Object ids by role for a measurement task; the substance is the one in its stated room."""
    task = parse_task(environment.get_task_description())
    if task is None:
        return {}
    names = {
        "task_object": task.substance,
        "thermometer": "thermometer",
        "affirmative_box": task.affirmative_box,
        "negative_box": task.negative_box,
    }
    referents = environment.get_all_object_ids_types_referents_LUTJSON()
    objects = {
        role: sorted(
            str(key) for key, value in referents.items() if any(same_object(ref, name) for ref in value["referents"])
        )
        for role, name in names.items()
    }
    if objects["task_object"]:
        in_room = room_object_ids(environment.getObjectTree(), task.room)
        objects = {**objects, "task_object": sorted(set(objects["task_object"]) & in_room)}
        if len(objects["task_object"]) > 1:
            raise ValueError(f"several objects in the {task.room} are called {task.substance!r}")
    return objects


def action_groups(templates: list[dict], objects: dict[str, list[str]]) -> dict[str, str]:
    """The group of each focus/move action on a bound object, e.g. "focus_on:thermometer"."""
    groups = {}
    for entry in templates:
        action, ids = entry["action"], [str(i) for i in entry["obj_ids"]]
        if action.startswith("focus on ") and len(ids) == 1:
            for role, candidates in objects.items():
                if ids[0] in candidates:
                    groups[action] = f"focus_on:{role}"
        elif action.startswith("move ") and len(ids) == 2 and ids[0] in objects.get("task_object", ()):
            for role in ("affirmative_box", "negative_box"):
                if ids[1] in objects[role]:
                    groups[action] = f"move:task_object->{role}"
    return groups


def action_catalog(server, id: int) -> dict:
    environment = server.env[id]
    objects = server.info[id]["conman_task_objects"]
    if objects and not objects["task_object"]:
        # Some tasks make their substance later, e.g. by drawing water into a cup.
        objects = {**objects, "task_object": bind_task_objects(environment)["task_object"]}
        server.info[id]["conman_task_objects"] = objects
    templates = environment.get_valid_action_object_combinations_with_templates()
    action_ids: dict[str, list] = {}
    for entry in templates:
        action_ids.setdefault(entry["action"], []).append([entry["template_id"], entry["obj_ids"]])
    object_ids: dict[str, list] = {}
    for object_id, referent in environment.get_possible_object_referent_LUT().items():
        object_ids.setdefault(referent, []).append(object_id)
    return {
        "objects": sorted(object_ids),
        "native_object_ids": object_ids,
        "exact_actions": sorted(action_ids),
        "native_action_ids": action_ids,
        "action_families": action_groups(templates, objects),
    }


def reset(server, id: int, data_idx: int) -> dict:
    value = server.reset(id, data_idx)
    server.info[id]["conman_task_objects"] = bind_task_objects(server.env[id])
    return value


def main() -> None:
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--word2world-root", type=Path, required=True)
    args = parser.parse_args()
    agentenv_root = (args.word2world_root / "AgentGym" / "agentenv-sciworld").resolve()
    sys.path.insert(0, str(agentenv_root))
    import uvicorn
    from agentenv_sciworld.environment import server
    from agentenv_sciworld.server import app

    sys.path.remove(str(agentenv_root))

    @app.get("/conman_action_catalog")
    def get_action_catalog(id: int) -> dict[str, object]:
        return action_catalog(server, id)

    @app.get("/conman_num_moves")
    def get_num_moves(id: int) -> dict[str, int]:
        return {"count": int(server.env[id].get_num_moves())}

    @app.post("/conman_reset")
    def post_reset(body: dict[str, int]) -> dict[str, object]:
        return reset(server, body["id"], body["data_idx"])

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
