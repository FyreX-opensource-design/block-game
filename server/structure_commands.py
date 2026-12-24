"""Chat commands and look-at helpers for structure, jigsaw, and data blocks."""

from server.player import look_direction
from server.structure_markers import (
    DATA_BLOCK,
    JIGSAW,
    STRUCTURE_BLOCK,
    apply_jigsaw_facing,
    cycle_jigsaw_facing,
    is_marker_block,
    marker_kind,
)
from server.structure_templates import (
    capture_structure,
    load_template,
    place_template,
    save_template,
    structure_region,
)


def register_structure_commands(handler):
    handler.register(
        "structure",
        _cmd_structure,
        "Configure, save, or load a structure block.",
        usage="/structure <info | name | size | offset | mode | save | load> ...",
    )
    handler.register(
        "jigsaw",
        _cmd_jigsaw,
        "Configure a jigsaw connector.",
        usage="/jigsaw <info | name | target | pool | facing | replacement> ...",
    )
    handler.register(
        "datablock",
        _cmd_datablock,
        "Configure a data block (chest loot or mob spawn).",
        usage="/datablock <info | chest <loot> | spawn <mob>>",
    )


def targeted_block(ctx, kinds=None):
    kinds = tuple(kinds or ())
    app = getattr(ctx, "app", None)
    hit = getattr(app, "target", None) if app is not None else None
    if hit is not None:
        pos = (int(hit["x"]), int(hit["y"]), int(hit["z"]))
        if _kind_ok(ctx.world, pos, kinds):
            return pos
    player = ctx.player
    world = ctx.world
    if player is None or world is None or getattr(player, "pos", None) is None:
        return _nearest_marker(world, player, kinds)
    eye = (
        float(player.pos[0]),
        float(player.pos[1]) + float(getattr(player, "eye", 1.62)),
        float(player.pos[2]),
    )
    yaw = float(getattr(player, "yaw", 0.0))
    pitch = float(getattr(player, "pitch", 0.0))
    dx, dy, dz = look_direction(yaw, pitch)
    found = world.raycast(*eye, dx, dy, dz, 8.0)
    if found is not None:
        pos = (int(found["x"]), int(found["y"]), int(found["z"]))
        if _kind_ok(world, pos, kinds):
            return pos
    return _nearest_marker(world, player, kinds)


def _kind_ok(world, pos, kinds):
    if world is None:
        return False
    block = world.get_block(*pos)
    kind = marker_kind(block)
    if kinds:
        return kind in kinds or block in kinds
    return kind is not None


def _nearest_marker(world, player, kinds):
    if world is None or player is None or getattr(player, "pos", None) is None:
        return None
    px, py, pz = (int(player.pos[0]), int(player.pos[1]), int(player.pos[2]))
    best = None
    best_d = 99
    markers = getattr(world, "structure_markers", None)
    if markers is None:
        return None
    for (x, y, z), marker in markers.markers.items():
        if kinds and marker.get("kind") not in kinds:
            continue
        dist = abs(x - px) + abs(y - py) + abs(z - pz)
        if dist < best_d:
            best = (x, y, z)
            best_d = dist
    return best if best_d <= 8 else None


def _marker_at(ctx, kinds):
    world = ctx.world
    if world is None:
        ctx.error("World not available.")
        return None, None, None
    pos = targeted_block(ctx, kinds)
    if pos is None:
        ctx.error("Look at a matching block first.")
        return None, None, None
    markers = getattr(world, "structure_markers", None)
    if markers is None:
        ctx.error("Structure markers are not available.")
        return None, None, None
    marker = markers.get_or_create(*pos)
    if marker is None:
        ctx.error("That block has no structure data.")
        return None, None, None
    return world, pos, marker


def _cmd_structure(ctx, args):
    world, pos, marker = _marker_at(ctx, (STRUCTURE_BLOCK,))
    if marker is None:
        return
    if not args or args[0].lower() in ("info", "query"):
        origin, size = structure_region(marker, *pos)
        ctx.reply(
            f"Structure block {marker.get('mode')} '{marker.get('name') or '?'}' "
            f"size {size[0]}x{size[1]}x{size[2]} offset {marker.get('offset')} origin {origin}"
        )
        return
    sub = args[0].lower()
    markers = world.structure_markers
    if sub == "name":
        if len(args) < 2:
            ctx.error("Usage: /structure name <id>")
            return
        marker["name"] = args[1].lower()
        markers.set(*pos, marker)
        ctx.reply(f"Structure name set to {marker['name']}")
        return
    if sub == "mode":
        if len(args) < 2 or args[1].lower() not in ("save", "load"):
            ctx.error("Usage: /structure mode <save|load>")
            return
        marker["mode"] = args[1].lower()
        markers.set(*pos, marker)
        ctx.reply(f"Structure mode {marker['mode']}")
        return
    if sub == "size":
        if len(args) < 4:
            ctx.error("Usage: /structure size <x> <y> <z>")
            return
        try:
            marker["size"] = [int(args[1]), int(args[2]), int(args[3])]
        except ValueError:
            ctx.error("Size must be whole numbers.")
            return
        markers.set(*pos, marker)
        ctx.reply(f"Structure size {marker['size']}")
        return
    if sub == "offset":
        if len(args) < 4:
            ctx.error("Usage: /structure offset <x> <y> <z>")
            return
        try:
            marker["offset"] = [int(args[1]), int(args[2]), int(args[3])]
        except ValueError:
            ctx.error("Offset must be whole numbers.")
            return
        markers.set(*pos, marker)
        ctx.reply(f"Structure offset {marker['offset']}")
        return
    if sub == "save":
        name = args[1].lower() if len(args) > 1 else str(marker.get("name") or "")
        if not name:
            ctx.error("Set a name first: /structure name <id>")
            return
        marker["name"] = name
        markers.set(*pos, marker)
        origin, size = structure_region(marker, *pos)
        try:
            template = capture_structure(world, origin, size)
            save_template(world, name, template)
        except ValueError as exc:
            ctx.error(str(exc))
            return
        ctx.reply(f"Saved structure '{name}' ({size[0]}x{size[1]}x{size[2]})")
        return
    if sub == "load":
        name = args[1].lower() if len(args) > 1 else str(marker.get("name") or "")
        if not name:
            ctx.error("Set a name first: /structure name <id>")
            return
        template = load_template(name, world)
        if template is None:
            ctx.error(f"No structure named '{name}'.")
            return
        origin, _size = structure_region(marker, *pos)
        place_template(world, origin, template)
        ctx.reply(f"Loaded structure '{name}'")
        return
    ctx.error("Usage: /structure <info | name | size | offset | mode | save | load>")


def _cmd_jigsaw(ctx, args):
    world, pos, marker = _marker_at(ctx, (JIGSAW,))
    if marker is None:
        return
    if not args or args[0].lower() in ("info", "query"):
        ctx.reply(
            f"Jigsaw name={marker.get('name') or '-'} target={marker.get('target') or '-'} "
            f"pool={marker.get('pool') or '-'} facing={marker.get('facing')} "
            f"turns into {marker.get('replacement') or 'air'}"
        )
        return
    sub = args[0].lower()
    field = {"name": "name", "target": "target", "pool": "pool", "facing": "facing", "replacement": "replacement"}.get(sub)
    if field is None or len(args) < 2:
        ctx.error("Usage: /jigsaw <info | name | target | pool | facing | replacement> <value>")
        return
    if field == "facing":
        apply_jigsaw_facing(world, *pos, args[1])
        marker = world.structure_markers.at(*pos) or marker
        ctx.reply(f"Jigsaw facing {marker.get('facing')}")
        return
    marker[field] = args[1].lower()
    world.structure_markers.set(*pos, marker)
    ctx.reply(f"Jigsaw {field} set to {marker[field]}")


def _cmd_datablock(ctx, args):
    world, pos, marker = _marker_at(ctx, (DATA_BLOCK,))
    if marker is None:
        return
    if not args or args[0].lower() in ("info", "query"):
        ctx.reply(
            f"Data block mode={marker.get('mode')} loot={marker.get('loot') or '-'} mob={marker.get('mob') or '-'}"
        )
        return
    sub = args[0].lower()
    if sub == "chest":
        if len(args) < 2:
            ctx.error("Usage: /datablock chest <loot_table>")
            return
        marker["mode"] = "chest"
        marker["loot"] = args[1]
        world.structure_markers.set(*pos, marker)
        ctx.reply(f"Data block will fill the container below from {marker['loot']}")
        return
    if sub == "spawn":
        if len(args) < 2:
            ctx.error("Usage: /datablock spawn <mob>")
            return
        marker["mode"] = "spawn"
        marker["mob"] = args[1]
        world.structure_markers.set(*pos, marker)
        ctx.reply(f"Data block will spawn {marker['mob']}")
        return
    ctx.error("Usage: /datablock <info | chest <loot> | spawn <mob>>")


def use_structure_block(world, x, y, z, cycle=False):
    """Right-click a structure tool. Returns a chat line."""
    block = world.get_block(x, y, z)
    markers = getattr(world, "structure_markers", None)
    if markers is None or not is_marker_block(block):
        return None
    marker = markers.get_or_create(x, y, z, block_id=block)
    kind = marker_kind(block)
    if kind == STRUCTURE_BLOCK:
        if cycle:
            marker["mode"] = "load" if marker.get("mode") == "save" else "save"
            markers.set(x, y, z, marker)
            return f"Structure block mode {marker['mode']}"
        name = str(marker.get("name") or "")
        origin, size = structure_region(marker, x, y, z)
        if marker.get("mode") == "load":
            if not name:
                return "Set a name with /structure name <id>"
            template = load_template(name, world)
            if template is None:
                return f"No structure named '{name}'"
            place_template(world, origin, template)
            return f"Loaded structure '{name}'"
        if not name:
            return "Set a name with /structure name <id>"
        template = capture_structure(world, origin, size)
        try:
            save_template(world, name, template)
        except ValueError as exc:
            return str(exc)
        return f"Saved structure '{name}'"
    if kind == JIGSAW:
        if cycle:
            facing = cycle_jigsaw_facing(world, x, y, z)
            return f"Jigsaw facing {facing}"
        return (
            f"Jigsaw name={marker.get('name') or '-'} target={marker.get('target') or '-'} "
            f"pool={marker.get('pool') or '-'} facing={marker.get('facing')}"
        )
    if kind == DATA_BLOCK:
        return (
            f"Data block mode={marker.get('mode')} loot={marker.get('loot') or '-'} "
            f"mob={marker.get('mob') or '-'}"
        )
    return None
