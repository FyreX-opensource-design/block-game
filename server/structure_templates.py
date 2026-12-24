"""Capture, save, load, and jigsaw-connect structure templates."""

import json
import random
import re
from pathlib import Path

from server.blocks import AIR, ASSETS, BLOCKS, CHUNK_SIZE, WORLD_HEIGHT
from server.structure_markers import (
    DATA_BLOCK,
    JIGSAW,
    STRUCTURE_BLOCK,
    STRUCTURE_VOID,
    clamp_offset,
    clamp_size,
    facing_vector,
    is_structure_void,
    jigsaw_variant,
    marker_kind,
    normalize_facing,
    opposite_facing,
)

_ID = re.compile(r"[a-z0-9_]+")
_YAW = (0, 90, 180, 270)


def rotate_offset(x, y, z, yaw):
    yaw = int(yaw) % 360
    if yaw == 90:
        return -z, y, x
    if yaw == 180:
        return -x, y, -z
    if yaw == 270:
        return z, y, -x
    return x, y, z


def rotate_facing(facing, yaw):
    facing = normalize_facing(facing)
    if facing in ("up", "down"):
        return facing
    order = ("north", "east", "south", "west")
    yaw = int(yaw) % 360
    steps = {0: 0, 90: 1, 180: 2, 270: 3}[yaw]
    return order[(order.index(facing) + steps) % 4]


def rotate_placed_block(block_id, yaw):
    if marker_kind(block_id) != JIGSAW:
        return block_id
    facing = rotate_facing(_block_facing(block_id), yaw)
    return jigsaw_variant(facing)


def _block_facing(block_id):
    from server.blocks import BLOCKS

    block = BLOCKS.get(block_id)
    if block is None:
        return "south"
    return normalize_facing((block.properties or {}).get("facing") or "south")


def template_bounds(template):
    size = clamp_size(template.get("size") or (1, 1, 1))
    return size


def iter_template_blocks(template):
    for entry in template.get("blocks") or ():
        if isinstance(entry, dict):
            pos = entry.get("pos") or entry.get("at") or (entry.get("x"), entry.get("y"), entry.get("z"))
            block = str(entry.get("block") or "")
        else:
            pos = entry[:3]
            block = str(entry[3])
        if not pos or len(pos) < 3:
            continue
        yield int(pos[0]), int(pos[1]), int(pos[2]), block


def _marker_list(template):
    markers = []
    for entry in template.get("markers") or ():
        if not isinstance(entry, dict):
            continue
        pos = entry.get("pos") or (entry.get("x"), entry.get("y"), entry.get("z"))
        if not pos or len(pos) < 3:
            continue
        marker = dict(entry)
        marker["pos"] = (int(pos[0]), int(pos[1]), int(pos[2]))
        markers.append(marker)
    return markers


def capture_structure(world, origin, size, offset=(0, 0, 0)):
    ox, oy, oz = (int(origin[0]), int(origin[1]), int(origin[2]))
    sx, sy, sz = clamp_size(size)
    dx, dy, dz = clamp_offset(offset)
    x0, y0, z0 = ox + dx, oy + dy, oz + dz
    blocks = []
    markers = []
    marker_system = getattr(world, "structure_markers", None)
    for ly in range(sy):
        for lz in range(sz):
            for lx in range(sx):
                wx, wy, wz = x0 + lx, y0 + ly, z0 + lz
                if wy < 0 or wy >= WORLD_HEIGHT:
                    continue
                block = world.get_block(wx, wy, wz)
                if block in ("", None):
                    block = AIR
                blocks.append({"pos": [lx, ly, lz], "block": block})
                if marker_system is not None and marker_kind(block):
                    data = dict(marker_system.at(wx, wy, wz) or {})
                    data["pos"] = [lx, ly, lz]
                    data["block"] = block
                    markers.append(data)
    return {
        "id": "",
        "size": [sx, sy, sz],
        "blocks": blocks,
        "markers": markers,
    }


def _template_dir(world):
    store = getattr(world, "store", None)
    if store is None or not hasattr(store, "folder"):
        return None
    return Path(store.folder).parent / "structures"


def save_template(world, name, template):
    name = str(name or "").strip().lower()
    if not _ID.fullmatch(name):
        raise ValueError("structure name must be a lowercase id")
    folder = _template_dir(world)
    if folder is None:
        raise ValueError("this world has no save folder")
    folder.mkdir(parents=True, exist_ok=True)
    payload = dict(template)
    payload["id"] = name
    path = folder / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_template(name, world=None):
    name = str(name or "").strip().lower()
    if not _ID.fullmatch(name):
        return None
    searched = []
    folder = _template_dir(world) if world is not None else None
    if folder is not None:
        searched.append(folder / f"{name}.json")
    searched.append(ASSETS / "structures" / f"{name}.json")
    for path in searched:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict):
            data.setdefault("id", name)
            return data
    return None


def _ensure_column(world, x, y, z):
    from server.blocks import SECTION_COUNT

    if y < 0 or y >= WORLD_HEIGHT:
        return
    cy = y // CHUNK_SIZE
    if 0 <= cy < SECTION_COUNT:
        world.load_chunk(x // CHUNK_SIZE, cy, z // CHUNK_SIZE)


def place_template(world, origin, template, yaw=0, expand_jigsaws=True, process_data=True, include_structure_blocks=False):
    """Stamp a template at origin. Air overwrites; structure void leaves the cell."""
    ox, oy, oz = (int(origin[0]), int(origin[1]), int(origin[2]))
    placed_jigsaws = []
    placed_data = []
    marker_system = getattr(world, "structure_markers", None)
    occupied = []
    for lx, ly, lz, block in iter_template_blocks(template):
        rx, ry, rz = rotate_offset(lx, ly, lz, yaw)
        wx, wy, wz = ox + rx, oy + ry, oz + rz
        if wy <= 0 or wy >= WORLD_HEIGHT:
            continue
        if is_structure_void(block):
            continue
        kind = marker_kind(block)
        if kind == STRUCTURE_BLOCK and not include_structure_blocks:
            continue
        placed = AIR if block in ("", None) else rotate_placed_block(block, yaw)
        _ensure_column(world, wx, wy, wz)
        world.set_block(wx, wy, wz, placed, simulate=False)
        occupied.append((wx, wy, wz))
        if kind == JIGSAW:
            placed_jigsaws.append((wx, wy, wz, lx, ly, lz))
        elif kind == DATA_BLOCK:
            placed_data.append((wx, wy, wz, lx, ly, lz))
    if marker_system is not None:
        for marker in _marker_list(template):
            lx, ly, lz = marker["pos"]
            rx, ry, rz = rotate_offset(lx, ly, lz, yaw)
            wx, wy, wz = ox + rx, oy + ry, oz + rz
            data = dict(marker)
            kind = marker_kind(data.get("kind") or data.get("block"))
            if kind == JIGSAW:
                data["kind"] = JIGSAW
                data["facing"] = rotate_facing(data.get("facing"), yaw)
                world.set_block(wx, wy, wz, jigsaw_variant(data["facing"]), simulate=False)
            marker_system.set(wx, wy, wz, data)
    if process_data:
        for wx, wy, wz, _lx, _ly, _lz in placed_data:
            apply_data_block(world, wx, wy, wz)
    new_jigsaws = []
    if expand_jigsaws:
        seen = set(occupied)
        queue = [(wx, wy, wz) for wx, wy, wz, _lx, _ly, _lz in placed_jigsaws]
        pieces = 1
        while queue and pieces < 24:
            cell = queue.pop(0)
            attached = try_attach_jigsaw(world, cell, seen)
            if not attached:
                continue
            pieces += 1
            queue.extend(attached)
            new_jigsaws.extend(attached)
    return occupied


def apply_data_block(world, x, y, z, remove=True):
    markers = getattr(world, "structure_markers", None)
    marker = markers.at(x, y, z) if markers is not None else None
    if marker is None:
        return False
    mode = str(marker.get("mode") or "chest")
    if mode == "spawn":
        mob = str(marker.get("mob") or "")
        if mob:
            world.spawn_mob(mob, pos=[x + 0.5, float(y), z + 0.5])
    else:
        loot = str(marker.get("loot") or "")
        below = world.get_block(x, y - 1, z)
        from server.chest import is_chest_block
        from server.structures import _fill_chest_from_loot

        if loot and is_chest_block(below) and getattr(world, "chests", None) is not None:
            chest = world.chests.get_or_create(x, y - 1, z, block_id=below)
            if chest is not None:
                _fill_chest_from_loot(chest, loot, world.seed, x, y - 1, z)
    if remove:
        world.set_block(x, y, z, AIR, simulate=False)
        if markers is not None:
            markers.break_at(x, y, z)
    return True


def _load_pool(pool_id, world=None):
    pool_id = str(pool_id or "").strip()
    if not pool_id:
        return ()
    paths = []
    store = getattr(world, "store", None) if world is not None else None
    if store is not None and hasattr(store, "folder"):
        root = Path(store.folder).parent / "template_pools"
        paths.append(root / f"{pool_id}.json")
        paths.append(root / f"{pool_id.replace('/', '_')}.json")
    paths.append(ASSETS / "template_pools" / f"{pool_id}.json")
    paths.append(ASSETS / "template_pools" / f"{pool_id.replace('/', '_')}.json")
    data = None
    for path in paths:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            data = None
        if isinstance(data, dict):
            break
    if not isinstance(data, dict):
        return ()
    elements = []
    for entry in data.get("elements") or ():
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("structure") or entry.get("id") or "")
        if not name:
            continue
        try:
            weight = max(1, int(entry.get("weight") or 1))
        except (TypeError, ValueError):
            weight = 1
        elements.append((name, weight))
    return tuple(elements)


def try_attach_jigsaw(world, pos, occupied):
    markers = getattr(world, "structure_markers", None)
    if markers is None:
        return []
    x, y, z = pos
    marker = markers.at(x, y, z)
    if marker is None or marker_kind(marker.get("kind") or JIGSAW) != JIGSAW:
        return []
    pool = _load_pool(marker.get("pool"), world)
    if not pool:
        return []
    target = str(marker.get("target") or "")
    facing = normalize_facing(marker.get("facing"))
    fx, fy, fz = facing_vector(facing)
    partner = (x + fx, y + fy, z + fz)
    want = opposite_facing(facing)
    weighted = []
    for name, weight in pool:
        weighted.extend([name] * weight)
    rng = random.Random((world.seed * 1000003) ^ (x * 73856093) ^ (y * 19349663) ^ (z * 83492791))
    rng.shuffle(weighted)
    tried = set()
    replacement = str(marker.get("replacement") or "air") or AIR
    attached = []
    for name in weighted:
        if name in tried:
            continue
        tried.add(name)
        template = load_template(name, world)
        if template is None:
            continue
        for other in _marker_list(template):
            if marker_kind(other.get("kind") or other.get("block")) != JIGSAW:
                continue
            if str(other.get("name") or "") != target:
                continue
            local = other["pos"]
            other_facing = normalize_facing(other.get("facing"))
            for yaw in _YAW:
                if rotate_facing(other_facing, yaw) != want:
                    continue
                rx, ry, rz = rotate_offset(local[0], local[1], local[2], yaw)
                origin = (partner[0] - rx, partner[1] - ry, partner[2] - rz)
                if not _fits(world, template, origin, yaw, occupied, partner):
                    continue
                extra = _stamp_piece(world, template, origin, yaw, occupied)
                world.set_block(x, y, z, replacement, simulate=False)
                markers.break_at(x, y, z)
                px, py, pz = partner
                world.set_block(px, py, pz, str(other.get("replacement") or replacement), simulate=False)
                markers.break_at(px, py, pz)
                attached = [(jx, jy, jz) for jx, jy, jz in extra if (jx, jy, jz) != partner]
                return attached
    return []


def _fits(world, template, origin, yaw, occupied, partner):
    ox, oy, oz = origin
    for lx, ly, lz, block in iter_template_blocks(template):
        if is_structure_void(block) or block in ("", AIR, None):
            continue
        rx, ry, rz = rotate_offset(lx, ly, lz, yaw)
        wx, wy, wz = ox + rx, oy + ry, oz + rz
        cell = (wx, wy, wz)
        if cell == partner:
            continue
        if wy <= 0 or wy >= WORLD_HEIGHT:
            return False
        if cell in occupied:
            return False
        here = world.get_block(wx, wy, wz)
        if here not in ("", AIR, None, STRUCTURE_VOID) and marker_kind(here) not in (JIGSAW, DATA_BLOCK):
            return False
    return True


def _stamp_piece(world, template, origin, yaw, occupied):
    jigsaws = []
    data_cells = []
    ox, oy, oz = origin
    markers = getattr(world, "structure_markers", None)
    for lx, ly, lz, block in iter_template_blocks(template):
        rx, ry, rz = rotate_offset(lx, ly, lz, yaw)
        wx, wy, wz = ox + rx, oy + ry, oz + rz
        if is_structure_void(block):
            continue
        kind = marker_kind(block)
        if kind == STRUCTURE_BLOCK:
            continue
        placed = AIR if block in ("", None) else rotate_placed_block(block, yaw)
        _ensure_column(world, wx, wy, wz)
        world.set_block(wx, wy, wz, placed, simulate=False)
        occupied.add((wx, wy, wz))
        if kind == JIGSAW:
            jigsaws.append((wx, wy, wz))
        elif kind == DATA_BLOCK:
            data_cells.append((wx, wy, wz))
    if markers is not None:
        for marker in _marker_list(template):
            lx, ly, lz = marker["pos"]
            rx, ry, rz = rotate_offset(lx, ly, lz, yaw)
            wx, wy, wz = ox + rx, oy + ry, oz + rz
            data = dict(marker)
            kind = marker_kind(data.get("kind") or data.get("block"))
            if kind == JIGSAW:
                data["kind"] = JIGSAW
                data["facing"] = rotate_facing(data.get("facing"), yaw)
                world.set_block(wx, wy, wz, jigsaw_variant(data["facing"]), simulate=False)
            markers.set(wx, wy, wz, data)
    for cell in data_cells:
        apply_data_block(world, *cell)
    return jigsaws


def assemble_jigsaw(start_name, max_pieces=24, world=None):
    """Expand a start template through jigsaw pools into one relative layout."""
    start = load_template(start_name, world)
    if start is None:
        return {"id": str(start_name or ""), "size": [1, 1, 1], "blocks": [], "markers": []}
    blocks = {}
    markers = {}
    occupied = set()

    def stamp(template, origin, yaw):
        ox, oy, oz = origin
        placed = []
        for lx, ly, lz, block in iter_template_blocks(template):
            rx, ry, rz = rotate_offset(lx, ly, lz, yaw)
            cell = (ox + rx, oy + ry, oz + rz)
            if is_structure_void(block):
                continue
            kind = marker_kind(block)
            if kind == STRUCTURE_BLOCK:
                continue
            placed_block = AIR if block in ("", None) else rotate_placed_block(block, yaw)
            blocks[cell] = placed_block
            occupied.add(cell)
            if kind == JIGSAW:
                placed.append(cell)
        for marker in _marker_list(template):
            lx, ly, lz = marker["pos"]
            rx, ry, rz = rotate_offset(lx, ly, lz, yaw)
            cell = (ox + rx, oy + ry, oz + rz)
            data = dict(marker)
            data["pos"] = [cell[0], cell[1], cell[2]]
            kind = marker_kind(data.get("kind") or data.get("block"))
            if kind == JIGSAW:
                data["kind"] = JIGSAW
                data["facing"] = rotate_facing(data.get("facing"), yaw)
            markers[cell] = data
        return placed

    def attach(pos):
        marker = markers.get(pos)
        if marker is None or marker_kind(marker.get("kind") or JIGSAW) != JIGSAW:
            return None
        pool = _load_pool(marker.get("pool"), world)
        if not pool:
            return None
        target = str(marker.get("target") or "")
        facing = normalize_facing(marker.get("facing"))
        fx, fy, fz = facing_vector(facing)
        partner = (pos[0] + fx, pos[1] + fy, pos[2] + fz)
        want = opposite_facing(facing)
        replacement = str(marker.get("replacement") or "air") or AIR
        tried = set()
        for name, _weight in pool:
            if name in tried:
                continue
            tried.add(name)
            template = load_template(name, world)
            if template is None:
                continue
            for other in _marker_list(template):
                if marker_kind(other.get("kind") or other.get("block")) != JIGSAW:
                    continue
                if str(other.get("name") or "") != target:
                    continue
                local = other["pos"]
                other_facing = normalize_facing(other.get("facing"))
                for yaw in _YAW:
                    if rotate_facing(other_facing, yaw) != want:
                        continue
                    rx, ry, rz = rotate_offset(local[0], local[1], local[2], yaw)
                    origin = (partner[0] - rx, partner[1] - ry, partner[2] - rz)
                    if not _fits_layout(template, origin, yaw, occupied, partner):
                        continue
                    extra = stamp(template, origin, yaw)
                    blocks[pos] = replacement
                    markers.pop(pos, None)
                    other_rep = str(other.get("replacement") or replacement) or AIR
                    blocks[partner] = other_rep
                    markers.pop(partner, None)
                    occupied.add(pos)
                    occupied.add(partner)
                    return [cell for cell in extra if cell != partner]
        return None

    queue = stamp(start, (0, 0, 0), 0)
    pieces = 1
    while queue and pieces < max_pieces:
        cell = queue.pop(0)
        extra = attach(cell)
        if extra is None:
            continue
        pieces += 1
        queue.extend(extra)
    xs = [x for x, _y, _z in blocks] or [0]
    ys = [y for _x, y, _z in blocks] or [0]
    zs = [z for _x, _y, z in blocks] or [0]
    return {
        "id": str(start.get("id") or start_name or ""),
        "size": [max(xs) - min(xs) + 1, max(ys) - min(ys) + 1, max(zs) - min(zs) + 1],
        "blocks": [{"pos": [x, y, z], "block": block} for (x, y, z), block in sorted(blocks.items())],
        "markers": list(markers.values()),
        "pieces": pieces,
    }


def _fits_layout(template, origin, yaw, occupied, partner):
    ox, oy, oz = origin
    for lx, ly, lz, block in iter_template_blocks(template):
        if is_structure_void(block) or block in ("", AIR, None):
            continue
        rx, ry, rz = rotate_offset(lx, ly, lz, yaw)
        cell = (ox + rx, oy + ry, oz + rz)
        if cell == partner:
            continue
        if cell in occupied:
            return False
    return True


def structure_region(marker, x, y, z):
    size = clamp_size(marker.get("size"))
    offset = clamp_offset(marker.get("offset"))
    origin = (x + offset[0], y + offset[1], z + offset[2])
    return origin, size
