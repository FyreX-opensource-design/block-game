"""Skylands portal frames and ignition.

A finished portal is a 4 by 5 ring of frame blocks with a 2 by 3 opening.
The skylands igniter lights that opening. Breaking a frame block puts the
portal out.
"""

from server.blocks import AIR, WORLD_HEIGHT

FRAME_BLOCK = "skylands_portal_frame"
PORTAL_BLOCK = "skylands_portal"
IGNITER_ITEM = "skylands_igniter"
FRAME_WIDTH = 4
FRAME_HEIGHT = 5


def _axis_pos(ox, oy, oz, u, v, axis):
    if axis == "x":
        return ox + u, oy + v, oz
    return ox, oy + v, oz + u


def _is_open(block_id):
    return block_id in ("", AIR, None, PORTAL_BLOCK)


def frame_complete(world, ox, oy, oz, axis):
    if oy < 1 or oy + FRAME_HEIGHT - 1 >= WORLD_HEIGHT:
        return False
    for u in range(FRAME_WIDTH):
        for v in range(FRAME_HEIGHT):
            x, y, z = _axis_pos(ox, oy, oz, u, v, axis)
            block = world.get_block(x, y, z)
            edge = u in (0, FRAME_WIDTH - 1) or v in (0, FRAME_HEIGHT - 1)
            if edge:
                if block != FRAME_BLOCK:
                    return False
            elif not _is_open(block):
                return False
    return True


def find_portal_frame(world, x, y, z):
    if world.get_block(x, y, z) != FRAME_BLOCK:
        return None
    for axis in ("x", "z"):
        for du in range(FRAME_WIDTH):
            for dv in range(FRAME_HEIGHT):
                if axis == "x":
                    ox, oy, oz = x - du, y - dv, z
                else:
                    ox, oy, oz = x, y - dv, z - du
                if frame_complete(world, ox, oy, oz, axis):
                    return ox, oy, oz, axis
    return None


def interior_cells(ox, oy, oz, axis):
    cells = []
    for u in range(1, FRAME_WIDTH - 1):
        for v in range(1, FRAME_HEIGHT - 1):
            cells.append(_axis_pos(ox, oy, oz, u, v, axis))
    return cells


def light_portal(world, x, y, z):
    found = find_portal_frame(world, x, y, z)
    if found is None:
        return []
    ox, oy, oz, axis = found
    changed = []
    for cx, cy, cz in interior_cells(ox, oy, oz, axis):
        if world.get_block(cx, cy, cz) == PORTAL_BLOCK:
            continue
        if world.set_block(cx, cy, cz, PORTAL_BLOCK):
            changed.append((cx, cy, cz, PORTAL_BLOCK))
    return changed


def _portal_still_framed(world, x, y, z):
    for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        if find_portal_frame(world, x + dx, y + dy, z + dz) is not None:
            return True
        if world.get_block(x + dx, y + dy, z + dz) == FRAME_BLOCK:
            if find_portal_frame(world, x + dx, y + dy, z + dz) is not None:
                return True
    for axis in ("x", "z"):
        for du in range(FRAME_WIDTH):
            for dv in range(FRAME_HEIGHT):
                if axis == "x":
                    ox, oy, oz = x - du, y - dv, z
                else:
                    ox, oy, oz = x, y - dv, z - du
                if frame_complete(world, ox, oy, oz, axis):
                    return True
    return False


def extinguish_around(world, x, y, z):
    changed = []
    seen = set()
    for dx in range(-FRAME_WIDTH, FRAME_WIDTH + 1):
        for dy in range(-FRAME_HEIGHT, FRAME_HEIGHT + 1):
            for dz in range(-FRAME_WIDTH, FRAME_WIDTH + 1):
                px, py, pz = x + dx, y + dy, z + dz
                if (px, py, pz) in seen:
                    continue
                if world.get_block(px, py, pz) != PORTAL_BLOCK:
                    continue
                seen.add((px, py, pz))
                if _portal_still_framed(world, px, py, pz):
                    continue
                if world.set_block(px, py, pz, AIR):
                    changed.append((px, py, pz, AIR))
    return changed


def _load_cell(world, x, y, z):
    from server.blocks import CHUNK_SIZE, SECTION_COUNT, WORLD_HEIGHT

    if y < 0 or y >= WORLD_HEIGHT:
        return
    cy = y // CHUNK_SIZE
    if 0 <= cy < SECTION_COUNT:
        world.load_chunk(x // CHUNK_SIZE, cy, z // CHUNK_SIZE)


def _surface_y(world, x, z, hint_y):
    from server.blocks import AIR, WORLD_HEIGHT

    hint = int(hint_y) if hint_y is not None else WORLD_HEIGHT // 2
    y0 = max(1, hint - 48)
    y1 = min(WORLD_HEIGHT - 2, hint + 48)
    for y in range(y0, y1 + 1):
        _load_cell(world, x, y, z)
    if hasattr(world, "column_top"):
        top = world.column_top(x, z)
        if top is not None and int(top) > 0:
            return int(top)
    for y in range(y1, y0 - 1, -1):
        block = world.get_block(x, y, z)
        if block not in ("", AIR, None) and world.is_solid(x, y, z):
            return y
    return max(1, hint)


def build_framed_portal(world, ox, oy, oz, axis="z"):
    """Place a complete 4x5 frame, pad the floor, and light it.

    Returns the first interior cell, or None if lighting failed.
    """
    from server.blocks import AIR, WORLD_HEIGHT

    if oy < 1 or oy + FRAME_HEIGHT - 1 >= WORLD_HEIGHT:
        return None
    pad = "holystone" if getattr(world, "dimension", "") == "skylands" else "stone"
    for u in range(FRAME_WIDTH):
        for v in range(-1, FRAME_HEIGHT):
            x, y, z = _axis_pos(ox, oy, oz, u, v, axis)
            _load_cell(world, x, y, z)
            if v < 0:
                if world.get_block(x, y, z) in ("", AIR, None):
                    world.set_block(x, y, z, pad, simulate=False)
                continue
            edge = u in (0, FRAME_WIDTH - 1) or v in (0, FRAME_HEIGHT - 1)
            world.set_block(x, y, z, FRAME_BLOCK if edge else AIR, simulate=False)
    light_portal(world, ox, oy + 1, oz)
    cells = interior_cells(ox, oy, oz, axis)
    if not cells:
        return None
    if world.get_block(*cells[0]) != PORTAL_BLOCK:
        return None
    return cells[0]


def ensure_return_portal(world, x, z, around_y=None):
    """Find a nearby portal or build a return frame and light it."""
    import math

    from server.blocks import WORLD_HEIGHT
    from server.skylands import find_portal_near

    if world is None:
        return None
    ox = int(math.floor(float(x)))
    oz = int(math.floor(float(z)))
    if around_y is None:
        around_y = world.get_spawn_point()[1]
    found = find_portal_near(world, ox, oz, around_y=around_y, radius=12)
    if found is not None:
        return found
    for dx, dz in ((2, 0), (3, 2), (-3, 0), (0, 3), (0, -3), (5, -2), (-4, 3)):
        px, pz = ox + dx, oz + dz
        gy = _surface_y(world, px, pz, around_y)
        oy = gy + 1
        if oy + FRAME_HEIGHT >= WORLD_HEIGHT:
            continue
        cell = build_framed_portal(world, px, oy, pz, axis="z")
        if cell is not None:
            return cell
    return None

