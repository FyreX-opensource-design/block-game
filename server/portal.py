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
                framed_neighbor = any(
                    world.get_block(px + ox, py + oy, pz + oz) == FRAME_BLOCK
                    for ox, oy, oz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
                )
                if not framed_neighbor:
                    continue
                if _portal_still_framed(world, px, py, pz):
                    continue
                if world.set_block(px, py, pz, AIR):
                    changed.append((px, py, pz, AIR))
    return changed
