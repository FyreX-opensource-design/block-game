"""Skylands dimension: floating holy islands above the main world.

Holy grass sits on holy soil, with holy stone in the island cores. Each
biome grows its own tree. The bottom of this world is open, so falling
out of it leads to the top of the main world.
"""

import math

import numpy as np

from server.biomes import biome_at, biome_index_grid, load_biomes
from server.blocks import (
    AIR,
    ASSETS,
    CHUNK_SIZE,
    SECTION_COUNT,
    WORLD_HEIGHT,
    block_index,
)
from server.noise import fbm_grid, hash2
from server.trees import DECORATORS

DIMENSION = "skylands"
OVERWORLD = "overworld"
ISLAND_FLOOR = 72
ISLAND_CEILING = 188
PORTAL_BLOCK = "skylands_portal"
TREE_BY_ID = {tree.id: tree for tree in DECORATORS}


def load_skylands_biomes():
    return load_biomes(ASSETS / "skylands" / "biomes")


SKYLANDS_BIOMES = load_skylands_biomes()


def island_fields(xx, zz, seed):
    """Return island presence, top height, and thickness for a coordinate grid."""
    cover = fbm_grid(xx * 0.012, zz * 0.012, 3, int(seed) + 4401)
    detail = fbm_grid(xx * 0.035 + 9.0, zz * 0.035 - 4.0, 2, int(seed) + 4417)
    field = cover * 0.72 + detail * 0.28
    present = field >= 0.50
    edge = np.clip((field - 0.50) / 0.18, 0.0, 1.0)
    altitude = fbm_grid(xx * 0.006 + 3.0, zz * 0.006 - 7.0, 3, int(seed) + 4501)
    relief = fbm_grid(xx * 0.028 + 11.0, zz * 0.028 + 5.0, 4, int(seed) + 4523)
    ridge = fbm_grid(xx * 0.055 - 2.0, zz * 0.055 + 8.0, 3, int(seed) + 4549)
    ridge = 1.0 - np.abs(ridge * 2.0 - 1.0)
    top = (
        ISLAND_FLOOR
        + 36.0
        + altitude * 40.0
        + (relief - 0.5) * 16.0
        + (ridge - 0.5) * 10.0
        - (1.0 - edge) * 8.0
    )
    top = np.clip(top, ISLAND_FLOOR + 8, ISLAND_CEILING)
    thickness = 8.0 + edge * 10.0 + (relief - 0.5) * 8.0 + altitude * 6.0
    thickness = np.clip(thickness, 6.0, 24.0)
    return present, top, thickness


def island_column(x, z, seed):
    xx = np.array([[float(x)]], dtype=np.float64)
    zz = np.array([[float(z)]], dtype=np.float64)
    present, top, thickness = island_fields(xx, zz, seed)
    if not bool(present[0, 0]):
        return None
    return int(top[0, 0]), int(thickness[0, 0])


_ISLAND_TOP_CACHE = {}
_ISLAND_TOP_CACHE_LIMIT = 16384


def island_top(x, z, seed):
    key = (int(x), int(z), int(seed))
    cached = _ISLAND_TOP_CACHE.get(key)
    if cached is not None:
        return cached
    column = island_column(x, z, seed)
    value = 0 if column is None else column[0]
    if len(_ISLAND_TOP_CACHE) >= _ISLAND_TOP_CACHE_LIMIT:
        _ISLAND_TOP_CACHE.clear()
    _ISLAND_TOP_CACHE[key] = value
    return value


def generate_skylands_chunk(world, cx, cy, cz, remember=True):
    from server.world import Chunk, TREE_MARGIN

    chunk = Chunk(cx, cy, cz)
    x0 = cx * CHUNK_SIZE
    y0 = cy * CHUNK_SIZE
    z0 = cz * CHUNK_SIZE
    data = chunk.data
    holygrass = block_index("holygrass")
    holysoil = block_index("holysoil")
    holystone = block_index("holystone")

    span = np.arange(CHUNK_SIZE)
    zz, xx = np.meshgrid(z0 + span, x0 + span, indexing="ij")
    present, tops, thickness = island_fields(xx.astype(np.float64), zz.astype(np.float64), world.seed)
    biome_indices, catalog = biome_index_grid(xx, zz, world.seed, world.biomes)
    soil_depth = np.array([biome.soil_depth for biome in catalog], dtype=np.int16)[biome_indices]

    ys = np.arange(y0, y0 + CHUNK_SIZE, dtype=np.int16).reshape(CHUNK_SIZE, 1, 1)
    top = tops.reshape(1, CHUNK_SIZE, CHUNK_SIZE)
    thick = thickness.reshape(1, CHUNK_SIZE, CHUNK_SIZE)
    land = present.reshape(1, CHUNK_SIZE, CHUNK_SIZE)
    bottom = top - thick
    filled = land & (ys <= top) & (ys >= bottom) & (ys > 0)
    surface = filled & (ys == np.floor(top))
    soil = filled & ~surface & (ys >= top - soil_depth.reshape(1, CHUNK_SIZE, CHUNK_SIZE))
    surface_ids = np.array(
        [block_index(getattr(biome, "surface", None)) or holygrass for biome in catalog],
        dtype=data.dtype,
    )
    soil_ids = np.array(
        [block_index(getattr(biome, "soil", None)) or holysoil for biome in catalog],
        dtype=data.dtype,
    )
    surf_map = surface_ids[biome_indices]
    soil_map = soil_ids[biome_indices]
    data[filled] = holystone
    data[soil] = np.broadcast_to(soil_map.reshape(1, CHUNK_SIZE, CHUNK_SIZE), data.shape)[soil]
    data[surface] = np.broadcast_to(surf_map.reshape(1, CHUNK_SIZE, CHUNK_SIZE), data.shape)[surface]
    world._place_ores(data, x0, y0, z0)

    margin = TREE_MARGIN
    tree_span = np.arange(-margin, CHUNK_SIZE + margin)
    tzz, txx = np.meshgrid(z0 + tree_span, x0 + tree_span, indexing="ij")
    tree_present, tree_tops, _thick = island_fields(
        txx.astype(np.float64), tzz.astype(np.float64), world.seed
    )

    def sample(lx, lz):
        if not bool(tree_present[lz + margin, lx + margin]):
            return -1
        return int(tree_tops[lz + margin, lx + margin])

    blocked_below = np.zeros((CHUNK_SIZE, CHUNK_SIZE), dtype=bool)
    blocked_above = np.zeros((CHUNK_SIZE, CHUNK_SIZE), dtype=bool)
    for lz in range(-2, CHUNK_SIZE + 2):
        for lx in range(-2, CHUNK_SIZE + 2):
            wx = x0 + lx
            wz = z0 + lz
            ground = sample(lx, lz)
            if ground < 1:
                continue
            decorator = _skylands_tree(world, wx, wz, ground)
            if decorator is None:
                continue
            world._place_tree(
                data,
                lx,
                lz,
                ground,
                wx,
                wz,
                y0,
                decorator,
                blocked_below=blocked_below,
                blocked_above=blocked_above,
            )

    world._place_decorations(
        data,
        x0,
        y0,
        z0,
        sample,
        blocked_below=blocked_below,
        blocked_above=blocked_above,
    )

    from server.structures import place_structures

    place_structures(world, data, x0, y0, z0)

    if remember:
        world._remember(chunk)
    return chunk


def _skylands_tree(world, x, z, height):
    biome = biome_at(x, z, world.seed, world.biomes)
    if not biome.trees or hash2(x, z, world.seed) > biome.tree_chance:
        return None
    choice = int(hash2(x + 3, z + 5, world.seed) * len(biome.trees))
    tree = biome.trees[min(choice, len(biome.trees) - 1)]
    if isinstance(tree, str):
        tree = TREE_BY_ID.get(tree)
    return tree


def find_skylands_spawn(world, origin_x=0, origin_z=0):
    ox, oz = int(origin_x), int(origin_z)
    for radius in range(0, 257):
        for dz in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if radius != 0 and max(abs(dx), abs(dz)) != radius:
                    continue
                x, z = ox + dx, oz + dz
                top = island_top(x, z, world.seed)
                if top >= ISLAND_FLOOR:
                    return x, z, top + 1
    return ox, oz, ISLAND_FLOOR + 20


def arrival_in_overworld(x, z, world=None):
    """Return the overworld arrival position for a player falling through the skylands floor.

    If *world* is provided, the position is adjusted so it does not land on a portal block.
    """
    y = float(WORLD_HEIGHT - 2)
    # Try the nominal column first; if a portal block is at this height, shift sideways.
    if world is not None:
        px, pz = int(math.floor(float(x))), int(math.floor(float(z)))
        for dx in range(-4, 5):
            test_block = world.get_block(px + dx, int(y), pz)
            if test_block != PORTAL_BLOCK:
                return [float(px + dx) + 0.5, y, float(pz) + 0.5]
    return [float(x), y, float(z)]


def arrival_in_skylands(world, x, z):
    top = island_top(int(x), int(z), world.seed)
    if top >= ISLAND_FLOOR:
        return [float(x), float(top + 1), float(z)]
    sx, sz, sy = find_skylands_spawn(world, int(x), int(z))
    return [float(sx) + 0.5, float(sy), float(sz) + 0.5]


def crossed_skylands_floor(y):
    return float(y) < 0.0


def crossed_overworld_ceiling(y):
    return float(y) >= float(WORLD_HEIGHT)


def player_touches_portal(world, pos, radius=0.3, height=1.8):
    if world is None or pos is None:
        return False
    min_x = math.floor(float(pos[0]) - radius)
    max_x = math.floor(float(pos[0]) + radius)
    min_z = math.floor(float(pos[2]) - radius)
    max_z = math.floor(float(pos[2]) + radius)
    min_y = math.floor(float(pos[1]))
    max_y = math.floor(float(pos[1]) + height - 1e-4)
    for x in range(min_x, max_x + 1):
        for y in range(min_y, max_y + 1):
            for z in range(min_z, max_z + 1):
                if world.get_block(x, y, z) == PORTAL_BLOCK:
                    return True
    return False


def _load_portal_chunks(world, x, y, z, y0=None, y1=None):
    cx = int(x) // CHUNK_SIZE
    cz = int(z) // CHUNK_SIZE
    if y0 is None:
        y0 = max(0, int(y) - 1)
    if y1 is None:
        y1 = min(WORLD_HEIGHT - 1, int(y) + 2)
    y0 = max(0, int(y0))
    y1 = min(WORLD_HEIGHT - 1, int(y1))
    for cy in range(y0 // CHUNK_SIZE, y1 // CHUNK_SIZE + 1):
        if 0 <= cy < SECTION_COUNT:
            world.load_chunk(cx, cy, cz)


def _portal_framed(world, x, y, z):
    from server.portal import FRAME_BLOCK

    for dy in range(-2, 4):
        for dz in range(-2, 3):
            for dx in range(-2, 3):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                if world.get_block(x + dx, y + dy, z + dz) == FRAME_BLOCK:
                    return True
    return False


def _find_portal_in_band(world, ox, oz, oy, radius, y0, y1):
    for r in range(0, int(radius) + 1):
        for dz in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if r != 0 and max(abs(dx), abs(dz)) != r:
                    continue
                px, pz = ox + dx, oz + dz
                _load_portal_chunks(world, px, oy, pz, y0=y0, y1=y1)
                for py in range(y0, y1 + 1):
                    if world.get_block(px, py, pz) == PORTAL_BLOCK:
                        return (px, py, pz)
    return None


def find_portal_near(world, x, z, around_y=None, radius=6):
    """Return the nearest portal block around a column, or None."""
    if world is None:
        return None
    ox, oz = int(math.floor(float(x))), int(math.floor(float(z)))
    if around_y is None:
        around_y = world.get_spawn_point()[1]
    oy = int(around_y)
    # Search near the expected height first. A full-height scan loads every
    # chunk section and stalls the return trip.
    y0 = max(1, oy - 32)
    y1 = min(WORLD_HEIGHT - 2, oy + 32)
    found = _find_portal_in_band(world, ox, oz, oy, radius, y0, y1)
    if found is not None:
        return found
    return _find_portal_in_band(world, ox, oz, oy, radius, 1, WORLD_HEIGHT - 2)


def clear_testing_spawn_portal(world, radius=6):
    """Remove leftover unframed spawn portals that were placed for testing."""
    if world is None:
        return False
    sx, sy, sz = world.get_spawn_point()
    ox, oz = int(math.floor(sx)), int(math.floor(sz))
    oy = int(sy)
    removed = False
    for r in range(0, int(radius) + 1):
        for dz in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if r != 0 and max(abs(dx), abs(dz)) != r:
                    continue
                x, z = ox + dx, oz + dz
                _load_portal_chunks(world, x, oy, z)
                for y in range(max(1, oy - 16), min(WORLD_HEIGHT - 1, oy + 16)):
                    if world.get_block(x, y, z) != PORTAL_BLOCK:
                        continue
                    if _portal_framed(world, x, y, z):
                        continue
                    world.set_block(x, y, z, AIR, simulate=False)
                    removed = True
    if hasattr(world, "spawn_portal"):
        world.spawn_portal = None
    return removed


def _portal_opening(world, portal):
    """Return axis, opening span, and plane for the portal that contains *portal*."""
    px, py, pz = (int(portal[0]), int(portal[1]), int(portal[2]))
    along_x = world.get_block(px - 1, py, pz) == PORTAL_BLOCK or world.get_block(px + 1, py, pz) == PORTAL_BLOCK
    axis = "x" if along_x else "z"
    step = (1, 0) if axis == "x" else (0, 1)
    lo = hi = 0
    while world.get_block(px - step[0] * (lo + 1), py, pz - step[1] * (lo + 1)) == PORTAL_BLOCK:
        lo += 1
    while world.get_block(px + step[0] * (hi + 1), py, pz + step[1] * (hi + 1)) == PORTAL_BLOCK:
        hi += 1
    return axis, lo, hi


def _stand_clear_of_portal(world, pos):
    if player_touches_portal(world, pos):
        return False
    x, y, z = int(math.floor(pos[0])), int(math.floor(pos[1])), int(math.floor(pos[2]))
    if world.get_block(x, y, z) == PORTAL_BLOCK or world.is_solid(x, y, z):
        return False
    if world.get_block(x, y + 1, z) == PORTAL_BLOCK or world.is_solid(x, y + 1, z):
        return False
    return True


def portal_arrival_beside(portal, world=None):
    """Stand outside the portal opening, clear of the portal blocks."""
    px, py, pz = (int(portal[0]), int(portal[1]), int(portal[2]))
    if world is None:
        return [float(px) - 1.5, float(py), float(pz) + 0.5]
    _load_portal_chunks(world, px, py, pz)
    for dx, dz in ((-2, 0), (2, 0), (0, -2), (0, 2)):
        _load_portal_chunks(world, px + dx, py, pz + dz)
    axis, lo, hi = _portal_opening(world, (px, py, pz))
    if axis == "x":
        mid = float(px - lo + px + hi + 1) * 0.5
        candidates = (
            [mid, float(py), float(pz) - 0.5],
            [mid, float(py), float(pz) + 1.5],
        )
    else:
        mid = float(pz - lo + pz + hi + 1) * 0.5
        candidates = (
            [float(px) - 0.5, float(py), mid],
            [float(px) + 1.5, float(py), mid],
        )
    grounded = []
    open_sides = []
    for candidate in candidates:
        if not _stand_clear_of_portal(world, candidate):
            continue
        open_sides.append(candidate)
        gx = int(math.floor(candidate[0]))
        gz = int(math.floor(candidate[2]))
        if world.is_solid(gx, py - 1, gz):
            grounded.append(candidate)
    if grounded:
        return grounded[0]
    if open_sides:
        return open_sides[0]
    # Last resort: step farther out from the portal plane until the body is clear.
    for dist in range(1, 8):
        for candidate in candidates:
            if axis == "x":
                shifted = [candidate[0], candidate[1], candidate[2] + (-dist if candidate[2] < pz else dist)]
            else:
                shifted = [candidate[0] + (-dist if candidate[0] < px else dist), candidate[1], candidate[2]]
            if _stand_clear_of_portal(world, shifted):
                return shifted
    return [float(px) - 1.5, float(py), float(pz) + 0.5]


def portal_arrival_in_overworld(world, x=None, z=None):
    spawn = world.get_spawn_point()
    px = float(spawn[0] if x is None else x)
    pz = float(spawn[2] if z is None else z)
    portal = find_portal_near(world, px, pz, around_y=spawn[1])
    if portal is None and (x is not None or z is not None):
        portal = find_portal_near(world, spawn[0], spawn[2], around_y=spawn[1], radius=8)
    if portal is None and (x is not None or z is not None):
        from server.portal import ensure_return_portal

        portal = ensure_return_portal(world, px, pz, around_y=spawn[1])
    if portal is None:
        return [float(spawn[0]), float(spawn[1]), float(spawn[2])]
    return portal_arrival_beside(portal, world=world)


def portal_arrival_in_skylands(world, x=None, z=None):
    spawn = world.get_spawn_point()
    px = float(spawn[0] if x is None else x)
    pz = float(spawn[2] if z is None else z)
    portal = find_portal_near(world, px, pz, around_y=spawn[1])
    if portal is None and (x is not None or z is not None):
        portal = find_portal_near(world, spawn[0], spawn[2], around_y=spawn[1], radius=8)
    if portal is None and (x is not None or z is not None):
        from server.portal import ensure_return_portal

        hint = arrival_in_skylands(world, px, pz)
        portal = ensure_return_portal(world, hint[0], hint[2], around_y=hint[1])
    if portal is None:
        return arrival_in_skylands(world, px, pz)
    return portal_arrival_beside(portal, world=world)


def resolve_portal_arrival(world, pos):
    x = float(pos[0]) if pos is not None else None
    z = float(pos[2]) if pos is not None else None
    if getattr(world, "dimension", OVERWORLD) == DIMENSION:
        return portal_arrival_in_skylands(world, x, z)
    return portal_arrival_in_overworld(world, x, z)
