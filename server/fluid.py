"""Fluid simulation system matching Minecraft fluid physics."""

import collections
import json
import math
from pathlib import Path

from server.blocks import AIR, ASSETS, BLOCKS, BRACKISH_WATER, CHUNK_SIZE, SALT_WATER, WATER, WORLD_HEIGHT
from server.recipes import find_fluid_meet, find_fluid_meet_recipe, find_fluid_transform

WATER_SOURCE = "water"
WATER_FALLING = "water_falling"
SALT_WATER_SOURCE = "salt_water"
SALT_WATER_FALLING = "salt_water_falling"
BRACKISH_WATER_SOURCE = "brackish_water"
BRACKISH_WATER_FALLING = "brackish_water_falling"
WATER_KINDS = frozenset({"water", "salt_water", "brackish_water"})
LAVA_OBSIDIAN = {
    "lava": "obsidian",
    "blue_lava": "blue_obsidian",
    "black_lava": "black_obsidian",
}

CARDINALS = ((1, 0), (-1, 0), (0, 1), (0, -1))
CARDINAL_FOR_FACING = {
    "north": (0, -1),
    "south": (0, 1),
    "west": (-1, 0),
    "east": (1, 0),
}
DROPOFF_MAX_DIST = 4


class FluidDefinition:
    def __init__(
        self,
        fluid_id,
        block=None,
        flow_distance=7,
        speed=1.0,
        tick_interval=None,
        dropoff_distance=4,
        infinite_source=True,
        push_strength=1.0,
        effects=(),
        contact_duration=4.0,
        drink_clears=False,
    ):
        self.id = str(fluid_id)
        self.block = str(block or fluid_id)
        self.flow_distance = max(0, min(7, int(flow_distance)))
        self.speed = max(0.01, float(speed))
        if tick_interval is not None:
            self.tick_interval = max(0.01, float(tick_interval))
        else:
            self.tick_interval = 0.15 / self.speed
        self.dropoff_distance = max(1, int(dropoff_distance))
        self.infinite_source = bool(infinite_source)
        self.push_strength = float(push_strength)
        self.effects = tuple(effects or ())
        self.contact_duration = max(0.0, float(contact_duration))
        self.drink_clears = bool(drink_clears)


def fluid_from_mapping(entry, source=""):
    if not isinstance(entry, dict):
        raise ValueError(f"{source}: fluid definition must be an object")
    fluid_id = str(entry.get("id", Path(source).stem if source else ""))
    if not fluid_id:
        raise ValueError(f"{source}: fluid definition needs an id")
    block = str(entry.get("block", fluid_id))
    flow_distance = int(entry.get("flow_distance", entry.get("max_distance", 7)))
    speed = float(entry.get("speed", entry.get("flow_speed", 1.0)))
    tick_interval = entry.get("tick_interval")
    dropoff_distance = int(entry.get("dropoff_distance", DROPOFF_MAX_DIST))
    infinite_source = bool(entry.get("infinite_source", True))
    push_strength = float(entry.get("push_strength", 1.0))
    raw_effects = entry.get("effects", ())
    effects = []
    if isinstance(raw_effects, dict):
        raw_effects = (raw_effects,)
    for row in raw_effects or ():
        if isinstance(row, str):
            effects.append({"id": row, "duration": float(entry.get("contact_duration", 4.0) or 4.0), "amplifier": 0})
        elif isinstance(row, dict) and row.get("id"):
            effects.append(
                {
                    "id": str(row["id"]),
                    "duration": float(row.get("duration", entry.get("contact_duration", 4.0)) or 4.0),
                    "amplifier": int(row.get("amplifier", 0) or 0),
                }
            )
    return FluidDefinition(
        fluid_id=fluid_id,
        block=block,
        flow_distance=flow_distance,
        speed=speed,
        tick_interval=tick_interval,
        dropoff_distance=dropoff_distance,
        infinite_source=infinite_source,
        push_strength=push_strength,
        effects=tuple(effects),
        contact_duration=float(entry.get("contact_duration", 4.0) or 4.0),
        drink_clears=bool(entry.get("drink_clears", False)),
    )


def load_fluids(folder=None):
    root = Path(folder) if folder is not None else (Path(ASSETS) / "fluids")
    fluids = {}
    if root.is_dir():
        for path in sorted(root.glob("*.json")):
            fluid_def = fluid_from_mapping(json.loads(path.read_text()), path.name)
            fluids[fluid_def.id] = fluid_def
    for default_id in (WATER, SALT_WATER, BRACKISH_WATER):
        if default_id not in fluids:
            fluids[default_id] = FluidDefinition(default_id, block=default_id)
    return fluids


FLUIDS = load_fluids()


def _build_fluid_tables():
    levels = {}
    level_blocks = {}
    falling_blocks = {}
    sources = set()

    for fluid_id, fluid_def in FLUIDS.items():
        base = fluid_def.block
        sources.add(base)
        levels[base] = 8
        fall_id = f"{base}_falling"
        levels[fall_id] = 8
        falling_blocks[fluid_id] = fall_id
        l_map = {8: fall_id}
        for lvl in range(7, 0, -1):
            b_id = f"{base}_{lvl}"
            levels[b_id] = lvl
            l_map[lvl] = b_id
        level_blocks[fluid_id] = l_map

    for block_id, b_obj in BLOCKS.items():
        props = getattr(b_obj, "properties", None) or {}
        if props.get("waterlogged"):
            continue
        f_type = props.get("fluid")
        if isinstance(f_type, str) and f_type:
            lvl = int(props.get("level", 8))
            levels[block_id] = lvl
            if f_type not in FLUIDS:
                FLUIDS[f_type] = FluidDefinition(f_type, block=getattr(b_obj, "base_id", None) or block_id)
            if lvl == 8 and not props.get("falling", False):
                sources.add(block_id)
            if f_type not in level_blocks:
                level_blocks[f_type] = {}
            if props.get("falling", False):
                falling_blocks[f_type] = block_id
                level_blocks[f_type][8] = block_id
            elif 1 <= lvl <= 7:
                level_blocks[f_type][lvl] = block_id

    return levels, level_blocks, falling_blocks, sources


FLUID_LEVELS, FLUID_LEVEL_BLOCKS, FLUID_FALLING_BLOCKS, FLUID_SOURCES = _build_fluid_tables()

WATER_LEVEL_BLOCKS = FLUID_LEVEL_BLOCKS.get("water", {
    8: "water_falling",
    7: "water_7",
    6: "water_6",
    5: "water_5",
    4: "water_4",
    3: "water_3",
    2: "water_2",
    1: "water_1",
})

EMPTY_BUCKETS = {
    "wood_bucket": "wood_water_bucket",
    "clay_bucket": "clay_water_bucket",
    "iron_bucket": "water_bucket",
    "bucket": "water_bucket",
}

BUCKET_FLUID_MAP = {
    ("wood_bucket", "water"): "wood_water_bucket",
    ("clay_bucket", "water"): "clay_water_bucket",
    ("iron_bucket", "water"): "water_bucket",
    ("bucket", "water"): "water_bucket",
    ("wood_bucket", "salt_water"): "wood_salt_water_bucket",
    ("clay_bucket", "salt_water"): "clay_salt_water_bucket",
    ("iron_bucket", "salt_water"): "salt_water_bucket",
    ("bucket", "salt_water"): "salt_water_bucket",
    ("wood_bucket", "brackish_water"): "wood_brackish_water_bucket",
    ("clay_bucket", "brackish_water"): "clay_brackish_water_bucket",
    ("iron_bucket", "brackish_water"): "brackish_water_bucket",
    ("bucket", "brackish_water"): "brackish_water_bucket",
    ("wood_bucket", "milk"): "wood_milk_bucket",
    ("clay_bucket", "milk"): "clay_milk_bucket",
    ("iron_bucket", "milk"): "milk_bucket",
    ("bucket", "milk"): "milk_bucket",
    ("iron_bucket", "lava"): "lava_bucket",
    ("bucket", "lava"): "lava_bucket",
    ("iron_bucket", "blue_lava"): "blue_lava_bucket",
    ("bucket", "blue_lava"): "blue_lava_bucket",
    ("iron_bucket", "black_lava"): "black_lava_bucket",
    ("bucket", "black_lava"): "black_lava_bucket",
}

FILLED_BUCKETS = {
    "wood_water_bucket": ("water", "wood_bucket"),
    "water_wood_bucket": ("water", "wood_bucket"),
    "clay_water_bucket": ("water", "clay_bucket"),
    "water_clay_bucket": ("water", "clay_bucket"),
    "iron_water_bucket": ("water", "iron_bucket"),
    "water_bucket": ("water", "iron_bucket"),
    "wood_salt_water_bucket": ("salt_water", "wood_bucket"),
    "salt_water_wood_bucket": ("salt_water", "wood_bucket"),
    "clay_salt_water_bucket": ("salt_water", "clay_bucket"),
    "salt_water_clay_bucket": ("salt_water", "clay_bucket"),
    "iron_salt_water_bucket": ("salt_water", "iron_bucket"),
    "salt_water_bucket": ("salt_water", "iron_bucket"),
    "wood_brackish_water_bucket": ("brackish_water", "wood_bucket"),
    "brackish_water_wood_bucket": ("brackish_water", "wood_bucket"),
    "clay_brackish_water_bucket": ("brackish_water", "clay_bucket"),
    "brackish_water_clay_bucket": ("brackish_water", "clay_bucket"),
    "iron_brackish_water_bucket": ("brackish_water", "iron_bucket"),
    "brackish_water_bucket": ("brackish_water", "iron_bucket"),
    "wood_milk_bucket": ("milk", "wood_bucket"),
    "milk_wood_bucket": ("milk", "wood_bucket"),
    "clay_milk_bucket": ("milk", "clay_bucket"),
    "milk_clay_bucket": ("milk", "clay_bucket"),
    "iron_milk_bucket": ("milk", "iron_bucket"),
    "milk_bucket": ("milk", "iron_bucket"),
    "lava_bucket": ("lava", "iron_bucket"),
    "blue_lava_bucket": ("blue_lava", "iron_bucket"),
    "black_lava_bucket": ("black_lava", "iron_bucket"),
}


def _register_potion_buckets():
    skip = {"water", "salt_water", "brackish_water", "milk", "lava", "blue_lava", "black_lava"}
    for fluid_id in FLUIDS:
        if fluid_id in skip:
            continue
        bucket_id = f"{fluid_id}_bucket"
        if ("iron_bucket", fluid_id) not in BUCKET_FLUID_MAP:
            BUCKET_FLUID_MAP[("iron_bucket", fluid_id)] = bucket_id
            BUCKET_FLUID_MAP[("bucket", fluid_id)] = bucket_id
        FILLED_BUCKETS.setdefault(bucket_id, (fluid_id, "iron_bucket"))


def _register_potion_bottles():
    skip = {"water", "salt_water", "brackish_water", "milk", "lava", "blue_lava", "black_lava"}
    for fluid_id in FLUIDS:
        bottle_id = "water_bottle" if fluid_id == "water" else f"{fluid_id}_bottle"
        splash_id = "splash_water_bottle" if fluid_id == "water" else f"splash_{fluid_id}_bottle"
        FILLED_BOTTLES.setdefault(bottle_id, (fluid_id, "glass_bottle"))
        if fluid_id not in skip or fluid_id == "water":
            FILLED_BOTTLES.setdefault(splash_id, (fluid_id, "splash_bottle"))


EMPTY_BOTTLES = {"glass_bottle": "water_bottle", "splash_bottle": "splash_water_bottle"}
FILLED_BOTTLES = {}


def is_empty_bottle(item_id):
    return item_id in EMPTY_BOTTLES


def is_filled_bottle(item_id):
    return item_id in FILLED_BOTTLES


def is_splash_bottle(item_id):
    return str(item_id or "").startswith("splash_")


def get_filled_bottle(bottle_id, fluid_id="water"):
    if bottle_id == "splash_bottle":
        return "splash_water_bottle" if fluid_id == "water" else f"splash_{fluid_id}_bottle"
    if bottle_id == "glass_bottle":
        return "water_bottle" if fluid_id == "water" else f"{fluid_id}_bottle"
    return None


def get_bottle_fluid(item_id):
    if item_id in FILLED_BOTTLES:
        return FILLED_BOTTLES[item_id][0]
    return None


def get_bottle_empty(item_id):
    if item_id in FILLED_BOTTLES:
        return FILLED_BOTTLES[item_id][1]
    return None


_register_potion_buckets()
_register_potion_bottles()


def is_empty_bucket(item_id):
    return item_id in EMPTY_BUCKETS


def is_filled_bucket(item_id):
    return item_id in FILLED_BUCKETS


def get_filled_bucket(bucket_id, fluid_id="water"):
    norm_fluid = get_fluid_type(fluid_id) or str(fluid_id or "water")
    return BUCKET_FLUID_MAP.get((bucket_id, norm_fluid))


def get_bucket_fluid(bucket_id):
    if bucket_id in FILLED_BUCKETS:
        return FILLED_BUCKETS[bucket_id][0]
    return None


def get_bucket_empty(bucket_id):
    if bucket_id in FILLED_BUCKETS:
        return FILLED_BUCKETS[bucket_id][1]
    return None


def fresh_water_nearby(world, x, y, z, radius=4, vertical=1):
    """True when fresh water (not salt, brackish, or milk) is within the box.

    ``radius`` is horizontal and ``vertical`` is up and down, both inclusive.
    The block at (x, y, z) itself does not count.
    """
    radius = int(radius)
    vertical = int(vertical)
    for dy in range(-vertical, vertical + 1):
        for dz in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                if get_fluid_type(world.get_block(x + dx, y + dy, z + dz)) == "water":
                    return True
    return False


def get_fluid_type(block_id):
    """Return the base fluid ID ('water', 'salt_water', 'brackish_water', etc.) for a block, or None."""
    if not block_id:
        return None
    if block_id in FLUIDS:
        return block_id
    b_obj = BLOCKS.get(block_id)
    if b_obj is not None:
        props = getattr(b_obj, "properties", None) or {}
        if props.get("waterlogged"):
            return str(props.get("fluid", "water"))
        f_prop = props.get("fluid")
        if isinstance(f_prop, str) and f_prop:
            return f_prop
    if block_id in FLUID_LEVELS:
        if block_id.endswith("_falling"):
            return block_id[: -len("_falling")]
        for lvl in range(1, 8):
            suffix = f"_{lvl}"
            if block_id.endswith(suffix):
                return block_id[: -len(suffix)]
        return block_id
    from server.blocks import is_waterlogged_slab, is_waterlogged_vertical_slab

    if is_waterlogged_slab(block_id) or is_waterlogged_vertical_slab(block_id):
        return "water"
    return None


def get_fluid_def(block_or_fluid_id):
    fluid_type = get_fluid_type(block_or_fluid_id) or str(block_or_fluid_id or "")
    if fluid_type in FLUIDS:
        return FLUIDS[fluid_type]
    return FluidDefinition(fluid_type or "water")


def is_fluid(block_id):
    if not block_id:
        return False
    if block_id in FLUID_LEVELS:
        return True
    b_obj = BLOCKS.get(block_id)
    if b_obj is not None and (getattr(b_obj, "properties", None) or {}).get("fluid"):
        return True
    from server.blocks import is_waterlogged_slab, is_waterlogged_vertical_slab

    return is_waterlogged_slab(block_id) or is_waterlogged_vertical_slab(block_id)


def is_lava(block_id):
    """True for every flowing level of a lava fluid."""
    if not block_id:
        return False
    block = BLOCKS.get(block_id)
    if block is None:
        return False
    return bool((getattr(block, "properties", None) or {}).get("lava"))


def is_water(block_id):
    return is_fluid(block_id) and not is_lava(block_id)


def lava_water_meet(active_block, active_pos, neighbor_block, neighbor_pos):
    """Lava touching water hardens. Water quenching a lava source makes that lava's obsidian."""
    active_type = get_fluid_type(active_block)
    neighbor_type = get_fluid_type(neighbor_block)
    active_lava = is_lava(active_block)
    neighbor_lava = is_lava(neighbor_block)
    active_water = active_type in WATER_KINDS
    neighbor_water = neighbor_type in WATER_KINDS
    if not ((active_lava and neighbor_water) or (neighbor_lava and active_water)):
        return None
    if active_lava:
        lava_block, lava_pos, lava_type = active_block, active_pos, active_type
    else:
        lava_block, lava_pos, lava_type = neighbor_block, neighbor_pos, neighbor_type
    if is_fluid_source(lava_block):
        result = LAVA_OBSIDIAN.get(lava_type)
    else:
        result = "cobble"
    if not result:
        return None
    return lava_pos, result


# Color, then how soon the view fades, then where it is solid.
# Lava is a short, thick fog. Water and milk let you see a little farther.
_SUBMERGED_FOG = {
    "water": ((0.05, 0.22, 0.45), 0.4, 12.0),
    "salt_water": ((0.04, 0.24, 0.38), 0.4, 11.0),
    "brackish_water": ((0.14, 0.28, 0.22), 0.4, 9.0),
    "milk": ((0.94, 0.93, 0.88), 0.3, 5.5),
    "lava": ((0.90, 0.32, 0.02), 0.15, 3.0),
    "blue_lava": ((0.05, 0.28, 0.85), 0.15, 3.4),
    "black_lava": ((0.08, 0.02, 0.03), 0.1, 2.0),
}


def submerged_fog(block_id):
    """Fog for a camera sitting inside a fluid, or None in open air."""
    kind = get_fluid_type(block_id)
    if not kind:
        return None
    return _SUBMERGED_FOG.get(kind, ((0.05, 0.20, 0.40), 0.4, 10.0))


def is_fluid_source(block_id):
    if not block_id:
        return False
    if block_id in FLUID_SOURCES:
        return True
    b_obj = BLOCKS.get(block_id)
    if b_obj is not None:
        props = getattr(b_obj, "properties", None) or {}
        if props.get("fluid") and not props.get("waterlogged") and not props.get("falling", False):
            if int(props.get("level", 8)) == 8:
                return True
    from server.blocks import get_slab_info, get_vertical_slab_info

    s_info = get_slab_info(block_id)
    if s_info is not None and s_info["waterlogged"]:
        return s_info.get("level", 8) == 8
    vs_info = get_vertical_slab_info(block_id)
    if vs_info is not None and vs_info["waterlogged"]:
        return vs_info.get("level", 8) == 8
    return False


def is_water_source(block_id):
    return is_fluid_source(block_id)


def is_falling_fluid(block_id):
    if not block_id:
        return False
    if block_id.endswith("_falling"):
        return True
    b_obj = BLOCKS.get(block_id)
    if b_obj is not None:
        return bool((getattr(b_obj, "properties", None) or {}).get("falling", False))
    return False


def get_fluid_level(block_id):
    if not block_id:
        return 0
    if block_id in FLUID_LEVELS:
        return FLUID_LEVELS[block_id]
    b_obj = BLOCKS.get(block_id)
    if b_obj is not None:
        props = getattr(b_obj, "properties", None) or {}
        if props.get("fluid") and not props.get("waterlogged"):
            return int(props.get("level", 8))
    from server.blocks import get_slab_info, get_vertical_slab_info

    s_info = get_slab_info(block_id)
    if s_info is not None and s_info["waterlogged"]:
        return s_info.get("level", 8)
    vs_info = get_vertical_slab_info(block_id)
    if vs_info is not None and vs_info["waterlogged"]:
        return vs_info.get("level", 8)
    return 0


def _fluid_falling_block(fluid_type):
    if fluid_type in FLUID_FALLING_BLOCKS:
        return FLUID_FALLING_BLOCKS[fluid_type]
    cand = f"{fluid_type}_falling"
    return cand if cand in BLOCKS else WATER_FALLING


def fluid_block_at_level(fluid_type, level):
    """The source or flowing block a logged slab leaves behind at this level."""
    fluid_type = fluid_type or "water"
    if int(level) >= 8:
        return fluid_type if fluid_type in BLOCKS else "water"
    return _fluid_level_block(fluid_type, int(level))


def _fluid_level_block(fluid_type, level):
    l_map = FLUID_LEVEL_BLOCKS.get(fluid_type)
    if l_map and level in l_map:
        return l_map[level]
    cand = f"{fluid_type}_{level}"
    if cand in BLOCKS:
        return cand
    return WATER_LEVEL_BLOCKS.get(level, f"water_{level}")


def _step_down_level(nbr_block, nbr_level, fluid_def):
    """Calculate the level a neighbor provides when spreading horizontally by 1 block."""
    max_flow = fluid_def.flow_distance
    if max_flow <= 0:
        return 0
    if is_fluid_source(nbr_block) or is_falling_fluid(nbr_block) or nbr_level >= 8:
        return min(7, max_flow)
    return min(nbr_level - 1, max_flow)


def can_flow_into(world, x, y, z, from_level=None, from_y=None, fluid_type=None, flow_dx=None, flow_dz=None, from_x=None, from_z=None):
    """Check if fluid can flow into (x, y, z).
    Must be in world vertical bounds and in a currently loaded chunk.
    Non-solid blocks (air, non-source fluid of the same type, or fluid_breakable) can be flowed into.
    Dry bottom slabs can be flowed into if from above or from level > 4 (over half height).
    Dry top slabs can be flowed into underneath.
    Vertical slabs can be flowed into from open front, sides, or above, but not through their solid back.
    """
    if y < 0 or y >= WORLD_HEIGHT:
        return False
    if hasattr(world, "chunk_key") and hasattr(world, "chunks"):
        try:
            ck = world.chunk_key(x, y, z)
            if isinstance(ck, (tuple, list)) and len(ck) == 3:
                if ck not in world.chunks:
                    return False
        except Exception:
            pass
    block = world.get_block(x, y, z)
    if block == AIR:
        return True
    b_obj = BLOCKS.get(block)
    if b_obj is not None and getattr(b_obj, "fluid_breakable", False):
        return True

    from server.blocks import (
        get_slab_info,
        get_vertical_slab_info,
        get_double_vertical_slab_info,
    )

    if get_double_vertical_slab_info(block) is not None:
        return False

    if from_x is not None:
        flow_dx = x - from_x
    if from_z is not None:
        flow_dz = z - from_z

    vs_info = get_vertical_slab_info(block)
    if vs_info is not None:
        if is_fluid_source(block):
            return False
        if from_y is not None and from_y == y + 1:
            return True
        if flow_dx is not None and flow_dz is not None and (flow_dx != 0 or flow_dz != 0):
            if (-flow_dx, -flow_dz) == CARDINAL_FOR_FACING.get(vs_info["facing"]):
                return False
            return True
        return True

    s_info = get_slab_info(block)
    if s_info is not None:
        if s_info["double"] or is_fluid_source(block):
            return False
        if s_info["half"] == "bottom":
            if from_y is not None and from_y == y + 1:
                return True
            if from_level is not None:
                return from_level > 4
            above = world.get_block(x, y + 1, z) if (y + 1 < WORLD_HEIGHT) else AIR
            if is_fluid(above):
                return True
            for dx, dz in CARDINALS:
                nbr = world.get_block(x + dx, y, z + dz)
                if is_fluid(nbr) and get_fluid_level(nbr) > 4:
                    return True
            return False
        elif s_info["half"] == "top":
            if from_y is not None and from_y == y + 1:
                return False
            return True

    if is_fluid(block) and not is_fluid_source(block):
        if fluid_type is not None:
            cur_type = get_fluid_type(block)
            if cur_type and cur_type != fluid_type:
                return False
        return True

    return False


def is_blocking(world, x, y, z, from_level=None, from_y=None, flow_dx=None, flow_dz=None, from_x=None, from_z=None):
    """Check if (x, y, z) blocks fluid flow (solid or unloaded)."""
    if y < 0 or y >= WORLD_HEIGHT:
        return True
    cx, cy, cz = world.chunk_key(x, y, z)
    if (cx, cy, cz) not in world.chunks:
        return True
    block = world.get_block(x, y, z)
    if block == AIR:
        return False
    b_obj = BLOCKS.get(block)
    if b_obj is not None and getattr(b_obj, "fluid_breakable", False):
        return False

    from server.blocks import (
        get_slab_info,
        get_vertical_slab_info,
        get_double_vertical_slab_info,
    )

    if get_double_vertical_slab_info(block) is not None:
        return True

    if from_x is not None:
        flow_dx = x - from_x
    if from_z is not None:
        flow_dz = z - from_z

    vs_info = get_vertical_slab_info(block)
    if vs_info is not None:
        if flow_dx is not None and flow_dz is not None and (flow_dx != 0 or flow_dz != 0):
            if (-flow_dx, -flow_dz) == CARDINAL_FOR_FACING.get(vs_info["facing"]):
                return True
            return False
        return False

    s_info = get_slab_info(block)
    if s_info is not None:
        if s_info["double"]:
            return True
        if s_info["half"] == "bottom":
            if from_level is not None:
                return from_level <= 4
            if from_y is not None and from_y == y + 1:
                return False
            return True
        elif s_info["half"] == "top":
            if from_y is not None and from_y == y + 1:
                return True
            return False

    if is_fluid(block):
        return False

    dx = flow_dx or 0
    dz = flow_dz or 0
    if (dx or dz) and lets_fluid_through(world, x, y, z, dx, 0, dz):
        return False

    return world.is_solid(x, y, z)


def _step_down_times(block, level, fluid_def, steps):
    """Drop `level` once for each block of travel, including the destination."""
    pot = int(level)
    source = block
    for i in range(max(0, int(steps))):
        pot = _step_down_level(source if i == 0 else "", pot, fluid_def)
        if pot <= 0:
            return 0
    return pot


def _flow_axis(dx, dy, dz):
    if dx:
        return 0
    if dy:
        return 1
    return 2


def _box_seals_axis(box, axis, x, y, z):
    """True when `box` covers the whole cell on the plane perpendicular to `axis`."""
    x0, y0, z0, x1, y1, z1 = box
    eps = 1e-3
    if axis != 0 and not (x0 <= x + eps and x1 >= x + 1.0 - eps):
        return False
    if axis != 1 and not (y0 <= y + eps and y1 >= y + 1.0 - eps):
        return False
    if axis != 2 and not (z0 <= z + eps and z1 >= z + 1.0 - eps):
        return False
    return True


def is_flow_porous(block_id):
    """Fences, gates, doors, and trapdoors leave an opening fluid can use."""
    if not block_id or block_id == AIR or is_fluid(block_id):
        return False
    from server.blocks import is_door, is_fence, is_fence_gate, is_trapdoor

    return bool(is_fence(block_id) or is_fence_gate(block_id) or is_door(block_id) or is_trapdoor(block_id))


def lets_fluid_through(world, x, y, z, dx, dy, dz):
    """True when fluid moving by (dx, dy, dz) can pass this block instead of stopping.

    A closed door or a trapdoor panel blocks only the direction its panel covers.
    Fence posts and gate bars leave gaps, so fluid runs through them open or closed.
    """
    if not dx and not dy and not dz:
        return False
    block_id = world.get_block(x, y, z)
    if not is_flow_porous(block_id):
        return False
    from server.blocks import door_bounds, get_door_info, get_trapdoor_info, is_fence, is_fence_gate, trapdoor_bounds

    if is_fence(block_id) or is_fence_gate(block_id):
        return True
    info = get_door_info(block_id)
    if info is not None:
        box = door_bounds(x, y, z, info["facing"], info["open"], info.get("hinge", "left"))
        return not _box_seals_axis(box, _flow_axis(dx, dy, dz), x, y, z)
    info = get_trapdoor_info(block_id)
    if info is not None:
        box = trapdoor_bounds(x, y, z, info["half"], info["facing"], info["open"])
        return not _box_seals_axis(box, _flow_axis(dx, dy, dz), x, y, z)
    return False


def _cell_beyond_porous(world, x, y, z, dx, dy, dz, limit):
    """First cell along this step that fluid cannot pass through.

    Returns (nx, ny, nz, steps), where steps is the distance from (x, y, z).
    """
    nx = x + dx
    ny = y + dy
    nz = z + dz
    steps = 1
    limit = max(1, int(limit))
    while steps <= limit:
        if ny < 0 or ny >= WORLD_HEIGHT:
            return None
        if lets_fluid_through(world, nx, ny, nz, dx, dy, dz):
            nx += dx
            ny += dy
            nz += dz
            steps += 1
            continue
        return nx, ny, nz, steps
    return None


def _fluid_upstream(world, x, y, z, dx, dz, limit=8):
    """Fluid that can reach (x, y, z) through porous blocks, and how far away it is."""
    found = _cell_beyond_porous(world, x, y, z, dx, 0, dz, limit)
    if found is None:
        return None
    nx, ny, nz, steps = found
    block = world.get_block(nx, ny, nz)
    if is_fluid(block):
        return block, steps
    return None


def _fluid_above(world, x, y, z, limit=4):
    """Fluid that can fall onto (x, y, z), looking up through porous blocks."""
    ny = y + 1
    seen = 0
    while ny < WORLD_HEIGHT and seen < limit:
        block = world.get_block(x, ny, z)
        if is_fluid(block):
            return block
        if lets_fluid_through(world, x, ny, z, 0, -1, 0):
            ny += 1
            seen += 1
            continue
        return None
    return None


def _fall_target(world, x, y, z, fluid_type=None):
    """Where fluid at (x, y, z) would land, skipping blocks that do not seal the column."""
    if y <= 0:
        return None
    found = _cell_beyond_porous(world, x, y, z, 0, -1, 0, 4)
    if found is None:
        return None
    nx, ny, nz, steps = found
    if can_flow_into(world, nx, ny, nz, fluid_type=fluid_type, from_y=ny + 1):
        return nx, ny, nz, steps
    return None


def get_fluid_flow(world, x, y, z):
    """Calculate the 3D flow vector (fx, fy, fz) of fluid at integer block (x, y, z).
    Returns (0.0, 0.0, 0.0) if no fluid at (x, y, z).
    Horizontal components point in direction of downhill / spread gradient.
    Vertical component is negative if falling fluid or open space directly below.
    """
    block = world.get_block(x, y, z)
    if not is_fluid(block):
        return (0.0, 0.0, 0.0)

    from server.blocks import get_vertical_slab_info

    cur_level = get_fluid_level(block)
    is_falling = is_falling_fluid(block)
    cur_vs = get_vertical_slab_info(block)

    fy = 0.0
    if is_falling or (y + 1 < WORLD_HEIGHT and is_falling_fluid(world.get_block(x, y + 1, z))):
        fy = -1.0
    elif y > 0 and _fall_target(world, x, y, z) is not None:
        fy = -0.5

    vx = 0.0
    vz = 0.0

    for dx, dz in CARDINALS:
        if cur_vs is not None and (dx, dz) == CARDINAL_FOR_FACING.get(cur_vs["facing"]):
            continue
        nx, nz = x + dx, z + dz
        nbr = world.get_block(nx, y, nz)
        nbr_vs = get_vertical_slab_info(nbr)
        if nbr_vs is not None and (-dx, -dz) == CARDINAL_FOR_FACING.get(nbr_vs["facing"]):
            continue

        if is_fluid(nbr):
            nbr_level = get_fluid_level(nbr)
            if is_falling_fluid(nbr):
                nbr_level = 0
            elif y > 0 and (can_flow_into(world, nx, y - 1, nz, from_y=y) or is_falling_fluid(world.get_block(nx, y - 1, nz))):
                nbr_level = 0
            diff = cur_level - nbr_level
            vx += dx * diff
            vz += dz * diff
        elif can_flow_into(world, nx, y, nz, flow_dx=dx, flow_dz=dz, from_y=y) or lets_fluid_through(
            world, nx, y, nz, dx, 0, dz
        ):
            if y > 0 and (can_flow_into(world, nx, y - 1, nz, from_y=y) or is_fluid(world.get_block(nx, y - 1, nz))):
                diff = cur_level + 1
            else:
                diff = cur_level
            vx += dx * diff
            vz += dz * diff

    h_len = math.hypot(vx, vz)
    if h_len > 1e-4:
        fx = vx / h_len
        fz = vz / h_len
    else:
        fx = 0.0
        fz = 0.0

    return (fx, fy, fz)


def get_entity_fluid_flow(world, min_x, min_y, min_z, max_x, max_y, max_z):
    """Compute the averaged fluid flow vector across an entity bounding box."""
    if world is None:
        return (0.0, 0.0, 0.0)

    total_fx = 0.0
    total_fy = 0.0
    total_fz = 0.0
    count = 0

    for y in range(min_y, max_y + 1):
        for z in range(min_z, max_z + 1):
            for x in range(min_x, max_x + 1):
                block = world.get_block(x, y, z)
                if is_fluid(block):
                    fx, fy, fz = get_fluid_flow(world, x, y, z)
                    total_fx += fx
                    total_fy += fy
                    total_fz += fz
                    count += 1

    if count == 0:
        return (0.0, 0.0, 0.0)

    h_len = math.hypot(total_fx, total_fz)
    if h_len > 1e-4:
        out_fx = total_fx / h_len
        out_fz = total_fz / h_len
    else:
        out_fx = 0.0
        out_fz = 0.0

    out_fy = max(-1.0, min(1.0, total_fy / count))
    return (out_fx, out_fy, out_fz)


def _is_dropoff_cell(world, x, y, z, fluid_type=None):
    """Return True if fluid at (x, y, z) can drop down into (x, y - 1, z)."""
    if y <= 0:
        return False
    # A fence or an open hatch is not a cell fluid can sit in, so it is not the hole.
    if is_flow_porous(world.get_block(x, y, z)):
        return False
    below = world.get_block(x, y - 1, z)
    if can_flow_into(world, x, y - 1, z, fluid_type=fluid_type, from_y=y) or _fall_target(world, x, y, z, fluid_type) is not None:
        return True
    # Non-source fluid below acts as a sink, whereas a full fluid source surface does not.
    return is_fluid(below) and not is_fluid_source(below)


def _blocks_horizontal_spread(world, x, y, z, block, fluid_type=None):
    """Return True if fluid at (x, y, z) cannot spread sideways due to falling/ocean rules."""
    if y <= 0:
        return False
    below = world.get_block(x, y - 1, z)
    if can_flow_into(world, x, y - 1, z, fluid_type=fluid_type, from_y=y) or _fall_target(world, x, y, z, fluid_type) is not None:
        return True
    if is_fluid(below):
        # A full fluid source resting on another source (e.g., deep ocean) spreads sideways;
        # a non-source stream hitting a pool/ocean does not fan out across the water surface.
        return not (is_fluid_source(block) and is_fluid_source(below))
    return False


def find_dropoff_directions(world, x, y, z, max_dist=None):
    """Minecraft slope / dropoff pathfinding within dropoff_distance (default 4) blocks.
    Finds which cardinal directions lead to a dropoff (a place where fluid can
    fall down) in the fewest number of steps. If no dropoff exists within max_dist,
    returns all valid passable horizontal directions.
    """
    from server.blocks import get_vertical_slab_info

    src_block = world.get_block(x, y, z)
    src_vs = get_vertical_slab_info(src_block)
    fluid_type = get_fluid_type(src_block)
    if max_dist is None:
        fluid_def = get_fluid_def(fluid_type) if fluid_type else None
        max_dist = fluid_def.dropoff_distance if fluid_def else DROPOFF_MAX_DIST

    valid_dirs = []
    for dx, dz in CARDINALS:
        if src_vs is not None and (dx, dz) == CARDINAL_FOR_FACING.get(src_vs["facing"]):
            continue
        nx = x + dx
        nz = z + dz
        nbr = world.get_block(nx, y, nz)
        nbr_vs = get_vertical_slab_info(nbr)
        if nbr_vs is not None and (-dx, -dz) == CARDINAL_FOR_FACING.get(nbr_vs["facing"]):
            continue
        beyond = _cell_beyond_porous(world, x, y, z, dx, 0, dz, max_dist)
        if beyond is None:
            continue
        tx, ty, tz, _steps = beyond
        if can_flow_into(world, tx, ty, tz, fluid_type=fluid_type, flow_dx=dx, flow_dz=dz, from_y=y):
            valid_dirs.append((dx, dz))

    if not valid_dirs:
        return ()

    best_dist = max_dist + 1
    dir_distances = {}

    for start_dx, start_dz in valid_dirs:
        sx = x + start_dx
        sz = z + start_dz

        # If immediate dropoff directly under start block
        if _is_dropoff_cell(world, sx, y, sz, fluid_type=fluid_type):
            dir_distances[(start_dx, start_dz)] = 1
            if 1 < best_dist:
                best_dist = 1
            continue

        queue = collections.deque([(sx, sz, 1)])
        visited = {(x, z), (sx, sz)}
        found_dist = max_dist + 1

        while queue:
            cx, cz, dist = queue.popleft()
            if dist >= max_dist or dist >= best_dist:
                continue
            cur_blk = world.get_block(cx, y, cz)
            cur_vs = get_vertical_slab_info(cur_blk)
            for ddx, ddz in CARDINALS:
                if cur_vs is not None and (ddx, ddz) == CARDINAL_FOR_FACING.get(cur_vs["facing"]):
                    continue
                nnx = cx + ddx
                nnz = cz + ddz
                if (nnx, nnz) in visited or is_blocking(world, nnx, y, nnz, flow_dx=ddx, flow_dz=ddz, from_y=y):
                    continue
                nbr_blk = world.get_block(nnx, y, nnz)
                nbr_vs = get_vertical_slab_info(nbr_blk)
                if nbr_vs is not None and (-ddx, -ddz) == CARDINAL_FOR_FACING.get(nbr_vs["facing"]):
                    continue
                visited.add((nnx, nnz))
                if _is_dropoff_cell(world, nnx, y, nnz, fluid_type=fluid_type):
                    found_dist = dist + 1
                    queue.clear()
                    break
                queue.append((nnx, nnz, dist + 1))

        dir_distances[(start_dx, start_dz)] = found_dist
        if found_dist < best_dist:
            best_dist = found_dist

    if best_dist <= max_dist:
        return tuple(d for d, dist in dir_distances.items() if dist == best_dist)
    return tuple(valid_dirs)


def compute_new_fluid_state(world, x, y, z):
    """Compute the new fluid block at (x, y, z) based on neighbors."""
    cx, cy, cz = world.chunk_key(x, y, z)
    if (cx, cy, cz) not in world.chunks:
        return world.get_block(x, y, z)

    cur = world.get_block(x, y, z)
    from server.blocks import (
        get_double_vertical_slab_info,
        get_slab_info,
        get_fluidlogged_slab,
        get_fluidlogged_vertical_slab,
        get_unwaterlogged_vertical_slab,
        get_vertical_slab_info,
    )

    if get_double_vertical_slab_info(cur) is not None:
        return cur

    vs_info = get_vertical_slab_info(cur)
    if vs_info is not None:
        if is_fluid_source(cur):
            return cur
        max_level = 0
        chosen = None
        held = get_fluid_type(cur) if vs_info["waterlogged"] else None
        above = world.get_block(x, y + 1, z) if (y + 1 < WORLD_HEIGHT) else AIR
        above_type = get_fluid_type(above)
        if above_type:
            max_level = 7
            chosen = above_type
        for dx, dz in CARDINALS:
            if (dx, dz) == CARDINAL_FOR_FACING.get(vs_info["facing"]):
                continue
            nx = x + dx
            nz = z + dz
            nbr = world.get_block(nx, y, nz)
            nbr_type = get_fluid_type(nbr)
            if not nbr_type:
                continue
            nbr_vs = get_vertical_slab_info(nbr)
            if nbr_vs is not None and (-dx, -dz) == CARDINAL_FOR_FACING.get(nbr_vs["facing"]):
                continue
            nbr_def = get_fluid_def(nbr_type)
            nbr_level = get_fluid_level(nbr)
            pot = _step_down_level(nbr, nbr_level, nbr_def)
            if pot <= 0:
                continue
            if _blocks_horizontal_spread(world, nx, y, nz, nbr, fluid_type=nbr_type):
                continue
            dirs = find_dropoff_directions(world, nx, y, nz, max_dist=nbr_def.dropoff_distance)
            if (-dx, -dz) in dirs and (pot > max_level or (pot == max_level and nbr_type == held)):
                max_level = pot
                chosen = nbr_type
        if max_level <= 0 or not chosen:
            if vs_info["waterlogged"]:
                return get_unwaterlogged_vertical_slab(cur)
            return cur
        return get_fluidlogged_vertical_slab(cur, level=max_level, fluid=chosen)

    s_info = get_slab_info(cur)
    if s_info is not None:
        if s_info["double"] or is_fluid_source(cur):
            return cur

        max_level = 0
        chosen = None
        held = get_fluid_type(cur) if s_info["waterlogged"] else None
        if s_info["half"] == "bottom":
            above = world.get_block(x, y + 1, z) if (y + 1 < WORLD_HEIGHT) else AIR
            above_type = get_fluid_type(above)
            if above_type:
                max_level = 7
                chosen = above_type
            for dx, dz in CARDINALS:
                nx = x + dx
                nz = z + dz
                nbr = world.get_block(nx, y, nz)
                nbr_type = get_fluid_type(nbr)
                if not nbr_type:
                    continue
                nbr_vs = get_vertical_slab_info(nbr)
                if nbr_vs is not None and (-dx, -dz) == CARDINAL_FOR_FACING.get(nbr_vs["facing"]):
                    continue
                nbr_def = get_fluid_def(nbr_type)
                nbr_level = get_fluid_level(nbr)
                pot = _step_down_level(nbr, nbr_level, nbr_def)
                if pot <= 3:
                    continue
                if _blocks_horizontal_spread(world, nx, y, nz, nbr, fluid_type=nbr_type):
                    continue
                dirs = find_dropoff_directions(world, nx, y, nz, max_dist=nbr_def.dropoff_distance)
                if (-dx, -dz) in dirs and (pot > max_level or (pot == max_level and nbr_type == held)):
                    max_level = pot
                    chosen = nbr_type
        elif s_info["half"] == "top":
            for dx, dz in CARDINALS:
                nx = x + dx
                nz = z + dz
                nbr = world.get_block(nx, y, nz)
                nbr_type = get_fluid_type(nbr)
                if not nbr_type:
                    continue
                nbr_vs = get_vertical_slab_info(nbr)
                if nbr_vs is not None and (-dx, -dz) == CARDINAL_FOR_FACING.get(nbr_vs["facing"]):
                    continue
                nbr_def = get_fluid_def(nbr_type)
                nbr_level = get_fluid_level(nbr)
                pot = _step_down_level(nbr, nbr_level, nbr_def)
                if pot <= 0:
                    continue
                if _blocks_horizontal_spread(world, nx, y, nz, nbr, fluid_type=nbr_type):
                    continue
                dirs = find_dropoff_directions(world, nx, y, nz, max_dist=nbr_def.dropoff_distance)
                if (-dx, -dz) in dirs and (pot > max_level or (pot == max_level and nbr_type == held)):
                    max_level = pot
                    chosen = nbr_type

        if max_level <= 0 or not chosen:
            if s_info["waterlogged"]:
                return f"{s_info['base_id']}_top" if s_info["half"] == "top" else s_info["base_id"]
            return cur
        return get_fluidlogged_slab(s_info["base_id"], half=s_info["half"], level=max_level, fluid=chosen)

    if is_fluid_source(cur):
        return cur
    if not can_flow_into(world, x, y, z):
        return cur

    below = world.get_block(x, y - 1, z)
    porous_floor = y > 0 and lets_fluid_through(world, x, y - 1, z, 0, -1, 0)
    below_solid_or_source = (y > 0) and not porous_floor and (world.is_solid(x, y - 1, z) or is_fluid_source(below))

    # Infinite fluid source: 2 or more adjacent sources of the same fluid with infinite_source=True
    if below_solid_or_source:
        source_counts = {}
        for dx, dz in CARDINALS:
            nbr_blk = world.get_block(x + dx, y, z + dz)
            if is_fluid_source(nbr_blk):
                f_type = get_fluid_type(nbr_blk) or "water"
                f_def = get_fluid_def(f_type)
                if f_def.infinite_source:
                    source_counts[f_type] = source_counts.get(f_type, 0) + 1
                    if source_counts[f_type] >= 2:
                        return f_def.block

    # Falling fluid from above, including fluid sitting over a fence or an open hatch.
    above = _fluid_above(world, x, y, z)
    if above is not None:
        above_type = get_fluid_type(above) or "water"
        if can_flow_into(world, x, y, z, from_y=y + 1, fluid_type=above_type):
            return _fluid_falling_block(above_type)

    # Horizontal spread. Porous blocks are skipped, so the source may be more than one cell away.
    max_level = 0
    chosen_fluid = None
    cur_type = get_fluid_type(cur) if is_fluid(cur) else None

    for dx, dz in CARDINALS:
        found = _fluid_upstream(world, x, y, z, dx, dz, 8)
        if found is None:
            continue
        nbr, steps = found
        nbr_vs = get_vertical_slab_info(nbr)
        if nbr_vs is not None and (-dx, -dz) == CARDINAL_FOR_FACING.get(nbr_vs["facing"]):
            continue
        nbr_type = get_fluid_type(nbr) or "water"
        nbr_def = get_fluid_def(nbr_type)
        nbr_level = get_fluid_level(nbr)
        pot = _step_down_times(nbr, nbr_level, nbr_def, steps)
        if pot <= 0:
            continue
        arrive = nbr_level if steps == 1 else _step_down_times(nbr, nbr_level, nbr_def, steps - 1)
        if not can_flow_into(world, x, y, z, from_level=arrive, from_y=y, fluid_type=nbr_type, flow_dx=-dx, flow_dz=-dz):
            continue
        src_x = x + dx * steps
        src_z = z + dz * steps
        if _blocks_horizontal_spread(world, src_x, y, src_z, nbr, fluid_type=nbr_type):
            continue
        dirs = find_dropoff_directions(world, src_x, y, src_z, max_dist=nbr_def.dropoff_distance)
        if (-dx, -dz) in dirs:
            if pot > max_level or (pot == max_level and nbr_type == cur_type):
                max_level = pot
                chosen_fluid = nbr_type

    if max_level <= 0 or not chosen_fluid:
        return AIR if is_fluid(cur) else cur
    return _fluid_level_block(chosen_fluid, max_level)


class FluidSystem:
    def __init__(self, world):
        self.world = world
        self.queue = set()
        self._order = collections.deque()
        self.tick_timer = 0.0
        self.tick_interval = 0.15
        self.fluid_timers = {}

    def _enqueue(self, pos):
        if pos not in self.queue:
            self.queue.add(pos)
            self._order.append(pos)

    def schedule(self, x, y, z):
        """Schedule a block and its 6 neighbors for fluid simulation if chunk is loaded."""
        if y < 0 or y >= WORLD_HEIGHT:
            return
        cx, cy, cz = self.world.chunk_key(x, y, z)
        if (cx, cy, cz) not in self.world.chunks:
            return
        self._enqueue((x, y, z))
        for dx, dz in CARDINALS:
            self._enqueue((x + dx, y, z + dz))
            # The cell past a fence, gate, or open hatch has to hear that this fluid changed,
            # or it keeps the level it had when the source was still there.
            beyond = _cell_beyond_porous(self.world, x, y, z, dx, 0, dz, 8)
            if beyond is not None and beyond[3] > 1:
                self._enqueue((beyond[0], beyond[1], beyond[2]))
        if y > 0:
            self._enqueue((x, y - 1, z))
            beyond = _cell_beyond_porous(self.world, x, y, z, 0, -1, 0, 4)
            if beyond is not None and beyond[3] > 1:
                self._enqueue((beyond[0], beyond[1], beyond[2]))
        if y + 1 < WORLD_HEIGHT:
            self._enqueue((x, y + 1, z))
            beyond = _cell_beyond_porous(self.world, x, y, z, 0, 1, 0, 4)
            if beyond is not None and beyond[3] > 1:
                self._enqueue((beyond[0], beyond[1], beyond[2]))

    def _dominant_fluid_for_cell(self, x, y, z):
        blk = self.world.get_block(x, y, z)
        f_type = get_fluid_type(blk)
        if f_type:
            return f_type
        above = _fluid_above(self.world, x, y, z)
        if above is not None:
            above_type = get_fluid_type(above)
            if above_type:
                return above_type
        for dx, dz in CARDINALS:
            found = _fluid_upstream(self.world, x, y, z, dx, dz, 8)
            if found is None:
                continue
            nbr_type = get_fluid_type(found[0])
            if nbr_type:
                return nbr_type
        return "water"

    def update(self, dt):
        """Tick fluid simulation in player loaded chunks, respecting each fluid's speed."""
        if not self.queue:
            self._order.clear()
            self.tick_timer = 0.0
            self.fluid_timers.clear()
            return []

        self.tick_timer += dt
        ready_fluids = set()
        for f_id, f_def in FLUIDS.items():
            t = self.fluid_timers.get(f_id, 0.0) + dt
            interval = f_def.tick_interval if self.tick_interval == 0.15 else (self.tick_interval / f_def.speed)
            if t >= interval:
                ready_fluids.add(f_id)
                self.fluid_timers[f_id] = 0.0
            else:
                self.fluid_timers[f_id] = t

        if self.tick_timer >= self.tick_interval:
            self.tick_timer = 0.0
            for f_id, f_def in FLUIDS.items():
                if f_def.speed >= 1.0:
                    ready_fluids.add(f_id)
                    self.fluid_timers[f_id] = 0.0

        if not ready_fluids:
            return []

        pending = []
        seen_pending = set()
        while self._order:
            pos = self._order.popleft()
            if pos in self.queue and pos not in seen_pending:
                pending.append(pos)
                seen_pending.add(pos)
        for pos in self.queue:
            if pos not in seen_pending:
                pending.append(pos)
                seen_pending.add(pos)
        self.queue.clear()

        changed_blocks = []
        limit = 128
        count = 0

        for x, y, z in pending:
            if count >= limit:
                self._enqueue((x, y, z))
                continue
            cx, cy, cz = self.world.chunk_key(x, y, z)
            if (cx, cy, cz) not in self.world.chunks:
                continue

            dom_fluid = self._dominant_fluid_for_cell(x, y, z)
            if dom_fluid not in ready_fluids:
                self._enqueue((x, y, z))
                continue

            count += 1
            cur = self.world.get_block(x, y, z)
            new_block = compute_new_fluid_state(self.world, x, y, z)
            if new_block != cur:
                if self.world.set_block(x, y, z, new_block):
                    changed_blocks.append((x, y, z, new_block))
                    self.schedule(x, y, z)
            elif is_fluid(cur):
                from server.blocks import get_slab_info

                cur_type = get_fluid_type(cur) or "water"
                cur_def = get_fluid_def(cur_type)
                s_info = get_slab_info(cur)
                can_fall_below = True
                if s_info is not None and s_info["half"] == "bottom":
                    can_fall_below = False

                # If fluid can fall down, schedule the landing cell, skipping fences and open hatches.
                cur_below = self.world.get_block(x, y - 1, z) if y > 0 else AIR
                fall = _fall_target(self.world, x, y, z, cur_type) if can_fall_below and y > 0 else None
                if fall is not None:
                    fx, fy, fz, _steps = fall
                    fall_blk = _fluid_falling_block(cur_type)
                    if self.world.get_block(fx, fy, fz) != fall_blk:
                        self._enqueue((fx, fy, fz))
                elif can_fall_below and y > 0 and is_fluid(cur_below) and not (is_fluid_source(cur) and is_fluid_source(cur_below)):
                    # Non-source fluid resting on fluid cannot spread horizontally
                    pass
                else:
                    cur_level = get_fluid_level(cur)
                    if _step_down_level(cur, cur_level, cur_def) > 0:
                        from server.blocks import (
                            get_fluidlogged_slab,
                            get_fluidlogged_vertical_slab,
                            get_slab_info,
                            get_vertical_slab_info,
                        )

                        cur_vs = get_vertical_slab_info(cur)
                        flow_dirs = find_dropoff_directions(self.world, x, y, z, max_dist=cur_def.dropoff_distance)
                        for dx, dz in flow_dirs:
                            if cur_vs is not None and (dx, dz) == CARDINAL_FOR_FACING.get(cur_vs["facing"]):
                                continue
                            nx = x + dx
                            nz = z + dz
                            nbr = self.world.get_block(nx, y, nz)
                            nbr_vs = get_vertical_slab_info(nbr)
                            if nbr_vs is not None and (-dx, -dz) == CARDINAL_FOR_FACING.get(nbr_vs["facing"]):
                                continue
                            beyond = _cell_beyond_porous(self.world, x, y, z, dx, 0, dz, cur_def.flow_distance)
                            if beyond is None:
                                continue
                            tx, _ty, tz, steps = beyond
                            target_level = _step_down_times(cur, cur_level, cur_def, steps)
                            if target_level <= 0:
                                continue
                            dest = self.world.get_block(tx, y, tz)
                            dest_vs = get_vertical_slab_info(dest)
                            if dest_vs is not None and (-dx, -dz) == CARDINAL_FOR_FACING.get(dest_vs["facing"]):
                                continue
                            arrive = cur_level if steps == 1 else _step_down_times(cur, cur_level, cur_def, steps - 1)
                            if can_flow_into(
                                self.world,
                                tx,
                                y,
                                tz,
                                from_level=arrive,
                                from_y=y,
                                fluid_type=cur_type,
                                flow_dx=dx,
                                flow_dz=dz,
                            ):
                                if dest_vs is not None:
                                    expected = get_fluidlogged_vertical_slab(dest, level=target_level, fluid=cur_type)
                                else:
                                    dest_slab = get_slab_info(dest)
                                    if dest_slab is not None and not dest_slab["double"]:
                                        expected = get_fluidlogged_slab(
                                            dest_slab["base_id"],
                                            half=dest_slab["half"],
                                            level=target_level,
                                            fluid=cur_type,
                                        )
                                    else:
                                        expected = _fluid_level_block(cur_type, target_level)
                                nbr_level = get_fluid_level(dest) if (is_fluid(dest) and get_fluid_type(dest) == cur_type) else 0
                                if nbr_level < target_level and dest != expected:
                                    self._enqueue((tx, y, tz))

            # Fluid collision transformation and fluid_meet interactions
            current_now = self.world.get_block(x, y, z)
            active_fluid = current_now if is_fluid(current_now) else None
            if active_fluid:
                active_type = get_fluid_type(active_fluid)
                active_is_source = is_fluid_source(active_fluid)
                for n_dx, n_dy, n_dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                    nx, ny, nz = x + n_dx, y + n_dy, z + n_dz
                    if not (0 <= ny < WORLD_HEIGHT):
                        continue
                    nbr = self.world.get_block(nx, ny, nz)
                    if is_fluid(nbr):
                        nbr_type = get_fluid_type(nbr)
                        if nbr_type and active_type and nbr_type != active_type:
                            quenched = lava_water_meet(active_fluid, (x, y, z), nbr, (nx, ny, nz))
                            if quenched is not None:
                                (tx, ty, tz), res_blk = quenched
                                old_blk = self.world.get_block(tx, ty, tz)
                                if res_blk and res_blk != old_blk and self.world.set_block(tx, ty, tz, res_blk):
                                    changed_blocks.append((tx, ty, tz, res_blk))
                                    self.schedule(tx, ty, tz)
                                    if (tx, ty, tz) == (x, y, z):
                                        active_fluid = res_blk
                                        active_type = get_fluid_type(active_fluid)
                                        active_is_source = False
                                continue
                            meet_recipe = find_fluid_meet_recipe(active_type, nbr_type)
                            if meet_recipe is not None:
                                nbr_is_source = is_fluid_source(nbr)
                                # If a fluid (flowing or source) hits a source block of the other fluid,
                                # convert the source block into source_result.
                                # If both are flowing, only place meet_recipe.result if explicitly defined.
                                target_pos = None
                                old_blk = None
                                res_blk = None
                                if not active_is_source and nbr_is_source:
                                    target_pos = (nx, ny, nz)
                                    old_blk = nbr
                                    res_blk = meet_recipe.source_result
                                elif active_is_source and not nbr_is_source:
                                    target_pos = (x, y, z)
                                    old_blk = active_fluid
                                    res_blk = meet_recipe.source_result
                                elif active_is_source and nbr_is_source:
                                    target_pos = (x, y, z)
                                    old_blk = active_fluid
                                    res_blk = meet_recipe.source_result or meet_recipe.result
                                elif meet_recipe.result:
                                    # Two flowing fluids meet: only place result if recipe defines a flow result
                                    target_pos = (x, y, z)
                                    old_blk = active_fluid
                                    res_blk = meet_recipe.result
                                if target_pos is not None and res_blk and res_blk != old_blk:
                                    tx, ty, tz = target_pos
                                    if self.world.set_block(tx, ty, tz, res_blk):
                                        changed_blocks.append((tx, ty, tz, res_blk))
                                        self.schedule(tx, ty, tz)
                                    if target_pos == (x, y, z):
                                        active_fluid = res_blk
                                        active_type = get_fluid_type(active_fluid)
                                        active_is_source = is_fluid_source(active_fluid)
                        continue

                    transformed = find_fluid_transform(active_fluid, nbr)
                    if transformed and transformed != nbr:
                        if self.world.set_block(nx, ny, nz, transformed):
                            changed_blocks.append((nx, ny, nz, transformed))
                            self.schedule(nx, ny, nz)
            else:
                for n_dx, n_dy, n_dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                    nx, ny, nz = x + n_dx, y + n_dy, z + n_dz
                    if 0 <= ny < WORLD_HEIGHT:
                        adj = self.world.get_block(nx, ny, nz)
                        if is_fluid(adj):
                            transformed = find_fluid_transform(adj, current_now)
                            if transformed and transformed != current_now:
                                if self.world.set_block(x, y, z, transformed):
                                    changed_blocks.append((x, y, z, transformed))
                                    self.schedule(x, y, z)
                                break

        return changed_blocks
