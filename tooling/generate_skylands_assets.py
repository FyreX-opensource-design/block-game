#!/usr/bin/env python3
"""Create skylands blocks, wood sets, ores, metals, and tools from existing art."""

import json
from pathlib import Path

import numpy as np

from server.images import read_png, write_png

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
TEX = ASSETS / "textures"


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load(path):
    return read_png(path)


def save(name, image):
    path = TEX / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, image)


def recolor(image, target, amount=0.72, lift=0.0):
    src = image.astype(np.float32)
    rgb = src[:, :, :3]
    lum = rgb[:, :, 0] * 0.299 + rgb[:, :, 1] * 0.587 + rgb[:, :, 2] * 0.114
    tint = np.array(target, dtype=np.float32)
    tint_lum = float(tint[0] * 0.299 + tint[1] * 0.587 + tint[2] * 0.114) or 1.0
    painted = tint.reshape(1, 1, 3) * (lum[:, :, None] / tint_lum)
    mixed = rgb * (1.0 - amount) + painted * amount
    mixed = np.clip(mixed + lift, 0, 255)
    out = src.copy()
    out[:, :, :3] = mixed
    return out.astype(np.uint8)


def copy_recolor(src_name, dest_name, target, amount=0.72, lift=0.0):
    save(dest_name, recolor(load(TEX / f"{src_name}.png"), target, amount, lift))


WOODS = (
    {
        "id": "skyroot",
        "title": "Skyroot",
        "source": "oak",
        "log": "log",
        "leaves_src": "leaves",
        "sapling_src": "oak_sapling",
        "planks_src": "planks",
        "door_src": "wooden_door",
        "door_bottom_src": "oak_door_bottom",
        "door_top_src": "oak_door_top",
        "doors_side_src": "oak_doors_side",
        "trapdoor_src": "wooden_trapdoor",
        "chest_src": "oak",
        "table_src": "oak",
        "tint": (168, 196, 142),
        "leaf_tint": (120, 196, 168),
        "mining_level": 0,
        "shape": "blob",
        "tree": {
            "trunk_min": 4,
            "trunk_extra": 2,
            "extra_threshold": 0.5,
            "radius": 2,
            "leaf_down": 2,
            "leaf_up": 2,
        },
    },
    {
        "id": "golden_oak",
        "title": "Golden Oak",
        "source": "oak",
        "log": "log",
        "leaves_src": "leaves",
        "sapling_src": "oak_sapling",
        "planks_src": "planks",
        "door_src": "wooden_door",
        "door_bottom_src": "oak_door_bottom",
        "door_top_src": "oak_door_top",
        "doors_side_src": "oak_doors_side",
        "trapdoor_src": "wooden_trapdoor",
        "chest_src": "oak",
        "table_src": "oak",
        "tint": (214, 168, 48),
        "leaf_tint": (232, 196, 64),
        "mining_level": 4,
        "shape": "blob",
        "tree": {
            "trunk_min": 5,
            "trunk_extra": 2,
            "extra_threshold": 0.5,
            "radius": 2,
            "leaf_down": 2,
            "leaf_up": 2,
        },
    },
    {
        "id": "silver_birch",
        "title": "Silver Birch",
        "source": "birch",
        "log": "birch_log",
        "leaves_src": "birch_leaves",
        "sapling_src": "birch_sapling",
        "planks_src": "birch_planks",
        "door_src": "birch_door",
        "door_bottom_src": "birch_door_bottom",
        "door_top_src": "birch_door_top",
        "doors_side_src": "birch_doors_side",
        "trapdoor_src": "birch_trapdoor",
        "chest_src": "birch",
        "table_src": "birch",
        "tint": (196, 206, 214),
        "leaf_tint": (176, 206, 196),
        "mining_level": 5,
        "shape": "birch",
        "tree": {
            "trunk_min": 6,
            "trunk_extra": 2,
            "extra_threshold": 0.5,
            "radius": 2,
            "leaf_down": 2,
            "leaf_up": 1,
        },
    },
    {
        "id": "bronze_pine",
        "title": "Bronze Pine",
        "source": "pine",
        "log": "pine_log",
        "leaves_src": "pine_leaves",
        "sapling_src": "pine_sapling",
        "planks_src": "pine_planks",
        "door_src": "pine_door",
        "door_bottom_src": "pine_door_bottom",
        "door_top_src": "pine_door_top",
        "doors_side_src": "pine_doors_side",
        "trapdoor_src": "pine_trapdoor",
        "chest_src": "pine",
        "table_src": "pine",
        "tint": (176, 112, 56),
        "leaf_tint": (92, 122, 64),
        "mining_level": 3,
        "shape": "conifer",
        "tree": {
            "trunk_min": 7,
            "trunk_extra": 3,
            "extra_threshold": 0.5,
            "radius": 2,
            "leaf_down": 5,
            "leaf_up": 1,
        },
    },
    {
        "id": "platinum_spruce",
        "title": "Platinum Spruce",
        "source": "spruce",
        "log": "spruce_log",
        "leaves_src": "spruce_leaves",
        "sapling_src": "spruce_sapling",
        "planks_src": "spruce_planks",
        "door_src": "spruce_door",
        "door_bottom_src": "spruce_door_bottom",
        "door_top_src": "spruce_door_top",
        "doors_side_src": "spruce_doors_side",
        "trapdoor_src": "spruce_trapdoor",
        "chest_src": "spruce",
        "table_src": "spruce",
        "tint": (214, 220, 228),
        "leaf_tint": (150, 176, 186),
        "mining_level": 6,
        "shape": "spruce",
        "tree": {
            "trunk_min": 7,
            "trunk_extra": 3,
            "extra_threshold": 0.5,
            "radius": 3,
            "leaf_down": 6,
            "leaf_up": 1,
        },
    },
    {
        "id": "palladium_acacia",
        "title": "Palladium Acacia",
        "source": "acacia",
        "log": "acacia_log",
        "leaves_src": "acacia_leaves",
        "sapling_src": "acacia_sapling",
        "planks_src": "acacia_planks",
        "door_src": "acacia_door",
        "door_bottom_src": "acacia_door_bottom",
        "door_top_src": "acacia_door_top",
        "doors_side_src": "acacia_doors_side",
        "trapdoor_src": "acacia_trapdoor",
        "chest_src": "acacia",
        "table_src": "acacia",
        "tint": (206, 214, 222),
        "leaf_tint": (168, 196, 176),
        "mining_level": 8,
        "shape": "acacia",
        "tree": {
            "trunk_min": 5,
            "trunk_extra": 2,
            "extra_threshold": 0.5,
            "radius": 2,
            "leaf_down": 1,
            "leaf_up": 1,
        },
    },
)

METALS = (
    {
        "id": "bronze",
        "title": "Bronze",
        "tint": (176, 112, 56),
        "ore_level": 3,
        "tool_level": 3,
        "speed": 5.5,
        "durability": 220,
        "axe_attack": 6.0,
        "pick_attack": 4.0,
        "min_y": 18,
        "max_y": 80,
        "threshold": 0.68,
        "seed_offset": 411,
        "existing_tools": True,
        "existing_ingot": True,
        "ore": False,
    },
    {
        "id": "gold",
        "title": "Gold",
        "tint": (232, 188, 48),
        "ore_level": 4,
        "tool_level": 4,
        "speed": 8.0,
        "durability": 180,
        "axe_attack": 6.5,
        "pick_attack": 4.5,
        "min_y": 8,
        "max_y": 48,
        "threshold": 0.70,
        "seed_offset": 523,
        "existing_tools": False,
        "existing_ingot": False,
    },
    {
        "id": "silver",
        "title": "Silver",
        "tint": (206, 214, 224),
        "ore_level": 5,
        "tool_level": 5,
        "speed": 9.0,
        "durability": 280,
        "axe_attack": 7.5,
        "pick_attack": 5.5,
        "min_y": 6,
        "max_y": 40,
        "threshold": 0.72,
        "seed_offset": 617,
        "existing_tools": False,
        "existing_ingot": False,
    },
    {
        "id": "platinum",
        "title": "Platinum",
        "tint": (226, 232, 238),
        "ore_level": 6,
        "tool_level": 6,
        "speed": 11.0,
        "durability": 720,
        "axe_attack": 9.0,
        "pick_attack": 6.5,
        "min_y": 4,
        "max_y": 28,
        "threshold": 0.74,
        "seed_offset": 733,
        "existing_tools": False,
        "existing_ingot": False,
    },
    {
        "id": "palladium",
        "title": "Palladium",
        "tint": (188, 206, 214),
        "ore_level": 7,
        "tool_level": 8,
        "speed": 13.0,
        "durability": 1680,
        "axe_attack": 11.0,
        "pick_attack": 8.0,
        "min_y": 2,
        "max_y": 18,
        "threshold": 0.76,
        "seed_offset": 829,
        "existing_tools": False,
        "existing_ingot": False,
    },
)

LANG = {}
LOG_TAGS = []
LOG_ITEM_TAGS = []
LEAF_TAGS = []
LEAF_ITEM_TAGS = []
PLANK_TAGS = []
AXE_TAGS = []


def item_block(item_id, lang=None, tab=None, texture=None, model="block"):
    entry = {
        "id": item_id,
        "lang": lang or f"block.{item_id}",
        "tab": tab or ["building"],
        "model": model,
        "block": item_id,
        "max_stack": 64,
        "left": "break",
        "right": "place",
        "durability": 0,
    }
    if texture:
        entry["model"] = "flat"
        entry["texture"] = texture
    dump(ASSETS / "items" / f"{item_id}.json", entry)


def loot_self(block_id, drop=None, tool=None, level=0):
    entry = {
        "type": "item",
        "name": drop or block_id,
        "count": 1,
    }
    if tool:
        entry["conditions"] = [{"condition": "match_tool", "tool": tool, "min_level": int(level)}]
    dump(
        ASSETS / "loot" / "blocks" / f"{block_id}.json",
        {"type": "block", "pools": [{"rolls": 1, "entries": [entry]}]},
    )


def fuel(item_id, burn):
    dump(ASSETS / "fuels" / f"{item_id}.json", {"item": item_id, "burn_time": float(burn)})


def wood_textures(wood):
    src = wood["source"]
    wid = wood["id"]
    tint = wood["tint"]
    leaf = wood["leaf_tint"]
    log_side = "oak_log_side" if src == "oak" else f"{src}_log_side"
    log_top = "oak_log_top" if src == "oak" else f"{src}_log_top"
    copy_recolor(log_side, f"{wid}_log_side", tint, 0.78)
    copy_recolor(log_top, f"{wid}_log_top", tint, 0.70)
    copy_recolor(wood["planks_src"], f"{wid}_planks", tint, 0.74)
    copy_recolor(wood["leaves_src"], f"{wid}_leaves", leaf, 0.80)
    copy_recolor(wood["sapling_src"], f"{wid}_sapling", leaf, 0.78)
    chest = wood["chest_src"]
    table = wood["table_src"]
    for suffix, source in (
        ("door", wood["door_src"]),
        ("door_bottom", wood["door_bottom_src"]),
        ("door_top", wood["door_top_src"]),
        ("doors_side", wood["doors_side_src"]),
        ("trapdoor", wood["trapdoor_src"]),
        ("chest_front", f"{chest}_chest_front"),
        ("chest_side", f"{chest}_chest_side"),
        ("chest_top", f"{chest}_chest_top"),
        ("crafting_table_top", f"{table}_crafting_table_top"),
        ("crafting_table_north_south", f"{table}_crafting_table_north_south"),
        ("crafting_table_east_west", f"{table}_crafting_table_east_west"),
    ):
        src_path = TEX / f"{source}.png"
        if not src_path.is_file():
            raise FileNotFoundError(src_path)
        copy_recolor(source, f"{wid}_{suffix}", tint, 0.70)


def write_wood(wood):
    wid = wood["id"]
    title = wood["title"]
    level = int(wood["mining_level"])
    log = f"{wid}_log"
    wood_block = f"{wid}_wood"
    planks = f"{wid}_planks"
    leaves = f"{wid}_leaves"
    sapling = f"{wid}_sapling"
    axe_level = level

    wood_textures(wood)

    dump(
        ASSETS / "blocks" / f"{log}.json",
        {
            "id": log,
            "lang": f"block.{log}",
            "tab": ["building", "natural"],
            "model": "cube",
            "hardness": 2.0 + level * 0.25,
            "tool": "axe",
            "mining_level": level,
            "loot_table": f"blocks/{log}",
            "sound": "wood",
            "properties": {"rotation": "axis"},
            "textures": {"top": f"{wid}_log_top", "side": f"{wid}_log_side", "bottom": f"{wid}_log_top"},
        },
    )
    dump(
        ASSETS / "blocks" / f"{wood_block}.json",
        {
            "id": wood_block,
            "lang": f"block.{wood_block}",
            "tab": ["building", "natural"],
            "model": "cube",
            "hardness": 2.0 + level * 0.25,
            "tool": "axe",
            "mining_level": level,
            "loot_table": f"blocks/{wood_block}",
            "sound": "wood",
            "properties": {"rotation": "axis"},
            "textures": {"top": f"{wid}_log_side", "side": f"{wid}_log_side", "bottom": f"{wid}_log_side"},
        },
    )
    dump(
        ASSETS / "blocks" / f"{planks}.json",
        {
            "id": planks,
            "lang": f"block.{planks}",
            "tab": "building",
            "model": "cube",
            "hardness": 2.0,
            "tool": "axe",
            "mining_level": 0,
            "loot_table": f"blocks/{planks}",
            "sound": "wood",
            "textures": {"top": f"{wid}_planks", "side": f"{wid}_planks", "bottom": f"{wid}_planks"},
        },
    )
    dump(
        ASSETS / "blocks" / f"{planks}_slab.json",
        {
            "id": f"{planks}_slab",
            "lang": f"block.{planks}_slab",
            "type": "slab",
            "tab": ["building"],
            "model": "slab",
            "hardness": 1.0,
            "tool": "axe",
            "mining_level": 0,
            "sound": "wood",
            "loot_table": f"blocks/{planks}_slab",
            "textures": {"top": f"{wid}_planks", "side": f"{wid}_planks", "bottom": f"{wid}_planks"},
        },
    )
    dump(
        ASSETS / "blocks" / f"{planks}_stairs.json",
        {
            "id": f"{planks}_stairs",
            "lang": f"block.{planks}_stairs",
            "type": "stairs",
            "tab": ["building"],
            "model": "stairs",
            "hardness": 2.0,
            "tool": "axe",
            "mining_level": 0,
            "sound": "wood",
            "loot_table": f"blocks/{planks}_stairs",
            "textures": {"top": f"{wid}_planks", "side": f"{wid}_planks", "bottom": f"{wid}_planks"},
        },
    )
    dump(
        ASSETS / "blocks" / f"{planks}_vertical_slab.json",
        {
            "id": f"{planks}_vertical_slab",
            "lang": f"block.{planks}_vertical_slab",
            "type": "vertical_slab",
            "tab": ["building"],
            "model": "vertical_slab",
            "hardness": 1.0,
            "tool": "axe",
            "mining_level": 0,
            "sound": "wood",
            "loot_table": f"blocks/{planks}_vertical_slab",
            "full_block": planks,
            "textures": {"top": f"{wid}_planks", "side": f"{wid}_planks", "bottom": f"{wid}_planks"},
        },
    )
    dump(
        ASSETS / "blocks" / f"{wid}_fence.json",
        {
            "id": f"{wid}_fence",
            "lang": f"block.{wid}_fence",
            "tab": ["building"],
            "model": "fence_post",
            "type": "fence",
            "solid": True,
            "hardness": 2.0,
            "tool": "axe",
            "mining_level": 0,
            "sound": "wood",
            "loot_table": f"blocks/{wid}_fence",
            "properties": {"fence": True},
            "textures": {"top": f"{wid}_planks", "side": f"{wid}_planks", "texture": f"{wid}_planks"},
        },
    )
    dump(
        ASSETS / "blocks" / f"{wid}_fence_gate.json",
        {
            "id": f"{wid}_fence_gate",
            "lang": f"block.{wid}_fence_gate",
            "tab": ["building"],
            "model": "fence_gate",
            "type": "fence_gate",
            "solid": True,
            "hardness": 2.0,
            "tool": "axe",
            "mining_level": 0,
            "sound": "wood",
            "loot_table": f"blocks/{wid}_fence_gate",
            "properties": {"fence_gate": True, "facing": "north", "open": False},
            "textures": {"top": f"{wid}_planks", "side": f"{wid}_planks", "texture": f"{wid}_planks"},
        },
    )
    dump(
        ASSETS / "blocks" / f"{wid}_door.json",
        {
            "id": f"{wid}_door",
            "lang": f"block.{wid}_door",
            "tab": ["building"],
            "model": "door_lower",
            "type": "door",
            "render": "cutout",
            "solid": True,
            "hardness": 3.0,
            "tool": "axe",
            "mining_level": 0,
            "sound": "wood",
            "loot_table": f"blocks/{wid}_door",
            "properties": {"door": True, "half": "lower", "facing": "south", "open": False},
            "textures": {
                "lower": f"{wid}_door_bottom",
                "upper": f"{wid}_door_top",
                "edge": f"{wid}_doors_side",
            },
        },
    )
    dump(
        ASSETS / "blocks" / f"{wid}_trapdoor.json",
        {
            "id": f"{wid}_trapdoor",
            "lang": f"block.{wid}_trapdoor",
            "tab": ["building"],
            "model": "trapdoor",
            "type": "trapdoor",
            "render": "cutout",
            "solid": True,
            "hardness": 3.0,
            "tool": "axe",
            "mining_level": 0,
            "sound": "wood",
            "loot_table": f"blocks/{wid}_trapdoor",
            "properties": {"trapdoor": True, "half": "bottom", "facing": "north", "open": False},
            "textures": {"texture": f"{wid}_trapdoor", "edge": f"{wid}_doors_side"},
        },
    )
    dump(
        ASSETS / "blocks" / f"{wid}_chest.json",
        {
            "id": f"{wid}_chest",
            "lang": f"block.{wid}_chest",
            "station": "chest",
            "slots": 15,
            "tab": "machines",
            "model": "orientable",
            "hardness": 2.5,
            "tool": "axe",
            "mining_level": 0,
            "sound": "wood",
            "loot_table": f"blocks/{wid}_chest",
            "properties": {"rotation": "horizontal"},
            "textures": {
                "top": f"{wid}_chest_top",
                "bottom": f"{wid}_chest_top",
                "side": f"{wid}_chest_side",
                "front": f"{wid}_chest_front",
            },
        },
    )
    dump(
        ASSETS / "blocks" / f"{wid}_crafting_table.json",
        {
            "id": f"{wid}_crafting_table",
            "lang": f"block.{wid}_crafting_table",
            "station": "crafting_table",
            "tab": "machines",
            "model": "cube",
            "hardness": 2.5,
            "tool": "axe",
            "mining_level": 0,
            "sound": "wood",
            "catalysts": 2,
            "loot_table": f"blocks/{wid}_crafting_table",
            "textures": {
                "up": f"{wid}_crafting_table_top",
                "north": f"{wid}_crafting_table_north_south",
                "east": f"{wid}_crafting_table_east_west",
                "south": f"{wid}_crafting_table_north_south",
                "west": f"{wid}_crafting_table_east_west",
                "down": f"{wid}_log_top",
            },
        },
    )
    dump(
        ASSETS / "blocks" / f"{leaves}.json",
        {
            "id": leaves,
            "lang": f"block.{leaves}",
            "tab": "natural",
            "model": "cube",
            "render": "cutout",
            "hardness": 0.2,
            "tool": "none",
            "mining_level": 0,
            "loot_table": f"blocks/{leaves}",
            "textures": {"top": f"{wid}_leaves", "side": f"{wid}_leaves", "bottom": f"{wid}_leaves"},
            "properties": {"leaf": True, "decayable": True},
        },
    )
    dump(
        ASSETS / "blocks" / f"{sapling}.json",
        {
            "id": sapling,
            "lang": f"block.{sapling}",
            "tab": "natural",
            "model": "cross",
            "render": "cutout",
            "solid": False,
            "hardness": 0.0,
            "tool": "none",
            "mining_level": 0,
            "loot_table": f"blocks/{sapling}",
            "fluid_breakable": True,
            "plant": True,
            "requires_soil": True,
            "textures": {"cross": f"{wid}_sapling"},
        },
    )

    for block_id, tab in (
        (log, ["building", "natural"]),
        (wood_block, ["building", "natural"]),
        (planks, "building"),
        (f"{planks}_slab", ["building"]),
        (f"{planks}_stairs", ["building"]),
        (f"{planks}_vertical_slab", ["building"]),
        (f"{wid}_fence", ["building"]),
        (f"{wid}_fence_gate", ["building"]),
        (f"{wid}_chest", "machines"),
        (f"{wid}_crafting_table", "machines"),
        (leaves, "natural"),
    ):
        item_block(block_id, tab=tab)
        loot_self(block_id)
    item_block(f"{wid}_door", lang=f"item.{wid}_door", tab="building", texture=f"{wid}_door")
    loot_self(f"{wid}_door")
    item_block(f"{wid}_trapdoor", tab=["building"])
    loot_self(f"{wid}_trapdoor")
    item_block(sapling, tab=["natural"], texture=f"{wid}_sapling", model="flat")
    loot_self(sapling)
    loot_self(log, tool="axe" if axe_level else None, level=axe_level)
    loot_self(wood_block, tool="axe" if axe_level else None, level=axe_level)

    dump(
        ASSETS / "loot" / "blocks" / f"{leaves}.json",
        {
            "type": "block",
            "pools": [
                {
                    "rolls": 1,
                    "entries": [
                        {"type": "item", "name": "stick", "count": 1, "chance": 0.2},
                        {"type": "item", "name": sapling, "count": 1, "chance": 0.05},
                    ],
                }
            ],
        },
    )

    dump(
        ASSETS / "recipes" / "crafting" / f"{planks}.json",
        {
            "id": planks,
            "type": "crafting_shapeless",
            "ingredients": [log],
            "result": {"item": planks, "count": 4},
        },
    )
    dump(
        ASSETS / "recipes" / "crafting" / f"{wood_block}.json",
        {
            "id": wood_block,
            "type": "crafting_shaped",
            "pattern": ["##", "##"],
            "key": {"#": log},
            "result": {"item": wood_block, "count": 3},
        },
    )
    dump(
        ASSETS / "recipes" / "crafting" / f"{wid}_sticks.json",
        {
            "id": f"{wid}_sticks",
            "type": "crafting_shaped",
            "pattern": ["#", "#"],
            "key": {"#": planks},
            "result": {"item": "stick", "count": 4},
        },
    )
    dump(
        ASSETS / "recipes" / "crafting" / f"{wid}_chest.json",
        {
            "id": f"{wid}_chest",
            "type": "crafting_shaped",
            "pattern": ["PPP", "P P", "PPP"],
            "key": {"P": planks},
            "result": {"item": f"{wid}_chest", "count": 1},
        },
    )
    dump(
        ASSETS / "recipes" / "crafting" / f"{wid}_crafting_table.json",
        {
            "id": f"{wid}_crafting_table",
            "type": "crafting_shaped",
            "pattern": ["#k", "bb"],
            "key": {"#": log, "b": "bricks", "k": "flint"},
            "result": {"item": f"{wid}_crafting_table", "count": 1},
        },
    )
    dump(
        ASSETS / "recipes" / "crafting" / f"{planks}_slab_from_{planks}_vertical_slab.json",
        {
            "id": f"{planks}_slab_from_{planks}_vertical_slab",
            "type": "crafting_shapeless",
            "ingredients": [f"{planks}_vertical_slab"],
            "result": {"item": f"{planks}_slab", "count": 1},
        },
    )
    dump(
        ASSETS / "recipes" / "carpenters_table" / f"{planks}_stairs.json",
        {
            "id": f"{planks}_stairs",
            "type": "carpenters_table",
            "pattern": ["#  ", "## ", "###"],
            "key": {"#": planks},
            "result": {"item": f"{planks}_stairs", "count": 4},
        },
    )
    dump(
        ASSETS / "recipes" / "carpenters_table" / f"{planks}_slab.json",
        {
            "id": f"{planks}_slab",
            "type": "carpenters_table",
            "pattern": ["###"],
            "key": {"#": planks},
            "result": {"item": f"{planks}_slab", "count": 6},
        },
    )
    dump(
        ASSETS / "recipes" / "carpenters_table" / f"{planks}_vertical_slab.json",
        {
            "id": f"{planks}_vertical_slab",
            "type": "carpenters_table",
            "pattern": ["#", "#", "#"],
            "key": {"#": f"{planks}_slab"},
            "result": {"item": f"{planks}_vertical_slab", "count": 3},
        },
    )
    dump(
        ASSETS / "recipes" / "carpenters_table" / f"{wid}_fence.json",
        {
            "id": f"{wid}_fence",
            "type": "carpenters_table",
            "pattern": ["#S#", "#S#"],
            "key": {"#": planks, "S": "#sticks"},
            "result": {"item": f"{wid}_fence", "count": 3},
        },
    )
    dump(
        ASSETS / "recipes" / "carpenters_table" / f"{wid}_fence_gate.json",
        {
            "id": f"{wid}_fence_gate",
            "type": "carpenters_table",
            "pattern": ["S#S", "S#S"],
            "key": {"#": planks, "S": "#sticks"},
            "result": {"item": f"{wid}_fence_gate", "count": 1},
        },
    )
    dump(
        ASSETS / "recipes" / "carpenters_table" / f"{wid}_door.json",
        {
            "id": f"{wid}_door",
            "type": "carpenters_table",
            "pattern": ["##", "##", "##"],
            "key": {"#": planks},
            "result": {"item": f"{wid}_door", "count": 3},
        },
    )
    dump(
        ASSETS / "recipes" / "carpenters_table" / f"{wid}_trapdoor.json",
        {
            "id": f"{wid}_trapdoor",
            "type": "carpenters_table",
            "pattern": ["###", "###"],
            "key": {"#": planks},
            "result": {"item": f"{wid}_trapdoor", "count": 2},
        },
    )

    dump(
        ASSETS / "trees" / f"{wid}.json",
        {
            "id": wid,
            "shape": wood["shape"],
            "trunk": log,
            "leaves": leaves,
            "valid_blocks": ["holygrass", "holysoil"],
            **wood["tree"],
        },
    )
    dump(
        ASSETS / "saplings" / f"{sapling}.json",
        {"id": sapling, "block": sapling, "trees": [wid], "min_time": 900, "max_time": 1800},
    )

    for item_id, burn in (
        (log, 15.0),
        (wood_block, 15.0),
        (planks, 15.0),
        (f"{planks}_slab", 7.5),
        (f"{wid}_chest", 15.0),
        (f"{wid}_crafting_table", 15.0),
    ):
        fuel(item_id, burn)

    LANG[f"block.{log}"] = f"{title} Log"
    LANG[f"block.{wood_block}"] = f"{title} Wood"
    LANG[f"block.{planks}"] = f"{title} Planks"
    LANG[f"block.{planks}_slab"] = f"{title} Planks Slab"
    LANG[f"item.{planks}_slab"] = f"{title} Planks Slab"
    LANG[f"block.{planks}_stairs"] = f"{title} Planks Stairs"
    LANG[f"block.{planks}_vertical_slab"] = f"{title} Planks Vertical Slab"
    LANG[f"item.{planks}_vertical_slab"] = f"{title} Planks Vertical Slab"
    LANG[f"block.{wid}_fence"] = f"{title} Fence"
    LANG[f"block.{wid}_fence_gate"] = f"{title} Fence Gate"
    LANG[f"block.{wid}_door"] = f"{title} Door"
    LANG[f"item.{wid}_door"] = f"{title} Door"
    LANG[f"block.{wid}_trapdoor"] = f"{title} Trapdoor"
    LANG[f"block.{wid}_chest"] = f"{title} Chest"
    LANG[f"item.{wid}_chest"] = f"{title} Chest"
    LANG[f"block.{wid}_crafting_table"] = f"{title} Crafting Table"
    LANG[f"block.{leaves}"] = f"{title} Leaves"
    LANG[f"block.{sapling}"] = f"{title} Sapling"

    LOG_TAGS.extend([log, f"{log}_x", f"{log}_z", wood_block, f"{wood_block}_x", f"{wood_block}_z"])
    LOG_ITEM_TAGS.extend([log, wood_block])
    LEAF_TAGS.extend([leaves, f"{leaves}_persistent"])
    LEAF_ITEM_TAGS.append(leaves)
    PLANK_TAGS.append(planks)


def write_holy_blocks():
    copy_recolor("dirt", "holysoil", (96, 142, 198), 0.92, lift=8)
    copy_recolor("grass_top", "holygrass_top", (186, 214, 168), 0.45, lift=22)
    copy_recolor("grass_side", "holygrass_side", (108, 150, 176), 0.78, lift=8)
    soil = load(TEX / "holysoil.png")
    side = load(TEX / "holygrass_side.png")
    side[5:] = soil[5:]
    save("holygrass_side", side)
    (TEX / "holystone").mkdir(parents=True, exist_ok=True)
    for i in range(1, 6):
        copy_recolor(f"stone/stone_var_{i}", f"holystone/holystone_var_{i}", (214, 220, 228), 0.50, lift=24)

    dump(
        ASSETS / "blocks" / "holysoil.json",
        {
            "id": "holysoil",
            "lang": "block.holysoil",
            "tab": "natural",
            "model": "cube",
            "soil": True,
            "hardness": 0.5,
            "tool": "shovel",
            "mining_level": 0,
            "loot_table": "blocks/holysoil",
            "sound": "dirt",
            "textures": {"top": "holysoil", "side": "holysoil", "bottom": "holysoil"},
        },
    )
    dump(
        ASSETS / "blocks" / "holygrass.json",
        {
            "id": "holygrass",
            "lang": "block.holygrass",
            "tab": "natural",
            "model": "cube",
            "soil": True,
            "hardness": 0.6,
            "tool": "shovel",
            "mining_level": 0,
            "loot_table": "blocks/holygrass",
            "sound": "grass",
            "tint": "grass",
            "textures": {"top": "holygrass_top", "side": "holygrass_side", "bottom": "holysoil"},
        },
    )
    palettes = [
        {
            "top": f"holystone/holystone_var_{i}",
            "side": f"holystone/holystone_var_{i}",
            "bottom": f"holystone/holystone_var_{i}",
        }
        for i in range(1, 6)
    ]
    dump(
        ASSETS / "blocks" / "holystone.json",
        {
            "id": "holystone",
            "lang": "block.holystone",
            "tab": ["building", "natural"],
            "model": "cube",
            "hardness": 1.5,
            "tool": "pickaxe",
            "mining_level": 1,
            "loot_table": "blocks/holystone",
            "sound": "stone",
            "textures": palettes[0],
            "palettes": palettes,
        },
    )
    item_block("holysoil", tab="natural")
    item_block("holygrass", tab="natural")
    item_block("holystone", tab=["building", "natural"])
    loot_self("holysoil")
    loot_self("holygrass", drop="holysoil")
    dump(
        ASSETS / "loot" / "blocks" / "holystone.json",
        {
            "type": "block",
            "pools": [
                {
                    "rolls": 1,
                    "entries": [
                        {
                            "type": "item",
                            "name": "holystone",
                            "count": 1,
                            "conditions": [{"condition": "match_tool", "tool": "pickaxe", "min_level": 1}],
                        }
                    ],
                }
            ],
        },
    )
    LANG["block.holysoil"] = "Holy Soil"
    LANG["block.holygrass"] = "Holy Grass"
    LANG["block.holystone"] = "Holy Stone"


def write_metal(metal):
    mid = metal["id"]
    title = metal["title"]
    tint = metal["tint"]
    ore = f"{mid}_ore"
    raw = f"raw_{mid}"
    ingot = f"{mid}_ingot"
    if metal.get("ore", True):
        ore_dir = TEX / ore
        ore_dir.mkdir(parents=True, exist_ok=True)
        palettes = []
        for i in range(1, 6):
            dest = f"{ore}/{ore}_var_{i}"
            copy_recolor(f"iron_ore/iron_ore_var_{i}", dest, tint, 0.62)
            palettes.append({"top": dest, "side": dest, "bottom": dest})
    else:
        palettes = []

    if palettes:
        dump(
            ASSETS / "blocks" / f"{ore}.json",
            {
                "id": ore,
                "lang": f"block.{ore}",
                "tab": ["natural"],
                "model": "cube",
                "hardness": 3.0 + metal["ore_level"] * 0.2,
                "tool": "pickaxe",
                "mining_level": metal["ore_level"],
                "loot_table": f"blocks/{ore}",
                "sound": "stone",
                "textures": palettes[0],
                "palettes": palettes,
            },
        )
        item_block(ore, tab=["natural"])
        dump(
            ASSETS / "loot" / "blocks" / f"{ore}.json",
            {
                "type": "block",
                "pools": [
                    {
                        "rolls": 1,
                        "entries": [
                            {
                                "type": "item",
                                "name": raw,
                                "count": 1,
                                "conditions": [
                                    {
                                        "condition": "match_tool",
                                        "tool": "pickaxe",
                                        "min_level": metal["ore_level"],
                                    }
                                ],
                            }
                        ],
                    }
                ],
            },
        )
        dump(
            ASSETS / "ores" / f"{mid}.json",
            {
                "id": mid,
                "block": ore,
                "target": [
                    "stone",
                    "granite",
                    "smooth_granite",
                    "gravelly_granite",
                    "diorite",
                    "smooth_diorite",
                    "gravelly_diorite",
                    "andesite",
                    "smooth_andesite",
                    "gravelly_andesite",
                    "marble",
                    "smooth_marble",
                    "gravelly_marble",
                    "limestone",
                    "smooth_limestone",
                    "gravelly_limestone",
                ],
                "min_y": metal["min_y"],
                "max_y": metal["max_y"],
                "scale": 0.14,
                "threshold": metal["threshold"],
                "octaves": 2,
                "seed_offset": metal["seed_offset"],
                "max_vein_size": 8,
                "enabled": True,
            },
        )

    if not metal["existing_ingot"]:
        copy_recolor("raw_iron", raw, tint, 0.78)
        copy_recolor("iron_ingot", ingot, tint, 0.80)
        dump(
            ASSETS / "items" / f"{raw}.json",
            {
                "id": raw,
                "lang": f"item.{raw}",
                "tab": "materials",
                "model": "flat",
                "texture": raw,
                "max_stack": 64,
                "left": "none",
                "right": "none",
                "durability": 0,
                "mining_level": 0,
                "mining_speed": 1,
                "attack": 1,
                "food": 0,
            },
        )
        dump(
            ASSETS / "items" / f"{ingot}.json",
            {
                "id": ingot,
                "lang": f"item.{ingot}",
                "tab": "materials",
                "model": "flat",
                "texture": ingot,
                "max_stack": 64,
                "left": "none",
                "right": "none",
                "durability": 0,
                "mining_level": 0,
                "mining_speed": 1,
                "attack": 1,
                "food": 0,
            },
        )
        LANG[f"item.{raw}"] = f"Raw {title}"
        LANG[f"item.{ingot}"] = f"{title} Ingot"
        dump(
            ASSETS / "recipes" / "smelting" / f"{ingot}_from_smelting_{raw}.json",
            {
                "id": f"{ingot}_from_smelting_{raw}",
                "type": "smelting",
                "ingredient": raw,
                "result": {"item": ingot, "count": 1},
                "cookingtime": 10.0,
                "experience": 0.7,
            },
        )
    elif palettes:
        copy_recolor("raw_iron", raw, tint, 0.78)
        dump(
            ASSETS / "items" / f"{raw}.json",
            {
                "id": raw,
                "lang": f"item.{raw}",
                "tab": "materials",
                "model": "flat",
                "texture": raw,
                "max_stack": 64,
                "left": "none",
                "right": "none",
                "durability": 0,
                "mining_level": 0,
                "mining_speed": 1,
                "attack": 1,
                "food": 0,
            },
        )
        LANG[f"item.{raw}"] = f"Raw {title}"
        dump(
            ASSETS / "recipes" / "smelting" / f"{ingot}_from_smelting_{raw}.json",
            {
                "id": f"{ingot}_from_smelting_{raw}",
                "type": "smelting",
                "ingredient": raw,
                "result": {"item": ingot, "count": 1},
                "cookingtime": 10.0,
                "experience": 0.7,
            },
        )

    if palettes:
        dump(
            ASSETS / "recipes" / "smelting" / f"{ingot}_from_smelting_{ore}.json",
            {
                "id": f"{ingot}_from_smelting_{ore}",
                "type": "smelting",
                "ingredient": ore,
                "result": {"item": ingot, "count": 1},
                "cookingtime": 10.0,
                "experience": 0.7,
            },
        )
        LANG[f"block.{ore}"] = f"{title} Ore"

    if metal["existing_tools"]:
        return

    copy_recolor("iron_axe", f"{mid}_axe", tint, 0.78)
    copy_recolor("iron_pickaxe", f"{mid}_pickaxe", tint, 0.78)
    for tool, attack, attack_speed in (
        ("axe", metal["axe_attack"], 1.1),
        ("pickaxe", metal["pick_attack"], 0.9),
    ):
        tid = f"{mid}_{tool}"
        dump(
            ASSETS / "items" / f"{tid}.json",
            {
                "id": tid,
                "lang": f"item.{tid}",
                "tab": "tools",
                "model": "flat",
                "texture": tid,
                "tool": tool,
                "max_stack": 1,
                "left": "mine",
                "right": "none",
                "durability": metal["durability"],
                "mining_level": metal["tool_level"],
                "mining_speed": metal["speed"],
                "attack": attack,
                "attack_speed": attack_speed,
                "reach": 6.0,
                "attack_reach": 3.5,
                "food": 0,
                "repair": ingot,
            },
        )
        LANG[f"item.{tid}"] = f"{title} {tool.title()}"
        if tool == "axe":
            pattern = ["##", "#X", " X"]
            mirror = ["##", "X#", "X "]
            AXE_TAGS.append(tid)
        else:
            pattern = ["###", " X ", " X "]
            mirror = None
        dump(
            ASSETS / "recipes" / "crafting" / f"{tid}.json",
            {
                "id": tid,
                "type": "crafting_shaped",
                "pattern": pattern,
                "key": {"#": ingot, "X": "#sticks"},
                "result": {"item": tid, "count": 1},
            },
        )
        if mirror:
            dump(
                ASSETS / "recipes" / "crafting" / f"{tid}_mirrored.json",
                {
                    "id": f"{tid}_mirrored",
                    "type": "crafting_shaped",
                    "pattern": mirror,
                    "key": {"#": ingot, "X": "#sticks"},
                    "result": {"item": tid, "count": 1},
                },
            )


def write_biomes():
    biomes = (
        ("sky_meadow", "Sky Meadow", 0.18, ["skyroot"], "#c5e0b0", 0.012),
        ("golden_grove", "Golden Grove", 0.34, ["golden_oak", "skyroot"], "#e6d27a", 0.018),
        ("silver_woods", "Silver Woods", 0.50, ["silver_birch"], "#d5e0d8", 0.016),
        ("bronze_highlands", "Bronze Highlands", 0.66, ["bronze_pine"], "#c4a06a", 0.014),
        ("platinum_peaks", "Platinum Peaks", 0.82, ["platinum_spruce"], "#d5dee6", 0.010),
        ("palladium_savanna", "Palladium Savanna", 1.00, ["palladium_acacia", "skyroot"], "#d7ddd0", 0.008),
    )
    folder = ASSETS / "skylands" / "biomes"
    for biome_id, name, ceiling, trees, color, chance in biomes:
        dump(
            folder / f"{biome_id}.json",
            {
                "id": biome_id,
                "name": name,
                "surface": "holygrass",
                "soil": "holysoil",
                "soil_depth": 3,
                "scale": 0.006,
                "octaves": 2,
                "seed_offset": 190,
                "ceiling": ceiling,
                "tree_chance": chance,
                "trees": trees,
                "decorations": [],
                "grass_color": color,
                "rainfall": 0.7,
            },
        )


def merge_tags():
    def add(path, values):
        data = json.loads(path.read_text(encoding="utf-8"))
        current = list(data.get("values") or [])
        for value in values:
            if value not in current:
                current.append(value)
        data["values"] = current
        dump(path, data)

    add(ASSETS / "tags" / "blocks" / "logs.json", LOG_TAGS)
    add(ASSETS / "tags" / "items" / "logs.json", LOG_ITEM_TAGS)
    add(ASSETS / "tags" / "blocks" / "leaves.json", LEAF_TAGS)
    add(ASSETS / "tags" / "items" / "leaves.json", LEAF_ITEM_TAGS)
    add(ASSETS / "tags" / "blocks" / "planks.json", PLANK_TAGS)
    add(ASSETS / "tags" / "items" / "planks.json", PLANK_TAGS)
    add(ASSETS / "tags" / "blocks" / "soil.json", ["holysoil", "holygrass"])
    add(ASSETS / "tags" / "items" / "axes.json", AXE_TAGS)


def merge_lang():
    path = ASSETS / "lang" / "en.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(LANG)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    write_holy_blocks()
    for wood in WOODS:
        write_wood(wood)
    for metal in METALS:
        write_metal(metal)
    write_biomes()
    merge_tags()
    merge_lang()
    print("Wrote skylands assets.")


if __name__ == "__main__":
    main()
