#!/usr/bin/env python3
"""Mushroom woods, plants, ocean isles, skylands glowshroom grove, and potion bases."""

import json
from pathlib import Path

import numpy as np

from server.images import read_png, write_png

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
TEX = ASSETS / "textures"

LANG = {}
LOG_TAGS = []
LOG_ITEM_TAGS = []
LEAF_TAGS = []
LEAF_ITEM_TAGS = []
PLANK_TAGS = []
SOIL_TAGS = []
POTION_FLUIDS = []
POTION_BLOCKS = []


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load(path):
    return read_png(path)


def save(name, image):
    path = TEX / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, np.ascontiguousarray(image, dtype=np.uint8))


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


def loot_self(block_id, drop=None):
    dump(
        ASSETS / "loot" / "blocks" / f"{block_id}.json",
        {
            "type": "block",
            "pools": [{"rolls": 1, "entries": [{"type": "item", "name": drop or block_id, "count": 1}]}],
        },
    )


def fuel(item_id, burn):
    dump(ASSETS / "fuels" / f"{item_id}.json", {"item": item_id, "burn_time": float(burn)})


def paint_shroom(stem, cap, spots=False):
    img = np.zeros((16, 16, 4), dtype=np.uint8)
    for y in range(8, 16):
        for x in range(7, 9):
            img[y, x] = (*stem, 255)
    for y in range(3, 9):
        width = 5 if y < 6 else 4 if y < 8 else 3
        for x in range(8 - width, 8 + width):
            img[y, x] = (*cap, 255)
    if spots:
        for x, y in ((5, 5), (9, 4), (7, 6), (10, 6)):
            if img[y, x, 3]:
                img[y, x] = (255, 236, 220, 255)
    return img


WOODS = (
    {
        "id": "brown_bolete",
        "title": "Brown Bolete",
        "stem": (92, 62, 38),
        "cap": (148, 92, 42),
        "plank": (126, 86, 48),
        "plant": "brown_shroom",
        "valid_blocks": ["mycelium"],
        "glow": False,
    },
    {
        "id": "red_toadstool",
        "title": "Red Toadstool",
        "stem": (232, 220, 198),
        "cap": (196, 42, 36),
        "plank": (186, 72, 58),
        "plant": "red_shroom",
        "valid_blocks": ["mycelium"],
        "glow": False,
        "spots": True,
    },
    {
        "id": "ink_cap",
        "title": "Ink Cap",
        "stem": (48, 42, 52),
        "cap": (36, 32, 44),
        "plank": (58, 50, 64),
        "plant": "ink_shroom",
        "valid_blocks": ["mycelium"],
        "glow": False,
    },
    {
        "id": "glowcap",
        "title": "Glowcap",
        "stem": (86, 64, 118),
        "cap": (72, 214, 186),
        "plank": (96, 168, 150),
        "plant": "glow_shroom",
        "valid_blocks": ["glow_mycelium", "holygrass", "holysoil"],
        "glow": True,
    },
)

PLANTS = (
    {
        "id": "brown_shroom",
        "title": "Brown Shroom",
        "stem": (92, 62, 38),
        "cap": (148, 92, 42),
        "surfaces": ["mycelium", "podzol", "dirt", "grass"],
        "glow": False,
        "potion": "awkward_potion",
    },
    {
        "id": "red_shroom",
        "title": "Red Shroom",
        "stem": (232, 220, 198),
        "cap": (196, 42, 36),
        "surfaces": ["mycelium", "podzol", "dirt", "grass"],
        "glow": False,
        "spots": True,
        "potion": "thick_potion",
    },
    {
        "id": "ink_shroom",
        "title": "Ink Shroom",
        "stem": (48, 42, 52),
        "cap": (36, 32, 44),
        "surfaces": ["mycelium", "podzol", "dirt", "grass"],
        "glow": False,
        "potion": "strange_potion",
    },
    {
        "id": "glow_shroom",
        "title": "Glow Shroom",
        "stem": (86, 64, 118),
        "cap": (72, 214, 186),
        "surfaces": ["glow_mycelium", "holygrass", "holysoil"],
        "glow": True,
        "potion": "glowceilal_potion",
    },
)

POTIONS = (
    {
        "id": "thick",
        "title": "Thick",
        "color": (186, 168, 142),
        "flow_distance": 2,
        "speed": 0.4,
        "ingredient": "red_shroom",
    },
    {
        "id": "strange",
        "title": "Strange",
        "color": (48, 138, 132),
        "flow_distance": 5,
        "speed": 0.8,
        "ingredient": "ink_shroom",
    },
    {
        "id": "glowceilal",
        "title": "Glowceilal",
        "color": (64, 214, 188),
        "flow_distance": 4,
        "speed": 0.7,
        "ingredient": "glow_shroom",
    },
)


def write_ground():
    copy_recolor("podzol_top", "mycelium_top", (118, 72, 128), 0.78, lift=6)
    copy_recolor("podzol_side", "mycelium_side", (96, 62, 86), 0.70, lift=4)
    copy_recolor("holygrass_top", "glow_mycelium_top", (72, 186, 168), 0.72, lift=18)
    copy_recolor("holygrass_side", "glow_mycelium_side", (86, 64, 128), 0.70, lift=10)
    save("glow_mycelium_glow", recolor(load(TEX / "glow_mycelium_top.png"), (120, 255, 220), 0.55, lift=40))

    dump(
        ASSETS / "blocks" / "mycelium.json",
        {
            "id": "mycelium",
            "lang": "block.mycelium",
            "tab": "natural",
            "model": "cube",
            "soil": True,
            "hardness": 0.6,
            "tool": "shovel",
            "mining_level": 0,
            "loot_table": "blocks/mycelium",
            "sound": "grass",
            "textures": {"top": "mycelium_top", "side": "mycelium_side", "bottom": "dirt"},
        },
    )
    dump(
        ASSETS / "blocks" / "glow_mycelium.json",
        {
            "id": "glow_mycelium",
            "lang": "block.glow_mycelium",
            "tab": "natural",
            "model": "cube",
            "soil": True,
            "hardness": 0.6,
            "tool": "shovel",
            "mining_level": 0,
            "loot_table": "blocks/glow_mycelium",
            "sound": "grass",
            "textures": {"top": "glow_mycelium_top", "side": "glow_mycelium_side", "bottom": "holysoil"},
            "fluorescence": {"texture": "glow_mycelium_glow", "start": 2, "full": 8, "strength": 1},
        },
    )
    item_block("mycelium", tab="natural")
    item_block("glow_mycelium", tab="natural")
    loot_self("mycelium", drop="dirt")
    loot_self("glow_mycelium", drop="holysoil")
    LANG["block.mycelium"] = "Mycelium"
    LANG["block.glow_mycelium"] = "Glow Mycelium"
    SOIL_TAGS.extend(["mycelium", "glow_mycelium"])


def write_plant(plant):
    pid = plant["id"]
    img = paint_shroom(plant["stem"], plant["cap"], spots=plant.get("spots"))
    save(pid, img)
    block = {
        "id": pid,
        "lang": f"block.{pid}",
        "tab": "natural",
        "model": "cross",
        "render": "cutout",
        "solid": False,
        "hardness": 0.0,
        "tool": "none",
        "mining_level": 0,
        "loot_table": f"blocks/{pid}",
        "fluid_breakable": True,
        "plant": True,
        "requires_soil": True,
        "sound": "grass",
        "textures": {"cross": pid},
    }
    if plant["glow"]:
        glow = img.copy()
        glow[:, :, :3] = np.clip(glow[:, :, :3].astype(np.int16) + 40, 0, 255)
        save(f"{pid}_glow", glow)
        block["light"] = {"r": 2, "g": 8, "b": 7, "uv": 10, "ir": 0}
        block["fluorescence"] = {"texture": f"{pid}_glow", "start": 1, "full": 5, "strength": 1}
    dump(ASSETS / "blocks" / f"{pid}.json", block)
    item_block(pid, tab="natural", texture=pid)
    loot_self(pid)
    dump(
        ASSETS / "decorations" / f"{pid}.json",
        {"id": pid, "block": pid, "chance": 0.12, "surfaces": plant["surfaces"]},
    )
    LANG[f"block.{pid}"] = plant["title"]
    LANG[f"item.{pid}"] = plant["title"]


def write_wood(wood):
    wid = wood["id"]
    title = wood["title"]
    stem = f"{wid}_stem"
    cap = f"{wid}_cap"
    planks = f"{wid}_planks"
    sapling = f"{wid}_sapling"

    copy_recolor("lichen_stem_side", f"{wid}_stem_side", wood["stem"], 0.82)
    copy_recolor("lichen_stem_top", f"{wid}_stem_top", wood["stem"], 0.78)
    copy_recolor("lichen_cap", cap, wood["cap"], 0.84)
    copy_recolor("lichen_planks", planks, wood["plank"], 0.80)
    sap = paint_shroom(wood["stem"], wood["cap"], spots=wood.get("spots"))
    save(sapling, sap)

    fluor = None
    if wood["glow"]:
        copy_recolor(f"{wid}_stem_side", f"{wid}_stem_glow", (160, 120, 220), 0.45, lift=30)
        copy_recolor(cap, f"{wid}_cap_glow", (120, 255, 210), 0.50, lift=36)
        copy_recolor(planks, f"{wid}_planks_glow", (120, 230, 200), 0.40, lift=24)
        fluor = True

    def maybe_fluor(texture, start, full, strength=1):
        if not fluor:
            return {}
        return {"fluorescence": {"texture": texture, "start": start, "full": full, "strength": strength}}

    dump(
        ASSETS / "blocks" / f"{stem}.json",
        {
            "id": stem,
            "lang": f"block.{stem}",
            "tab": ["building", "natural"],
            "model": "cube",
            "hardness": 2.0,
            "tool": "axe",
            "mining_level": 0,
            "loot_table": f"blocks/{stem}",
            "sound": "wood",
            "properties": {"rotation": "axis"},
            "textures": {"top": f"{wid}_stem_top", "side": f"{wid}_stem_side", "bottom": f"{wid}_stem_top"},
            **maybe_fluor(f"{wid}_stem_glow", 2, 8),
        },
    )
    dump(
        ASSETS / "blocks" / f"{cap}.json",
        {
            "id": cap,
            "lang": f"block.{cap}",
            "tab": "natural",
            "model": "cube",
            "render": "cutout",
            "hardness": 0.2,
            "tool": "none",
            "mining_level": 0,
            "loot_table": f"blocks/{cap}",
            "textures": {"top": cap, "side": cap, "bottom": cap},
            "properties": {"leaf": True, "decayable": True},
            **maybe_fluor(f"{wid}_cap_glow", 2, 8),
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
            "textures": {"top": planks, "side": planks, "bottom": planks},
            **maybe_fluor(f"{wid}_planks_glow", 4, 12, 0.5),
        },
    )
    for kind, model, hardness in (
        (f"{planks}_slab", "slab", 1.0),
        (f"{planks}_stairs", "stairs", 2.0),
        (f"{planks}_vertical_slab", "vertical_slab", 1.0),
    ):
        entry = {
            "id": kind,
            "lang": f"block.{kind}",
            "type": kind.rsplit("_", 1)[-1] if "vertical" not in kind else "vertical_slab",
            "tab": ["building"],
            "model": "vertical_slab" if "vertical" in kind else model,
            "hardness": hardness,
            "tool": "axe",
            "mining_level": 0,
            "sound": "wood",
            "loot_table": f"blocks/{kind}",
            "textures": {"top": planks, "side": planks, "bottom": planks},
        }
        if "vertical" in kind:
            entry["type"] = "vertical_slab"
            entry["full_block"] = planks
        elif kind.endswith("_slab"):
            entry["type"] = "slab"
        else:
            entry["type"] = "stairs"
        dump(ASSETS / "blocks" / f"{kind}.json", entry)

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
            "textures": {"top": planks, "side": planks, "texture": planks},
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
            "textures": {"top": planks, "side": planks, "texture": planks},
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
            "textures": {"cross": sapling},
        },
    )

    for block_id, tab in (
        (stem, ["building", "natural"]),
        (planks, "building"),
        (f"{planks}_slab", ["building"]),
        (f"{planks}_stairs", ["building"]),
        (f"{planks}_vertical_slab", ["building"]),
        (f"{wid}_fence", ["building"]),
        (f"{wid}_fence_gate", ["building"]),
        (cap, "natural"),
    ):
        item_block(block_id, tab=tab)
        loot_self(block_id)
    item_block(sapling, tab=["natural"], texture=sapling)
    loot_self(sapling)
    loot_self(stem)

    dump(
        ASSETS / "loot" / "blocks" / f"{cap}.json",
        {
            "type": "block",
            "pools": [
                {
                    "rolls": 1,
                    "entries": [
                        {"type": "item", "name": wood["plant"], "count": 1, "chance": 0.25},
                        {"type": "item", "name": sapling, "count": 1, "chance": 0.08},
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
            "ingredients": [stem],
            "result": {"item": planks, "count": 4},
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
        ASSETS / "trees" / f"{wid}.json",
        {
            "id": wid,
            "shape": "mushroom",
            "trunk": stem,
            "leaves": cap,
            "trunk_min": 4,
            "trunk_extra": 2,
            "extra_threshold": 0.45,
            "radius": 3,
            "leaf_down": 1,
            "leaf_up": 1,
            "valid_blocks": wood["valid_blocks"],
        },
    )
    dump(
        ASSETS / "saplings" / f"{sapling}.json",
        {"id": sapling, "block": sapling, "trees": [wid], "min_time": 900, "max_time": 1800},
    )
    for item_id, burn in ((stem, 15.0), (planks, 15.0), (f"{planks}_slab", 7.5)):
        fuel(item_id, burn)

    LANG[f"block.{stem}"] = f"{title} Stem"
    LANG[f"block.{cap}"] = f"{title} Cap"
    LANG[f"block.{planks}"] = f"{title} Planks"
    LANG[f"block.{planks}_slab"] = f"{title} Planks Slab"
    LANG[f"item.{planks}_slab"] = f"{title} Planks Slab"
    LANG[f"block.{planks}_stairs"] = f"{title} Planks Stairs"
    LANG[f"block.{planks}_vertical_slab"] = f"{title} Planks Vertical Slab"
    LANG[f"item.{planks}_vertical_slab"] = f"{title} Planks Vertical Slab"
    LANG[f"block.{wid}_fence"] = f"{title} Fence"
    LANG[f"block.{wid}_fence_gate"] = f"{title} Fence Gate"
    LANG[f"block.{sapling}"] = f"{title} Sapling"
    LOG_TAGS.extend([stem, f"{stem}_x", f"{stem}_z"])
    LOG_ITEM_TAGS.append(stem)
    LEAF_TAGS.extend([cap, f"{cap}_persistent"])
    LEAF_ITEM_TAGS.append(cap)
    PLANK_TAGS.append(planks)


def tint_liquid(src_name, dest_name, color):
    src = load(TEX / src_name).astype(np.float32)
    out = src.copy()
    a = src[:, :, 3]
    rgb = src[:, :, :3]
    liquid = a > 8
    tint = np.array(color, dtype=np.float32)
    lum = rgb.mean(axis=2, keepdims=True) / 180.0
    painted = np.clip(tint * (0.45 + lum * 0.8), 0, 255)
    out[liquid, :3] = painted[liquid]
    save(dest_name.replace(".png", ""), out.astype(np.uint8))


def write_potion(potion):
    pid = potion["id"]
    fluid = f"{pid}_potion"
    color = potion["color"]
    title = potion["title"]
    copy_recolor("awkward_potion", fluid, color, 0.92, lift=8)
    tint_liquid("awkward_potion_bottle.png", f"{fluid}_bottle.png", color)
    tint_liquid("splash_awkward_potion_bottle.png", f"splash_{fluid}_bottle.png", color)
    tint_liquid("awkward_potion_bucket.png", f"{fluid}_bucket.png", color)

    dump(
        ASSETS / "potions" / f"{pid}.json",
        {
            "id": pid,
            "name": f"{title} Potion",
            "fluid": fluid,
            "color": list(color),
            "duration": 0,
            "amplifier": 0,
            "splash": True,
            "effects": [],
        },
    )
    dump(
        ASSETS / "fluids" / f"{fluid}.json",
        {
            "id": fluid,
            "block": fluid,
            "flow_distance": potion["flow_distance"],
            "speed": potion["speed"],
            "dropoff_distance": 2,
            "infinite_source": False,
            "push_strength": 0.4,
            "effects": [],
            "contact_duration": 4.0,
        },
    )
    dump(
        ASSETS / "blocks" / f"{fluid}.json",
        {
            "id": fluid,
            "lang": f"block.{fluid}",
            "model": "cube",
            "render": "cutout",
            "solid": False,
            "opacity": 0.55,
            "hardness": 100.0,
            "tool": "none",
            "mining_level": 0,
            "properties": {"fluid": fluid, "level": 8, "potion": True},
            "textures": {"top": fluid, "side": fluid, "bottom": fluid},
            "creative": False,
        },
    )
    dump(
        ASSETS / "items" / f"{fluid}.json",
        {
            "id": fluid,
            "lang": f"block.{fluid}",
            "tab": [],
            "model": "block",
            "block": fluid,
            "max_stack": 64,
            "left": "none",
            "right": "place",
            "durability": 0,
            "mining_level": 0,
            "mining_speed": 1,
            "attack": 0,
            "food": 0,
        },
    )
    dump(
        ASSETS / "items" / f"{fluid}_bottle.json",
        {
            "id": f"{fluid}_bottle",
            "name": f"{title} Potion",
            "lang": f"item.{fluid}_bottle",
            "tab": ["potions"],
            "model": "flat",
            "texture": f"{fluid}_bottle",
            "max_stack": 16,
            "left": "none",
            "right": "use",
            "durability": 0,
            "mining_level": 0,
            "mining_speed": 1,
            "attack": 0,
            "food": 0,
        },
    )
    dump(
        ASSETS / "items" / f"splash_{fluid}_bottle.json",
        {
            "id": f"splash_{fluid}_bottle",
            "name": f"Splash {title} Potion",
            "lang": f"item.splash_{fluid}_bottle",
            "tab": ["potions"],
            "model": "flat",
            "texture": f"splash_{fluid}_bottle",
            "max_stack": 16,
            "left": "none",
            "right": "use",
            "durability": 0,
            "mining_level": 0,
            "mining_speed": 1,
            "attack": 0,
            "food": 0,
        },
    )
    dump(
        ASSETS / "items" / f"{fluid}_bucket.json",
        {
            "id": f"{fluid}_bucket",
            "name": f"{title} Potion Bucket",
            "lang": f"item.{fluid}_bucket",
            "tab": ["tools", "potions"],
            "model": "flat",
            "texture": f"{fluid}_bucket",
            "max_stack": 1,
            "left": "none",
            "right": "use",
            "durability": 0,
            "mining_level": 0,
            "mining_speed": 1,
            "attack": 1,
            "food": 0,
        },
    )
    dump(
        ASSETS / "recipes" / "crafting" / f"splash_{fluid}_from_bottle.json",
        {
            "id": f"splash_{fluid}_from_bottle",
            "type": "crafting_shapeless",
            "ingredients": [f"{fluid}_bottle", "sulfur"],
            "result": {"item": f"splash_{fluid}_bottle", "count": 1},
        },
    )
    dump(
        ASSETS / "recipes" / "brewing" / f"brew_{pid}.json",
        {
            "id": f"brew_{pid}",
            "type": "brewing",
            "ingredient": potion["ingredient"],
            "fluid": "water",
            "result_fluid": fluid,
            "cauldrons": ["#cauldrons"],
            "fire": ["*"],
            "heat_time": 8.0,
        },
    )
    LANG[f"block.{fluid}"] = f"{title} Potion"
    LANG[f"item.{fluid}_bottle"] = f"{title} Potion"
    LANG[f"item.splash_{fluid}_bottle"] = f"Splash {title} Potion"
    LANG[f"item.{fluid}_bucket"] = f"{title} Potion Bucket"
    POTION_FLUIDS.append(fluid)
    POTION_BLOCKS.append(fluid)


def write_awkward_from_shroom():
    dump(
        ASSETS / "recipes" / "brewing" / "brew_awkward_from_brown_shroom.json",
        {
            "id": "brew_awkward_from_brown_shroom",
            "type": "brewing",
            "ingredient": "brown_shroom",
            "fluid": "water",
            "result_fluid": "awkward_potion",
            "cauldrons": ["#cauldrons"],
            "fire": ["*"],
            "heat_time": 8.0,
        },
    )


def write_biomes():
    dump(
        ASSETS / "biomes" / "mushroom_isles.json",
        {
            "id": "mushroom_isles",
            "name": "Mushroom Isles",
            "variant_of": "ocean",
            "inland": False,
            "valid_spawn": False,
            "variant_noise": {
                "scale": 0.012,
                "octaves": 2,
                "seed_offset": 8127,
                "offset": [-41.6, 19.3],
                "threshold": 0.7,
                "above": True,
            },
            "island": {
                "shore": 0.08,
                "core": 0.16,
                "rise": 2,
                "crest": 5,
                "relief": 4,
                "relief_scale": 0.032,
                "edge": 62,
                "fade": 0.08,
                "beach": {
                    "surface": "sand",
                    "soil": "sand",
                    "subsoil": "sandstone",
                    "soil_depth": 3,
                    "subsoil_depth": 3,
                    "margin": 2,
                },
            },
            "surface": "mycelium",
            "soil": "dirt",
            "soil_depth": 3,
            "scale": 0.006,
            "octaves": 2,
            "seed_offset": 90,
            "ceiling": 0.3,
            "tree_chance": 0.05,
            "trees": ["brown_bolete", "red_toadstool", "ink_cap"],
            "decorations": [
                {"feature": "brown_shroom", "chance": 0.16},
                {"feature": "red_shroom", "chance": 0.12},
                {"feature": "ink_shroom", "chance": 0.08},
            ],
            "grass_color": "#8a6a98",
            "foliage_color": "#c45a48",
            "rainfall": 1.1,
        },
    )
    dump(
        ASSETS / "skylands" / "biomes" / "glowshroom_isle.json",
        {
            "id": "glowshroom_isle",
            "name": "Glowshroom Isle",
            "variant_of": "sky_meadow",
            "variant_noise": {
                "scale": 0.014,
                "octaves": 2,
                "seed_offset": 7741,
                "offset": [12.4, -9.8],
                "threshold": 0.68,
                "above": True,
            },
            "surface": "glow_mycelium",
            "soil": "holysoil",
            "soil_depth": 3,
            "scale": 0.006,
            "octaves": 2,
            "seed_offset": 190,
            "ceiling": 0.18,
            "tree_chance": 0.04,
            "trees": ["glowcap"],
            "decorations": [{"feature": "glow_shroom", "chance": 0.22}],
            "grass_color": "#6ee0c8",
            "foliage_color": "#9a6ad0",
            "rainfall": 0.8,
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
    add(ASSETS / "tags" / "blocks" / "soil.json", SOIL_TAGS)
    add(ASSETS / "tags" / "fluids" / "potions.json", POTION_FLUIDS)
    add(ASSETS / "tags" / "blocks" / "potions.json", POTION_BLOCKS)


def merge_lang():
    path = ASSETS / "lang" / "en.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(LANG)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def main():
    write_ground()
    for plant in PLANTS:
        write_plant(plant)
    for wood in WOODS:
        write_wood(wood)
    for potion in POTIONS:
        write_potion(potion)
    write_awkward_from_shroom()
    write_biomes()
    merge_tags()
    merge_lang()
    print("Wrote mushroom assets.")


if __name__ == "__main__":
    main()
