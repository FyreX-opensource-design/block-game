#!/usr/bin/env python3
"""Create skylands ores, amberite torches, and zekalium/arcanium metal sets."""

import json
from pathlib import Path

from server.images import read_png, write_png
from tooling.generate_skylands_assets import copy_recolor, dump, item_block, load, save, LANG

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
TEX = ASSETS / "textures"


def material_item(item_id, title):
    dump(
        ASSETS / "items" / f"{item_id}.json",
        {
            "id": item_id,
            "lang": f"item.{item_id}",
            "tab": "materials",
            "model": "flat",
            "texture": item_id,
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
    LANG[f"item.{item_id}"] = title


def ore_block(ore_id, title, mining_level, palettes, hardness=3.0):
    dump(
        ASSETS / "blocks" / f"{ore_id}.json",
        {
            "id": ore_id,
            "lang": f"block.{ore_id}",
            "tab": ["natural"],
            "model": "cube",
            "hardness": hardness,
            "tool": "pickaxe",
            "mining_level": mining_level,
            "loot_table": f"blocks/{ore_id}",
            "sound": "stone",
            "textures": palettes[0],
            "palettes": palettes,
        },
    )
    item_block(ore_id, tab=["natural"])
    LANG[f"block.{ore_id}"] = title


def ore_palettes(source_dir, dest_id, tint, amount=0.62):
    dest_dir = TEX / dest_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    palettes = []
    for i in range(1, 6):
        dest = f"{dest_id}/{dest_id}_var_{i}"
        copy_recolor(f"{source_dir}/{source_dir}_var_{i}", dest, tint, amount)
        palettes.append({"top": dest, "side": dest, "bottom": dest})
    return palettes


def write_ore_def(ore_id, block, min_y, max_y, threshold, seed_offset, vein):
    dump(
        ASSETS / "ores" / "skylands" / f"{ore_id}.json",
        {
            "id": ore_id,
            "block": block,
            "target": "holystone",
            "min_y": min_y,
            "max_y": max_y,
            "scale": 0.14,
            "threshold": threshold,
            "octaves": 2,
            "seed_offset": seed_offset,
            "max_vein_size": vein,
            "enabled": True,
        },
    )


def write_amberite():
    palettes = ore_palettes("coal_ore", "amberite_ore", (214, 156, 42), 0.58)
    ore_block("amberite_ore", "Amberite Ore", 1, palettes, hardness=3.0)
    dump(
        ASSETS / "loot" / "blocks" / "amberite_ore.json",
        {
            "type": "block",
            "pools": [
                {
                    "rolls": 1,
                    "entries": [
                        {
                            "type": "item",
                            "name": "amberite",
                            "count": 1,
                            "conditions": [
                                {"condition": "match_tool", "tool": "pickaxe", "min_level": 1}
                            ],
                        }
                    ],
                }
            ],
        },
    )
    copy_recolor("coal", "amberite", (232, 176, 48), 0.78, lift=8)
    material_item("amberite", "Amberite")
    dump(
        ASSETS / "fuels" / "amberite.json",
        {"item": "amberite", "burn_time": 80.0, "fuel_set": "amberite"},
    )
    write_ore_def("amberite", "amberite_ore", 72, 188, 0.60, 901, 16)

    copy_recolor("torch", "amberite_torch", (255, 214, 64), 0.72, lift=18)
    dump(
        ASSETS / "blocks" / "amberite_torch.json",
        {
            "id": "amberite_torch",
            "lang": "block.amberite_torch",
            "tab": ["building", "tools"],
            "model": "torch",
            "render": "cutout",
            "solid": False,
            "hardness": 0.0,
            "tool": "none",
            "mining_level": 0,
            "fluid_breakable": True,
            "light": {"r": 15, "g": 13, "b": 3, "uv": 0, "ir": 14},
            "properties": {"torch": True, "tags": ["torches"]},
            "textures": {"torch": "amberite_torch"},
        },
    )
    dump(
        ASSETS / "items" / "amberite_torch.json",
        {
            "id": "amberite_torch",
            "lang": "block.amberite_torch",
            "tab": ["building", "tools"],
            "model": "flat",
            "block": "amberite_torch",
            "texture": "amberite_torch",
            "max_stack": 64,
            "left": "break",
            "right": "place",
            "durability": 0,
            "mining_level": 0,
            "mining_speed": 1,
            "attack": 1,
            "food": 0,
        },
    )
    dump(
        ASSETS / "loot" / "blocks" / "amberite_torch.json",
        {
            "type": "block",
            "pools": [{"rolls": 1, "entries": [{"type": "item", "name": "amberite_torch", "count": 1}]}],
        },
    )
    dump(
        ASSETS / "recipes" / "crafting" / "amberite_torch.json",
        {
            "id": "amberite_torch",
            "type": "crafting_shaped",
            "pattern": ["C", "S"],
            "key": {"C": "amberite", "S": "#sticks"},
            "result": {"item": "amberite_torch", "count": 4},
        },
    )
    LANG["block.amberite_torch"] = "Amberite Torch"


def write_metal(metal):
    mid = metal["id"]
    title = metal["title"]
    tint = metal["tint"]
    ore = f"{mid}_ore"
    raw = f"raw_{mid}"
    ingot = f"{mid}_ingot"
    palettes = ore_palettes("iron_ore", ore, tint, 0.62)
    ore_block(ore, f"{title} Ore", metal["ore_level"], palettes, hardness=3.0 + metal["ore_level"] * 0.2)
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
    write_ore_def(mid, ore, metal["min_y"], metal["max_y"], metal["threshold"], metal["seed_offset"], metal["vein"])

    copy_recolor("raw_iron", raw, tint, 0.78)
    copy_recolor("iron_ingot", ingot, tint, 0.80)
    copy_recolor("iron_block", f"{mid}_block", tint, 0.78)
    material_item(raw, f"Raw {title}")
    material_item(ingot, f"{title} Ingot")

    dump(
        ASSETS / "blocks" / f"{mid}_block.json",
        {
            "id": f"{mid}_block",
            "lang": f"block.{mid}_block",
            "tab": ["building", "materials"],
            "model": "cube",
            "hardness": 5.0,
            "tool": "pickaxe",
            "mining_level": 2,
            "loot_table": f"blocks/{mid}_block",
            "sound": "stone",
            "textures": {"top": f"{mid}_block", "side": f"{mid}_block", "bottom": f"{mid}_block"},
        },
    )
    item_block(f"{mid}_block", tab=["building", "materials"])
    dump(
        ASSETS / "loot" / "blocks" / f"{mid}_block.json",
        {
            "type": "block",
            "pools": [
                {
                    "rolls": 1,
                    "entries": [
                        {
                            "type": "item",
                            "name": f"{mid}_block",
                            "count": 1,
                            "conditions": [
                                {"condition": "match_tool", "tool": "pickaxe", "min_level": 2}
                            ],
                        }
                    ],
                }
            ],
        },
    )
    LANG[f"block.{mid}_block"] = f"{title} Block"
    dump(
        ASSETS / "recipes" / "crafting" / f"{mid}_block_from_ingots.json",
        {
            "id": f"{mid}_block_from_ingots",
            "type": "crafting_shaped",
            "pattern": ["###", "###", "###"],
            "key": {"#": ingot},
            "result": {"item": f"{mid}_block", "count": 1},
        },
    )
    dump(
        ASSETS / "recipes" / "crafting" / f"{mid}_ingots_from_block.json",
        {
            "id": f"{mid}_ingots_from_block",
            "type": "crafting_shapeless",
            "ingredients": [f"{mid}_block"],
            "result": {"item": ingot, "count": 9},
        },
    )

    cook = metal["cook"]
    folder = "blasting" if cook == "blasting" else "smelting"
    for ingredient, suffix in ((raw, raw), (ore, ore)):
        recipe_id = f"{ingot}_from_{cook}_{suffix}"
        dump(
            ASSETS / "recipes" / folder / f"{recipe_id}.json",
            {
                "id": recipe_id,
                "type": cook,
                "ingredient": ingredient,
                "result": {"item": ingot, "count": 1},
                "cookingtime": 10.0,
                "experience": 0.7,
            },
        )
    if cook == "smelting":
        for ingredient, suffix in ((raw, raw), (ore, ore)):
            recipe_id = f"{ingot}_from_blasting_{suffix}"
            dump(
                ASSETS / "recipes" / "blasting" / f"{recipe_id}.json",
                {
                    "id": recipe_id,
                    "type": "blasting",
                    "ingredient": ingredient,
                    "result": {"item": ingot, "count": 1},
                    "cookingtime": 10.0,
                    "experience": 0.7,
                },
            )

    tools = (
        ("pickaxe", ["###", " X ", " X "], None, metal["pick_attack"], 0.9, "mine"),
        ("axe", ["##", "#X", " X"], ["##", "X#", "X "], metal["axe_attack"], 1.1, "mine"),
        ("shovel", ["#", "X", "X"], None, metal["shovel_attack"], 1.2, "mine"),
        ("hoe", ["##", " X", " X"], ["##", "X ", "X "], metal["hoe_attack"], 1.2, "mine"),
        ("sword", ["#", "#", "X"], None, metal["sword_attack"], 1.4, "attack"),
    )
    for tool, pattern, mirror, attack, attack_speed, left in tools:
        tid = f"{mid}_{tool}"
        copy_recolor(f"iron_{tool}", tid, tint, 0.78)
        entry = {
            "id": tid,
            "lang": f"item.{tid}",
            "tab": "tools",
            "model": "flat",
            "texture": tid,
            "tool": tool,
            "max_stack": 1,
            "left": left,
            "right": "none",
            "durability": metal["durability"],
            "mining_level": 0 if tool == "sword" else metal["tool_level"],
            "mining_speed": 1.0 if tool == "sword" else metal["speed"],
            "attack": attack,
            "attack_speed": attack_speed,
            "reach": 6.0,
            "attack_reach": 3.5,
            "food": 0,
            "repair": ingot,
        }
        if metal.get("undead_scale"):
            entry["undead_attack"] = round(attack * metal["undead_scale"], 2)
            entry["living_attack"] = round(attack * metal["living_scale"], 2)
        dump(ASSETS / "items" / f"{tid}.json", entry)
        LANG[f"item.{tid}"] = f"{title} {tool.title()}"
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


def merge_tags():
    for path in (
        ASSETS / "tags" / "blocks" / "torches.json",
        ASSETS / "tags" / "items" / "torches.json",
    ):
        data = json.loads(path.read_text(encoding="utf-8"))
        values = list(data.get("values") or [])
        if "amberite_torch" not in values:
            values.append("amberite_torch")
        data["values"] = values
        dump(path, data)
    axes = ASSETS / "tags" / "items" / "axes.json"
    data = json.loads(axes.read_text(encoding="utf-8"))
    values = list(data.get("values") or [])
    for axe in ("zekalium_axe", "arcanium_axe"):
        if axe not in values:
            values.append(axe)
    data["values"] = values
    dump(axes, data)


def merge_lang():
    path = ASSETS / "lang" / "en.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(LANG)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def retint_holy_soil():
    copy_recolor("dirt", "holysoil", (96, 142, 198), 0.92, lift=8)
    copy_recolor("grass_side", "holygrass_side", (108, 150, 176), 0.78, lift=8)
    soil = load(TEX / "holysoil.png")
    side = load(TEX / "holygrass_side.png")
    side[5:] = soil[5:]
    save("holygrass_side", side)


METALS = (
    {
        "id": "zekalium",
        "title": "Zekalium",
        "tint": (92, 168, 156),
        "ore_level": 3,
        "tool_level": 4,
        "speed": 7.0,
        "durability": 250,
        "pick_attack": 5.0,
        "axe_attack": 7.0,
        "shovel_attack": 5.0,
        "hoe_attack": 5.0,
        "sword_attack": 7.0,
        "undead_scale": 1.45,
        "living_scale": 0.7,
        "min_y": 72,
        "max_y": 176,
        "threshold": 0.66,
        "seed_offset": 917,
        "vein": 8,
        "cook": "smelting",
    },
    {
        "id": "arcanium",
        "title": "Arcanium",
        "tint": (156, 92, 206),
        "ore_level": 4,
        "tool_level": 5,
        "speed": 8.0,
        "durability": 320,
        "pick_attack": 5.5,
        "axe_attack": 7.5,
        "shovel_attack": 5.5,
        "hoe_attack": 5.5,
        "sword_attack": 8.0,
        "min_y": 72,
        "max_y": 160,
        "threshold": 0.72,
        "seed_offset": 933,
        "vein": 6,
        "cook": "blasting",
    },
)


def main():
    retint_holy_soil()
    write_amberite()
    for metal in METALS:
        write_metal(metal)
    merge_tags()
    merge_lang()
    print("Wrote skylands ores.")


if __name__ == "__main__":
    main()
