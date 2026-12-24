#!/usr/bin/env python3
"""Paint structure-tool blocks and write their items, loot, and lang keys."""

import json
from pathlib import Path

import numpy as np

from server.images import write_png

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
TEX = ASSETS / "textures"


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def save(name, image):
    TEX.mkdir(parents=True, exist_ok=True)
    write_png(TEX / f"{name}.png", np.ascontiguousarray(image, dtype=np.uint8))


def cube(base, border, pattern=None, glyph=None, glyph_color=(255, 255, 255)):
    img = np.zeros((16, 16, 4), dtype=np.uint8)
    img[:, :] = (*base, 255)
    img[0, :] = (*border, 255)
    img[-1, :] = (*border, 255)
    img[:, 0] = (*border, 255)
    img[:, -1] = (*border, 255)
    if pattern == "grid":
        for i in range(16):
            if i % 4 == 0:
                img[i, :, :3] = np.clip(np.array(base) + 40, 0, 255)
                img[:, i, :3] = np.clip(np.array(base) + 40, 0, 255)
    if pattern == "noise":
        rng = np.random.default_rng(19)
        delta = rng.integers(-18, 19, size=(16, 16), dtype=np.int16)
        img[:, :, :3] = np.clip(img[:, :, :3].astype(np.int16) + delta[:, :, None], 0, 255)
    if glyph:
        for x, y in glyph:
            img[y, x, :3] = glyph_color
    img[:, :, 3] = 255
    return img


# Simple 5x5-ish letters centered on the 16x16 face.
S = ((5, 4), (6, 4), (7, 4), (8, 4), (9, 4), (5, 5), (5, 6), (6, 7), (7, 7), (8, 7), (9, 8), (9, 9), (5, 10), (6, 10), (7, 10), (8, 10), (9, 10), (5, 9))
J = ((5, 4), (6, 4), (7, 4), (8, 4), (9, 4), (7, 5), (7, 6), (7, 7), (7, 8), (7, 9), (5, 10), (6, 10), (7, 10), (5, 9))
D = ((5, 4), (6, 4), (7, 4), (8, 4), (5, 5), (9, 5), (5, 6), (9, 6), (5, 7), (9, 7), (5, 8), (9, 8), (5, 9), (9, 9), (5, 10), (6, 10), (7, 10), (8, 10))
V = ((5, 4), (9, 4), (5, 5), (9, 5), (5, 6), (9, 6), (6, 7), (8, 7), (6, 8), (8, 8), (7, 9), (7, 10))


def block_json(block_id, tab="machines", solid=True, opacity=1.0, render="opaque", hardness=1.5, model="cube", textures=None, properties=None):
    entry = {
        "id": block_id,
        "lang": f"block.{block_id}",
        "tab": tab,
        "model": model,
        "hardness": hardness,
        "tool": "pickaxe",
        "mining_level": 0,
        "loot_table": f"blocks/{block_id}",
        "sound": "stone",
        "solid": solid,
        "textures": textures or {"top": block_id, "side": block_id, "bottom": block_id},
    }
    if properties:
        entry["properties"] = properties
    if render != "opaque":
        entry["render"] = render
    if opacity != 1.0:
        entry["opacity"] = opacity
    if not solid:
        entry["solid"] = False
    dump(ASSETS / "blocks" / f"{block_id}.json", entry)


def item_json(block_id, tab="machines"):
    dump(
        ASSETS / "items" / f"{block_id}.json",
        {
            "id": block_id,
            "lang": f"block.{block_id}",
            "tab": tab,
            "model": "block",
            "block": block_id,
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


def loot_json(block_id):
    dump(
        ASSETS / "loot" / "blocks" / f"{block_id}.json",
        {"type": "block", "pools": [{"rolls": 1, "entries": [{"type": "item", "name": block_id, "count": 1}]}]},
    )


def main():
    arrow_up = (
        (7, 2), (8, 2),
        (6, 3), (7, 3), (8, 3), (9, 3),
        (5, 4), (6, 4), (7, 4), (8, 4), (9, 4), (10, 4),
        (4, 5), (5, 5), (10, 5), (11, 5),
        (7, 6), (8, 6),
        (7, 7), (8, 7),
        (7, 8), (8, 8),
        (7, 9), (8, 9),
        (7, 10), (8, 10),
        (7, 11), (8, 11),
        (6, 12), (7, 12), (8, 12), (9, 12),
    )
    save("structure_block", cube((32, 90, 96), (12, 28, 32), glyph=S, glyph_color=(210, 255, 255)))
    save("jigsaw_side", cube((92, 42, 118), (36, 12, 48), glyph=J, glyph_color=(210, 150, 230)))
    save("jigsaw_top", cube((72, 32, 96), (28, 8, 40), pattern="grid"))
    save("jigsaw_front", cube((118, 52, 148), (48, 16, 64), glyph=arrow_up, glyph_color=(255, 240, 120)))
    save("jigsaw", cube((92, 42, 118), (36, 12, 48), glyph=arrow_up, glyph_color=(255, 240, 120)))
    save("data_block", cube((168, 132, 36), (72, 52, 12), glyph=D, glyph_color=(255, 245, 180)))
    void = cube((186, 48, 186), (80, 16, 80), pattern="grid", glyph=V, glyph_color=(255, 210, 255))
    void[1:15, 1:15, 3] = 180
    save("structure_void", void)
    save("bedrock", cube((42, 42, 48), (18, 18, 22), pattern="noise"))

    for block_id, kwargs in (
        ("structure_block", {"tab": "machines", "hardness":  -1}),
        ("jigsaw", {"tab": "machines", "hardness": -1}),
        ("data_block", {"tab": "machines", "hardness": -1}),
        ("structure_void", {"tab": "machines", "solid": False, "render": "cutout", "opacity": 0.35, "hardness": 0.0}),
        ("bedrock", {"tab": "building", "hardness": 1000}),
    ):
        hardness = kwargs.get("hardness", 1.5)
        # JSON has no -1 unbreakable; survival mining uses a huge hardness instead.
        if hardness < 0:
            hardness = 50.0
        extra = {}
        if block_id == "jigsaw":
            extra = {
                "model": "orientable",
                "textures": {
                    "top": "jigsaw_top",
                    "bottom": "jigsaw_top",
                    "side": "jigsaw_side",
                    "front": "jigsaw_front",
                },
                "properties": {"rotation": "horizontal", "facing": "south"},
            }
        block_json(
            block_id,
            tab=kwargs.get("tab", "machines"),
            solid=kwargs.get("solid", True),
            opacity=kwargs.get("opacity", 1.0),
            render=kwargs.get("render", "opaque"),
            hardness=hardness,
            **extra,
        )
        item_json(block_id, tab=kwargs.get("tab", "machines"))
        loot_json(block_id)

    lang_path = ASSETS / "lang" / "en.json"
    lang = json.loads(lang_path.read_text(encoding="utf-8"))
    lang.update(
        {
            "block.structure_block": "Structure Block",
            "block.jigsaw": "Jigsaw Block",
            "block.data_block": "Data Block",
            "block.structure_void": "Structure Void",
            "block.bedrock": "Bedrock",
            "world_type.default": "Default",
            "world_type.superflat": "Superflat",
        }
    )
    lang_path.write_text(json.dumps(lang, indent=2) + "\n", encoding="utf-8")
    print("wrote structure blocks")


if __name__ == "__main__":
    main()
