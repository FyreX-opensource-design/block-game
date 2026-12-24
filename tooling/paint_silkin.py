#!/usr/bin/env python3
"""Paint Silkin entity sheet and silkin silk item."""

from pathlib import Path

import numpy as np

from server.images import write_png
from server.mobs import MOBS

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "assets" / "textures"
OUT = TEX / "entity" / "silkin.png"

OLIVE = (72, 92, 48, 255)
OLIVE_DARK = (48, 64, 32, 255)
OLIVE_BELLY = (86, 102, 54, 255)
OLIVE_SNOUT = (96, 114, 62, 255)
LEG = (36, 42, 28, 255)
EYE_WELL = (16, 8, 12, 255)
EYE = (186, 36, 32, 255)
GLAND = (58, 70, 40, 255)
GLAND_HOLE = (32, 24, 22, 255)
COCOON = (214, 196, 148, 255)
COCOON_DARK = (168, 148, 104, 255)
NOSTRIL = (28, 22, 18, 255)


def fill(img, u0, v0, u1, v1, rgba, noise=6, seed=0):
    u0, u1 = sorted((int(u0), int(u1)))
    v0, v1 = sorted((int(v0), int(v1)))
    u0 = max(0, u0)
    v0 = max(0, v0)
    u1 = min(img.shape[1], u1)
    v1 = min(img.shape[0], v1)
    if u1 <= u0 or v1 <= v0:
        return
    color = np.array(rgba, dtype=np.int16)
    patch = np.broadcast_to(color, (v1 - v0, u1 - u0, 4)).copy()
    rng = np.random.default_rng(seed + u0 * 17 + v0 * 31)
    delta = rng.integers(-noise, noise + 1, size=patch.shape[:2], dtype=np.int16)
    patch[:, :, :3] = np.clip(patch[:, :, :3] + delta[:, :, None], 0, 255)
    img[v0:v1, u0:u1] = patch.astype(np.uint8)


def color_for(name):
    if name == "spinneret":
        return GLAND, 3
    if name in ("eyes_l", "eyes_r", "eyes"):
        return EYE_WELL, 1
    if name.startswith("arm_"):
        return LEG, 5
    if name in ("base", "hind"):
        return OLIVE_BELLY, 8
    if str(name).startswith("tail"):
        return OLIVE_DARK, 6
    if name == "snout":
        return OLIVE_SNOUT, 4
    if name == "cocoon":
        return COCOON, 5
    if name == "head":
        return OLIVE, 5
    return OLIVE, 6


def _dots(img, part, face="north"):
    u0, v0, u1, v1 = (int(v) for v in part["uv"][face])
    cols = np.linspace(u0 + 1, max(u0 + 1, u1 - 2), 2).astype(int)
    rows = np.linspace(v0 + 1, max(v0 + 1, v1 - 2), 2).astype(int)
    for x in cols:
        for y in rows:
            if v0 <= y < v1 and u0 <= x < u1:
                img[y, x] = EYE


def paint_entity():
    spec = MOBS["silkin"]
    width, height = (int(v) for v in spec.model.texture_size)
    img = np.zeros((height, width, 4), dtype=np.uint8)
    fill(img, 0, 0, width, height, OLIVE_DARK, noise=4, seed=1)
    for part in spec.model.parts:
        rgba, noise = color_for(part["name"])
        for face, uv in part["uv"].items():
            fill(img, uv[0], uv[1], uv[2], uv[3], rgba, noise=noise, seed=hash((part["name"], face)) & 0xFFFF)
    by_name = {part["name"]: part for part in spec.model.parts}
    for name in ("eyes_l", "eyes_r"):
        if name not in by_name:
            continue
        _dots(img, by_name[name], "north")
        outer = "east" if name.endswith("_l") else "west"
        _dots(img, by_name[name], outer)
    snout = by_name.get("snout")
    if snout is not None:
        u0, v0, u1, v1 = (int(v) for v in snout["uv"]["north"])
        mid = (u0 + u1) // 2
        y = v1 - 2
        if v0 <= y < v1:
            if u0 + 1 < u1:
                img[y, u0 + 1] = NOSTRIL
            if mid + 1 < u1:
                img[y, min(u1 - 1, mid + 1)] = NOSTRIL
    spin = by_name.get("spinneret")
    if spin is not None:
        u0, v0, u1, v1 = (int(v) for v in spin["uv"]["south"])
        cx, cy = (u0 + u1) // 2, (v0 + v1) // 2
        if v0 <= cy < v1 and u0 <= cx < u1:
            img[cy, cx] = GLAND_HOLE
    cocoon = by_name.get("cocoon")
    if cocoon is not None:
        for face in ("north", "east"):
            u0, v0, u1, v1 = (int(v) for v in cocoon["uv"][face])
            fill(img, u0, v0 + (v1 - v0) // 3, u1, v0 + (v1 - v0) // 3 + 1, COCOON_DARK, noise=0, seed=0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    write_png(OUT, img)
    return img


def paint_silk_item():
    img = np.zeros((16, 16, 4), dtype=np.uint8)
    strand = (
        (3, 2), (4, 2), (5, 3), (6, 3), (7, 4), (8, 4), (9, 5),
        (10, 6), (11, 7), (11, 8), (12, 9), (12, 10), (13, 11), (13, 12),
        (4, 3), (5, 4), (6, 5), (7, 5), (8, 6), (9, 7), (10, 8),
        (10, 9), (11, 10), (11, 11), (12, 12), (12, 13),
    )
    shadow = (
        (3, 3), (4, 4), (5, 5), (6, 6), (7, 6), (8, 7), (9, 8),
        (10, 10), (11, 12), (12, 14), (13, 13),
    )
    shine = ((5, 2), (7, 4), (9, 5), (11, 7), (12, 10), (6, 4), (8, 5))
    for x, y in strand:
        img[y, x] = (210, 188, 128, 255)
    for x, y in shadow:
        img[y, x] = (140, 118, 72, 255)
    for x, y in shine:
        img[y, x] = (244, 230, 186, 255)
    img[1, 4] = (186, 164, 110, 255)
    img[14, 13] = (186, 164, 110, 255)
    write_png(TEX / "silkin_silk.png", img)


def paint():
    paint_entity()
    paint_silk_item()
    return OUT


if __name__ == "__main__":
    paint()
    print(OUT)
    print(TEX / "silkin_silk.png")
