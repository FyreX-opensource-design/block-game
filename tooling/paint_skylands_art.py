#!/usr/bin/env python3
"""Paint skylands mob, ore, silk, and potion-bucket sprites."""

from pathlib import Path

import numpy as np

from server.images import read_png, write_png

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "assets" / "textures"


def save(rel, image):
    path = TEX / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    write_png(path, np.ascontiguousarray(image, dtype=np.uint8))


def blank(w, h):
    return np.zeros((h, w, 4), dtype=np.uint8)


def fill(img, x0, y0, x1, y1, rgba, noise=0, seed=0):
    x0, x1 = sorted((int(x0), int(x1)))
    y0, y1 = sorted((int(y0), int(y1)))
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(img.shape[1], x1)
    y1 = min(img.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return
    color = np.array(rgba, dtype=np.int16)
    patch = np.broadcast_to(color, (y1 - y0, x1 - x0, 4)).copy()
    if noise:
        rng = np.random.default_rng(seed + x0 * 17 + y0 * 31)
        delta = rng.integers(-noise, noise + 1, size=patch.shape[:2], dtype=np.int16)
        patch[:, :, :3] = np.clip(patch[:, :, :3] + delta[:, :, None], 0, 255)
    img[y0:y1, x0:x1] = patch.astype(np.uint8)


def pixel(img, x, y, rgba):
    if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
        img[y, x] = np.array(rgba, dtype=np.uint8)


def hue_shift_spider(src, magenta=True):
    img = src.astype(np.float32)
    rgb = img[:, :, :3]
    a = img[:, :, 3]
    lum = rgb[:, :, 0] * 0.3 + rgb[:, :, 1] * 0.5 + rgb[:, :, 2] * 0.2
    # Eyes stay bright.
    eyes = (rgb[:, :, 0] > 140) & (rgb[:, :, 1] < 80) & (a > 8)
    body = (a > 8) & ~eyes
    out = img.copy()
    # Dark purple hide with magenta abdomen highlights.
    purple = np.array([78.0, 22.0, 96.0])
    highlight = np.array([168.0, 48.0, 186.0])
    gold = np.array([232.0, 186.0, 64.0])
    t = np.clip(lum / 80.0, 0.0, 1.0)
    painted = purple * (1.0 - t[:, :, None]) + highlight * t[:, :, None]
    out[body, :3] = np.clip(painted[body], 0, 255)
    out[eyes, :3] = gold
    out[:, :, 3] = a
    return out.astype(np.uint8)


def _blit(dst, dx, dy, src, sx0, sy0, sx1, sy1):
    w = int(sx1 - sx0)
    h = int(sy1 - sy0)
    dst[dy : dy + h, dx : dx + w] = src[sy0:sy1, sx0:sx1]


def paint_winged_pig():
    """64x64 matching assets/mobs/winged_pig.lua UVs. Face copied from pig.png."""
    pig = read_png(TEX / "entity" / "pig.png")
    img = blank(64, 64)
    pink = tuple(int(v) for v in pig[12, 12])
    dark = tuple(int(v) for v in pig[12, 2])
    hoof = tuple(int(v) for v in pig[18, 10])
    wing = (248, 244, 236, 255)
    wing_edge = (232, 196, 208, 255)
    # Body: up/down 10x14, sides 10x8 / 14x8
    fill(img, 0, 0, 10, 14, pink, 5, 31)
    fill(img, 10, 0, 20, 14, dark, 4, 32)
    fill(img, 0, 14, 10, 22, pink, 5, 33)
    fill(img, 10, 14, 20, 22, pink, 5, 34)
    fill(img, 20, 14, 34, 22, dark, 4, 35)
    fill(img, 34, 14, 48, 22, dark, 4, 36)
    # Head: pig 64x32 head cube, packed at y=22.
    _blit(img, 0, 22, pig, 0, 8, 8, 16)
    _blit(img, 8, 22, pig, 8, 8, 16, 16)
    _blit(img, 16, 22, pig, 16, 8, 24, 16)
    _blit(img, 24, 22, pig, 24, 8, 32, 16)
    _blit(img, 32, 22, pig, 8, 0, 16, 8)
    _blit(img, 40, 22, pig, 16, 0, 24, 8)
    # Snout box 4x3x1
    _blit(img, 48, 16, pig, 17, 17, 21, 20)
    _blit(img, 52, 16, pig, 22, 17, 26, 20)
    _blit(img, 56, 16, pig, 16, 17, 17, 20)
    _blit(img, 57, 16, pig, 21, 17, 22, 20)
    _blit(img, 48, 19, pig, 17, 16, 21, 17)
    _blit(img, 52, 19, pig, 21, 16, 25, 17)
    # Wings: 8x4 sides, 8x5 up/down
    fill(img, 48, 0, 56, 4, wing, 3, 41)
    fill(img, 48, 4, 56, 8, wing, 3, 42)
    fill(img, 56, 0, 61, 4, wing_edge, 3, 43)
    fill(img, 56, 4, 61, 8, wing_edge, 3, 44)
    fill(img, 48, 8, 56, 13, wing, 4, 45)
    fill(img, 56, 8, 64, 13, wing, 4, 46)
    for x in range(48, 56, 2):
        pixel(img, x, 10, (210, 168, 186, 255))
    # Legs
    fill(img, 0, 32, 4, 36, pink, 2, 51)
    fill(img, 4, 32, 8, 36, pink, 2, 52)
    fill(img, 8, 32, 12, 36, dark, 2, 53)
    fill(img, 12, 32, 16, 36, dark, 2, 54)
    fill(img, 0, 36, 4, 40, pink, 1, 55)
    fill(img, 4, 36, 8, 40, hoof)
    return img


def paint_winged_cow():
    """64x64 matching assets/mobs/winged_cow.lua UVs."""
    img = blank(64, 64)
    hide = (126, 86, 58, 255)
    shade = (92, 62, 42, 255)
    muzzle = (236, 220, 196, 255)
    hoof = (48, 36, 28, 255)
    wing = (248, 244, 236, 255)
    wing_edge = (214, 196, 168, 255)
    fill(img, 0, 0, 60, 49, hide, 2, 70)
    # Body
    fill(img, 0, 0, 12, 18, hide, 5, 71)
    fill(img, 12, 0, 24, 18, shade, 4, 72)
    fill(img, 0, 18, 12, 28, hide, 5, 73)
    fill(img, 12, 18, 24, 28, hide, 5, 74)
    fill(img, 24, 18, 42, 28, shade, 4, 75)
    fill(img, 42, 18, 60, 28, shade, 4, 76)
    fill(img, 2, 2, 5, 6, muzzle, 1, 77)
    fill(img, 7, 8, 10, 12, muzzle, 1, 78)
    # Head
    fill(img, 0, 28, 8, 36, hide, 4, 81)
    fill(img, 8, 28, 16, 36, shade, 3, 82)
    fill(img, 16, 28, 22, 36, hide, 3, 83)
    fill(img, 22, 28, 28, 36, hide, 3, 84)
    fill(img, 28, 28, 36, 34, hide, 3, 85)
    fill(img, 36, 28, 44, 34, shade, 2, 86)
    pixel(img, 2, 31, (248, 244, 236, 255))
    pixel(img, 5, 31, (248, 244, 236, 255))
    pixel(img, 2, 32, (28, 20, 16, 255))
    pixel(img, 5, 32, (28, 20, 16, 255))
    fill(img, 3, 33, 5, 36, muzzle)
    pixel(img, 3, 34, (72, 48, 40, 255))
    pixel(img, 4, 34, (72, 48, 40, 255))
    # Horns on head up
    fill(img, 28, 28, 30, 30, (232, 224, 208, 255))
    fill(img, 34, 28, 36, 30, (232, 224, 208, 255))
    # Wings: 10x5 north/south, 6x5 east/west, 10x6 up/down
    fill(img, 48, 0, 58, 5, wing, 3, 91)
    fill(img, 48, 5, 58, 10, wing, 3, 92)
    fill(img, 58, 0, 64, 5, wing_edge, 3, 93)
    fill(img, 58, 5, 64, 10, wing_edge, 3, 94)
    fill(img, 48, 10, 58, 16, wing, 4, 95)
    fill(img, 48, 28, 58, 34, wing, 4, 96)
    for x in range(48, 58, 2):
        pixel(img, x, 12, (196, 176, 148, 255))
    # Legs
    fill(img, 0, 36, 4, 45, hide, 2, 94)
    fill(img, 4, 36, 8, 45, hide, 2, 95)
    fill(img, 8, 36, 12, 45, shade, 2, 96)
    fill(img, 12, 36, 16, 45, shade, 2, 97)
    fill(img, 0, 42, 4, 45, hoof)
    fill(img, 4, 42, 8, 45, hoof)
    fill(img, 0, 45, 4, 49, hide, 1, 98)
    fill(img, 4, 45, 8, 49, hoof)
    return img


def paint_cloud_spirit():
    img = blank(32, 32)
    cloud = (246, 250, 255, 255)
    shade = (198, 214, 232, 255)
    glow = (168, 210, 246, 255)
    fill(img, 8, 0, 16, 8, cloud, 6, 61)
    fill(img, 16, 0, 24, 8, shade, 5, 62)
    fill(img, 8, 8, 16, 16, cloud, 6, 63)
    fill(img, 16, 8, 24, 16, cloud, 5, 64)
    fill(img, 8, 16, 16, 24, shade, 5, 65)
    fill(img, 16, 16, 24, 24, glow, 5, 66)
    fill(img, 0, 16, 4, 21, cloud, 4, 67)
    fill(img, 4, 16, 6, 21, shade, 3, 68)
    fill(img, 0, 21, 4, 23, glow, 2, 69)
    fill(img, 24, 16, 28, 21, cloud, 4, 70)
    fill(img, 28, 16, 30, 21, shade, 3, 71)
    fill(img, 24, 21, 28, 23, glow, 2, 72)
    pixel(img, 11, 11, (48, 64, 88, 255))
    pixel(img, 14, 11, (48, 64, 88, 255))
    return img


def paint_silk():
    img = blank(16, 16)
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
        pixel(img, x, y, (196, 48, 168, 255))
    for x, y in shadow:
        pixel(img, x, y, (118, 28, 104, 255))
    for x, y in shine:
        pixel(img, x, y, (248, 186, 232, 255))
    pixel(img, 4, 1, (168, 72, 148, 255))
    pixel(img, 13, 14, (168, 72, 148, 255))
    return img


def paint_ores():
    holy_dir = TEX / "holystone"
    jobs = (
        ("amberite_ore", (214, 132, 28), (255, 214, 96)),
        ("zekalium_ore", (48, 176, 168), (186, 255, 236)),
        ("arcanium_ore", (132, 48, 196), (226, 156, 255)),
    )
    for i in range(1, 6):
        stone = read_png(holy_dir / f"holystone_var_{i}.png").astype(np.float32)
        for name, crystal, shine in jobs:
            out = stone.copy()
            rng = np.random.default_rng(i * 97 + sum(crystal))
            clusters = int(rng.integers(4, 7))
            for _ in range(clusters):
                cx = int(rng.integers(1, 15))
                cy = int(rng.integers(1, 15))
                for dx in range(-2, 3):
                    for dy in range(-2, 3):
                        x, y = cx + dx, cy + dy
                        if not (0 <= x < 16 and 0 <= y < 16):
                            continue
                        dist = dx * dx + dy * dy
                        if dist > 4 or rng.random() < 0.35 * dist:
                            continue
                        color = shine if dist <= 1 and rng.random() > 0.45 else crystal
                        jitter = rng.integers(-10, 11, size=3)
                        out[y, x, :3] = np.clip(np.array(color) + jitter, 0, 255)
            save(f"{name}/{name}_var_{i}.png", out.astype(np.uint8))


def paint_potion_buckets():
    water = read_png(TEX / "water_bucket.png").astype(np.float32)
    empty = read_png(TEX / "iron_bucket.png").astype(np.float32)
    rgb = water[:, :, :3]
    a = water[:, :, 3]
    # Liquid is the saturated blue that is not on the empty bucket.
    empty_a = empty[:, :, 3] > 8
    liquid = (a > 8) & ((rgb[:, :, 2] > rgb[:, :, 0] + 20) | ((rgb[:, :, 2] > 80) & (rgb[:, :, 0] < 90)))
    # Keep the iron rim from the empty bucket where both exist.
    colors = {
        "awkward_potion": (118, 58, 168),
        "poison_potion": (62, 148, 42),
        "swiftness_potion": (48, 158, 214),
        "strength_potion": (186, 42, 36),
        "healing_potion": (228, 48, 78),
        "fire_resistance_potion": (232, 122, 28),
        "weakness_potion": (96, 72, 96),
        "harming_potion": (132, 24, 48),
    }
    for fluid, rgb_t in colors.items():
        out = empty.copy()
        tint = np.array(rgb_t, dtype=np.float32)
        lum = rgb.mean(axis=2, keepdims=True) / 180.0
        painted = np.clip(tint * (0.45 + lum * 0.8), 0, 255)
        mask = liquid
        out[mask, :3] = painted[mask]
        out[mask, 3] = 255
        # Keep the metal where the empty bucket is opaque and not liquid.
        metal = empty_a & ~mask
        out[metal] = empty[metal]
        save(f"{fluid}_bucket.png", out.astype(np.uint8))


def main():
    save("entity/winged_pig.png", paint_winged_pig())
    save("entity/winged_cow.png", paint_winged_cow())
    save("entity/cloud_spirit.png", paint_cloud_spirit())
    spider = read_png(TEX / "entity" / "spider.png")
    save("entity/arcane_arachnid.png", hue_shift_spider(spider))
    save("magenta_silk.png", paint_silk())
    paint_ores()
    paint_potion_buckets()
    print("painted skylands art")


if __name__ == "__main__":
    main()
