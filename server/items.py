import json
import re

import numpy as np

from server.blocks import ASSETS, BLOCKS, BY_INDEX, TABS, _block_name, _load_lang
from server.icons import ICON_SIZE, render_block_icon, render_flat_icon, render_model_icon
from server.images import read_png

_ID = re.compile(r"[a-z0-9_]+")
ACTIONS = ("none", "break", "place", "use", "mine", "eat", "attack")


def _parse_item_damage_types(entry):
    """Tuples of (type_id, share). Shares are 0-1 and total at most 1."""
    raw = entry.get("damage_types", entry.get("damage_shares"))
    rows = []
    if isinstance(raw, dict):
        for type_id, share in raw.items():
            rows.append((str(type_id).strip().lower(), share))
    elif isinstance(raw, (list, tuple)):
        for part in raw:
            if isinstance(part, str):
                rows.append((part.strip().lower(), 1.0))
            elif isinstance(part, dict) and (part.get("id") or part.get("type")):
                rows.append(
                    (
                        str(part.get("id") or part.get("type")).strip().lower(),
                        part.get("share", part.get("percent", part.get("amount", 1.0))),
                    )
                )
    elif entry.get("damage_type"):
        rows.append((str(entry.get("damage_type")).strip().lower(), 1.0))
    parsed = []
    as_percent = False
    for type_id, share in rows:
        if not type_id:
            continue
        try:
            value = float(share)
        except (TypeError, ValueError):
            continue
        if value > 1.0:
            as_percent = True
        parsed.append([type_id, value])
    if as_percent:
        for row in parsed:
            row[1] = row[1] / 100.0
    total = sum(max(0.0, row[1]) for row in parsed)
    cleaned = []
    for type_id, value in parsed:
        share = max(0.0, float(value))
        if share <= 0:
            continue
        if total > 1.0:
            share = share / total
        cleaned.append((type_id, min(1.0, share)))
    if not cleaned:
        return ()
    capped = 0.0
    out = []
    for type_id, share in cleaned:
        if capped >= 1.0:
            break
        share = min(share, 1.0 - capped)
        out.append((type_id, share))
        capped += share
    return tuple(out)


class Item:
    def __init__(
        self,
        item_id,
        name,
        model,
        block,
        texture,
        max_stack,
        left,
        right,
        durability,
        mining_level,
        mining_speed,
        attack,
        food,
        repair,
        tabs,
        tool=None,
        saturation=None,
        attack_speed=1.0,
        reach=6.0,
        attack_reach=3.5,
        damage_type=None,
        damage_types=(),
    ):
        self.id = item_id
        self.name = name
        self.model = model
        self.block = block
        self.texture = texture
        self.max_stack = max_stack
        self.left = left
        self.right = right
        self.durability = durability
        self.mining_level = mining_level
        self.mining_speed = mining_speed
        self.attack = attack
        self.food = food
        self.saturation = float(saturation) if saturation is not None else round(float(food) * 0.6, 1)
        self.repair = repair
        self.tabs = tabs
        self.tool = str(tool).lower() if tool and tool != "none" else None
        # attack_speed: attacks per second while holding this item.
        self.attack_speed = float(attack_speed)
        # reach: block targeting distance for aim rays.
        self.reach = float(reach)
        # attack_reach: entity attack distance (melee).
        self.attack_reach = float(attack_reach)
        self.damage_type = str(damage_type).lower() if damage_type else ""
        self.damage_types = tuple(damage_types or ())
        self.book = None
        self.icon = (0.0, 0.0, 1.0, 1.0)


def canonical_item(value):
    from server.blocks import BLOCKS, canonical_id

    if value is None or value == "" or value == "air":
        return ""
    if isinstance(value, dict):
        value = value.get("id", "")
    if isinstance(value, str) and value in ITEMS:
        return value
    block_id = canonical_id(value)
    if block_id:
        block = BLOCKS.get(block_id)
        if block and getattr(block, "base_id", None) and block.base_id in ITEMS:
            return block.base_id
        if block_id in ITEMS:
            return block_id
    return ""


def stack_limit(item_id):
    item = ITEMS.get(item_id)
    if item is None:
        return 64
    return item.max_stack


def creative_items(tab_id):
    ordered = []
    seen = set()
    for block in BY_INDEX:
        if block is None or block.id in seen:
            continue
        item = ITEMS.get(block.id)
        if item is not None and tab_id in item.tabs:
            seen.add(block.id)
            ordered.append(block.id)
    extras = sorted(
        item.id
        for item in ITEMS.values()
        if not item.block and tab_id in item.tabs and item.id not in seen
    )
    # Seeds and other items that place a block under a different id.
    placed = sorted(
        item.id
        for item in ITEMS.values()
        if item.block and item.id != item.block and tab_id in item.tabs and item.id not in seen
    )
    return tuple(ordered + extras + placed)


def _load_items():
    folder = ASSETS / "items"
    paths = sorted(folder.glob("*.json"))
    if not paths:
        raise FileNotFoundError(folder)
    lang = _load_lang()
    tab_ids = {tab.id for tab in TABS if tab.screen == "blocks"}
    prepared = []
    seen = set()
    for path in paths:
        entry = json.loads(path.read_text())
        item_id = str(entry.get("id", ""))
        if path.stem != item_id or _ID.fullmatch(item_id) is None:
            raise ValueError(f"{path.name} must be named {item_id}.json")
        if item_id in seen:
            raise ValueError(f"duplicate item {item_id}")
        seen.add(item_id)
        prepared.append((entry, _block_name(entry, lang)))
    from server.crop_data import item_entries

    for entry in item_entries():
        item_id = str(entry.get("id", ""))
        if item_id in seen:
            continue
        if _ID.fullmatch(item_id) is None:
            raise ValueError(f"item id {item_id!r} must be a lowercase name")
        seen.add(item_id)
        prepared.append((entry, _block_name(entry, lang)))
    items = {}
    pictures = {}
    for entry, name in prepared:
        item = _item_from_entry(entry, name, tab_ids)
        items[item.id] = item
        pictures[item.id] = _picture(entry, item)
    missing = [block_id for block_id in BLOCKS if block_id not in items and not getattr(BLOCKS[block_id], "is_variant", False)]
    if missing:
        raise ValueError(f"{missing[0]} needs an item definition")
    for entry, _name in prepared:
        repair = str(entry.get("repair", ""))
        if repair and repair not in items:
            raise ValueError(f"{entry['id']} repairs with unknown item {repair}")
    for tab in TABS:
        if tab.icon and tab.icon not in items:
            raise ValueError(f"{tab.id} icon is not an item")
    atlas, rects = _pack(pictures, [str(entry["id"]) for entry, _name in prepared])
    for item_id, rect in rects.items():
        items[item_id].icon = rect
    return items, atlas


def _item_from_entry(entry, name, tab_ids):
    item_id = str(entry["id"])
    model = str(entry.get("model", "flat"))
    if model not in ("block", "flat", "axes"):
        raise ValueError(f"{item_id} model must be block, flat, or axes")
    block = str(entry.get("block", ""))
    if block and block not in BLOCKS:
        raise ValueError(f"{item_id} block {block} does not exist")
    if model == "block" and not block:
        raise ValueError(f"{item_id} needs a block")
    texture = str(entry.get("texture", ""))
    if model in ("flat", "axes") and not texture:
        raise ValueError(f"{item_id} needs a texture")
    if texture and not (ASSETS / "textures" / f"{texture}.png").is_file():
        raise ValueError(f"{item_id} texture {texture} was not found")
    left = str(entry.get("left", "none"))
    right = str(entry.get("right", "none"))
    if left not in ACTIONS or right not in ACTIONS:
        raise ValueError(f"{item_id} click action must be one of {', '.join(ACTIONS)}")
    if right == "place" and not block:
        raise ValueError(f"{item_id} places a block")
    max_stack = _whole(entry.get("max_stack", 64), item_id, "max_stack")
    durability = _whole(entry.get("durability", 0), item_id, "durability")
    mining_level = _whole(entry.get("mining_level", 0), item_id, "mining_level")
    if max_stack < 1 or durability < 0 or mining_level < 0:
        raise ValueError(f"{item_id} stack, durability, and mining level must stay positive")
    mining_speed = _number(entry.get("mining_speed", 1), item_id, "mining_speed")
    attack = _number(entry.get("attack", 1), item_id, "attack")
    attack_speed = _number(entry.get("attack_speed", 1.0), item_id, "attack_speed")
    reach = _number(entry.get("reach", 6.0), item_id, "reach")
    attack_reach = _number(entry.get("attack_reach", 3.5), item_id, "attack_reach")
    food = _whole(entry.get("food", 0), item_id, "food")
    if (
        mining_speed <= 0
        or attack < 0
        or food < 0
        or attack_speed <= 0
        or reach <= 0
        or attack_reach <= 0
    ):
        raise ValueError(f"{item_id} speed, attack, and reach must stay usable")
    raw_tabs = entry.get("tab", [])
    if isinstance(raw_tabs, str):
        raw_tabs = [raw_tabs]
    tabs = []
    for tab_id in raw_tabs:
        if tab_id not in tab_ids:
            raise ValueError(f"{item_id} tab {tab_id} is not a creative tab")
        if tab_id not in tabs:
            tabs.append(str(tab_id))
    tool = entry.get("tool")
    if not tool:
        if "pickaxe" in item_id:
            tool = "pickaxe"
        elif "axe" in item_id:
            tool = "axe"
        elif "shovel" in item_id:
            tool = "shovel"
        elif "hoe" in item_id:
            tool = "hoe"
    item = Item(
        item_id,
        name,
        model,
        block,
        texture,
        max_stack,
        left,
        right,
        durability,
        mining_level,
        mining_speed,
        attack,
        food,
        str(entry.get("repair", "")),
        tuple(tabs),
        tool=tool,
        saturation=entry.get("saturation"),
        attack_speed=attack_speed,
        reach=reach,
        attack_reach=attack_reach,
        damage_type=entry.get("damage_type"),
        damage_types=_parse_item_damage_types(entry),
    )
    book = entry.get("book")
    if book not in (None, ""):
        from server.books import BOOKS

        if not isinstance(book, str) or book not in BOOKS:
            raise ValueError(f"{item_id} book {book!r} is not a written book")
        item.book = book
    return item


def _picture(entry, item):
    if item.model in ("flat", "axes"):
        return render_flat_icon(read_png(ASSETS / "textures" / f"{item.texture}.png"))
    block_path = ASSETS / "blocks" / f"{item.block}.json"
    if not block_path.is_file():
        block = BLOCKS.get(item.block)
        if block and getattr(block, "base_id", None):
            block_path = ASSETS / "blocks" / f"{block.base_id}.json"
    block_entry = json.loads(block_path.read_text()) if block_path.is_file() else {}
    textures = block_entry.get("textures", {})

    # Check for custom model (e.g. fence_inventory, or non-cube block models)
    model_name = entry.get("item_model")
    if not model_name:
        if block_entry.get("type") == "fence" or block_entry.get("model") == "fence_post":
            model_name = "fence_inventory"
        elif block_entry.get("type") == "wall" or block_entry.get("model") == "wall_post" or "wall" in entry.get("id", ""):
            model_name = "wall_inventory"
        elif block_entry.get("model") and block_entry["model"] not in ("cube", "orientable") and block_entry.get("type") != "slab":
            model_name = block_entry["model"]

    if model_name:
        model_path = ASSETS / "models" / f"{model_name}.json"
        if model_path.is_file():
            model_doc = json.loads(model_path.read_text())
            elements = model_doc.get("elements", [])
            if elements:
                loaded_textures = {}
                default_tex = None
                for k, v in textures.items():
                    tex_file = ASSETS / "textures" / f"{v}.png"
                    if tex_file.is_file():
                        tex_img = read_png(tex_file)
                        loaded_textures[k] = tex_img
                        if default_tex is None or k in ("texture", "side", "top"):
                            default_tex = tex_img
                if default_tex is None and item.texture:
                    tex_file = ASSETS / "textures" / f"{item.texture}.png"
                    if tex_file.is_file():
                        default_tex = read_png(tex_file)
                if default_tex is not None:
                    return render_model_icon(elements, loaded_textures, default_texture=default_tex)

    def _find_tex_name(*candidates):
        for name in candidates:
            if name and (ASSETS / "textures" / f"{name}.png").is_file():
                return name
        return None

    top_name = _find_tex_name(
        textures.get("top"),
        textures.get("up"),
        textures.get("side"),
        textures.get("texture"),
        item.texture,
        item.id,
    )
    if not top_name:
        for val in textures.values():
            if _find_tex_name(val):
                top_name = val
                break

    south_name = (
        _find_tex_name(
            textures.get("south"),
            textures.get("front"),
            textures.get("side"),
            textures.get("texture"),
            textures.get("north"),
            textures.get("west"),
            textures.get("east"),
            top_name,
        )
        or top_name
    )
    east_name = (
        _find_tex_name(
            textures.get("east"),
            textures.get("right"),
            textures.get("side"),
            textures.get("texture"),
            textures.get("west"),
            south_name,
        )
        or south_name
    )

    top_name = top_name or item.texture or item.id
    south_name = south_name or top_name
    east_name = east_name or south_name

    top_img = read_png(ASSETS / "textures" / f"{top_name}.png")
    south_img = read_png(ASSETS / "textures" / f"{south_name}.png")
    east_img = read_png(ASSETS / "textures" / f"{east_name}.png")

    is_slab = (
        block_entry.get("type") == "slab"
        or "slab" in block_entry.get("model", "")
        or "slab" in getattr(item, "id", "")
    )
    height_scale = 0.5 if is_slab else 1.0
    return render_block_icon(
        top_img,
        south_img,
        side_east=east_img,
        height_scale=height_scale,
    )


def _pack(pictures, order):
    tile = ICON_SIZE
    columns = min(16, len(order))
    rows = (len(order) + columns - 1) // columns
    atlas = np.zeros((rows * tile, columns * tile, 4), dtype=np.uint8)
    rects = {}
    for index, item_id in enumerate(order):
        column = index % columns
        row = index // columns
        x0 = column * tile
        y0 = row * tile
        atlas[y0 : y0 + tile, x0 : x0 + tile] = np.flipud(pictures[item_id])
        rects[item_id] = (
            (x0 + 0.5) / atlas.shape[1],
            (y0 + 0.5) / atlas.shape[0],
            (x0 + tile - 0.5) / atlas.shape[1],
            (y0 + tile - 0.5) / atlas.shape[0],
        )
    return atlas, rects


def _whole(value, item_id, name):
    number = _number(value, item_id, name)
    if int(number) != number:
        raise ValueError(f"{item_id} {name} must be a whole number")
    return int(number)


def _number(value, item_id, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{item_id} {name} must be a number")
    return float(value)


ITEMS, ITEM_ATLAS = _load_items()
import server.potions  # noqa: E402  # potion defs, splash bottles, overlays


def item_atlas_bytes():
    image = np.ascontiguousarray(ITEM_ATLAS)
    return image.tobytes(), (image.shape[1], image.shape[0])
