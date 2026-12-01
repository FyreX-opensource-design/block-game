"""An in-world bowl station (Mortar and Pestle) for grinding items.

Place items into the bowl by right-clicking with an ingredient (up to 4 items).
Right-click a few times (empty-handed, or with an item that cannot be added) to
grind the contents into the crafted output, then right-click to collect the
finished items. Shift-right-click pulls the last added ingredient back out.
Breaking the block drops any items inside.
"""

import json
from pathlib import Path

from server.blocks import AIR, ASSETS, BLOCKS
from server.pit_kiln import split_stacks
from server.recipes import RECIPES, _cell_name, _shapeless_consumes
from server.stacks import (
    empty_stack,
    make_stack,
    normalize_stack,
    spend_ingredient,
    stack_count,
    stack_damage,
    stack_id,
)
from server.tags import matches_ingredient

SAVE_FILE = "mortars.json"
DEFAULT_MAX_ITEMS = 4
DEFAULT_GRINDS = 4


def _item_name(item_id):
    from server.items import ITEMS

    item = ITEMS.get(item_id)
    if item is not None and getattr(item, "name", ""):
        return item.name
    block = BLOCKS.get(item_id)
    if block is not None and getattr(block, "name", ""):
        return block.name
    return str(item_id).replace("_", " ").title()


def is_mortar_block(block_or_id):
    if not block_or_id:
        return False
    block = BLOCKS.get(block_or_id) if isinstance(block_or_id, str) else block_or_id
    if block is None:
        return False
    return (
        getattr(block, "station", None) == "mortar"
        or block.id == "mortar_and_pestle"
        or getattr(block, "base_id", "") == "mortar_and_pestle"
    )


def mortar_recipe_types(block_or_id=None):
    if block_or_id:
        block = BLOCKS.get(block_or_id) if isinstance(block_or_id, str) else block_or_id
        if block is not None and getattr(block, "recipe_types", None):
            return tuple(block.recipe_types)
    return ("grinding",)


def mortar_required_grinds(recipe=None, block_or_id=None):
    if recipe is not None:
        grinds = getattr(recipe, "grinds", None)
        if grinds is not None and int(grinds) > 0:
            return int(grinds)
    if block_or_id:
        block = BLOCKS.get(block_or_id) if isinstance(block_or_id, str) else block_or_id
        if block is not None:
            props = getattr(block, "properties", None) or {}
            if "grinds" in props:
                try:
                    return max(1, int(props["grinds"]))
                except (TypeError, ValueError):
                    pass
    return DEFAULT_GRINDS


def find_mortar_recipe(items, recipe_types=None):
    """Find a grinding recipe matching the list of item IDs in the mortar bowl.

    Supports both single-ingredient recipes (``ingredient``) and multi-ingredient
    shapeless recipes (``ingredients``).
    """
    actual = [
        BLOCKS[i].base_id if i in BLOCKS and getattr(BLOCKS[i], "base_id", None) else str(i)
        for i in items
        if i
    ]
    if not actual:
        return None
    allowed = set(recipe_types) if recipe_types else {"grinding"}
    filled = [(idx, item_id) for idx, item_id in enumerate(actual)]
    tagged = None
    for recipe in RECIPES:
        if recipe.type not in allowed or recipe.shaped:
            continue
        if not recipe.ingredients or len(recipe.ingredients) != len(actual):
            continue
        if len(recipe.ingredients) == 1:
            ing = _cell_name(recipe.ingredients[0])
            if not (matches_ingredient(ing, actual[0]) or matches_ingredient(ing, items[0])):
                continue
            if str(ing).startswith("#"):
                if tagged is None:
                    tagged = recipe
                continue
            return recipe
        paired = _shapeless_consumes(filled, recipe.ingredients)
        if paired is None:
            continue
        if any(str(_cell_name(ing)).startswith("#") for ing in recipe.ingredients):
            if tagged is None:
                tagged = recipe
            continue
        return recipe
    return tagged


def can_add_to_mortar(current_items, new_item_id, recipe_types=None, max_items=DEFAULT_MAX_ITEMS):
    """Return True if ``new_item_id`` can be added to a bowl holding ``current_items``.

    An item is accepted if the bowl has room and the resulting set of items is a
    subset of at least one valid recipe for this mortar station.
    """
    if not new_item_id or len(current_items) >= max_items:
        return False
    from server.items import ITEMS

    if new_item_id not in ITEMS and new_item_id not in BLOCKS:
        return False
    candidate = list(current_items) + [new_item_id]
    allowed = set(recipe_types) if recipe_types else {"grinding"}
    for recipe in RECIPES:
        if recipe.type not in allowed or recipe.shaped or not recipe.ingredients:
            continue
        if len(recipe.ingredients) < len(candidate) or len(recipe.ingredients) > max_items:
            continue
        # Check if candidate can be matched to a subset of recipe.ingredients
        remaining = [_cell_name(ing) for ing in recipe.ingredients]
        ok = True
        for item_id in candidate:
            norm = BLOCKS[item_id].base_id if item_id in BLOCKS and getattr(BLOCKS[item_id], "base_id", None) else item_id
            found_idx = None
            for idx, expected in enumerate(remaining):
                if matches_ingredient(expected, item_id) or matches_ingredient(expected, norm):
                    found_idx = idx
                    break
            if found_idx is None:
                ok = False
                break
            remaining.pop(found_idx)
        if ok:
            return True
    return False


class Mortar:
    def __init__(self, x, y, z, block_id="mortar_and_pestle"):
        self.x = int(x)
        self.y = int(y)
        self.z = int(z)
        self.block_id = str(block_id or "mortar_and_pestle")
        self.items = []  # list of single-item stacks in the bowl
        self.grinds = 0
        self.required_grinds = DEFAULT_GRINDS
        self.output = []  # list of result stacks ready to collect

    @property
    def pos(self):
        return (self.x, self.y, self.z)

    @property
    def item_ids(self):
        return [stack_id(s) for s in self.items if stack_id(s)]

    def is_empty(self):
        return not self.items and not self.output

    def matched_recipe(self):
        if not self.items or self.output:
            return None
        return find_mortar_recipe(self.item_ids, mortar_recipe_types(self.block_id))

    def contents(self):
        """All stacks to drop if the mortar block is broken."""
        drops = []
        for s in self.items:
            sid = stack_id(s)
            cnt = stack_count(s)
            if sid and cnt > 0:
                drops.append((sid, cnt, stack_damage(s)))
        for s in self.output:
            sid = stack_id(s)
            cnt = stack_count(s)
            if sid and cnt > 0:
                drops.append((sid, cnt, stack_damage(s)))
        return drops

    def to_dict(self):
        return {
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "block_id": self.block_id,
            "items": [dict(s) for s in self.items if stack_id(s)],
            "grinds": int(self.grinds),
            "required_grinds": int(self.required_grinds),
            "output": [dict(s) for s in self.output if stack_id(s)],
        }

    @classmethod
    def from_dict(cls, data):
        m = cls(
            data.get("x", 0),
            data.get("y", 0),
            data.get("z", 0),
            block_id=data.get("block_id", "mortar_and_pestle"),
        )
        m.items = []
        for s in data.get("items", []) or []:
            norm = normalize_stack(s)
            if stack_id(norm):
                m.items.append(make_stack(stack_id(norm), max(1, stack_count(norm)), damage=stack_damage(norm)))
        m.grinds = max(0, int(data.get("grinds", 0) or 0))
        m.required_grinds = max(1, int(data.get("required_grinds", DEFAULT_GRINDS) or DEFAULT_GRINDS))
        m.output = []
        for s in data.get("output", []) or []:
            norm = normalize_stack(s)
            if stack_id(norm):
                m.output.append(make_stack(stack_id(norm), max(1, stack_count(norm)), damage=stack_damage(norm)))
        return m


class MortarSystem:
    def __init__(self, world):
        self.world = world
        self.mortars = {}
        self._load()

    def is_mortar(self, x, y, z):
        block_id = self.world.get_block(int(x), int(y), int(z))
        return is_mortar_block(block_id)

    def mortar_at(self, x, y, z):
        return self.mortars.get((int(x), int(y), int(z)))

    def get_or_create(self, x, y, z):
        pos = (int(x), int(y), int(z))
        block_id = self.world.get_block(*pos)
        if not is_mortar_block(block_id):
            return None
        mortar = self.mortars.get(pos)
        if mortar is None:
            mortar = Mortar(*pos, block_id=block_id)
            self.mortars[pos] = mortar
        else:
            mortar.block_id = block_id
        return mortar

    def has_output(self, x, y, z):
        mortar = self.mortar_at(x, y, z)
        return mortar is not None and bool(mortar.output)

    def can_grind(self, x, y, z):
        mortar = self.mortar_at(x, y, z)
        if mortar is None or mortar.output:
            return False
        return mortar.matched_recipe() is not None

    def add_item(self, x, y, z, item_id, damage=0):
        """Place one item into the bowl. Returns True if accepted."""
        from server.items import canonical_item

        pos = (int(x), int(y), int(z))
        block_id = self.world.get_block(*pos)
        if not is_mortar_block(block_id):
            return False
        item_id = canonical_item(item_id)
        if not item_id:
            return False
        mortar = self.mortars.get(pos)
        if mortar is not None and mortar.output:
            return False
        current = mortar.item_ids if mortar is not None else []
        r_types = mortar_recipe_types(block_id)
        if not can_add_to_mortar(current, item_id, recipe_types=r_types):
            return False
        if mortar is None:
            mortar = Mortar(*pos, block_id=block_id)
            self.mortars[pos] = mortar
        mortar.items.append(make_stack(item_id, 1, damage=damage))
        mortar.grinds = 0
        recipe = mortar.matched_recipe()
        mortar.required_grinds = mortar_required_grinds(recipe, block_id)
        self._remesh(*pos)
        return True

    def grind(self, x, y, z):
        """Advance grinding by one right-click.

        Returns ``"crafted"`` when the recipe finishes into output,
        ``"progress"`` when grind count increases, or ``""`` if not grindable.
        """
        pos = (int(x), int(y), int(z))
        mortar = self.mortars.get(pos)
        if mortar is None or mortar.output:
            return ""
        recipe = mortar.matched_recipe()
        if recipe is None:
            return ""
        mortar.required_grinds = mortar_required_grinds(recipe, mortar.block_id)
        mortar.grinds += 1
        if mortar.grinds >= mortar.required_grinds:
            mortar.output = split_stacks(recipe.result, recipe.count or 1)
            mortar.items = []
            mortar.grinds = 0
            self._remesh(*pos)
            return "crafted"
        self._remesh(*pos)
        return "progress"

    def take_output(self, x, y, z):
        """Take finished output stacks from the bowl."""
        pos = (int(x), int(y), int(z))
        mortar = self.mortars.get(pos)
        if mortar is None or not mortar.output:
            return []
        stacks = list(mortar.output)
        mortar.output = []
        mortar.grinds = 0
        if mortar.is_empty():
            self.mortars.pop(pos, None)
        self._remesh(*pos)
        return stacks

    def pop_item(self, x, y, z):
        """Remove and return the last placed ingredient stack from the bowl."""
        pos = (int(x), int(y), int(z))
        mortar = self.mortars.get(pos)
        if mortar is None:
            return empty_stack()
        if mortar.output:
            stacks = self.take_output(x, y, z)
            return stacks[0] if stacks else empty_stack()
        if not mortar.items:
            return empty_stack()
        stack = mortar.items.pop()
        mortar.grinds = 0
        if mortar.is_empty():
            self.mortars.pop(pos, None)
        self._remesh(*pos)
        return stack

    def break_at(self, x, y, z, spawn=True):
        pos = (int(x), int(y), int(z))
        mortar = self.mortars.pop(pos, None)
        if mortar is None or not spawn:
            return
        for item_id, count, _dmg in mortar.contents():
            self.world.spawn_item(item_id, count=count, pos=(pos[0] + 0.5, pos[1] + 0.4, pos[2] + 0.5))

    def export(self):
        return [m.to_dict() for m in self.mortars.values() if not m.is_empty()]

    def import_data(self, data):
        self.mortars = {}
        if not data:
            return
        entries = data.get("mortars", data) if isinstance(data, dict) else data
        if not isinstance(entries, list):
            return
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            m = Mortar.from_dict(entry)
            if not m.is_empty():
                self.mortars[m.pos] = m

    def save(self):
        store = getattr(self.world, "store", None)
        if store is None or not hasattr(store, "write_meta"):
            return
        store.write_meta(SAVE_FILE, {"version": 1, "mortars": self.export()})

    def _load(self):
        store = getattr(self.world, "store", None)
        if store is None or not hasattr(store, "read_meta"):
            return
        self.import_data(store.read_meta(SAVE_FILE))

    def _remesh(self, x, y, z):
        cx, cy, cz = self.world.chunk_key(x, y, z)
        self.world.mark_dirty(cx, cy, cz)


def mortar_contents_text(mortar):
    """HUD status text when aiming at a Mortar and Pestle."""
    if mortar is None or mortar.is_empty():
        return "Empty bowl\nRight-click with items to add"
    if mortar.output:
        lines = [
            f"{_item_name(stack_id(s))} ×{stack_count(s)}"
            for s in mortar.output
            if stack_id(s)
        ]
        lines.append("Right-click to take")
        return "\n".join(lines)
    counts = {}
    order = []
    for s in mortar.items:
        sid = stack_id(s)
        if not sid:
            continue
        if sid not in counts:
            counts[sid] = 0
            order.append(sid)
        counts[sid] += stack_count(s)
    lines = [f"{_item_name(sid)} ×{counts[sid]}" for sid in order]
    recipe = mortar.matched_recipe()
    if recipe is not None:
        req = mortar_required_grinds(recipe, mortar.block_id)
        lines.append(f"Grinding {mortar.grinds}/{req} (Right-click)")
    else:
        lines.append("Add more ingredients")
    return "\n".join(lines)


def mortar_status(world, x, y, z):
    """Status string for the mortar under the crosshair, or empty string."""
    if world is None:
        return ""
    x, y, z = int(x), int(y), int(z)
    block_id = world.get_block(x, y, z)
    if not is_mortar_block(block_id):
        return ""
    mortars = getattr(world, "mortars", None)
    mortar = mortars.mortar_at(x, y, z) if mortars is not None else None
    return mortar_contents_text(mortar)


def _box(origin, extent, uv):
    faces = {index: uv for index in range(6)}
    return {
        "from": [float(value) for value in origin],
        "to": [float(value) for value in extent],
        "faces": faces,
        "cutout": True,
    }


def _item_uv(item_id, fallback_uv):
    block = BLOCKS.get(item_id)
    if block is not None and getattr(block, "face_uvs", None):
        uv = block.face_uvs[2] or block.face_uvs[0]
        if uv is not None:
            return uv
    return fallback_uv


def mortar_elements(world, x, y, z, block):
    """Render the mortar bowl, animated pestle position while grinding, and items inside."""
    template = list(getattr(block, "elements", None) or [])
    mortars = getattr(world, "mortars", None)
    mortar = mortars.mortar_at(x, y, z) if mortars is not None else None
    if not template:
        return template
    fallback_uv = next(iter((template[0].get("faces") or {}).values()), None)
    if fallback_uv is None:
        return template

    # Base bowl elements are all template elements except the pestle (last element if >= 6 elements)
    if len(template) >= 6:
        bowl_elements = [dict(el) for el in template[:-1]]
        pestle_template = dict(template[-1])
    else:
        bowl_elements = [dict(el) for el in template]
        pestle_template = None

    elements = list(bowl_elements)

    # Position pestle based on grind progress
    if pestle_template is not None:
        step = (mortar.grinds % 4) if (mortar is not None and mortar.grinds > 0) else 0
        offsets = ((0.0, 0.0), (1.5, 0.5), (0.5, 1.5), (-1.0, 1.0))
        dx, dz = offsets[step]
        p_from = list(pestle_template["from"])
        p_to = list(pestle_template["to"])
        elements.append(
            {
                "from": [p_from[0] + dx, p_from[1], p_from[2] + dz],
                "to": [p_to[0] + dx, p_to[1], p_to[2] + dz],
                "faces": dict(pestle_template["faces"]),
                "cutout": True,
            }
        )

    if mortar is None or mortar.is_empty():
        return elements

    if mortar.output:
        out_id = stack_id(mortar.output[0])
        uv = _item_uv(out_id, fallback_uv)
        elements.append(_box((4.5, 2.0, 4.5), (11.5, 5.5, 11.5), uv))
        return elements

    # Draw up to 4 ingredient cubes inside the bowl
    quadrants = (
        (4.5, 4.5, 7.5, 7.5),
        (8.5, 4.5, 11.5, 7.5),
        (4.5, 8.5, 7.5, 11.5),
        (8.5, 8.5, 11.5, 11.5),
    )
    # As grinds increase, items flatten slightly into a ground layer
    crush = min(1.2, 0.3 * mortar.grinds)
    for idx, stack in enumerate(mortar.items[:4]):
        sid = stack_id(stack)
        uv = _item_uv(sid, fallback_uv)
        x0, z0, x1, z1 = quadrants[idx]
        elements.append(_box((x0, 2.0, z0), (x1, 4.5 - crush, z1), uv))
    return elements
