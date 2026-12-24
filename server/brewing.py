"""Cauldron brewing and campfire cooking.

A campfire under a cauldron heats whatever fluid is inside. The cauldron kind,
the fluid, the fire, and the ingredient pick a brewing recipe. Campfires also
cook food on their four slots while lit.
"""

from __future__ import annotations

import json
from pathlib import Path

from server.blocks import ASSETS, BLOCKS, item_world_uv
from server.recipes import smelt_match
from server.stacks import empty_stack, make_stack, normalize_stack, stack_count, stack_damage, stack_id
from server.tags import has_block_tag, matches_ingredient

SAVE_FILE = "brewing.json"
BREWING = "brewing"
COOK_SLOTS = 4
CAULDRON_DOSES = 3


class BrewRecipe:
    def __init__(
        self,
        recipe_id,
        ingredient,
        fluid,
        result_fluid,
        cauldrons=(),
        fire=(),
        heat_time=8.0,
        consume=True,
        source="",
    ):
        self.id = str(recipe_id)
        self.ingredient = str(ingredient)
        self.fluid = str(fluid)
        self.result_fluid = str(result_fluid)
        self.cauldrons = tuple(str(c) for c in cauldrons) or ("#cauldrons",)
        self.fire = tuple(str(f) for f in fire) or ("*",)
        self.heat_time = max(0.1, float(heat_time))
        self.consume = bool(consume)
        self.source = str(source)


def _as_list(value):
    if value in (None, "", "*"):
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(v) for v in value)


def brew_recipe_from_mapping(fields, source=""):
    if not isinstance(fields, dict):
        raise ValueError(f"{source}: brewing recipe must be an object")
    recipe_id = str(fields.get("id", Path(source).stem if source else "")).strip().lower()
    ingredient = str(fields.get("ingredient", fields.get("item", ""))).strip()
    fluid = str(fields.get("fluid", "water")).strip().lower()
    result = fields.get("result_fluid", fields.get("result", ""))
    if isinstance(result, dict):
        result = result.get("fluid", result.get("item", result.get("block", "")))
    result_fluid = str(result).strip().lower()
    if not recipe_id or not ingredient or not result_fluid:
        raise ValueError(f"{source}: brewing recipe needs id, ingredient, and result_fluid")
    return BrewRecipe(
        recipe_id,
        ingredient,
        fluid,
        result_fluid,
        cauldrons=_as_list(fields.get("cauldrons", fields.get("cauldron"))),
        fire=_as_list(fields.get("fire", fields.get("fires"))),
        heat_time=float(fields.get("heat_time", fields.get("time", 8.0)) or 8.0),
        consume=bool(fields.get("consume", True)),
        source=str(source),
    )


def load_brew_recipes(folder=None):
    root = Path(folder) if folder is not None else Path(ASSETS) / "recipes" / "brewing"
    recipes = []
    if root.is_dir():
        for path in sorted(root.glob("*.json")):
            recipes.append(brew_recipe_from_mapping(json.loads(path.read_text(encoding="utf-8")), path))
    return tuple(recipes)


BREW_RECIPES = ()


def is_cauldron_block(block_or_id):
    block = BLOCKS.get(block_or_id) if isinstance(block_or_id, str) else block_or_id
    if block is None:
        if isinstance(block_or_id, str):
            return has_block_tag(block_or_id, "cauldrons") or block_or_id.endswith("_cauldron") or block_or_id == "cauldron"
        return False
    props = getattr(block, "properties", None) or {}
    if props.get("cauldron") or getattr(block, "station", None) == "cauldron":
        return True
    bid = getattr(block, "id", "")
    base = getattr(block, "base_id", bid)
    return has_block_tag(bid, "cauldrons") or has_block_tag(base, "cauldrons") or str(base).endswith("_cauldron") or str(base) == "cauldron"


def is_campfire_block(block_or_id):
    block = BLOCKS.get(block_or_id) if isinstance(block_or_id, str) else block_or_id
    if block is None:
        if isinstance(block_or_id, str):
            return has_block_tag(block_or_id, "campfires") or "campfire" in block_or_id
        return False
    props = getattr(block, "properties", None) or {}
    if props.get("campfire") or getattr(block, "station", None) == "campfire":
        return True
    bid = getattr(block, "id", "")
    base = getattr(block, "base_id", bid)
    return has_block_tag(bid, "campfires") or "campfire" in str(base)


def campfire_collision_boxes(x, y, z):
    """Logs sit under half a block, so you can walk over a campfire."""
    x, y, z = float(x), float(y), float(z)
    return [(x, y, z, x + 1.0, y + 0.44, z + 1.0)]


def _any_uv(element):
    faces = element.get("faces") or {}
    if not faces:
        return None
    return next(iter(faces.values()))


def _box(origin, extent, uv, cutout=True, translucent=False):
    faces = {index: uv for index in range(6)}
    element = {
        "from": [float(value) for value in origin],
        "to": [float(value) for value in extent],
        "faces": faces,
        "cutout": bool(cutout) and not translucent,
    }
    if translucent:
        element["translucent"] = True
        element["cutout"] = False
    return element


def _item_uv(item_id, fallback_uv):
    return item_world_uv(item_id, fallback_uv)


def _item_sprite(cx, cy, cz, width, height, uv):
    """Two crossed cutout planes, like a dropped item standing in the world."""
    half_w = float(width) * 0.5
    half_d = 0.35
    y0 = float(cy)
    y1 = float(cy) + float(height)
    return [
        {
            "from": [cx - half_w, y0, cz - half_d],
            "to": [cx + half_w, y1, cz + half_d],
            "faces": {4: uv, 5: uv},
            "cutout": True,
        },
        {
            "from": [cx - half_d, y0, cz - half_w],
            "to": [cx + half_d, y1, cz + half_w],
            "faces": {0: uv, 1: uv},
            "cutout": True,
        },
    ]


def _fluid_uv(fluid_id, fallback_uv):
    from server.fluid import get_fluid_type

    kind = get_fluid_type(fluid_id) or str(fluid_id or "")
    return _item_uv(kind, fallback_uv)


def cauldron_elements(world, x, y, z, block):
    """Basin mesh plus a fluid plane (and any brewing ingredient) inside."""
    template = getattr(block, "elements", None) or ()
    if not template:
        return template
    brewing = getattr(world, "brewing", None) if world is not None else None
    pot = brewing.cauldron_at(x, y, z) if brewing is not None else None
    if pot is None or not pot.fluid:
        return template
    template = [dict(el) for el in template]
    fallback = _any_uv(template[0])
    uv = _fluid_uv(pot.fluid, fallback)
    top = 4.0 + 2.0 * max(1, min(CAULDRON_DOSES, int(pot.level or CAULDRON_DOSES)))
    fluid = _box((2.2, top - 1.2, 2.2), (13.8, top, 13.8), uv, cutout=True)
    from server.fluid import is_lava

    if is_lava(pot.fluid):
        fluid["cutout"] = True
    template.append(fluid)
    if pot.ingredient:
        item_uv = _item_uv(pot.ingredient, uv)
        template.extend(_item_sprite(8.0, 10.3, 8.0, 6.5, 5.4, item_uv))
    return template


def campfire_elements(world, x, y, z, block):
    """Log pile, flame sheets while lit, and food on the four corners."""
    template = [dict(el) for el in (getattr(block, "elements", None) or ())]
    brewing = getattr(world, "brewing", None) if world is not None else None
    camp = brewing.campfire_at(x, y, z) if brewing is not None else None
    fallback = _any_uv(template[0]) if template else None
    if camp is not None and camp.lit:
        fire = BLOCKS.get("fire") or BLOCKS.get(camp.fire_kind)
        fire_uv = None
        if fire is not None:
            for element in getattr(fire, "elements", None) or ():
                faces = element.get("faces") or {}
                fire_uv = faces.get(6) or faces.get(7) or next(iter(faces.values()), None)
                if fire_uv is not None:
                    break
        if fire_uv is None:
            fire_uv = fallback
        if fire_uv is not None:
            template.append(
                {
                    "from": [1.0, 2.0, 7.7],
                    "to": [15.0, 16.0, 8.3],
                    "faces": {4: fire_uv, 5: fire_uv},
                    "cutout": True,
                }
            )
            template.append(
                {
                    "from": [7.7, 2.0, 1.0],
                    "to": [8.3, 16.0, 15.0],
                    "faces": {0: fire_uv, 1: fire_uv},
                    "cutout": True,
                }
            )
    if camp is None:
        return template
    corners = (
        (2.5, 7.2, 2.5, 6.0, 9.4, 6.0),
        (10.0, 7.2, 2.5, 13.5, 9.4, 6.0),
        (2.5, 7.2, 10.0, 6.0, 9.4, 13.5),
        (10.0, 7.2, 10.0, 13.5, 9.4, 13.5),
    )
    for i, slot in enumerate(camp.slots):
        sid = stack_id(slot)
        if not sid or i >= len(corners):
            continue
        x0, y0, z0, x1, y1, z1 = corners[i]
        cx = (x0 + x1) * 0.5
        cz = (z0 + z1) * 0.5
        width = min(x1 - x0, z1 - z0)
        template.extend(_item_sprite(cx, y0, cz, width, max(2.4, y1 - y0), _item_uv(sid, fallback)))
    return template


def brewing_status(world, x, y, z):
    """Crosshair text for a cauldron or campfire, or empty."""
    if world is None:
        return ""
    brewing = getattr(world, "brewing", None)
    if brewing is None:
        return ""
    x, y, z = int(x), int(y), int(z)
    block_id = world.get_block(x, y, z)
    if is_cauldron_block(block_id):
        pot = brewing.cauldron_at(x, y, z)
        if pot is None or not pot.fluid:
            return "Empty cauldron"
        from server.blocks import BLOCKS as _BLOCKS

        fluid_name = getattr(_BLOCKS.get(pot.fluid), "name", None) or pot.fluid.replace("_", " ").title()
        lines = [f"{fluid_name}  {int(pot.level)}/{CAULDRON_DOSES}"]
        if pot.ingredient:
            from server.items import ITEMS

            item = ITEMS.get(pot.ingredient)
            name = getattr(item, "name", None) or pot.ingredient.replace("_", " ").title()
            lines.append(f"Brewing {name}")
        return "\n".join(lines)
    if is_campfire_block(block_id):
        camp = brewing.campfire_at(x, y, z)
        if camp is None or not camp.lit:
            return "Campfire\nLight with a fire starter"
        lines = ["Lit campfire"]
        for slot in camp.slots:
            sid = stack_id(slot)
            if sid:
                lines.append(sid.replace("_", " ").title())
        return "\n".join(lines)
    return ""


def cauldron_heat_speed(block_or_id):
    block = BLOCKS.get(block_or_id) if isinstance(block_or_id, str) else block_or_id
    if block is None:
        return 1.0
    props = getattr(block, "properties", None) or {}
    try:
        return max(0.1, float(props.get("heat_speed", 1.0) or 1.0))
    except (TypeError, ValueError):
        return 1.0


def cauldron_allows_fluid(block_or_id, fluid_id):
    block = BLOCKS.get(block_or_id) if isinstance(block_or_id, str) else block_or_id
    if block is None:
        return True
    props = getattr(block, "properties", None) or {}
    allowed = props.get("fluids", props.get("allowed_fluids", "*"))
    if allowed in (None, "", "*"):
        return True
    names = _as_list(allowed)
    fluid_id = str(fluid_id or "")
    return any(matches_ingredient(name, fluid_id) or name == fluid_id for name in names)


def _matches_any(patterns, actual):
    if not patterns or patterns == ("*",):
        return True
    actual = str(actual or "")
    for pattern in patterns:
        if pattern == "*":
            return True
        if matches_ingredient(pattern, actual) or pattern == actual:
            return True
    return False


def find_brew_recipe(ingredient, fluid, cauldron, fire_kind):
    fluid = str(fluid or "").strip().lower()
    ingredient = str(ingredient or "").strip()
    if not ingredient or not fluid:
        return None
    matches = []
    for recipe in BREW_RECIPES:
        if recipe.fluid != fluid and recipe.fluid != "*":
            continue
        if not matches_ingredient(recipe.ingredient, ingredient):
            continue
        if not _matches_any(recipe.cauldrons, cauldron):
            continue
        if not _matches_any(recipe.fire, fire_kind):
            continue
        matches.append(recipe)
    if not matches:
        return None
    matches.sort(key=lambda r: (r.fire == ("*",), r.cauldrons == ("#cauldrons",), r.id))
    return matches[0]


def heat_under(world, x, y, z, brewing=None):
    """(fire_kind, heat_scale) from the block below a cauldron, or ('', 0)."""
    if world is None:
        return "", 0.0
    below = world.get_block(x, y - 1, z)
    if not below:
        return "", 0.0
    if is_campfire_block(below):
        fire = brewing if brewing is not None else getattr(world, "brewing", None)
        camp = fire.campfire_at(x, y - 1, z) if fire is not None else None
        if camp is not None and camp.lit:
            kind = camp.fire_kind or "fire"
            return kind, 1.0
        return "", 0.0
    block = BLOCKS.get(below)
    props = getattr(block, "properties", None) or {} if block is not None else {}
    fire_kind = str(props.get("fire") or props.get("lava") or "")
    if fire_kind:
        scale = 1.5 if fire_kind == "blue_fire" else 0.8 if props.get("lava") else 1.0
        return fire_kind, scale
    if below in ("fire", "blue_fire") or str(below).endswith("_fire"):
        kind = "blue_fire" if "blue" in below else "fire"
        return kind, 1.5 if kind == "blue_fire" else 1.0
    return "", 0.0


class Cauldron:
    def __init__(self, x=0, y=0, z=0, block_id="cauldron", fluid="", ingredient="", heat=0.0, level=0):
        self.x = int(x)
        self.y = int(y)
        self.z = int(z)
        self.block_id = str(block_id or "cauldron")
        self.fluid = str(fluid or "")
        self.ingredient = str(ingredient or "")
        self.heat = float(heat)
        self.level = int(level or 0)
        if self.fluid and self.level <= 0:
            self.level = CAULDRON_DOSES
        if not self.fluid:
            self.level = 0

    @property
    def pos(self):
        return (self.x, self.y, self.z)

    def to_dict(self):
        return {
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "block_id": self.block_id,
            "fluid": self.fluid,
            "ingredient": self.ingredient,
            "heat": round(self.heat, 3),
            "level": int(self.level),
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            data.get("x", 0),
            data.get("y", 0),
            data.get("z", 0),
            block_id=data.get("block_id", "cauldron"),
            fluid=data.get("fluid", ""),
            ingredient=data.get("ingredient", ""),
            heat=data.get("heat", 0.0),
            level=data.get("level", CAULDRON_DOSES if data.get("fluid") else 0),
        )


class Campfire:
    def __init__(self, x=0, y=0, z=0, block_id="campfire", lit=False, fire_kind="fire"):
        self.x = int(x)
        self.y = int(y)
        self.z = int(z)
        self.block_id = str(block_id or "campfire")
        self.lit = bool(lit)
        self.fire_kind = str(fire_kind or "fire")
        self.slots = [empty_stack() for _ in range(COOK_SLOTS)]
        self.progress = [0.0] * COOK_SLOTS

    @property
    def pos(self):
        return (self.x, self.y, self.z)

    def to_dict(self):
        return {
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "block_id": self.block_id,
            "lit": self.lit,
            "fire_kind": self.fire_kind,
            "slots": [dict(normalize_stack(s)) for s in self.slots],
            "progress": list(self.progress),
        }

    @classmethod
    def from_dict(cls, data):
        camp = cls(
            data.get("x", 0),
            data.get("y", 0),
            data.get("z", 0),
            block_id=data.get("block_id", "campfire"),
            lit=data.get("lit", False),
            fire_kind=data.get("fire_kind", "fire"),
        )
        for i, stack in enumerate(data.get("slots") or []):
            if i >= COOK_SLOTS:
                break
            camp.slots[i] = normalize_stack(stack)
        prog = data.get("progress") or []
        for i, value in enumerate(prog):
            if i >= COOK_SLOTS:
                break
            camp.progress[i] = float(value or 0.0)
        return camp


class BrewingSystem:
    def __init__(self, world):
        self.world = world
        self.cauldrons = {}
        self.campfires = {}
        self._load()

    def cauldron_at(self, x, y, z):
        return self.cauldrons.get((int(x), int(y), int(z)))

    def campfire_at(self, x, y, z):
        return self.campfires.get((int(x), int(y), int(z)))

    def _refresh(self, x, y, z):
        world = self.world
        if world is None:
            return
        x, y, z = int(x), int(y), int(z)
        if hasattr(world, "chunk_key") and hasattr(world, "mark_dirty"):
            cx, cy, cz = world.chunk_key(x, y, z)
            world.mark_dirty(cx, cy, cz)
        callback = getattr(world, "on_block_set", None)
        if callable(callback):
            callback(x, y, z, world.get_block(x, y, z))

    def get_or_create_cauldron(self, x, y, z, block_id=None):
        pos = (int(x), int(y), int(z))
        b_id = block_id or self.world.get_block(*pos)
        if not is_cauldron_block(b_id):
            return None
        pot = self.cauldrons.get(pos)
        if pot is None:
            pot = Cauldron(*pos, block_id=b_id)
            self.cauldrons[pos] = pot
        else:
            pot.block_id = str(b_id)
        return pot

    def get_or_create_campfire(self, x, y, z, block_id=None):
        pos = (int(x), int(y), int(z))
        b_id = block_id or self.world.get_block(*pos)
        if not is_campfire_block(b_id):
            return None
        camp = self.campfires.get(pos)
        if camp is None:
            camp = Campfire(*pos, block_id=b_id)
            self.campfires[pos] = camp
        else:
            camp.block_id = str(b_id)
        return camp

    def break_at(self, x, y, z, spawn=True):
        pos = (int(x), int(y), int(z))
        pot = self.cauldrons.pop(pos, None)
        camp = self.campfires.pop(pos, None)
        if not spawn:
            return
        if pot is not None and pot.ingredient:
            self.world.spawn_item(pot.ingredient, count=1, pos=(pos[0] + 0.5, pos[1] + 0.4, pos[2] + 0.5))
        if camp is not None:
            for stack in camp.slots:
                sid = stack_id(stack)
                cnt = stack_count(stack)
                if sid and cnt > 0:
                    self.world.spawn_item(sid, count=cnt, pos=(pos[0] + 0.5, pos[1] + 0.4, pos[2] + 0.5), damage=stack_damage(stack))

    def fill_cauldron(self, x, y, z, fluid_id, doses=None):
        pot = self.get_or_create_cauldron(x, y, z)
        if pot is None:
            return False
        fluid_id = str(fluid_id or "")
        if not fluid_id:
            return False
        if not cauldron_allows_fluid(pot.block_id, fluid_id):
            return False
        amount = CAULDRON_DOSES if doses is None else max(1, min(CAULDRON_DOSES, int(doses)))
        if pot.fluid and pot.fluid != fluid_id:
            return False
        if pot.level >= CAULDRON_DOSES:
            return False
        pot.fluid = fluid_id
        pot.level = min(CAULDRON_DOSES, pot.level + amount)
        pot.ingredient = ""
        pot.heat = 0.0
        self._refresh(x, y, z)
        return True

    def scoop_cauldron(self, x, y, z, doses=None):
        pot = self.cauldron_at(x, y, z)
        if pot is None or not pot.fluid:
            return ""
        fluid = pot.fluid
        take = pot.level if doses is None else max(1, min(pot.level, int(doses)))
        pot.level -= take
        if pot.level <= 0:
            pot.fluid = ""
            pot.ingredient = ""
            pot.heat = 0.0
            pot.level = 0
        self._refresh(x, y, z)
        return fluid

    def add_ingredient(self, x, y, z, item_id):
        pot = self.get_or_create_cauldron(x, y, z)
        if pot is None or not pot.fluid or pot.ingredient:
            return False
        kind, _scale = heat_under(self.world, pot.x, pot.y, pot.z, brewing=self)
        recipe = find_brew_recipe(item_id, pot.fluid, pot.block_id, kind or "*")
        if recipe is None:
            return False
        pot.ingredient = item_id
        pot.heat = 0.0
        self._refresh(x, y, z)
        return True

    def light_campfire(self, x, y, z, fire_kind="fire"):
        camp = self.get_or_create_campfire(x, y, z)
        if camp is None:
            return False
        was_lit = camp.lit
        camp.lit = True
        camp.fire_kind = str(fire_kind or "fire")
        if not was_lit:
            self._notify_campfire_light(camp.x, camp.y, camp.z, lit=True)
        self._refresh(x, y, z)
        return True

    def extinguish_campfire(self, x, y, z):
        camp = self.campfire_at(x, y, z)
        if camp is None:
            return False
        was_lit = camp.lit
        camp.lit = False
        if was_lit:
            self._notify_campfire_light(camp.x, camp.y, camp.z, lit=False)
        self._refresh(x, y, z)
        return True

    def _notify_campfire_light(self, x, y, z, lit):
        lighting = getattr(self.world, "lighting", None)
        if lighting is None:
            return
        lighting.on_block_changed(int(x), int(y), int(z), was_emitter=True, light_decreased=not lit)

    def add_cook_item(self, x, y, z, item_id, count=1, damage=0):
        camp = self.get_or_create_campfire(x, y, z)
        if camp is None:
            return 0
        cooked = smelt_match(item_id, recipe_types=("cooking",))
        if cooked is None:
            return 0
        placed = 0
        for i, slot in enumerate(camp.slots):
            if placed >= count:
                break
            if stack_id(slot):
                continue
            camp.slots[i] = make_stack(item_id, 1, damage=damage)
            camp.progress[i] = 0.0
            placed += 1
        if placed:
            self._refresh(x, y, z)
        return placed

    def take_cook_item(self, x, y, z):
        camp = self.campfire_at(x, y, z)
        if camp is None:
            return None
        for i, slot in enumerate(camp.slots):
            sid = stack_id(slot)
            if not sid:
                continue
            done = smelt_match(sid, recipe_types=("cooking",))
            need = float(done[2]) if done is not None else 10.0
            if done is not None and camp.progress[i] + 1e-6 >= need:
                camp.slots[i] = empty_stack()
                camp.progress[i] = 0.0
                self._refresh(x, y, z)
                return make_stack(done[0], done[1])
        for i, slot in enumerate(camp.slots):
            sid = stack_id(slot)
            if sid:
                taken = slot
                camp.slots[i] = empty_stack()
                camp.progress[i] = 0.0
                self._refresh(x, y, z)
                return taken
        return None

    def update(self, dt):
        dt = max(0.0, float(dt))
        for camp in list(self.campfires.values()):
            if not is_campfire_block(self.world.get_block(camp.x, camp.y, camp.z)):
                self.campfires.pop(camp.pos, None)
                continue
            if not camp.lit:
                continue
            for i, slot in enumerate(camp.slots):
                sid = stack_id(slot)
                if not sid:
                    camp.progress[i] = 0.0
                    continue
                done = smelt_match(sid, recipe_types=("cooking",))
                if done is None:
                    continue
                need = float(done[2])
                camp.progress[i] = min(need, camp.progress[i] + dt)
                if camp.progress[i] + 1e-6 >= need and sid != done[0]:
                    camp.slots[i] = make_stack(done[0], done[1])
                    camp.progress[i] = need
                    self._refresh(camp.x, camp.y, camp.z)
        for pot in list(self.cauldrons.values()):
            if not is_cauldron_block(self.world.get_block(pot.x, pot.y, pot.z)):
                self.cauldrons.pop(pot.pos, None)
                continue
            if not pot.fluid or not pot.ingredient:
                continue
            kind, fire_scale = heat_under(self.world, pot.x, pot.y, pot.z, brewing=self)
            if not kind or fire_scale <= 0:
                continue
            recipe = find_brew_recipe(pot.ingredient, pot.fluid, pot.block_id, kind)
            if recipe is None:
                continue
            speed = cauldron_heat_speed(pot.block_id) * fire_scale
            pot.heat += dt * speed
            if pot.heat + 1e-6 >= recipe.heat_time:
                pot.fluid = recipe.result_fluid
                pot.ingredient = ""
                pot.heat = 0.0
                self._refresh(pot.x, pot.y, pot.z)
        self._catch_fluid_from_above()

    def _catch_fluid_from_above(self):
        """A source sitting on an empty cauldron pours in instead of spreading."""
        from server.fluid import get_fluid_type, is_fluid_source

        world = self.world
        if world is None:
            return
        for pot in list(self.cauldrons.values()):
            if pot.fluid or not is_cauldron_block(world.get_block(pot.x, pot.y, pot.z)):
                continue
            above = world.get_block(pot.x, pot.y + 1, pot.z)
            if not is_fluid_source(above):
                continue
            fluid_id = get_fluid_type(above)
            if not fluid_id or not cauldron_allows_fluid(pot.block_id, fluid_id):
                continue
            if self.fill_cauldron(pot.x, pot.y, pot.z, fluid_id):
                world.set_block(pot.x, pot.y + 1, pot.z, "air")

    def export(self):
        return {
            "version": 1,
            "cauldrons": [c.to_dict() for c in self.cauldrons.values() if c.fluid or c.ingredient],
            "campfires": [c.to_dict() for c in self.campfires.values() if c.lit or any(stack_id(s) for s in c.slots)],
        }

    def import_data(self, data):
        self.cauldrons = {}
        self.campfires = {}
        if not data:
            return
        for entry in data.get("cauldrons") or []:
            if isinstance(entry, dict):
                pot = Cauldron.from_dict(entry)
                self.cauldrons[pot.pos] = pot
        for entry in data.get("campfires") or []:
            if isinstance(entry, dict):
                camp = Campfire.from_dict(entry)
                self.campfires[camp.pos] = camp

    def save(self):
        store = getattr(self.world, "store", None)
        if store is None or not hasattr(store, "write_meta"):
            return
        store.write_meta(SAVE_FILE, self.export())

    def _load(self):
        store = getattr(self.world, "store", None)
        if store is None or not hasattr(store, "read_meta"):
            return
        self.import_data(store.read_meta(SAVE_FILE))


BREW_RECIPES = load_brew_recipes()
