"""Data-driven potions.

Each file in ``assets/potions`` describes a drinkable (and optional splash)
potion: duration, intensity, status effects, a damage type to cause on use,
and extra taken/dealt affinities while it lasts.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from server.blocks import ASSETS
from server.lua import load_table

_ID = __import__("re").compile(r"[a-z0-9_]+")


class Potion:
    def __init__(
        self,
        potion_id,
        name,
        fluid="",
        color=(180, 80, 200),
        duration=12.0,
        amplifier=0,
        splash=True,
        splash_duration=None,
        splash_radius=3.0,
        effects=(),
        hit_damage=0.0,
        hit_type="",
        taken=None,
        dealt=None,
        source="",
    ):
        self.id = str(potion_id)
        self.name = str(name)
        self.fluid = str(fluid or "")
        self.color = tuple(int(c) for c in color[:3])
        self.duration = max(0.0, float(duration))
        self.amplifier = max(0, int(amplifier))
        self.splash = bool(splash)
        if splash_duration is None:
            self.splash_duration = self.duration * 0.75 if self.duration else 0.0
        else:
            self.splash_duration = max(0.0, float(splash_duration))
        self.splash_radius = max(0.5, float(splash_radius))
        self.effects = tuple(effects or ())
        self.hit_damage = max(0.0, float(hit_damage))
        self.hit_type = str(hit_type or "").strip().lower()
        self.taken = dict(taken or {})
        self.dealt = dict(dealt or {})
        self.source = str(source)

    @property
    def drink_item(self):
        if not self.fluid:
            return ""
        if self.fluid == "water":
            return "water_bottle"
        return f"{self.fluid}_bottle"

    @property
    def splash_item(self):
        if not self.fluid:
            return ""
        if self.fluid == "water":
            return "splash_water_bottle"
        return f"splash_{self.fluid}_bottle"


def potion_from_mapping(fields, source=""):
    if not isinstance(fields, dict):
        raise ValueError(f"{source}: potion file must be an object")
    potion_id = str(fields.get("id", Path(source).stem if source else "")).strip().lower()
    if not potion_id or _ID.fullmatch(potion_id) is None:
        raise ValueError(f"{source}: potion id must be a lowercase name")
    color = fields.get("color", (180, 80, 200))
    if isinstance(color, str) and color.startswith("#") and len(color) == 7:
        color = (int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16))
    elif isinstance(color, (list, tuple)) and len(color) >= 3:
        color = tuple(int(c) for c in color[:3])
    else:
        color = (180, 80, 200)
    raw_effects = fields.get("effects", ())
    if isinstance(raw_effects, dict):
        raw_effects = (raw_effects,)
    effects = []
    for row in raw_effects or ():
        if isinstance(row, str):
            effects.append({"id": row})
        elif isinstance(row, dict) and row.get("id"):
            entry = {"id": str(row["id"]).strip().lower()}
            if row.get("duration") is not None:
                entry["duration"] = float(row.get("duration") or 0.0)
            if row.get("amplifier") is not None:
                entry["amplifier"] = int(row.get("amplifier") or 0)
            effects.append(entry)
    hit = fields.get("hit") or fields.get("damage") or {}
    if not isinstance(hit, dict):
        hit = {}
    taken = fields.get("taken") or fields.get("damage_taken") or {}
    dealt = fields.get("dealt") or fields.get("damage_dealt") or {}
    if not isinstance(taken, dict):
        taken = {}
    if not isinstance(dealt, dict):
        dealt = {}
    return Potion(
        potion_id,
        fields.get("name", potion_id.replace("_", " ").title() + " Potion"),
        fluid=str(fields.get("fluid", "") or "").strip().lower(),
        color=color,
        duration=float(fields.get("duration", 12.0) or 0.0),
        amplifier=int(fields.get("amplifier", 0) or 0),
        splash=bool(fields.get("splash", True)),
        splash_duration=fields.get("splash_duration"),
        splash_radius=float(fields.get("splash_radius", fields.get("radius", 3.0)) or 3.0),
        effects=effects,
        hit_damage=float(hit.get("damage", hit.get("amount", 0.0)) or 0.0),
        hit_type=str(hit.get("type", hit.get("damage_type", hit.get("id", ""))) or ""),
        taken={str(k).strip().lower(): float(v) for k, v in taken.items()},
        dealt={str(k).strip().lower(): float(v) for k, v in dealt.items()},
        source=str(source),
    )


def load_potions(folder=None):
    root = Path(folder) if folder is not None else ASSETS / "potions"
    loaded = {}
    if root.is_dir():
        for path in sorted(root.iterdir()):
            fields = _read_file(path)
            if fields is None:
                continue
            potion = potion_from_mapping(fields, path)
            if potion.id in loaded:
                raise ValueError(f"{path}: duplicate potion id {potion.id}")
            loaded[potion.id] = potion
    return loaded


def _read_file(path):
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix == ".lua":
        return load_table(path)
    return None


def _overlay_id(potion):
    return f"potion_{potion.id}"


def _ensure_overlay(potion):
    if not potion.taken and not potion.dealt:
        return ""
    from server.effects import Effect, EFFECTS

    eid = _overlay_id(potion)
    if eid not in EFFECTS:
        weaker = bool(potion.taken) and any(float(v) > 1.0 for v in potion.taken.values())
        EFFECTS[eid] = Effect(
            eid,
            potion.name,
            color=potion.color,
            beneficial=not weaker,
            modifiers={"damage": dict(potion.taken), "dealt": dict(potion.dealt)},
            source=potion.source,
        )
    return eid


def apply_potion(host, potion, splash=False):
    """Drink or splash ``potion`` onto ``host``. Returns True if anything applied."""
    if isinstance(potion, str):
        potion = POTIONS.get(potion) or POTION_BY_FLUID.get(potion)
    if potion is None:
        return False
    from server.effects import apply_instant, effects_of

    duration = potion.splash_duration if splash else potion.duration
    amplifier = potion.amplifier
    applied = False
    if potion.hit_damage > 0:
        from server.damage import apply_typed_damage, get_damage_type

        amount = potion.hit_damage * (1.0 + amplifier)
        apply_typed_damage(
            host,
            amount,
            get_damage_type(potion.hit_type or "magic"),
            source=potion.id,
        )
        applied = True
    effects = effects_of(host)
    if effects is None:
        return applied
    attached = False
    for row in potion.effects:
        if splash and row.get("duration") is not None and potion.duration:
            d = float(row["duration"]) * (potion.splash_duration / potion.duration)
        elif row.get("duration") is not None:
            d = float(row["duration"])
        else:
            d = duration
        amp = int(row["amplifier"]) if row.get("amplifier") is not None else amplifier
        extra_taken = potion.taken if not attached else None
        extra_dealt = potion.dealt if not attached else None
        effect = effects.add(
            row["id"],
            duration=d,
            amplifier=amp,
            source=potion.id,
            taken=extra_taken,
            dealt=extra_dealt,
        )
        if effect is not None and effect.instant:
            apply_instant(effect, host, amplifier=amp)
        if effect is not None:
            applied = True
            if not effect.instant:
                attached = True
    if (potion.taken or potion.dealt) and not attached:
        overlay = _ensure_overlay(potion)
        if overlay:
            hold = duration if duration > 0 else 8.0
            effects.add(overlay, duration=hold, amplifier=amplifier, source=potion.id)
            applied = True
    return applied


def apply_potion_from_fluid(host, fluid_id, splash=False):
    potion = POTION_BY_FLUID.get(str(fluid_id or ""))
    if potion is None:
        return False
    return apply_potion(host, potion, splash=splash)


def potion_from_item(item_id):
    item_id = str(item_id or "")
    if item_id in POTION_BY_ITEM:
        return POTION_BY_ITEM[item_id]
    from server.fluid import get_bottle_fluid

    fluid_id = get_bottle_fluid(item_id)
    if fluid_id:
        return POTION_BY_FLUID.get(fluid_id)
    return None


def is_splash_item(item_id):
    from server.fluid import FILLED_BOTTLES

    if item_id == "splash_bottle":
        return True
    pair = FILLED_BOTTLES.get(item_id)
    return pair is not None and pair[1] == "splash_bottle"


def _hosts_near(world, pos, radius, extra_hosts=()):
    hosts = []
    seen = set()

    def add(host):
        if host is None:
            return
        ident = id(host)
        if ident in seen:
            return
        seen.add(ident)
        hosts.append(host)

    for host in extra_hosts or ():
        add(host)
    if world is None:
        return hosts
    for entity in getattr(world, "entities", ()):
        if getattr(entity, "is_mob", False) and getattr(entity, "alive", True):
            add(entity)
    for player in getattr(world, "players", {}).values():
        if not getattr(player, "dead", False):
            add(player)
    r2 = float(radius) * float(radius)
    px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
    nearby = []
    for host in hosts:
        hp = getattr(host, "pos", None)
        if hp is None or len(hp) < 3:
            continue
        height = float(getattr(host, "height", 1.8) or 1.8)
        dx = float(hp[0]) - px
        dy = float(hp[1]) + height * 0.5 - py
        dz = float(hp[2]) - pz
        if dx * dx + dy * dy + dz * dz <= r2:
            nearby.append(host)
    return nearby


def apply_splash(world, pos, potion, extra_hosts=()):
    if isinstance(potion, str):
        potion = POTIONS.get(potion) or POTION_BY_FLUID.get(potion)
    if potion is None:
        return 0
    count = 0
    for host in _hosts_near(world, pos, potion.splash_radius, extra_hosts=extra_hosts):
        if apply_potion(host, potion, splash=True):
            count += 1
    return count


def _unit(direction):
    dx, dy, dz = direction
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length < 1e-8:
        return None
    return (dx / length, dy / length, dz / length)


def throw_potion(world, origin, direction, item_id, owner=""):
    """Spawn a thrown splash bottle along ``direction``."""
    potion = potion_from_item(item_id)
    unit = _unit(direction)
    if unit is None or world is None:
        return None
    speed = 14.0
    velocity = [unit[0] * speed, unit[1] * speed, unit[2] * speed]
    potion_id = potion.id if potion is not None else ""
    radius = potion.splash_radius if potion is not None else 3.0
    return world.spawn_arrow(
        item_id,
        origin,
        velocity,
        damage=0.0,
        power=1.0,
        gravity=8.0,
        owner=owner,
        recoverable=False,
        potion_id=potion_id,
        splash_radius=radius,
    )


def _index_potions(loaded):
    by_fluid = {}
    by_item = {}
    for potion in loaded.values():
        _ensure_overlay(potion)
        if potion.fluid:
            by_fluid[potion.fluid] = potion
            drink = potion.drink_item
            splash = potion.splash_item
            if drink:
                by_item[drink] = potion
            if splash:
                by_item[splash] = potion
    return by_fluid, by_item


POTIONS = load_potions()
POTION_BY_FLUID, POTION_BY_ITEM = _index_potions(POTIONS)
