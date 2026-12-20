"""Data-driven damage types.

Every file in ``assets/damage`` (``.json`` or ``.lua``) describes one damage
type. Environmental kinds (``fall``, ``suffocation``, ``starvation``,
``contact``) hook into player health. Combat kinds (``combat``, ``magic``,
``poison``) are used by weapons, potions, and brewing.

Weapons pick a type automatically from ``weapons`` on the damage asset, or from
an item's own ``damage_type`` field. Types can scale other types through
``vs`` and change potion effect duration/amplifier through ``effect_modifiers``.
Mobs can be weak or strong to a type through ``weak_to`` / ``strong_to`` /
``immune_to`` on the mob asset.
"""

import json
from pathlib import Path

from server.blocks import ASSETS
from server.lua import load_table

DEFAULT_MAX_HEALTH = 20.0
KINDS = (
    "fall",
    "suffocation",
    "starvation",
    "contact",
    "combat",
    "magic",
    "poison",
)

_BUILTIN = (
    {
        "id": "fall",
        "name": "Fall",
        "kind": "fall",
        "damage": 1.0,
        "min_distance": 3.0,
        "per_block": True,
        "message": "fell from a high place",
    },
    {
        "id": "suffocation",
        "name": "Suffocation",
        "kind": "suffocation",
        "damage": 1.0,
        "interval": 0.5,
        "message": "suffocated in a block",
    },
    {
        "id": "starvation",
        "name": "Starvation",
        "kind": "starvation",
        "damage": 1.0,
        "interval": 4.0,
        "message": "starved to death",
    },
    {
        "id": "stalagmite",
        "name": "Stalagmite",
        "kind": "fall",
        "damage": 2.0,
        "min_distance": 0.8,
        "per_block": True,
        "message": "was impaled on a stalagmite",
    },
    {
        "id": "cactus",
        "name": "Cactus",
        "kind": "contact",
        "damage": 1.0,
        "interval": 0.5,
        "message": "was pricked to death by a cactus",
    },
)


class DamageType:
    def __init__(
        self,
        damage_id,
        name,
        kind,
        damage,
        message="",
        min_distance=3.0,
        per_block=True,
        interval=0.5,
        weapons=(),
        vs=None,
        on_hit=(),
        effect_modifiers=None,
        priority=0,
        source="",
    ):
        self.id = str(damage_id)
        self.name = str(name)
        self.kind = str(kind)
        self.damage = float(damage)
        self.message = str(message)
        self.min_distance = float(min_distance)
        self.per_block = bool(per_block)
        self.interval = float(interval)
        self.weapons = tuple(str(w).lower() for w in weapons if w)
        self.vs = {str(k).lower(): float(v) for k, v in dict(vs or {}).items()}
        self.on_hit = tuple(on_hit or ())
        self.effect_modifiers = dict(effect_modifiers or {})
        self.priority = int(priority)
        self.source = str(source)

    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "damage": self.damage,
            "message": self.message,
            "min_distance": self.min_distance,
            "per_block": self.per_block,
            "interval": self.interval,
            "weapons": list(self.weapons),
            "vs": dict(self.vs),
            "priority": self.priority,
        }

    def __repr__(self):
        return f"DamageType({self.id!r}, kind={self.kind!r}, damage={self.damage})"


def damage_type_from_mapping(fields, source="<builtin>"):
    if not isinstance(fields, dict):
        raise ValueError(f"{source}: damage type file must be an object")

    damage_id = str(fields.get("id", "")).strip().lower()
    if not damage_id:
        raise ValueError(f"{source}: damage type id is required")

    kind = str(fields.get("kind", damage_id)).strip().lower()
    if not kind:
        raise ValueError(f"{source}: damage kind is required")
    if kind not in KINDS:
        raise ValueError(f"{source}: unknown damage kind {kind!r} (expected one of {', '.join(KINDS)})")

    damage = _number(fields.get("damage", 1.0), "damage", source)
    if damage < 0:
        raise ValueError(f"{source}: damage must be zero or greater")

    min_distance = _number(fields.get("min_distance", 3.0), "min_distance", source)
    if min_distance < 0:
        raise ValueError(f"{source}: min_distance must be zero or greater")

    interval = _number(fields.get("interval", 0.5), "interval", source)
    if interval <= 0:
        raise ValueError(f"{source}: interval must be greater than zero")

    weapons = fields.get("weapons", fields.get("tools", ()))
    if isinstance(weapons, str):
        weapons = (weapons,)
    on_hit = fields.get("on_hit", fields.get("effects", ()))
    if isinstance(on_hit, dict):
        on_hit = (on_hit,)
    elif not isinstance(on_hit, (list, tuple)):
        on_hit = ()

    return DamageType(
        damage_id,
        fields.get("name", damage_id.replace("_", " ").title()),
        kind,
        damage,
        message=fields.get("message", ""),
        min_distance=min_distance,
        per_block=bool(fields.get("per_block", True)),
        interval=interval,
        weapons=weapons or (),
        vs=fields.get("vs") or {},
        on_hit=tuple(on_hit),
        effect_modifiers=fields.get("effect_modifiers") or {},
        priority=int(fields.get("priority", 0) or 0),
        source=source,
    )


def load_damage_types(folder=None):
    root = Path(folder) if folder is not None else ASSETS / "damage"
    types = {}
    if root.is_dir():
        for path in sorted(root.iterdir()):
            fields = _read_file(path)
            if fields is None:
                continue
            damage_type = damage_type_from_mapping(fields, path)
            if damage_type.id in types:
                raise ValueError(f"{path}: duplicate damage type id {damage_type.id}")
            types[damage_type.id] = damage_type
    if not types:
        for fields in _BUILTIN:
            damage_type = damage_type_from_mapping(fields)
            types[damage_type.id] = damage_type
    return types


DAMAGE_TYPES = {}


def get_damage_type(damage_id):
    if damage_id is None:
        return None
    if isinstance(damage_id, DamageType):
        return damage_id
    return DAMAGE_TYPES.get(str(damage_id or "").strip().lower())


def damage_types_for_kind(kind):
    kind = str(kind or "").strip().lower()
    return tuple(damage_type for damage_type in DAMAGE_TYPES.values() if damage_type.kind == kind)


def damage_type_for_item(item):
    """Primary combat type for a held item. Tools are assigned from damage assets."""
    if item is None:
        return get_damage_type("blunt")
    shares = getattr(item, "damage_types", None) or ()
    if shares:
        best = max(shares, key=lambda row: row[1])
        found = get_damage_type(best[0])
        if found is not None:
            return found
    explicit = getattr(item, "damage_type", None) or ""
    if explicit:
        found = get_damage_type(explicit)
        if found is not None:
            return found
    tool = str(getattr(item, "tool", "") or "").lower()
    matches = [dtype for dtype in DAMAGE_TYPES.values() if tool and tool in dtype.weapons]
    if matches:
        matches.sort(key=lambda d: (-d.priority, d.id))
        return matches[0]
    return get_damage_type("blunt")


def damage_shares_for_item(item):
    """(DamageType, share) pairs for one attack. Shares sum to at most 1.0."""
    if item is None:
        dtype = get_damage_type("blunt")
        return ((dtype, 1.0),) if dtype is not None else ()
    raw = getattr(item, "damage_types", None) or ()
    shares = []
    used = 0.0
    for type_id, share in raw:
        dtype = get_damage_type(type_id)
        if dtype is None:
            continue
        part = max(0.0, min(1.0 - used, float(share)))
        if part <= 0:
            continue
        shares.append((dtype, part))
        used += part
        if used >= 1.0:
            break
    if shares:
        return tuple(shares)
    dtype = damage_type_for_item(item)
    if dtype is None:
        return ()
    return ((dtype, 1.0),)


def scale_effect(effect_id, duration, amplifier, damage_type):
    dtype = get_damage_type(damage_type)
    if dtype is None:
        return float(duration), max(0, int(amplifier))
    table = dtype.effect_modifiers.get(str(effect_id or "").strip().lower())
    if not isinstance(table, dict):
        return float(duration), max(0, int(amplifier))
    duration = float(duration) * float(table.get("duration", 1.0) or 1.0)
    amplifier = int(amplifier) + int(table.get("amplifier", 0) or 0)
    return max(0.0, duration), max(0, amplifier)


def target_affinity(target, damage_id):
    """How much of this type the target's body takes. 1.0 if it has no table."""
    if target is None:
        return 1.0
    table = getattr(target, "damage_taken", None)
    if not table:
        mob_type = getattr(target, "mob_type", None)
        if mob_type:
            from server.mobs import MOBS

            spec = MOBS.get(mob_type)
            table = getattr(spec, "damage_taken", None) if spec is not None else None
    if not table:
        return 1.0
    key = str(damage_id or "").strip().lower()
    if key in table:
        return max(0.0, float(table[key]))
    wildcard = table.get("*")
    if wildcard is not None:
        return max(0.0, float(wildcard))
    return 1.0


def scaled_damage(amount, damage_type, target=None, attacker=None, item=None):
    amount = float(amount)
    dtype = get_damage_type(damage_type)
    if dtype is None and item is not None:
        dtype = damage_type_for_item(item)
    if dtype is None:
        dtype = get_damage_type("blunt")
    from server.effects import effects_of

    atk_effects = effects_of(attacker)
    tgt_effects = effects_of(target)
    if atk_effects is not None:
        amount *= atk_effects.damage_dealt(dtype.id if dtype else "")
    if tgt_effects is not None:
        amount *= tgt_effects.damage_taken(dtype.id if dtype else "")
    amount *= target_affinity(target, dtype.id if dtype else "")
    if dtype is not None:
        vs_all = dtype.vs.get("*")
        if vs_all is not None:
            amount *= float(vs_all)
        other = _target_damage_type(target)
        if other is not None and other.id != dtype.id and other.id in dtype.vs:
            amount *= float(dtype.vs[other.id])
    return max(0.0, amount), dtype


def _target_damage_type(target):
    if target is None:
        return None
    held = getattr(target, "held_item", None)
    if not held:
        return None
    from server.items import ITEMS

    item = ITEMS.get(held) if isinstance(held, str) else held
    if item is None:
        return None
    return damage_type_for_item(item)


def apply_on_hit_effects(target, damage_type, attacker=None):
    dtype = get_damage_type(damage_type)
    if dtype is None or not dtype.on_hit:
        return
    from server.effects import effects_of

    effects = effects_of(target)
    if effects is None:
        return
    for entry in dtype.on_hit:
        if isinstance(entry, str):
            effect_id, duration, amplifier = entry, 5.0, 0
        elif isinstance(entry, dict):
            effect_id = str(entry.get("effect", entry.get("id", ""))).strip().lower()
            duration = float(entry.get("duration", 5.0) or 0.0)
            amplifier = int(entry.get("amplifier", 0) or 0)
            chance = float(entry.get("chance", 1.0) or 1.0)
            if chance < 1.0:
                import random

                if random.random() > chance:
                    continue
        else:
            continue
        if not effect_id:
            continue
        applied = effects.add(effect_id, duration=duration, amplifier=amplifier, source=dtype.id, damage_type=dtype)
        from server.effects import EFFECTS, apply_instant

        effect = EFFECTS.get(effect_id)
        if effect is not None and effect.instant:
            apply_instant(effect, target, amplifier=amplifier)


def apply_typed_damage(target, amount, damage_type, attacker=None, item=None, source="", knockback_dir=None, world=None):
    """Deal scaled damage of ``damage_type`` to a player or mob."""
    amount, dtype = scaled_damage(amount, damage_type, target=target, attacker=attacker, item=item)
    if amount <= 0:
        return 0.0 if hasattr(target, "health") and not hasattr(target, "alive") else False
    apply_on_hit_effects(target, dtype, attacker=attacker)
    if hasattr(target, "take_damage"):
        try:
            return target.take_damage(
                amount,
                damage_type=dtype,
                attacker=attacker,
                item=item,
                knockback_dir=knockback_dir,
                world=world,
                _typed=True,
            )
        except TypeError:
            try:
                return target.take_damage(amount, damage_type=dtype)
            except TypeError:
                return target.take_damage(amount)
    return 0.0


def strike(target, amount, attacker=None, item=None, world=None, knockback_dir=None):
    """Melee hit using the item's damage shares, totaling at most the attack."""
    shares = damage_shares_for_item(item)
    if not shares:
        return apply_typed_damage(
            target,
            amount,
            get_damage_type("blunt"),
            attacker=attacker,
            item=item,
            world=world,
            knockback_dir=knockback_dir,
        )
    total = 0.0
    primary = shares[0][0]
    last = None
    for dtype, share in shares:
        scaled, resolved = scaled_damage(float(amount) * share, dtype, target=target, attacker=attacker, item=item)
        apply_on_hit_effects(target, resolved, attacker=attacker)
        total += scaled
        last = resolved
        if resolved is not None:
            primary = resolved
    if total <= 0:
        return 0.0 if hasattr(target, "health") and not hasattr(target, "alive") else False
    if hasattr(target, "take_damage"):
        try:
            return target.take_damage(
                total,
                damage_type=primary or last,
                attacker=attacker,
                item=item,
                knockback_dir=knockback_dir,
                world=world,
                _typed=True,
            )
        except TypeError:
            try:
                return target.take_damage(total, damage_type=primary)
            except TypeError:
                return target.take_damage(total)
    return 0.0


def _read_file(path):
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix == ".lua":
        return load_table(path)
    return None


def _number(value, name, source):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{source}: {name} must be a number")
    return float(value)


DAMAGE_TYPES = load_damage_types()
