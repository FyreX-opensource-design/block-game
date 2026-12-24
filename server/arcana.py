"""Per-world Arcana stores keyed by creature UUID and world seed."""

import hashlib


UNDEAD_TYPES = frozenset(
    {
        "zombie",
        "desert_zombie",
        "skeleton",
        "desert_skeleton",
    }
)


def _digest(uuid_str, seed):
    raw = f"{uuid_str or ''}:{int(seed)}".encode("utf-8")
    return hashlib.sha256(raw).digest()


def max_arcana_for(uuid_str, seed):
    """Stable per-world capacity from UUID and seed, in 40–80."""
    n = int.from_bytes(_digest(uuid_str, seed)[:4], "big")
    return 40 + (n % 41)


def bind_creature(creature, world):
    """Attach an Arcana store if this creature does not already have one."""
    if creature is None or world is None:
        return creature
    uuid_str = str(getattr(creature, "uuid", "") or "")
    if not uuid_str:
        return creature
    seed = int(getattr(world, "seed", 0) or 0)
    capacity = float(max_arcana_for(uuid_str, seed))
    if getattr(creature, "max_arcana", None) is None:
        creature.max_arcana = capacity
    else:
        creature.max_arcana = float(creature.max_arcana)
    if getattr(creature, "arcana", None) is None:
        creature.arcana = float(creature.max_arcana)
    else:
        creature.arcana = max(0.0, min(float(creature.max_arcana), float(creature.arcana)))
    return creature


def restore_arcana(creature, data):
    if creature is None or not isinstance(data, dict):
        return
    if data.get("max_arcana") is not None:
        try:
            creature.max_arcana = float(data.get("max_arcana"))
        except (TypeError, ValueError):
            pass
    if data.get("arcana") is not None:
        try:
            creature.arcana = float(data.get("arcana"))
        except (TypeError, ValueError):
            pass


def drain_arcana(creature, amount):
    """Remove Arcana from a store. Returns how much was actually taken."""
    if creature is None:
        return 0.0
    have = float(getattr(creature, "arcana", 0.0) or 0.0)
    take = max(0.0, min(have, float(amount)))
    creature.arcana = have - take
    return take


def is_undead(creature):
    kind = str(getattr(creature, "mob_type", "") or getattr(creature, "type", "") or "")
    return kind in UNDEAD_TYPES
