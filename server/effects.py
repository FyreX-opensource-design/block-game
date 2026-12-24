"""Data-driven potion effects.

Each file in ``assets/effects`` (``.json`` or ``.lua``) is one effect. Hosts
(players and mobs) keep an :class:`EffectSet` and tick it every frame.
"""

from __future__ import annotations

import json
from pathlib import Path

from server.blocks import ASSETS
from server.lua import load_table

_ID = __import__("re").compile(r"[a-z0-9_]+")


class Effect:
    def __init__(
        self,
        effect_id,
        name,
        color=(180, 180, 180),
        beneficial=True,
        instant=False,
        modifiers=None,
        tick=None,
        heal=0.0,
        clears=False,
        source="",
    ):
        self.id = str(effect_id)
        self.name = str(name)
        self.color = tuple(int(c) for c in color[:3])
        self.beneficial = bool(beneficial)
        self.instant = bool(instant)
        self.modifiers = dict(modifiers or {})
        self.tick = dict(tick or {})
        self.heal = float(heal)
        self.clears = bool(clears)
        self.source = str(source)

    def scale(self, amplifier):
        amp = max(0, int(amplifier))
        return 1.0 + amp


class EffectInstance:
    def __init__(self, effect_id, duration=0.0, amplifier=0, source="", taken=None, dealt=None):
        self.id = str(effect_id)
        self.duration = float(duration)
        self.amplifier = max(0, int(amplifier))
        self.source = str(source or "")
        self.timer = 0.0
        self.taken = dict(taken or {})
        self.dealt = dict(dealt or {})

    def to_dict(self):
        data = {
            "id": self.id,
            "duration": round(self.duration, 3),
            "amplifier": self.amplifier,
            "source": self.source,
        }
        if self.taken:
            data["taken"] = dict(self.taken)
        if self.dealt:
            data["dealt"] = dict(self.dealt)
        return data

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            return None
        effect_id = str(data.get("id", "")).strip().lower()
        if not effect_id:
            return None
        return cls(
            effect_id,
            duration=float(data.get("duration", 0.0) or 0.0),
            amplifier=int(data.get("amplifier", 0) or 0),
            source=str(data.get("source", "") or ""),
            taken=data.get("taken") or {},
            dealt=data.get("dealt") or {},
        )


class EffectSet:
    def __init__(self):
        self._active = {}

    def __iter__(self):
        return iter(self._active.values())

    def __len__(self):
        return len(self._active)

    def get(self, effect_id):
        return self._active.get(str(effect_id or "").strip().lower())

    def has(self, effect_id):
        return self.get(effect_id) is not None

    def amplifier(self, effect_id):
        inst = self.get(effect_id)
        return inst.amplifier if inst is not None else -1

    def clear(self):
        self._active.clear()

    def remove(self, effect_id):
        self._active.pop(str(effect_id or "").strip().lower(), None)

    def add(self, effect_id, duration=0.0, amplifier=0, source="", damage_type=None, taken=None, dealt=None):
        from server.damage import scale_effect

        effect_id = str(effect_id or "").strip().lower()
        effect = EFFECTS.get(effect_id)
        if effect is None:
            return None
        duration, amplifier = scale_effect(effect_id, duration, amplifier, damage_type)
        if effect.clears:
            self.clear()
            return effect
        if effect.instant:
            return effect
        existing = self._active.get(effect_id)
        if existing is None or amplifier > existing.amplifier or (
            amplifier == existing.amplifier and duration > existing.duration
        ):
            inst = EffectInstance(
                effect_id,
                duration=duration,
                amplifier=amplifier,
                source=source,
                taken=taken if taken is not None else getattr(existing, "taken", None),
                dealt=dealt if dealt is not None else getattr(existing, "dealt", None),
            )
            if existing is not None:
                inst.timer = existing.timer
                if taken is None and existing.taken:
                    inst.taken = dict(existing.taken)
                if dealt is None and existing.dealt:
                    inst.dealt = dict(existing.dealt)
            self._active[effect_id] = inst
        elif existing is not None:
            if taken:
                existing.taken.update(taken)
            if dealt:
                existing.dealt.update(dealt)
        return effect

    def modifier(self, name, default=0.0):
        total = 0.0
        found = False
        for inst in self._active.values():
            effect = EFFECTS.get(inst.id)
            if effect is None:
                continue
            raw = effect.modifiers.get(name)
            if raw is None:
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            found = True
            total += value * effect.scale(inst.amplifier)
        return total if found else float(default)

    def damage_taken(self, damage_id):
        scale = 1.0
        key = str(damage_id or "").strip().lower()
        for inst in self._active.values():
            effect = EFFECTS.get(inst.id)
            table = {}
            if effect is not None and isinstance(effect.modifiers.get("damage"), dict):
                table.update(effect.modifiers.get("damage"))
            if inst.taken:
                table.update(inst.taken)
            if not table:
                continue
            if key in table:
                factor = float(table[key])
            elif "*" in table:
                factor = float(table["*"])
            else:
                continue
            extra = max(0, inst.amplifier) * 0.2
            if factor < 1.0:
                factor = max(0.0, factor - extra * (1.0 - factor))
            else:
                factor = factor + extra * (factor - 1.0)
            scale *= factor
        return scale

    def damage_dealt(self, damage_id):
        scale = 1.0
        strength = self.amplifier("strength")
        if strength >= 0:
            scale *= 1.0 + 0.3 * (strength + 1)
        weakness = self.amplifier("weakness")
        if weakness >= 0:
            scale *= max(0.1, 1.0 - 0.2 * (weakness + 1))
        key = str(damage_id or "").strip().lower()
        for inst in self._active.values():
            effect = EFFECTS.get(inst.id)
            table = {}
            if effect is not None and isinstance(effect.modifiers.get("dealt"), dict):
                table.update(effect.modifiers.get("dealt"))
            if inst.dealt:
                table.update(inst.dealt)
            if not table:
                continue
            if key in table:
                factor = float(table[key])
            elif "*" in table:
                factor = float(table["*"])
            else:
                continue
            extra = max(0, inst.amplifier) * 0.2
            if factor < 1.0:
                factor = max(0.0, factor - extra * (1.0 - factor))
            else:
                factor = factor + extra * (factor - 1.0)
            scale *= factor
        return scale

    def tick(self, dt, host=None):
        events = []
        expired = []
        dt = max(0.0, float(dt))
        for effect_id, inst in list(self._active.items()):
            effect = EFFECTS.get(effect_id)
            if effect is None:
                expired.append(effect_id)
                continue
            inst.duration -= dt
            tick = effect.tick
            if tick and host is not None:
                interval = float(tick.get("interval", 1.0) or 1.0)
                inst.timer += dt
                while inst.timer + 1e-9 >= interval:
                    inst.timer -= interval
                    events.extend(_apply_tick(effect, inst, host))
            if inst.duration <= 0.0:
                expired.append(effect_id)
        for effect_id in expired:
            self._active.pop(effect_id, None)
        return events

    def to_list(self):
        return [inst.to_dict() for inst in self._active.values()]

    def load_list(self, rows):
        self._active = {}
        if not rows:
            return
        for row in rows:
            inst = EffectInstance.from_dict(row)
            if inst is not None and inst.id in EFFECTS:
                self._active[inst.id] = inst


def _apply_tick(effect, inst, host):
    events = []
    tick = effect.tick or {}
    heal = float(tick.get("heal", 0.0) or 0.0) * effect.scale(inst.amplifier)
    if heal and hasattr(host, "set_health"):
        host.set_health(float(getattr(host, "health", 0.0)) + heal)
    damage = float(tick.get("damage", 0.0) or 0.0) * effect.scale(inst.amplifier)
    if damage > 0:
        from server.damage import apply_typed_damage, get_damage_type

        dtype = get_damage_type(tick.get("damage_type") or effect.id)
        min_health = tick.get("min_health")
        if min_health is not None and float(getattr(host, "health", 0.0)) <= float(min_health):
            return events
        apply_typed_damage(host, damage, dtype, source=effect.id)
        events.append((effect.id, damage))
    hunger = float(tick.get("hunger", 0.0) or 0.0)
    if hunger and hasattr(host, "set_hunger"):
        host.set_hunger(float(getattr(host, "hunger", 0.0)) - hunger * effect.scale(inst.amplifier))
    return events


def apply_instant(effect, host, amplifier=0):
    if effect is None:
        return
    scale = effect.scale(amplifier)
    if effect.heal and hasattr(host, "set_health"):
        host.set_health(float(getattr(host, "health", 0.0)) + effect.heal * scale)
    tick = effect.tick or {}
    damage = float(tick.get("damage", 0.0) or 0.0) * scale
    if damage > 0:
        from server.damage import apply_typed_damage, get_damage_type

        apply_typed_damage(host, damage, get_damage_type(tick.get("damage_type") or effect.id))
    if effect.clears and hasattr(host, "effects"):
        host.effects.clear()


def effects_of(host):
    effects = getattr(host, "effects", None)
    if isinstance(effects, EffectSet):
        return effects
    return None


def apply_fluid_contact(host, fluid_id, drink=False):
    """Apply a fluid's effects. Milk and other ``drink_clears`` fluids only
    strip effects when drunk, not when standing in them."""
    from server.fluid import FLUIDS

    fluid = FLUIDS.get(str(fluid_id or ""))
    effects = effects_of(host)
    if fluid is None or effects is None:
        return False
    if drink and fluid.drink_clears:
        effects.clear()
        return True
    if not fluid.effects:
        return False
    applied = False
    for row in fluid.effects:
        effect = effects.add(
            row["id"],
            duration=float(row.get("duration") or fluid.contact_duration),
            amplifier=int(row.get("amplifier", 0) or 0),
            source=fluid.id,
        )
        if effect is not None and effect.instant:
            apply_instant(effect, host, amplifier=int(row.get("amplifier", 0) or 0))
        if effect is not None:
            applied = True
    return applied


def effect_from_mapping(fields, source="<builtin>"):
    if not isinstance(fields, dict):
        raise ValueError(f"{source}: effect file must be an object")
    effect_id = str(fields.get("id", "")).strip().lower()
    if not effect_id or _ID.fullmatch(effect_id) is None:
        raise ValueError(f"{source}: effect id must be a lowercase name")
    color = fields.get("color", (180, 180, 180))
    if isinstance(color, str) and color.startswith("#") and len(color) == 7:
        color = (int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16))
    elif isinstance(color, (list, tuple)) and len(color) >= 3:
        color = tuple(int(c) for c in color[:3])
    else:
        color = (180, 180, 180)
    beneficial = fields.get("beneficial")
    if beneficial is None:
        beneficial = not bool(fields.get("harmful", False))
    return Effect(
        effect_id,
        fields.get("name", effect_id.replace("_", " ").title()),
        color=color,
        beneficial=bool(beneficial),
        instant=bool(fields.get("instant", False)),
        modifiers=fields.get("modifiers") or {},
        tick=fields.get("tick") or {},
        heal=float(fields.get("heal", 0.0) or 0.0),
        clears=bool(fields.get("clears", fields.get("clear", False))),
        source=str(source),
    )


def load_effects(folder=None):
    root = Path(folder) if folder is not None else ASSETS / "effects"
    loaded = {}
    if root.is_dir():
        for path in sorted(root.iterdir()):
            fields = _read_file(path)
            if fields is None:
                continue
            effect = effect_from_mapping(fields, path)
            if effect.id in loaded:
                raise ValueError(f"{path}: duplicate effect id {effect.id}")
            loaded[effect.id] = effect
    return loaded


def _read_file(path):
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix == ".lua":
        return load_table(path)
    return None


EFFECTS = {}


def get_effect(effect_id):
    return EFFECTS.get(str(effect_id or "").strip().lower())


EFFECTS = load_effects()
