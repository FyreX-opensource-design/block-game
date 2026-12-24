"""Per-entity attributes and equipment, keyed by the mob's UUID.

The same mob type can spawn with different stats and held items. Values live
on the individual, persist through ``to_dict``, and restore with the UUID.
"""

from server.stacks import empty_stack, make_stack, normalize_stack, stack_count, stack_id

EQUIP_SLOTS = ("mainhand", "offhand", "head", "chest", "legs", "feet")


class AttributeSet:
    def __init__(self, values=None):
        self.values = {}
        if values:
            for name, value in values.items():
                try:
                    self.values[str(name)] = float(value)
                except (TypeError, ValueError):
                    continue

    def get(self, name, default=0.0):
        return float(self.values.get(name, default))

    def has(self, name):
        return name in self.values

    def set(self, name, value):
        self.values[str(name)] = float(value)
        return self.values[str(name)]

    def to_mapping(self):
        return {name: round(value, 4) for name, value in self.values.items()}

    @classmethod
    def from_mapping(cls, data):
        if not isinstance(data, dict):
            return cls()
        return cls(data)


def empty_equipment():
    return {slot: empty_stack() for slot in EQUIP_SLOTS}


def equipment_from_mapping(data):
    gear = empty_equipment()
    if not isinstance(data, dict):
        return gear
    for slot in EQUIP_SLOTS:
        raw = data.get(slot)
        if raw in (None, "", {}):
            continue
        if isinstance(raw, dict):
            gear[slot] = normalize_stack(raw)
        else:
            gear[slot] = make_stack(str(raw), 1)
    return gear


def equipment_to_mapping(gear):
    out = {}
    if not isinstance(gear, dict):
        return out
    for slot in EQUIP_SLOTS:
        stack = gear.get(slot)
        if stack_id(stack) and stack_count(stack) > 0:
            out[slot] = dict(stack)
    return out
