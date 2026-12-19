"""In-world storage containers (chests and custom crates).

Any block with ``station`` set to ``chest``, ``storage``, or ``container``
opens a slot grid. Slot count comes from the block's ``slots`` field
(default 27). Contents persist in ``chests.json``.
"""

from server.blocks import BLOCKS
from server.stacks import empty_slots, normalize_stack, stack_count, stack_damage, stack_id

SAVE_FILE = "chests.json"
CHEST_STATIONS = ("chest", "storage", "container")
DEFAULT_SLOTS = 27


def is_chest_block(block_or_id):
    if not block_or_id:
        return False
    block = BLOCKS.get(block_or_id) if isinstance(block_or_id, str) else block_or_id
    if block is None:
        return False
    station = getattr(block, "station", None) or (getattr(block, "properties", None) or {}).get("station")
    return str(station or "").lower() in CHEST_STATIONS


def chest_slot_count(block_or_id, default=DEFAULT_SLOTS):
    if not is_chest_block(block_or_id):
        return 0
    block = BLOCKS.get(block_or_id) if isinstance(block_or_id, str) else block_or_id
    raw = getattr(block, "slots", None)
    if raw is None:
        raw = (getattr(block, "properties", None) or {}).get("slots")
    try:
        n = int(raw)
    except (TypeError, ValueError):
        n = default
    return max(1, n)


def chest_grid_shape(n):
    """Return (columns, rows) for a chest with ``n`` slots."""
    n = max(1, int(n))
    if n % 9 == 0:
        cols = 9
    elif n <= 9:
        cols = 3 if n > 3 else n
    elif n % 5 == 0:
        cols = 5
    else:
        cols = min(9, n)
    rows = (n + cols - 1) // cols
    return cols, rows


class Chest:
    def __init__(self, x=0, y=0, z=0, block_id="chest", slots=None):
        self.x = int(x)
        self.y = int(y)
        self.z = int(z)
        self.block_id = str(block_id or "chest")
        n = int(slots) if slots is not None else chest_slot_count(self.block_id)
        self.slots = empty_slots(max(1, n))

    @property
    def pos(self):
        return (self.x, self.y, self.z)

    def ensure_size(self, n=None):
        n = chest_slot_count(self.block_id) if n is None else int(n)
        n = max(1, n)
        if len(self.slots) == n:
            return
        old = list(self.slots)
        self.slots = empty_slots(n)
        for i, stack in enumerate(old[:n]):
            self.slots[i] = normalize_stack(stack)

    def contents(self):
        drops = []
        for stack in self.slots:
            sid = stack_id(stack)
            cnt = stack_count(stack)
            if sid and cnt > 0:
                drops.append((sid, cnt, stack_damage(stack)))
        return drops

    def is_empty(self):
        return not self.contents()

    def to_dict(self):
        return {
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "block_id": self.block_id,
            "slots": [dict(normalize_stack(s)) for s in self.slots],
        }

    @classmethod
    def from_dict(cls, data):
        block_id = data.get("block_id", "chest")
        raw_slots = data.get("slots") or []
        chest = cls(
            data.get("x", 0),
            data.get("y", 0),
            data.get("z", 0),
            block_id=block_id,
            slots=max(len(raw_slots), chest_slot_count(block_id) or DEFAULT_SLOTS),
        )
        for i, stack in enumerate(raw_slots):
            if i >= len(chest.slots):
                break
            chest.slots[i] = normalize_stack(stack)
        chest.ensure_size()
        return chest


class ChestSystem:
    def __init__(self, world):
        self.world = world
        self.chests = {}
        self._load()

    def chest_at(self, x, y, z):
        return self.chests.get((int(x), int(y), int(z)))

    def get_or_create(self, x, y, z, block_id=None):
        pos = (int(x), int(y), int(z))
        b_id = block_id or self.world.get_block(*pos)
        if not is_chest_block(b_id):
            return None
        chest = self.chests.get(pos)
        if chest is None:
            chest = Chest(*pos, block_id=b_id)
            self.chests[pos] = chest
        else:
            chest.block_id = str(b_id)
            chest.ensure_size()
        return chest

    def break_at(self, x, y, z, spawn=True):
        pos = (int(x), int(y), int(z))
        chest = self.chests.pop(pos, None)
        if chest is None or not spawn:
            return
        for item_id, count, dmg in chest.contents():
            self.world.spawn_item(item_id, count=count, pos=(pos[0] + 0.5, pos[1] + 0.4, pos[2] + 0.5), damage=dmg)

    def export(self):
        return [c.to_dict() for c in self.chests.values() if not c.is_empty()]

    def import_data(self, data):
        self.chests = {}
        if not data:
            return
        entries = data.get("chests", data) if isinstance(data, dict) else data
        if not isinstance(entries, list):
            return
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            chest = Chest.from_dict(entry)
            self.chests[chest.pos] = chest

    def save(self):
        store = getattr(self.world, "store", None)
        if store is None or not hasattr(store, "write_meta"):
            return
        store.write_meta(SAVE_FILE, {"version": 1, "chests": self.export()})

    def _load(self):
        store = getattr(self.world, "store", None)
        if store is None or not hasattr(store, "read_meta"):
            return
        self.import_data(store.read_meta(SAVE_FILE))
