"""Per-block data for structure, jigsaw, and data blocks."""

from server.blocks import BLOCKS

SAVE_FILE = "structure_markers.json"

STRUCTURE_BLOCK = "structure_block"
JIGSAW = "jigsaw"
DATA_BLOCK = "data_block"
STRUCTURE_VOID = "structure_void"

MARKER_BLOCKS = (STRUCTURE_BLOCK, JIGSAW, DATA_BLOCK)
MAX_SIZE = 64

_FACINGS = ("north", "south", "east", "west", "up", "down")
_FACE_VEC = {
    "north": (0, 0, -1),
    "south": (0, 0, 1),
    "west": (-1, 0, 0),
    "east": (1, 0, 0),
    "up": (0, 1, 0),
    "down": (0, -1, 0),
}
_OPPOSITE = {
    "north": "south",
    "south": "north",
    "west": "east",
    "east": "west",
    "up": "down",
    "down": "up",
}


def _block_id(block_or_id):
    if not block_or_id:
        return ""
    if isinstance(block_or_id, str):
        return block_or_id
    return str(getattr(block_or_id, "id", "") or "")


def marker_kind(block_or_id):
    block_id = _block_id(block_or_id)
    if block_id in MARKER_BLOCKS:
        return block_id
    block = BLOCKS.get(block_id)
    if block is None:
        return None
    base = str(getattr(block, "base_id", block_id) or block_id)
    return base if base in MARKER_BLOCKS else None


def is_marker_block(block_or_id):
    return marker_kind(block_or_id) is not None


def block_facing(block_or_id, default="south"):
    block_id = _block_id(block_or_id)
    block = BLOCKS.get(block_id)
    if block is None:
        return default
    facing = str((block.properties or {}).get("facing") or default)
    return normalize_facing(facing)


def jigsaw_variant(facing):
    from server.blocks import rotation_variant

    return rotation_variant(JIGSAW, normalize_facing(facing))


def apply_jigsaw_facing(world, x, y, z, facing):
    facing = normalize_facing(facing)
    markers = getattr(world, "structure_markers", None)
    if markers is not None:
        marker = markers.get_or_create(x, y, z, block_id=JIGSAW) or default_marker(JIGSAW)
        marker["facing"] = facing
        markers.set(x, y, z, marker)
    world.set_block(x, y, z, jigsaw_variant(facing), simulate=False)
    return facing


def cycle_jigsaw_facing(world, x, y, z):
    order = ("south", "west", "north", "east")
    markers = getattr(world, "structure_markers", None)
    current = "south"
    if markers is not None:
        marker = markers.at(x, y, z)
        if marker is not None:
            current = normalize_facing(marker.get("facing"))
    else:
        current = block_facing(world.get_block(x, y, z))
    if current not in order:
        current = "south"
    nxt = order[(order.index(current) + 1) % len(order)]
    return apply_jigsaw_facing(world, x, y, z, nxt)


def structure_aabb(marker, x, y, z):
    from server.structure_templates import structure_region

    origin, size = structure_region(marker, x, y, z)
    ox, oy, oz = origin
    sx, sy, sz = size
    return (ox, oy, oz, ox + sx, oy + sy, oz + sz)


def iter_structure_guides(world, eye, target=None, held_id="", view_range=48):
    """World-space overlays for structure and jigsaw blocks.

    Yields ``("box", aabb, mode, focused)`` or ``("arrow", x, y, z, facing, focused)``.
    """
    markers = getattr(world, "structure_markers", None)
    if markers is None:
        return
    ex, ey, ez = (int(eye[0]), int(eye[1]), int(eye[2]))
    focused = None
    if target is not None:
        focused = (int(target[0]), int(target[1]), int(target[2]))
    held = str(held_id or "")
    show_boxes = held in (STRUCTURE_BLOCK, "structure_block") or (
        focused is not None and marker_kind(world.get_block(*focused)) == STRUCTURE_BLOCK
    )
    show_arrows = held in (JIGSAW, "jigsaw") or (
        focused is not None and marker_kind(world.get_block(*focused)) == JIGSAW
    )
    for (x, y, z), marker in markers.markers.items():
        kind = marker.get("kind") or marker_kind(world.get_block(x, y, z))
        is_focus = focused == (x, y, z)
        dist = abs(x - ex) + abs(y - ey) + abs(z - ez)
        if kind == STRUCTURE_BLOCK and (is_focus or (show_boxes and dist <= view_range)):
            yield ("box", structure_aabb(marker, x, y, z), str(marker.get("mode") or "save"), is_focus)
        elif kind == JIGSAW and (is_focus or (show_arrows and dist <= 16)):
            yield ("arrow", x, y, z, normalize_facing(marker.get("facing")), is_focus)


def is_structure_void(block_or_id):
    block_id = block_or_id if isinstance(block_or_id, str) else getattr(block_or_id, "id", "")
    return block_id == STRUCTURE_VOID


def facing_vector(facing):
    return _FACE_VEC.get(str(facing or "south"), (0, 0, 1))


def opposite_facing(facing):
    return _OPPOSITE.get(str(facing or "south"), "north")


def normalize_facing(facing):
    value = str(facing or "south").lower()
    return value if value in _FACINGS else "south"


def clamp_size(size):
    out = []
    for value in list(size or ())[:3]:
        try:
            out.append(max(1, min(MAX_SIZE, int(value))))
        except (TypeError, ValueError):
            out.append(1)
    while len(out) < 3:
        out.append(1)
    return out


def clamp_offset(offset):
    out = []
    for value in list(offset or ())[:3]:
        try:
            out.append(max(-MAX_SIZE, min(MAX_SIZE, int(value))))
        except (TypeError, ValueError):
            out.append(0)
    while len(out) < 3:
        out.append(0)
    return out


def default_marker(block_id):
    kind = marker_kind(block_id) or str(block_id or "")
    if kind == STRUCTURE_BLOCK:
        return {
            "kind": STRUCTURE_BLOCK,
            "name": "",
            "mode": "save",
            "size": [5, 5, 5],
            "offset": [0, 1, 0],
        }
    if kind == JIGSAW:
        return {
            "kind": JIGSAW,
            "name": "",
            "target": "",
            "pool": "",
            "replacement": "air",
            "facing": block_facing(block_id),
        }
    if kind == DATA_BLOCK:
        return {
            "kind": DATA_BLOCK,
            "mode": "chest",
            "loot": "",
            "mob": "",
        }
    return {"kind": kind}


def _pos_key(x, y, z):
    return (int(x), int(y), int(z))


class StructureMarkerSystem:
    def __init__(self, world):
        self.world = world
        self.markers = {}
        self._load()

    def at(self, x, y, z):
        return self.markers.get(_pos_key(x, y, z))

    def get_or_create(self, x, y, z, block_id=None):
        pos = _pos_key(x, y, z)
        block_id = block_id or self.world.get_block(*pos)
        kind = marker_kind(block_id)
        if kind is None:
            return None
        marker = self.markers.get(pos)
        if marker is None:
            marker = default_marker(block_id)
            self.markers[pos] = marker
        marker["kind"] = kind
        return marker

    def sync_block(self, x, y, z, block_id=None):
        block_id = block_id or self.world.get_block(x, y, z)
        marker = self.get_or_create(x, y, z, block_id=block_id)
        if marker is not None and marker.get("kind") == JIGSAW:
            marker["facing"] = block_facing(block_id)
        return marker

    def set(self, x, y, z, data):
        pos = _pos_key(x, y, z)
        marker = dict(data or {})
        marker["kind"] = marker_kind(marker.get("kind") or self.world.get_block(*pos)) or str(marker.get("kind") or "")
        if marker["kind"] == STRUCTURE_BLOCK:
            marker["size"] = clamp_size(marker.get("size"))
            marker["offset"] = clamp_offset(marker.get("offset"))
            marker["mode"] = "load" if str(marker.get("mode")) == "load" else "save"
            marker["name"] = str(marker.get("name") or "")
        elif marker["kind"] == JIGSAW:
            marker["facing"] = normalize_facing(marker.get("facing"))
            marker["name"] = str(marker.get("name") or "")
            marker["target"] = str(marker.get("target") or "")
            marker["pool"] = str(marker.get("pool") or "")
            replacement = str(marker.get("replacement") or "air")
            marker["replacement"] = replacement if replacement in BLOCKS or replacement in ("", "air") else "air"
        elif marker["kind"] == DATA_BLOCK:
            marker["mode"] = "spawn" if str(marker.get("mode")) == "spawn" else "chest"
            marker["loot"] = str(marker.get("loot") or "")
            marker["mob"] = str(marker.get("mob") or "")
        self.markers[pos] = marker
        return marker

    def break_at(self, x, y, z):
        return self.markers.pop(_pos_key(x, y, z), None)

    def export(self):
        entries = []
        for (x, y, z), marker in sorted(self.markers.items()):
            entry = dict(marker)
            entry["x"] = x
            entry["y"] = y
            entry["z"] = z
            entries.append(entry)
        return entries

    def import_data(self, data):
        self.markers = {}
        if not data:
            return
        entries = data.get("markers", data) if isinstance(data, dict) else data
        if not isinstance(entries, list):
            return
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            try:
                x, y, z = int(entry["x"]), int(entry["y"]), int(entry["z"])
            except (KeyError, TypeError, ValueError):
                continue
            self.set(x, y, z, entry)

    def save(self):
        store = getattr(self.world, "store", None)
        if store is None or not hasattr(store, "write_meta"):
            return
        store.write_meta(SAVE_FILE, {"version": 1, "markers": self.export()})

    def _load(self):
        store = getattr(self.world, "store", None)
        if store is None or not hasattr(store, "read_meta"):
            return
        self.import_data(store.read_meta(SAVE_FILE))
