"""Data-driven world generators.

JSON files in ``assets/world_types`` choose noise terrain or a flat column of
layers. Worlds store the type id on the save so it survives reload.
"""

import json
import re
from pathlib import Path

from server.blocks import ASSETS, BLOCKS, WORLD_HEIGHT, block_index

_ID = re.compile(r"[a-z0-9_]+")


class WorldType:
    def __init__(self, type_id, data):
        self.id = type_id
        self.generator = str(data.get("generator") or "noise").lower()
        if self.generator not in ("noise", "flat"):
            self.generator = "noise"
        is_flat = self.generator == "flat"
        self.caves = bool(data["caves"]) if "caves" in data else not is_flat
        self.features = bool(data["features"]) if "features" in data else not is_flat
        self.structures = bool(data["structures"]) if "structures" in data else not is_flat
        self.decorations = bool(data["decorations"]) if "decorations" in data else not is_flat
        self.trees = bool(data["trees"]) if "trees" in data else not is_flat
        self.biome = str(data.get("biome") or "plains")
        layers = []
        for entry in data.get("layers") or ():
            if isinstance(entry, dict):
                block = str(entry.get("block") or "stone")
                height = int(entry.get("height") or 1)
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                block, height = str(entry[0]), int(entry[1])
            else:
                continue
            if block not in BLOCKS:
                continue
            layers.append((block, max(1, height)))
        if is_flat and not layers:
            layers = [("stone", 1), ("dirt", 2), ("grass", 1)]
        self.layers = tuple(layers)
        self._column = None

    @property
    def surface_y(self):
        if not self.layers:
            return 63
        return min(WORLD_HEIGHT - 2, sum(height for _block, height in self.layers) - 1)

    def column_indices(self):
        if self._column is not None:
            return self._column
        column = [0] * WORLD_HEIGHT
        y = 0
        for block, height in self.layers:
            idx = block_index(block)
            for _ in range(height):
                if y >= WORLD_HEIGHT:
                    break
                column[y] = idx
                y += 1
        self._column = tuple(column)
        return self._column


def load_world_types(folder=None):
    root = Path(folder) if folder is not None else ASSETS / "world_types"
    types = {}
    if root.is_dir():
        for path in sorted(root.iterdir()):
            if path.suffix != ".json":
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, dict):
                continue
            type_id = str(data.get("id", path.stem))
            if not _ID.fullmatch(type_id) or type_id in types:
                continue
            types[type_id] = WorldType(type_id, data)
    if "default" not in types:
        types["default"] = WorldType("default", {"generator": "noise"})
    if "superflat" not in types:
        types["superflat"] = WorldType(
            "superflat",
            {
                "generator": "flat",
                "layers": [{"block": "stone", "height": 1}, {"block": "dirt", "height": 2}, {"block": "grass", "height": 1}],
            },
        )
    return types


WORLD_TYPES = load_world_types()
WORLD_TYPE_ORDER = tuple(key for key in ("default", "superflat") if key in WORLD_TYPES) + tuple(
    key for key in WORLD_TYPES if key not in ("default", "superflat")
)


def resolve_world_type(value):
    if isinstance(value, WorldType):
        return value
    type_id = str(value or "default")
    return WORLD_TYPES.get(type_id) or WORLD_TYPES["default"]


def next_world_type_id(current):
    order = WORLD_TYPE_ORDER or ("default",)
    current = str(current or "default")
    if current not in order:
        return order[0]
    return order[(order.index(current) + 1) % len(order)]


def world_type_label(type_id):
    names = {"default": "Default", "superflat": "Superflat"}
    return names.get(str(type_id or "default"), str(type_id).replace("_", " ").title())
