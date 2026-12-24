"""Data-driven world structures.

Structure files live in ``assets/structures`` as JSON or Lua. Each one lists
relative blocks and where it may generate. Chunk generation stamps any
structure whose footprint reaches the current chunk. Optional chests are
filled from loot tables when the chunk is remembered.
"""

import json
import random
import re
from pathlib import Path

from server.blocks import AIR, ASSETS, BLOCKS, CHUNK_SIZE, WATER_LEVEL, WORLD_HEIGHT, block_index
from server.chest import is_chest_block
from server.lua import load_table
from server.noise import hash2

_ID = re.compile(r"[a-z0-9_]+")


class Structure:
    def __init__(self, structure_id, data):
        self.id = structure_id
        self.chance = float(data.get("chance", 0.002))
        self.dimensions = tuple(str(v) for v in data.get("dimensions", ("overworld",)))
        self.biomes = tuple(str(v) for v in data.get("biomes", ()))
        raw_biome_chance = data.get("biome_chance") or {}
        self.biome_chance = {str(k): float(v) for k, v in raw_biome_chance.items()}
        self.surface = bool(data.get("surface", True))
        self.flatten = bool(data.get("flatten", True))
        self.worldgen = bool(data.get("worldgen", True))
        self.world_types = tuple(str(v) for v in data.get("world_types") or ())
        self.y_offset = int(data.get("y_offset") or 0)
        self.start_template = str(data.get("start_template") or data.get("start") or "")
        self.seed_offset = int(data.get("seed_offset", 12011))
        if self.start_template:
            from server.structure_templates import assemble_jigsaw

            assembled = assemble_jigsaw(self.start_template)
            data = dict(data)
            data["blocks"] = assembled.get("blocks") or ()
            data["markers"] = assembled.get("markers") or ()
        blocks = []
        max_x = max_y = max_z = 0
        min_x = min_y = min_z = 0
        seen = set()
        for entry in data.get("blocks", ()):
            if isinstance(entry, dict):
                pos = entry.get("pos") or entry.get("at") or (entry.get("x"), entry.get("y"), entry.get("z"))
                block = str(entry.get("block", ""))
            else:
                pos = entry[:3]
                block = str(entry[3])
            x, y, z = int(pos[0]), int(pos[1]), int(pos[2])
            if not block:
                continue
            blocks.append((x, y, z, block))
            seen.add((x, y, z))
            min_x, max_x = min(min_x, x), max(max_x, x)
            min_y, max_y = min(min_y, y), max(max_y, y)
            min_z, max_z = min(min_z, z), max(max_z, z)
        chests = []
        for entry in data.get("chests", ()):
            if not isinstance(entry, dict):
                continue
            pos = entry.get("pos") or entry.get("at") or (entry.get("x"), entry.get("y"), entry.get("z"))
            x, y, z = int(pos[0]), int(pos[1]), int(pos[2])
            block = str(entry.get("block") or "oak_chest")
            loot = str(entry.get("loot") or entry.get("loot_table") or "")
            chests.append((x, y, z, block, loot))
            if (x, y, z) not in seen:
                blocks.append((x, y, z, block))
                seen.add((x, y, z))
            min_x, max_x = min(min_x, x), max(max_x, x)
            min_y, max_y = min(min_y, y), max(max_y, y)
            min_z, max_z = min(min_z, z), max(max_z, z)
        data_blocks = []
        for entry in data.get("markers") or ():
            if not isinstance(entry, dict):
                continue
            if str(entry.get("kind") or entry.get("block") or "") != "data_block":
                continue
            pos = entry.get("pos") or (entry.get("x"), entry.get("y"), entry.get("z"))
            if not pos or len(pos) < 3:
                continue
            x, y, z = int(pos[0]), int(pos[1]), int(pos[2])
            data_blocks.append((x, y, z, dict(entry)))
            min_x, max_x = min(min_x, x), max(max_x, x)
            min_y, max_y = min(min_y, y), max(max_y, y)
            min_z, max_z = min(min_z, z), max(max_z, z)
        self.blocks = tuple(blocks)
        self.chests = tuple(chests)
        self.data_blocks = tuple(data_blocks)
        self.min_x, self.max_x = min_x, max_x
        self.min_y, self.max_y = min_y, max_y
        self.min_z, self.max_z = min_z, max_z

    def chance_for(self, biome_id):
        if biome_id in self.biome_chance:
            return self.biome_chance[biome_id]
        return self.chance


def load_structures(folder=None):
    root = Path(folder) if folder is not None else ASSETS / "structures"
    if not root.is_dir():
        return ()
    structures = []
    seen = set()
    for path in sorted(root.iterdir()):
        data = None
        if path.suffix == ".lua":
            data = load_table(path)
        elif path.suffix == ".json":
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                data = None
        if not isinstance(data, dict):
            continue
        sid = str(data.get("id", path.stem))
        if not _ID.fullmatch(sid) or sid in seen:
            continue
        if data.get("worldgen") is False:
            continue
        seen.add(sid)
        structures.append(Structure(sid, data))
    return tuple(structures)


STRUCTURES = load_structures()


def structures_for_world_type(world_type, structures=None):
    """Pick worldgen structures allowed for this world type."""
    all_structures = STRUCTURES if structures is None else tuple(structures)
    type_id = getattr(world_type, "id", None) or "default"
    allow_untyped = bool(getattr(world_type, "structures", True))
    picked = []
    for structure in all_structures:
        types = getattr(structure, "world_types", ()) or ()
        if types:
            if type_id in types:
                picked.append(structure)
        elif allow_untyped:
            picked.append(structure)
    return tuple(picked)


def _surface_y(world, x, z):
    world_type = getattr(world, "world_type", None)
    if world_type is not None and getattr(world_type, "generator", "") == "flat":
        return int(world_type.surface_y)
    if getattr(world, "dimension", "overworld") == "skylands":
        from server.skylands import island_top

        top = island_top(x, z, world.seed)
        return top if top else None
    from server.biomes import biome_at
    from server.noise import terrain_height

    height = terrain_height(x, z, world.seed, world.biomes)
    if height <= WATER_LEVEL and getattr(world, "dimension", "overworld") != "skylands":
        biome = biome_at(x, z, world.seed, world.biomes)
        island = getattr(biome, "island", None)
        if not island:
            return None
    return int(height)


def _origin_for_chunk(structure, ncx, ncz, seed):
    span_x = max(1, CHUNK_SIZE - (structure.max_x - structure.min_x) - 2)
    span_z = max(1, CHUNK_SIZE - (structure.max_z - structure.min_z) - 2)
    ox = ncx * CHUNK_SIZE + 1 + int(hash2(ncx + 3, ncz + 9, seed + structure.seed_offset + 17) * span_x)
    oz = ncz * CHUNK_SIZE + 1 + int(hash2(ncx - 5, ncz + 2, seed + structure.seed_offset + 29) * span_z)
    return ox, oz


def iter_structure_placements(world, cx, cz):
    """Yield (structure, ox, ground, oz, biome) for structures that can stamp near a chunk."""
    structures = getattr(world, "structures", ()) or ()
    if not structures:
        return
    dimension = getattr(world, "dimension", "overworld")
    from server.biomes import biome_at

    type_id = getattr(getattr(world, "world_type", None), "id", "default")
    for structure in structures:
        if structure.dimensions and dimension not in structure.dimensions:
            continue
        if structure.world_types and type_id not in structure.world_types:
            continue
        for ncz in (cz - 1, cz, cz + 1):
            for ncx in (cx - 1, cx, cx + 1):
                roll = hash2(ncx + 17, ncz - 29, world.seed + structure.seed_offset)
                ox, oz = _origin_for_chunk(structure, ncx, ncz, world.seed)
                biome = biome_at(ox, oz, world.seed, world.biomes)
                if structure.biomes and biome.id not in structure.biomes:
                    continue
                if roll > structure.chance_for(biome.id):
                    continue
                ground = _surface_y(world, ox, oz)
                if ground is None:
                    continue
                if not structure.surface:
                    ground = int(ground) + int(structure.y_offset)
                    floor = ground + structure.min_y
                    if floor < 1:
                        ground += 1 - floor
                if ground + structure.min_y < 1 or ground + structure.max_y + 1 >= WORLD_HEIGHT:
                    continue
                if structure.flatten and structure.surface:
                    samples = [
                        _surface_y(world, ox + dx, oz + dz)
                        for dx, dz in (
                            (structure.min_x, structure.min_z),
                            (structure.max_x, structure.min_z),
                            (structure.min_x, structure.max_z),
                            (structure.max_x, structure.max_z),
                        )
                    ]
                    if any(sample is None for sample in samples):
                        continue
                    if max(samples) - min(samples) > 2:
                        continue
                    ground = min(samples)
                yield structure, ox, ground, oz, biome


def place_structures(world, data, x0, y0, z0):
    cx = x0 // CHUNK_SIZE
    cz = z0 // CHUNK_SIZE
    for structure, ox, ground, oz, biome in iter_structure_placements(world, cx, cz):
        _stamp_structure(world, data, x0, y0, z0, structure, ox, ground, oz, biome)


def fill_structure_chests(world, chunk):
    """Fill loot chests stamped by structures, once per chest position."""
    chests = getattr(world, "chests", None)
    if chests is None or chunk is None:
        return
    x0 = chunk.cx * CHUNK_SIZE
    y0 = chunk.cy * CHUNK_SIZE
    z0 = chunk.cz * CHUNK_SIZE
    for structure, ox, ground, oz, _biome in iter_structure_placements(world, chunk.cx, chunk.cz):
        if not structure.chests:
            continue
        for dx, dy, dz, block, loot in structure.chests:
            wx, wy, wz = ox + dx, ground + dy, oz + dz
            if not (x0 <= wx < x0 + CHUNK_SIZE and y0 <= wy < y0 + CHUNK_SIZE and z0 <= wz < z0 + CHUNK_SIZE):
                continue
            if chests.chest_at(wx, wy, wz) is not None:
                continue
            here = world.get_block(wx, wy, wz)
            if here != block or not is_chest_block(here):
                continue
            chest = chests.get_or_create(wx, wy, wz, block_id=here)
            if chest is None:
                continue
            _fill_chest_from_loot(chest, loot, world.seed, wx, wy, wz)


def fill_structure_data(world, chunk):
    """Run data blocks (chest loot or one-shot mob spawn) after a structure stamps."""
    from server.structure_templates import apply_data_block

    markers = getattr(world, "structure_markers", None)
    if markers is None or chunk is None:
        return
    x0 = chunk.cx * CHUNK_SIZE
    y0 = chunk.cy * CHUNK_SIZE
    z0 = chunk.cz * CHUNK_SIZE
    for structure, ox, ground, oz, _biome in iter_structure_placements(world, chunk.cx, chunk.cz):
        for dx, dy, dz, marker in getattr(structure, "data_blocks", ()):
            wx, wy, wz = ox + dx, ground + dy, oz + dz
            if not (x0 <= wx < x0 + CHUNK_SIZE and y0 <= wy < y0 + CHUNK_SIZE and z0 <= wz < z0 + CHUNK_SIZE):
                continue
            data = dict(marker)
            data["kind"] = "data_block"
            markers.set(wx, wy, wz, data)
            apply_data_block(world, wx, wy, wz)


def _fill_chest_from_loot(chest, table_id, seed, x, y, z):
    from server.loot import load_loot_table, roll_loot_table
    from server.items import stack_limit
    from server.stacks import make_stack

    if not table_id:
        return
    table = load_loot_table(table_id)
    if not table:
        return
    rng = random.Random((int(seed) * 1000003) ^ (int(x) * 73856093) ^ (int(y) * 19349663) ^ (int(z) * 83492791))
    drops = roll_loot_table(table, {"random": rng})
    slots = list(range(len(chest.slots)))
    rng.shuffle(slots)
    slot_i = 0
    for item_id, count in drops:
        remaining = int(count)
        while remaining > 0 and slot_i < len(slots):
            limit = max(1, int(stack_limit(item_id)))
            take = min(remaining, limit)
            chest.slots[slots[slot_i]] = make_stack(item_id, take)
            remaining -= take
            slot_i += 1


def _stamp_structure(world, data, x0, y0, z0, structure, ox, ground, oz, biome):
    surface = getattr(biome, "surface", None) or "grass"
    if structure.flatten and structure.surface:
        for dz in range(structure.min_z, structure.max_z + 1):
            for dx in range(structure.min_x, structure.max_x + 1):
                wx, wz = ox + dx, oz + dz
                lx, lz = wx - x0, wz - z0
                if not (0 <= lx < CHUNK_SIZE and 0 <= lz < CHUNK_SIZE):
                    continue
                local = _surface_y(world, wx, wz)
                if local is None:
                    continue
                for y in range(min(local, ground), max(local, ground) + 1):
                    if y0 <= y < y0 + CHUNK_SIZE:
                        data[y - y0, lz, lx] = block_index(surface if y == ground else (getattr(biome, "soil", None) or surface))
                clear_top = ground + structure.max_y + 1
                for y in range(ground + 1, clear_top + 1):
                    if y0 <= y < y0 + CHUNK_SIZE:
                        data[y - y0, lz, lx] = 0

    for dx, dy, dz, block in structure.blocks:
        wx, wy, wz = ox + dx, ground + dy, oz + dz
        if wy <= 0 or wy >= WORLD_HEIGHT:
            continue
        lx, ly, lz = wx - x0, wy - y0, wz - z0
        if 0 <= lx < CHUNK_SIZE and 0 <= ly < CHUNK_SIZE and 0 <= lz < CHUNK_SIZE:
            if block in ("", AIR, None):
                data[ly, lz, lx] = 0
            elif block == "structure_void":
                continue
            elif block in BLOCKS:
                data[ly, lz, lx] = block_index(block)
