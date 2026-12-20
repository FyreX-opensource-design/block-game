from concurrent.futures import ThreadPoolExecutor

import numpy as np

CHUNK_SIZE = 16
WORLD_HEIGHT = 256
SECTION_COUNT = WORLD_HEIGHT // CHUNK_SIZE

LIGHT_MIN = 0
LIGHT_MAX = 15
LIGHT_CHANNELS = 5
CHANNEL_R = 0
CHANNEL_G = 1
CHANNEL_B = 2
CHANNEL_UV = 3
CHANNEL_IR = 4
CHANNEL_NAMES = ("red", "green", "blue", "uv", "infrared")


def parse_light_levels(val):
    """Parse light levels into a 5-tuple of integers (0..15) for R, G, B, UV, IR."""
    if val is None:
        return (0, 0, 0, 0, 0)
    if isinstance(val, (int, float)):
        v = int(max(0, min(LIGHT_MAX, round(val))))
        return (v, v, v, v, v)
    if isinstance(val, dict):
        r = int(val.get("r", val.get("red", 0)))
        g = int(val.get("g", val.get("green", 0)))
        b = int(val.get("b", val.get("blue", 0)))
        uv = int(val.get("uv", 0))
        ir = int(val.get("ir", val.get("infrared", 0)))
        return (
            max(0, min(LIGHT_MAX, r)),
            max(0, min(LIGHT_MAX, g)),
            max(0, min(LIGHT_MAX, b)),
            max(0, min(LIGHT_MAX, uv)),
            max(0, min(LIGHT_MAX, ir)),
        )
    if isinstance(val, (list, tuple)):
        if len(val) == 3:
            return (
                max(0, min(LIGHT_MAX, int(val[0]))),
                max(0, min(LIGHT_MAX, int(val[1]))),
                max(0, min(LIGHT_MAX, int(val[2]))),
                0,
                0,
            )
        if len(val) >= 5:
            return tuple(max(0, min(LIGHT_MAX, int(val[i]))) for i in range(5))
        if len(val) == 1:
            v = int(max(0, min(LIGHT_MAX, val[0])))
            return (v, v, v, v, v)
    return (0, 0, 0, 0, 0)


class Fluorescence:
    """How a block's surface shifts color as UV light on it rises.

    ``start`` and ``full`` are UV levels from 0 to 15. Nothing happens below
    ``start``. At ``full`` the surface has moved ``strength`` of the way
    toward ``color`` and glows by that same amount in the dark. ``texture``
    is an overlay: its color tints the glow and its alpha decides which
    pixels react. ``packed`` is the vec4 the mesh hands to the shader.
    """

    __slots__ = ("color", "start", "full", "strength", "packed", "texture")

    def __init__(self, color, start, full, strength, packed, texture=None):
        self.color = color
        self.start = float(start)
        self.full = float(full)
        self.strength = float(strength)
        self.packed = packed
        self.texture = texture


def _smoothstep(edge0, edge1, x):
    span = edge1 - edge0
    if span <= 0.0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (float(x) - edge0) / span))
    return t * t * (3.0 - 2.0 * t)


def fluorescence_response(uv_level, spec):
    """Shift amount at a UV level, in the same units the world shader uses."""
    if spec is None or spec.strength <= 0.0:
        return 0.0
    end = spec.full if spec.full > spec.start else spec.start + 0.05
    return _smoothstep(spec.start, end, float(uv_level)) * spec.strength


def _fluor_channel(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"fluorescence {name} must be a number") from exc
    return max(0.0, min(float(LIGHT_MAX), number))


def _fluor_color(value):
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("#"):
            text = text[1:]
        if len(text) == 3:
            text = "".join(ch * 2 for ch in text)
        if len(text) not in (6, 8):
            raise ValueError("fluorescence color must be #rrggbb")
        try:
            return tuple(int(text[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
        except ValueError as exc:
            raise ValueError("fluorescence color must be #rrggbb") from exc
    if isinstance(value, dict):
        value = (
            value.get("r", value.get("red")),
            value.get("g", value.get("green")),
            value.get("b", value.get("blue")),
        )
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        try:
            channels = [float(value[0]), float(value[1]), float(value[2])]
        except (TypeError, ValueError) as exc:
            raise ValueError("fluorescence color must be rgb") from exc
        if any(channel > 1.0 for channel in channels):
            channels = [channel / 255.0 for channel in channels]
        return tuple(max(0.0, min(1.0, channel)) for channel in channels)
    raise ValueError("fluorescence color must be an rgb list or #rrggbb")


def parse_fluorescence(value):
    """Parse a block ``fluorescence`` object. None means the block ignores UV."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("fluorescence must be an object with color, start, and full")
    texture = str(value.get("texture") or "") or None
    if "color" in value:
        color = _fluor_color(value["color"])
    elif texture:
        color = (1.0, 1.0, 1.0)
    else:
        raise ValueError("fluorescence needs a color or a texture")
    start = _fluor_channel(value.get("start", 1), "start")
    full = _fluor_channel(value.get("full", 8), "full")
    try:
        strength = float(value.get("strength", 1))
    except (TypeError, ValueError) as exc:
        raise ValueError("fluorescence strength must be a number") from exc
    strength = max(0.0, min(4.0, strength))
    # The shader packs start and full as integers and strength in sixteenths.
    start_i = int(round(start))
    full_i = int(round(full))
    if full_i < start_i:
        start_i, full_i = full_i, start_i
    strength_i = int(round(strength * 16.0))
    strength_q = strength_i / 16.0
    if strength_q <= 0.0:
        return None
    packed_a = float(start_i + full_i * 16 + strength_i * 256)
    return Fluorescence(
        color,
        float(start_i),
        float(full_i),
        strength_q,
        (color[0], color[1], color[2], packed_a),
        texture,
    )


def get_block_opacity(block_obj):
    """Return opacity 0..15 of a block, driven by asset metadata and properties."""
    if block_obj is None:
        return 0
    if isinstance(block_obj, str):
        from server.blocks import BLOCKS

        block_obj = BLOCKS.get(block_obj)
        if block_obj is None:
            return 0

    # 1. Direct block attribute or property light_opacity (asset-driven first)
    lo = getattr(block_obj, "light_opacity", None)
    if lo is None:
        lo = getattr(block_obj, "properties", {}).get("light_opacity")
    if lo is not None:
        if getattr(block_obj, "waterlogged", False) or getattr(block_obj, "properties", {}).get("waterlogged"):
            return max(int(lo), 2)
        return int(lo)

    props = getattr(block_obj, "properties", None) or {}
    if props.get("waterlogged") or getattr(block_obj, "waterlogged", False):
        return 2

    bid = getattr(block_obj, "id", "")
    base = getattr(block_obj, "base_id", bid)

    # 2. Fluids attenuate light by 2
    if props.get("fluid") or bid.startswith("water") or "water" in bid:
        return 2

    # 3. Non-solid blocks never block light (air, plants, torches, crystals, etc.)
    if not getattr(block_obj, "solid", True):
        return 0

    # 4. Leaves attenuate light slightly by 1
    if props.get("leaf") or bid == "leaves" or base == "leaves" or "leaves" in bid:
        return 1

    # 5. Glass and translucent blocks let light pass freely
    if getattr(block_obj, "glass", False) or props.get("glass") or getattr(block_obj, "translucent", False) or "glass" in bid:
        return 0

    # 6. Non-full-cube blocks (slabs, stairs, fences, walls, doors, trapdoors, dripstones, sub-cells, etc.)
    # never extinguish light across the entire cell unless explicitly capped
    if not getattr(block_obj, "full_cube", False):
        if props.get("offset_block") and props.get("capped"):
            return 15
        return 0

    # 7. Cutout on full cube (e.g. decorative transparent panels)
    if getattr(block_obj, "cutout", False):
        return 0

    # 8. Full opaque cube
    if getattr(block_obj, "full_cube", False):
        return 15

    opacity = getattr(block_obj, "opacity", 1.0)
    return int(round(opacity * 15))


def get_block_emission(block_obj):
    """Return emission (r, g, b, uv, ir) tuple of a block definition."""
    if block_obj is None:
        return (0, 0, 0, 0, 0)
    if isinstance(block_obj, str):
        from server.blocks import BLOCKS

        block_obj = BLOCKS.get(block_obj)
        if block_obj is None:
            return (0, 0, 0, 0, 0)
    if hasattr(block_obj, "emission") and block_obj.emission:
        return block_obj.emission
    if hasattr(block_obj, "light") and block_obj.light:
        return block_obj.light
    return (0, 0, 0, 0, 0)


_OPACITY_LUT = None
_EMISSION_LUT = None


def _get_luts():
    global _OPACITY_LUT, _EMISSION_LUT
    from server.blocks import BY_INDEX

    if _OPACITY_LUT is not None and len(_OPACITY_LUT) >= len(BY_INDEX):
        return _OPACITY_LUT, _EMISSION_LUT

    lut_size = max(256, len(BY_INDEX))
    op_lut = np.zeros(lut_size, dtype=np.int16)
    em_lut = np.zeros((lut_size, 5), dtype=np.int16)
    start = 0
    if _OPACITY_LUT is not None:
        prev_len = len(_OPACITY_LUT)
        op_lut[:prev_len] = _OPACITY_LUT
        em_lut[:prev_len] = _EMISSION_LUT
        start = prev_len
    for i in range(start, len(BY_INDEX)):
        b = BY_INDEX[i]
        if b is not None:
            op_lut[i] = get_block_opacity(b)
            em_lut[i] = get_block_emission(b)
    _OPACITY_LUT = op_lut
    _EMISSION_LUT = em_lut
    return _OPACITY_LUT, _EMISSION_LUT


class LightingSystem:
    def __init__(self, world, max_workers=4):
        self.world = world
        self.light_sources = {}  # (x, y, z) -> (r, g, b, uv, ir)
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="lighting")
        self._batch_depth = 0
        self._batch_keys = set()
        self._batch_emitters = set()
        self._batch_full_relight = False
        self._pending_light = []
        self._pending_light_set = set()

    def begin_batch(self):
        """Mark light dirty without recomputing until :meth:`end_batch`.

        A fluid tick can replace dozens of cells (and the plants in them).
        Recomputing a chunk section on every cell is what hitches the frame.
        """
        self._batch_depth += 1

    def end_batch(self):
        self._batch_depth = max(0, self._batch_depth - 1)
        if self._batch_depth > 0:
            return
        keys = self._batch_keys
        emitters = self._batch_emitters
        full_relight = self._batch_full_relight
        self._batch_keys = set()
        self._batch_emitters = set()
        self._batch_full_relight = False
        if not keys and not emitters:
            return
        ordered = sorted(keys, key=lambda k: -k[1])
        spread = full_relight or not emitters
        for ckey in ordered:
            chunk = self.world.chunks.get(ckey)
            if chunk is not None and not getattr(chunk, "light_valid", False):
                self.compute_chunk_lighting(*ckey, spread=spread)
        if emitters and not full_relight:
            for ckey in ordered:
                self._queue_neighbor_light(*ckey)
            return
        origins = ordered or list(emitters)
        passes = 3 if emitters and full_relight else (1 if emitters else 2)
        for _ in range(passes):
            re_invalidated = [
                ckey
                for ckey, chunk in self.world.chunks.items()
                if not getattr(chunk, "light_valid", False)
                and any(
                    abs(ckey[0] - cx) <= 1 and abs(ckey[1] - cy) <= 1 and abs(ckey[2] - cz) <= 1
                    for cx, cy, cz in origins
                )
            ]
            if not re_invalidated:
                break
            for ckey in sorted(re_invalidated, key=lambda k: -k[1]):
                # Neighbors of the edited chunks need a recompute, but must
                # not spread again or a sand/fluid batch flood-fills dirty
                # keys across the whole loaded world.
                self.compute_chunk_lighting(*ckey, spread=False)

    def close(self):
        self._executor.shutdown(wait=False)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def compute_chunks_parallel(self, chunk_keys):
        """Compute lighting for multiple chunks concurrently in worker threads."""
        keys = [k for k in chunk_keys if k in self.world.chunks]
        if not keys:
            return
        if len(keys) == 1:
            self.compute_chunk_lighting(*keys[0])
            return
        futures = [self._executor.submit(self.compute_chunk_lighting, *k) for k in keys]
        for f in futures:
            f.result()

    def get_opacity(self, x, y, z):
        if y < 0:
            return 15
        if y >= WORLD_HEIGHT:
            return 0
        block_id = self.world.get_block(x, y, z)
        from server.blocks import BLOCKS

        block = BLOCKS.get(block_id)
        return get_block_opacity(block)

    def get_emission(self, x, y, z, block_id=None):
        key = (int(x), int(y), int(z))
        if key in self.light_sources:
            return self.light_sources[key]
        furnace = self.world.get_furnace(x, y, z)
        if furnace is not None and furnace.is_lit:
            # Lit furnace emits high warm RGB, low UV, max Infrared
            return (15, 11, 4, 2, 15)
        brewing = getattr(self.world, "brewing", None)
        if brewing is not None:
            camp = brewing.campfire_at(x, y, z)
            if camp is not None and camp.lit:
                return (12, 8, 3, 0, 8)
        if block_id is None:
            block_id = self.world.get_block(x, y, z)
        from server.blocks import BLOCKS

        block = BLOCKS.get(block_id)
        return get_block_emission(block)

    def get_skylight(self, x, y, z):
        if y >= WORLD_HEIGHT:
            return 15
        if y < 0:
            return 0
        chunk = self.world.chunk_at(x, y, z)
        if chunk is None:
            top = self.world.column_top(x, z)
            if y < top:
                return 0
            from server.blocks import WATER_LEVEL

            if y <= WATER_LEVEL and top < WATER_LEVEL:
                depth = WATER_LEVEL - y
                return max(0, 15 - depth * 2)
            return 15
        self.ensure_chunk_lit(chunk)
        lx = x - chunk.cx * CHUNK_SIZE
        ly = y - chunk.cy * CHUNK_SIZE
        lz = z - chunk.cz * CHUNK_SIZE
        return int(chunk.skylight[ly, lz, lx])

    def get_blocklight(self, x, y, z):
        if y < 0 or y >= WORLD_HEIGHT:
            return (0, 0, 0, 0, 0)
        chunk = self.world.chunk_at(x, y, z)
        if chunk is None:
            return (0, 0, 0, 0, 0)
        self.ensure_chunk_lit(chunk)
        lx = x - chunk.cx * CHUNK_SIZE
        ly = y - chunk.cy * CHUNK_SIZE
        lz = z - chunk.cz * CHUNK_SIZE
        return tuple(int(v) for v in chunk.blocklight[ly, lz, lx])

    def get_light(self, x, y, z):
        sky = self.get_skylight(x, y, z)
        bl = self.get_blocklight(x, y, z)
        return {
            "sky": sky,
            "block": bl,
            "r": bl[0],
            "g": bl[1],
            "b": bl[2],
            "uv": bl[3],
            "ir": bl[4],
        }

    def set_blocklight(self, x, y, z, r, g, b, uv=0, ir=0):
        key = (int(x), int(y), int(z))
        levels = parse_light_levels((r, g, b, uv, ir))
        previous = self.light_sources.get(key, (0, 0, 0, 0, 0))
        if any(v > 0 for v in levels):
            self.light_sources[key] = levels
        else:
            self.light_sources.pop(key, None)
        decreased = any(old > new for old, new in zip(previous, levels))
        self.on_block_changed(x, y, z, was_emitter=True, light_decreased=decreased)

    def clear_blocklight(self, x, y, z):
        key = (int(x), int(y), int(z))
        if key in self.light_sources:
            del self.light_sources[key]
            self.on_block_changed(x, y, z, was_emitter=True, light_decreased=True)

    def ensure_chunk_lit(self, chunk):
        if not getattr(chunk, "light_valid", False):
            cx, cy, cz = chunk.cx, chunk.cy, chunk.cz
            # Ensure chunks directly above in column are lit first (top-down)
            for ty in range(SECTION_COUNT - 1, cy, -1):
                ach = self.world.chunks.get((cx, ty, cz))
                if ach is not None and not getattr(ach, "light_valid", False):
                    self.compute_chunk_lighting(cx, ty, cz)
            self.compute_chunk_lighting(chunk.cx, chunk.cy, chunk.cz)

    def _queue_neighbor_light(self, cx, cy, cz):
        for dx, dy, dz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            key = (cx + dx, cy + dy, cz + dz)
            if key in self._pending_light_set or key not in self.world.chunks:
                continue
            self._pending_light_set.add(key)
            self._pending_light.append(key)

    def drain_pending_light(self, limit=1):
        """Relight one queued neighbor. Lava spread fills these in across frames."""
        done = 0
        while self._pending_light and done < limit:
            key = self._pending_light.pop(0)
            self._pending_light_set.discard(key)
            chunk = self.world.chunks.get(key)
            if chunk is None:
                continue
            before_block = chunk.blocklight.copy() if hasattr(chunk, "blocklight") else None
            before_sky = chunk.skylight.copy() if hasattr(chunk, "skylight") else None
            self.compute_chunk_lighting(*key, spread=False)
            changed = before_block is None or not np.array_equal(chunk.blocklight, before_block)
            changed = changed or before_sky is None or not np.array_equal(chunk.skylight, before_sky)
            if changed:
                self.world.mark_dirty(*key)
            done += 1
        return done

    def compute_chunk_lighting(self, cx, cy, cz, spread=True):
        chunk = self.world.chunks.get((cx, cy, cz))
        if chunk is None:
            return
        if not hasattr(chunk, "skylight"):
            chunk.skylight = np.zeros((CHUNK_SIZE, CHUNK_SIZE, CHUNK_SIZE), dtype=np.uint8)
        if not hasattr(chunk, "blocklight"):
            chunk.blocklight = np.zeros((CHUNK_SIZE, CHUNK_SIZE, CHUNK_SIZE, 5), dtype=np.uint8)

        # Save boundary blocklight faces before recomputation to detect light decreases
        old_bl_faces = {
            (cx + 1, cy, cz): chunk.blocklight[:, :, -1].copy(),
            (cx - 1, cy, cz): chunk.blocklight[:, :, 0].copy(),
            (cx, cy, cz + 1): chunk.blocklight[:, -1, :].copy(),
            (cx, cy, cz - 1): chunk.blocklight[:, 0, :].copy(),
            (cx, cy - 1, cz): chunk.blocklight[0, :, :].copy(),
            (cx, cy + 1, cz): chunk.blocklight[-1, :, :].copy(),
        }

        x0 = cx * CHUNK_SIZE
        y0 = cy * CHUNK_SIZE
        z0 = cz * CHUNK_SIZE

        op_lut, em_lut = _get_luts()

        # 1. Build padded opacity array: (18, 18, 18)
        op_grid = np.zeros((CHUNK_SIZE + 2, CHUNK_SIZE + 2, CHUNK_SIZE + 2), dtype=np.int16)
        op_grid[1:-1, 1:-1, 1:-1] = op_lut[chunk.data]

        below = self.world.chunks.get((cx, cy - 1, cz))
        above = self.world.chunks.get((cx, cy + 1, cz))
        left = self.world.chunks.get((cx - 1, cy, cz))
        right = self.world.chunks.get((cx + 1, cy, cz))
        near = self.world.chunks.get((cx, cy, cz - 1))
        far = self.world.chunks.get((cx, cy, cz + 1))

        if below is not None:
            op_grid[0, 1:-1, 1:-1] = op_lut[below.data[-1, :, :]]
        elif cy == 0:
            op_grid[0, 1:-1, 1:-1] = 15

        if above is not None:
            op_grid[-1, 1:-1, 1:-1] = op_lut[above.data[0, :, :]]

        if left is not None:
            op_grid[1:-1, 1:-1, 0] = op_lut[left.data[:, :, -1]]

        if right is not None:
            op_grid[1:-1, 1:-1, -1] = op_lut[right.data[:, :, 0]]

        if near is not None:
            op_grid[1:-1, 0, 1:-1] = op_lut[near.data[:, -1, :]]

        if far is not None:
            op_grid[1:-1, -1, 1:-1] = op_lut[far.data[:, 0, :]]

        # 2. Skylight direct vertical raycast
        sky_grid = np.zeros((CHUNK_SIZE + 2, CHUNK_SIZE + 2, CHUNK_SIZE + 2), dtype=np.int16)

        # Top boundary incoming light
        if above is not None and getattr(above, "light_valid", False):
            sky_grid[-1, 1:-1, 1:-1] = above.skylight[0, :, :]
        elif cy >= SECTION_COUNT - 1:
            sky_grid[-1, 1:-1, 1:-1] = 15
        else:
            col_chunks = [self.world.chunks.get((cx, ty, cz)) for ty in range(SECTION_COUNT - 1, cy, -1)]
            col_sky = np.full((CHUNK_SIZE, CHUNK_SIZE), 15, dtype=np.int16)
            for ch in col_chunks:
                if ch is not None:
                    op_ch = op_lut[ch.data]
                    for ly in range(CHUNK_SIZE - 1, -1, -1):
                        cur_op = op_ch[ly]
                        atten = np.where(cur_op == 0, 0, cur_op)
                        col_sky = np.maximum(0, col_sky - atten)
            sky_grid[-1, 1:-1, 1:-1] = col_sky

        # Copy boundary skylight from neighbors
        if below is not None and hasattr(below, "skylight"):
            sky_grid[0, 1:-1, 1:-1] = below.skylight[-1, :, :]
        if left is not None and hasattr(left, "skylight"):
            sky_grid[1:-1, 1:-1, 0] = left.skylight[:, :, -1]
        if right is not None and hasattr(right, "skylight"):
            sky_grid[1:-1, 1:-1, -1] = right.skylight[:, :, 0]
        if near is not None and hasattr(near, "skylight"):
            sky_grid[1:-1, 0, 1:-1] = near.skylight[:, -1, :]
        if far is not None and hasattr(far, "skylight"):
            sky_grid[1:-1, -1, 1:-1] = far.skylight[:, 0, :]

        # Vertical rays downwards
        for ly in range(CHUNK_SIZE, 0, -1):
            cur_op = op_grid[ly, 1:-1, 1:-1]
            above_val = sky_grid[ly + 1, 1:-1, 1:-1]
            atten = np.where(cur_op == 0, 0, cur_op)
            sky_grid[ly, 1:-1, 1:-1] = np.maximum(0, above_val - atten)

        # Vectorized skylight relaxation (diffuse into shadows/caves)
        if np.any(sky_grid > 0):
            sky_step = np.maximum(1, op_grid[1:-1, 1:-1, 1:-1])
            for _ in range(15):
                prev = sky_grid[1:-1, 1:-1, 1:-1].copy()
                cands = [
                    sky_grid[1:-1, 1:-1, 1:-1],
                    sky_grid[2:, 1:-1, 1:-1] - sky_step,
                    sky_grid[:-2, 1:-1, 1:-1] - sky_step,
                    sky_grid[1:-1, 2:, 1:-1] - sky_step,
                    sky_grid[1:-1, :-2, 1:-1] - sky_step,
                    sky_grid[1:-1, 1:-1, 2:] - sky_step,
                    sky_grid[1:-1, 1:-1, :-2] - sky_step,
                ]
                sky_grid[1:-1, 1:-1, 1:-1] = np.maximum(0, np.maximum.reduce(cands))
                if np.array_equal(sky_grid[1:-1, 1:-1, 1:-1], prev):
                    break

        chunk.skylight = sky_grid[1:-1, 1:-1, 1:-1].astype(np.uint8)

        # 3. Blocklight calculation
        bl_grid = np.zeros((CHUNK_SIZE + 2, CHUNK_SIZE + 2, CHUNK_SIZE + 2, 5), dtype=np.int16)
        has_emit = False

        em_chunk = em_lut[chunk.data]
        if np.any(em_chunk > 0):
            bl_grid[1:-1, 1:-1, 1:-1] = np.maximum(bl_grid[1:-1, 1:-1, 1:-1], em_chunk)
            has_emit = True

        # Check lit furnaces in chunk bounds
        if getattr(self.world, "furnaces", None):
            from server.blocks import BLOCKS
            for (fx, fy, fz), furnace in list(self.world.furnaces.items()):
                if x0 <= fx < x0 + CHUNK_SIZE and y0 <= fy < y0 + CHUNK_SIZE and z0 <= fz < z0 + CHUNK_SIZE:
                    # Verify furnace block actually still exists at this position
                    b_id = self.world.get_block(fx, fy, fz)
                    is_f_block = False
                    if b_id:
                        b_obj = BLOCKS.get(b_id)
                        if b_obj and (b_obj.id == "furnace" or getattr(b_obj, "base_id", "") == "furnace" or getattr(b_obj, "station", None) == "furnace"):
                            is_f_block = True
                        elif b_id == "sub_cell" or (b_obj and getattr(b_obj, "properties", {}).get("sub_cell")):
                            s_cell = self.world.get_sub_cell(fx, fy, fz)
                            if s_cell and any(
                                (so := BLOCKS.get(o)) and (so.id == "furnace" or getattr(so, "base_id", "") == "furnace" or getattr(so, "station", None) == "furnace")
                                for o in s_cell.octants if o
                            ):
                                is_f_block = True
                    if not is_f_block:
                        self.world.furnaces.pop((fx, fy, fz), None)
                        continue

                    if getattr(furnace, "is_lit", False):
                        bl_grid[fy - y0 + 1, fz - z0 + 1, fx - x0 + 1] = np.maximum(
                            bl_grid[fy - y0 + 1, fz - z0 + 1, fx - x0 + 1],
                            (15, 11, 4, 2, 15),
                        )
                        has_emit = True

        brewing = getattr(self.world, "brewing", None)
        if brewing is not None:
            for (fx, fy, fz), camp in list(brewing.campfires.items()):
                if camp is None or not camp.lit:
                    continue
                if x0 <= fx < x0 + CHUNK_SIZE and y0 <= fy < y0 + CHUNK_SIZE and z0 <= fz < z0 + CHUNK_SIZE:
                    bl_grid[fy - y0 + 1, fz - z0 + 1, fx - x0 + 1] = np.maximum(
                        bl_grid[fy - y0 + 1, fz - z0 + 1, fx - x0 + 1],
                        (12, 8, 3, 0, 8),
                    )
                    has_emit = True

        # Check registered light sources
        if self.light_sources:
            for (sx, sy, sz), emit in self.light_sources.items():
                if x0 <= sx < x0 + CHUNK_SIZE and y0 <= sy < y0 + CHUNK_SIZE and z0 <= sz < z0 + CHUNK_SIZE:
                    bl_grid[sy - y0 + 1, sz - z0 + 1, sx - x0 + 1] = np.maximum(
                        bl_grid[sy - y0 + 1, sz - z0 + 1, sx - x0 + 1], emit
                    )
                    has_emit = True

        # Copy boundary blocklight from neighbors if present
        if below is not None and hasattr(below, "blocklight"):
            if np.any(below.blocklight[-1, :, :] > 0):
                bl_grid[0, 1:-1, 1:-1] = below.blocklight[-1, :, :]
                has_emit = True
        if above is not None and hasattr(above, "blocklight"):
            if np.any(above.blocklight[0, :, :] > 0):
                bl_grid[-1, 1:-1, 1:-1] = above.blocklight[0, :, :]
                has_emit = True
        if left is not None and hasattr(left, "blocklight"):
            if np.any(left.blocklight[:, :, -1] > 0):
                bl_grid[1:-1, 1:-1, 0] = left.blocklight[:, :, -1]
                has_emit = True
        if right is not None and hasattr(right, "blocklight"):
            if np.any(right.blocklight[:, :, 0] > 0):
                bl_grid[1:-1, 1:-1, -1] = right.blocklight[:, :, 0]
                has_emit = True
        if near is not None and hasattr(near, "blocklight"):
            if np.any(near.blocklight[:, -1, :] > 0):
                bl_grid[1:-1, 0, 1:-1] = near.blocklight[:, -1, :]
                has_emit = True
        if far is not None and hasattr(far, "blocklight"):
            if np.any(far.blocklight[:, 0, :] > 0):
                bl_grid[1:-1, -1, 1:-1] = far.blocklight[:, 0, :]
                has_emit = True

        if has_emit:
            bl_step = np.maximum(1, op_grid[1:-1, 1:-1, 1:-1, None])
            for _ in range(15):
                prev = bl_grid[1:-1, 1:-1, 1:-1].copy()
                cands = [
                    bl_grid[1:-1, 1:-1, 1:-1],
                    bl_grid[2:, 1:-1, 1:-1] - bl_step,
                    bl_grid[:-2, 1:-1, 1:-1] - bl_step,
                    bl_grid[1:-1, 2:, 1:-1] - bl_step,
                    bl_grid[1:-1, :-2, 1:-1] - bl_step,
                    bl_grid[1:-1, 1:-1, 2:] - bl_step,
                    bl_grid[1:-1, 1:-1, :-2] - bl_step,
                ]
                bl_grid[1:-1, 1:-1, 1:-1] = np.maximum(0, np.maximum.reduce(cands))
                if np.array_equal(bl_grid[1:-1, 1:-1, 1:-1], prev):
                    break
            chunk.blocklight = bl_grid[1:-1, 1:-1, 1:-1].astype(np.uint8)
        else:
            chunk.blocklight.fill(0)

        chunk.light_valid = True
        if not spread:
            return

        # Propagate boundary skylight spillover into neighbors
        if np.any(chunk.skylight > 0):
            sky_spill = (
                (cx + 1, cy, cz, chunk.skylight[:, :, -1], lambda ch: ch.skylight[:, :, 0], lambda ch: ch.data[:, :, 0]),
                (cx - 1, cy, cz, chunk.skylight[:, :, 0], lambda ch: ch.skylight[:, :, -1], lambda ch: ch.data[:, :, -1]),
                (cx, cy, cz + 1, chunk.skylight[:, -1, :], lambda ch: ch.skylight[:, 0, :], lambda ch: ch.data[:, 0, :]),
                (cx, cy, cz - 1, chunk.skylight[:, 0, :], lambda ch: ch.skylight[:, -1, :], lambda ch: ch.data[:, -1, :]),
                (cx, cy - 1, cz, chunk.skylight[0, :, :], lambda ch: ch.skylight[-1, :, :], lambda ch: ch.data[-1, :, :]),
                (cx, cy + 1, cz, chunk.skylight[-1, :, :], lambda ch: ch.skylight[0, :, :], lambda ch: ch.data[0, :, :]),
            )
            for ncx, ncy, ncz, edge, n_fn, n_data_fn in sky_spill:
                if 0 <= ncy < SECTION_COUNT:
                    nch = self.world.chunks.get((ncx, ncy, ncz))
                    if nch is not None and getattr(nch, "light_valid", False):
                        n_step = np.maximum(1, op_lut[n_data_fn(nch)])
                        potential = np.maximum(0, edge.astype(np.int16) - n_step)
                        diff = potential - n_fn(nch).astype(np.int16)
                        if np.any(diff > 0):
                            nch.light_valid = False
                            self.world.mark_dirty(ncx, ncy, ncz)

        # Propagate boundary blocklight spillover into neighbors
        if has_emit or any(v is not None and np.any(v > 0) for v in old_bl_faces.values()):
            bl_spill = (
                (cx + 1, cy, cz, chunk.blocklight[:, :, -1], lambda ch: ch.blocklight[:, :, 0], lambda ch: ch.data[:, :, 0]),
                (cx - 1, cy, cz, chunk.blocklight[:, :, 0], lambda ch: ch.blocklight[:, :, -1], lambda ch: ch.data[:, :, -1]),
                (cx, cy, cz + 1, chunk.blocklight[:, -1, :], lambda ch: ch.blocklight[:, 0, :], lambda ch: ch.data[:, 0, :]),
                (cx, cy, cz - 1, chunk.blocklight[:, 0, :], lambda ch: ch.blocklight[:, -1, :], lambda ch: ch.data[:, -1, :]),
                (cx, cy - 1, cz, chunk.blocklight[0, :, :], lambda ch: ch.blocklight[-1, :, :], lambda ch: ch.data[-1, :, :]),
                (cx, cy + 1, cz, chunk.blocklight[-1, :, :], lambda ch: ch.blocklight[0, :, :], lambda ch: ch.data[0, :, :]),
            )
            for ncx, ncy, ncz, edge, n_fn, n_data_fn in bl_spill:
                if 0 <= ncy < SECTION_COUNT:
                    nch = self.world.chunks.get((ncx, ncy, ncz))
                    if nch is not None and getattr(nch, "light_valid", False):
                        old_edge = old_bl_faces.get((ncx, ncy, ncz))
                        decreased = old_edge is not None and np.any(edge < old_edge)
                        if decreased:
                            nch.light_valid = False
                            self.world.mark_dirty(ncx, ncy, ncz)
                        else:
                            n_step = np.maximum(1, op_lut[n_data_fn(nch)])[..., None]
                            potential = np.maximum(0, edge.astype(np.int16) - n_step)
                            diff = potential - n_fn(nch).astype(np.int16)
                            if np.any(diff > 0):
                                nch.light_valid = False
                                self.world.mark_dirty(ncx, ncy, ncz)

    def _peek_skylight(self, x, y, z):
        """Read stored skylight without recomputing.

        ``get_skylight`` relights the column. Calling it while a fluid tick is
        marking chunks dirty recomputes those chunks once per changed cell.
        """
        if y >= WORLD_HEIGHT:
            return 15
        if y < 0:
            return 0
        chunk = self.world.chunk_at(x, y, z)
        if chunk is None or not hasattr(chunk, "skylight"):
            return 15
        lx = int(x) - chunk.cx * CHUNK_SIZE
        ly = int(y) - chunk.cy * CHUNK_SIZE
        lz = int(z) - chunk.cz * CHUNK_SIZE
        return int(chunk.skylight[ly, lz, lx])

    def on_block_changed(self, x, y, z, was_emitter=False, light_decreased=False, full_relight=True):
        """Called when a block is placed, broken, or updated at (x, y, z)."""
        emit = self.get_emission(x, y, z)
        is_emitter = (
            was_emitter
            or any(v > 0 for v in emit)
            or (int(x), int(y), int(z)) in self.light_sources
        )
        cx = x // CHUNK_SIZE
        cy = y // CHUNK_SIZE
        cz = z // CHUNK_SIZE
        lx = x % CHUNK_SIZE
        ly = y % CHUNK_SIZE
        lz = z % CHUNK_SIZE

        affected = {(cx, cy, cz)}

        # Direct face neighbors across boundaries
        if lx == 0:
            affected.add((cx - 1, cy, cz))
        elif lx == CHUNK_SIZE - 1:
            affected.add((cx + 1, cy, cz))

        if lz == 0:
            affected.add((cx, cy, cz - 1))
        elif lz == CHUNK_SIZE - 1:
            affected.add((cx, cy, cz + 1))

        if ly == 0 and cy > 0:
            affected.add((cx, cy - 1, cz))
        elif ly == CHUNK_SIZE - 1 and cy < SECTION_COUNT - 1:
            affected.add((cx, cy + 1, cz))

        # A removed light has to be cleared from the neighborhood or it echoes
        # back in from chunk borders. Added light only needs the edited chunk;
        # spillover pulls in the neighbors that actually get brighter.
        if light_decreased:
            for dcy in (-1, 0, 1):
                ty = cy + dcy
                if not (0 <= ty < SECTION_COUNT):
                    continue
                for dcz in (-1, 0, 1):
                    for dcx in (-1, 0, 1):
                        affected.add((cx + dcx, ty, cz + dcz))

        # Vertical skylight downward propagation (only if sunlight can reach this height).
        # A fluid's small opacity change is handled inside its own section; walking
        # three sections down is what made lava flow hitch.
        if full_relight and (y >= WORLD_HEIGHT - 1 or self._peek_skylight(x, y + 1, z) > 0):
            for dcy in range(1, 4):
                if cy - dcy >= 0:
                    affected.add((cx, cy - dcy, cz))

        valid_keys = sorted(
            (k for k in affected if k in self.world.chunks),
            key=lambda k: abs(k[0] - cx) + abs(k[1] - cy) + abs(k[2] - cz),
        )
        for ckey in valid_keys:
            ch = self.world.chunks[ckey]
            ch.light_valid = False
            if light_decreased and hasattr(ch, "blocklight"):
                ch.blocklight.fill(0)
            self.world.mark_dirty(*ckey)

        if self._batch_depth > 0:
            self._batch_keys.update(valid_keys)
            if is_emitter:
                self._batch_emitters.add((cx, cy, cz))
            if full_relight:
                self._batch_full_relight = True
            return

        # Immediately recompute lighting for affected chunks so no chunk is left with stale or zero light.
        # Spread into neighbors now. A batched fluid tick defers that work so
        # flowing lava does not rebuild the whole neighborhood in one frame.
        for ckey in valid_keys:
            self.compute_chunk_lighting(*ckey, spread=True)
        if is_emitter:
            passes = 3 if full_relight else 1
            for _ in range(passes):
                re_invalidated = [
                    ckey for ckey in valid_keys
                    if not getattr(self.world.chunks[ckey], "light_valid", False)
                ]
                if not re_invalidated:
                    break
                for ckey in re_invalidated:
                    self.compute_chunk_lighting(*ckey)
        else:
            # Recompute any adjacent face neighbor chunk that was invalidated due to spill or decrease
            for _ in range(2):
                re_invalidated = [
                    ckey for ckey in self.world.chunks
                    if not getattr(self.world.chunks[ckey], "light_valid", False)
                    and abs(ckey[0] - cx) <= 1 and abs(ckey[1] - cy) <= 1 and abs(ckey[2] - cz) <= 1
                ]
                if not re_invalidated:
                    break
                for ckey in re_invalidated:
                    self.compute_chunk_lighting(*ckey)

