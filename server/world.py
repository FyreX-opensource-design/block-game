import math
import queue
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from server.biomes import BIOMES, biome_at, biome_index_grid
from server.blocks import (
    AIR,
    BLOCKS,
    BRACKISH_WATER,
    CHUNK_SIZE,
    CLAY,
    GRAVEL,
    GRASS,
    LOAD_RADIUS,
    MUD,
    MUDDY_GRASS,
    SALT_WATER,
    SAND,
    SECTION_COUNT,
    STONE,
    UNLOAD_RADIUS,
    VERTICAL_RADIUS,
    VERTICAL_UNLOAD,
    SUB_CELL_BLOCK,
    WATER,
    WATER_LEVEL,
    WORLD_HEIGHT,
    block_from_index,
    ASSETS,
    block_index,
    get_double_vertical_slab_info,
    get_vertical_slab_info,
    get_vertical_slab_offset_info,
    get_vertical_slab_torch_info,
    is_sub_cell,
    is_vertical_slab,
    is_vertical_slab_offset,
    vertical_slab_bounds,
    vertical_slab_offset_bounds,
)
from server.caves import load_caves
from server.ores import load_ores
from server.noise import (
    fbm3_grid,
    fbm_grid,
    hash2,
    hash2_grid,
    terrain_grid,
    terrain_height,
)

TREE_MARGIN = 4


def _intersect_ray_box(ox, oy, oz, dx, dy, dz, bx0, by0, bz0, bx1, by1, bz1):
    inv_dx = 1.0 / dx if dx != 0 else (1e30 if dx >= 0 else -1e30)
    inv_dy = 1.0 / dy if dy != 0 else (1e30 if dy >= 0 else -1e30)
    inv_dz = 1.0 / dz if dz != 0 else (1e30 if dz >= 0 else -1e30)

    tx0 = (bx0 - ox) * inv_dx
    tx1 = (bx1 - ox) * inv_dx
    if tx0 > tx1:
        tx0, tx1 = tx1, tx0

    ty0 = (by0 - oy) * inv_dy
    ty1 = (by1 - oy) * inv_dy
    if ty0 > ty1:
        ty0, ty1 = ty1, ty0

    tz0 = (bz0 - oz) * inv_dz
    tz1 = (bz1 - oz) * inv_dz
    if tz0 > tz1:
        tz0, tz1 = tz1, tz0

    tmin = max(tx0, ty0, tz0)
    tmax = min(tx1, ty1, tz1)

    if tmax < 0 or tmin > tmax:
        return None

    if tmin < 0:
        t_hit = 0.0
        hit_x, hit_y, hit_z = ox, oy, oz
        normal = (0, 1, 0)
    else:
        t_hit = tmin
        hit_x = ox + dx * t_hit
        hit_y = oy + dy * t_hit
        hit_z = oz + dz * t_hit
        # Determine the normal at the actual hit point by checking
        # which boundary the hit coordinate lies on.
        tol = 1e-5
        if abs(hit_x - bx0) < tol:
            normal = (-1, 0, 0)
        elif abs(hit_x - bx1) < tol:
            normal = (1, 0, 0)
        elif abs(hit_y - by0) < tol:
            normal = (0, -1, 0)
        elif abs(hit_y - by1) < tol:
            normal = (0, 1, 0)
        elif abs(hit_z - bz0) < tol:
            normal = (0, 0, -1)
        elif abs(hit_z - bz1) < tol:
            normal = (0, 0, 1)
        else:
            # Fallback to the original entry-point logic
            if abs(tmin - tx0) < 1e-5:
                normal = (-1 if dx > 0 else 1, 0, 0)
            elif abs(tmin - ty0) < 1e-5:
                normal = (0, -1 if dy > 0 else 1, 0)
            else:
                normal = (0, 0, -1 if dz > 0 else 1)

    return t_hit, hit_x, hit_y, hit_z, normal


class Chunk:
    def __init__(self, cx, cy, cz):
        self.cx = cx
        self.cy = cy
        self.cz = cz
        self.data = np.zeros((CHUNK_SIZE, CHUNK_SIZE, CHUNK_SIZE), dtype=np.uint16)
        self.skylight = np.zeros((CHUNK_SIZE, CHUNK_SIZE, CHUNK_SIZE), dtype=np.uint8)
        self.blocklight = np.zeros((CHUNK_SIZE, CHUNK_SIZE, CHUNK_SIZE, 5), dtype=np.uint8)
        self.light_valid = False
        self.sub_cells = {}


def tree_at(x, z, seed=0):
    height = terrain_height(x, z, seed)
    return _tree_site(x, z, height, seed, BIOMES, lambda px, pz: terrain_height(px, pz, seed)) is not None


def _column_surface(biome, height):
    """Block that ends up on top of a column, including an island beach."""
    beach = (getattr(biome, "island", None) or {}).get("beach")
    if beach and height <= WATER_LEVEL + int(beach["margin"]):
        return beach["surface"]
    return biome.surface


def _supports_tree(tree, surface_id):
    from server.tags import has_block_tag

    valid_b = getattr(tree, "valid_blocks", ("grass", "dirt", "muddy_grass", "mud"))
    for vb in valid_b:
        if str(vb).startswith("#"):
            if has_block_tag(surface_id, vb[1:]):
                return True
        elif surface_id == vb:
            return True
    return surface_id in ("grass", "dirt", "muddy_grass", "mud")


def _tree_site(x, z, height, seed, biomes, height_at):
    biome = biome_at(x, z, seed, biomes)
    if not biome.trees or hash2(x, z, seed) > biome.tree_chance or height < WATER_LEVEL:
        return None
    choice = int(hash2(x + 3, z + 5, seed) * len(biome.trees))
    tree = biome.trees[min(choice, len(biome.trees) - 1)]
    # The beach replaces the biome surface, so a mushroom must not be sited
    # there. Neighbor chunks would otherwise keep the cap and drop the stem.
    if not _supports_tree(tree, _column_surface(biome, height)):
        return None
    for dz in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dz == 0:
                continue
            if abs(height_at(x + dx, z + dz) - height) > 1:
                return None
    return tree


def _block_is_snow(block_id):
    block = BLOCKS.get(block_id) if not isinstance(block_id, int) else block_from_index(block_id)
    if block is None:
        return False
    return bool((block.properties or {}).get("snow_layers"))


def _trunk_can_replace(stored, leaves_index):
    """Trunks replace air, leaves, and snow so a layer does not erase the bottom log."""
    if stored == 0 or stored == leaves_index:
        return True
    return _block_is_snow(stored)


def tree_blocks(tree, x, ground, z, seed):
    """Return the blocks of ``tree`` rooted at (x, ground, z) as world coordinates.

    Each entry is ``(x, y, z, block_id, replace)``. ``replace`` is true for trunk
    blocks (which may replace leaves or air), and false for leaves (air only).
    """
    extra = tree.trunk_extra if hash2(x + 19, z - 7, seed) > tree.extra_threshold else 0
    trunk = max(1, tree.trunk_min + extra)
    blocks = []

    def set_air(bx, by, bz, block_id):
        blocks.append((bx, by, bz, block_id, False))

    def set_trunk(bx, by, bz, block_id):
        blocks.append((bx, by, bz, block_id, True))

    shape = getattr(tree, "shape", "blob").lower()

    if shape in ("conifer", "pine", "cone"):
        # Conifer / Pine shape: tall trunk with tiered tapering foliage
        for i in range(1, trunk + 1):
            set_trunk(x, ground + i, z, tree.trunk)
        leaf_start = ground + max(2, trunk - tree.leaf_down)
        # Tip block on top of trunk
        set_air(x, ground + trunk + 1, z, tree.leaves)
        for y in range(leaf_start, ground + trunk + 1):
            dy_from_top = (ground + trunk) - y
            if dy_from_top == 0:
                cur_r = 1
            elif dy_from_top % 2 == 1:
                cur_r = min(tree.radius, 1)
            else:
                cur_r = min(tree.radius, 2 + (dy_from_top // 4))
            for dz in range(-cur_r, cur_r + 1):
                for dx in range(-cur_r, cur_r + 1):
                    if dx == 0 and dz == 0:
                        continue
                    if cur_r > 1 and abs(dx) == cur_r and abs(dz) == cur_r:
                        continue
                    set_air(x + dx, y, z + dz, tree.leaves)

    elif shape == "spruce":
        # Fuller than pine: drooping shelves that shrink toward a bare tip.
        for i in range(1, trunk + 1):
            set_trunk(x, ground + i, z, tree.trunk)
        set_air(x, ground + trunk + 1, z, tree.leaves)
        leaf_start = ground + max(2, trunk - tree.leaf_down)
        for y in range(leaf_start, ground + trunk + 1):
            dy_from_top = (ground + trunk) - y
            if dy_from_top == 0:
                cur_r = 1
            else:
                cur_r = max(1, tree.radius - (dy_from_top // 3))
                if dy_from_top % 3 != 1:
                    cur_r = max(1, cur_r - 1)
            for dz in range(-cur_r, cur_r + 1):
                for dx in range(-cur_r, cur_r + 1):
                    if dx == 0 and dz == 0:
                        continue
                    if cur_r > 1 and abs(dx) == cur_r and abs(dz) == cur_r:
                        continue
                    set_air(x + dx, y, z + dz, tree.leaves)

    elif shape in ("redwood", "giant"):
        # 2x2 trunk. (x, z) is the north-west corner; foliage is centered on the trunk.
        columns = ((0, 0), (1, 0), (0, 1), (1, 1))
        for i in range(1, trunk + 1):
            for dx, dz in columns:
                set_trunk(x + dx, ground + i, z + dz, tree.trunk)
        top = ground + trunk
        for dx, dz in columns:
            set_air(x + dx, top + 1, z + dz, tree.leaves)
        leaf_start = ground + max(4, trunk - tree.leaf_down)
        for y in range(leaf_start, top + 1):
            dy_from_top = top - y
            cur_r = 2 if dy_from_top <= 1 else min(tree.radius, 2 + dy_from_top // 3)
            for dz in range(-cur_r + 1, cur_r + 1):
                for dx in range(-cur_r + 1, cur_r + 1):
                    if (dx, dz) in columns:
                        continue
                    if max(abs(dx - 0.5), abs(dz - 0.5)) > cur_r:
                        continue
                    if cur_r > 2 and abs(dx - 0.5) > cur_r - 1 and abs(dz - 0.5) > cur_r - 1:
                        continue
                    set_air(x + dx, y, z + dz, tree.leaves)

    elif shape in ("tall", "column", "birch"):
        # Tall slender tree with compact cylindrical canopy
        for i in range(1, trunk + 1):
            set_trunk(x, ground + i, z, tree.trunk)
        top = ground + trunk
        for dy in range(-tree.leaf_down, tree.leaf_up + 1):
            cur_r = tree.radius
            for dz in range(-cur_r, cur_r + 1):
                for dx in range(-cur_r, cur_r + 1):
                    if dx == 0 and dz == 0 and dy <= 0:
                        continue
                    if abs(dx) == cur_r and abs(dz) == cur_r and (dy == -tree.leaf_down or dy == tree.leaf_up):
                        continue
                    set_air(x + dx, top + dy, z + dz, tree.leaves)

    elif shape in ("shrub", "bush"):
        # Low bush resting on ground
        set_trunk(x, ground + 1, z, tree.trunk)
        for dy in range(0, tree.leaf_up + 1):
            cur_r = tree.radius if dy == 0 else max(0, tree.radius - 1)
            for dz in range(-cur_r, cur_r + 1):
                for dx in range(-cur_r, cur_r + 1):
                    if dx == 0 and dz == 0 and dy == 0:
                        continue
                    if cur_r > 1 and abs(dx) == cur_r and abs(dz) == cur_r:
                        continue
                    set_air(x + dx, ground + 1 + dy, z + dz, tree.leaves)

    elif shape in ("branching", "fancy", "large_oak"):
        # Majestic branching tree with angled branches and leafy clusters
        from server.blocks import rotation_variant

        for i in range(1, trunk + 1):
            set_trunk(x, ground + i, z, tree.trunk)
        top = ground + trunk
        branch_dirs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1))
        branch_cnt = min(getattr(tree, "branch_count", 3), len(branch_dirs))
        for b_idx in range(branch_cnt):
            dir_idx = int(hash2(x + b_idx * 7, z - b_idx * 13, seed) * len(branch_dirs))
            bdx, bdz = branch_dirs[dir_idx]
            if abs(bdx) > abs(bdz):
                branch_axis = "x"
            elif abs(bdz) > abs(bdx):
                branch_axis = "z"
            else:
                branch_axis = "x" if (bdx * bdz > 0) else "z"
            branch_log = rotation_variant(tree.trunk, branch_axis)
            blen = getattr(tree, "branch_length", 2)
            by = ground + max(2, trunk - 1)
            bx, bz = x, z
            for step in range(1, blen + 1):
                bx += bdx
                bz += bdz
                by += (1 if step == blen else 0)
                set_trunk(bx, by, bz, branch_log)
            # Crown around branch tip
            for c_dy in range(-1, 2):
                for c_dz in range(-1, 2):
                    for c_dx in range(-1, 2):
                        if abs(c_dx) == 1 and abs(c_dz) == 1 and abs(c_dy) == 1:
                            continue
                        set_air(bx + c_dx, by + c_dy, bz + c_dz, tree.leaves)
        # Central crown
        for dy in range(-1, tree.leaf_up + 1):
            for dz in range(-tree.radius, tree.radius + 1):
                for dx in range(-tree.radius, tree.radius + 1):
                    if dx == 0 and dz == 0 and dy <= 0:
                        continue
                    if abs(dx) == tree.radius and abs(dz) == tree.radius:
                        continue
                    set_air(x + dx, top + dy, z + dz, tree.leaves)

    elif shape in ("canopy", "flat", "acacia"):
        # Umbrella canopy tree
        for i in range(1, trunk + 1):
            set_trunk(x, ground + i, z, tree.trunk)
        top = ground + trunk
        # Top fork
        set_trunk(x + 1, top, z, tree.trunk)
        set_trunk(x - 1, top, z, tree.trunk)
        for dy in (0, 1):
            cur_r = tree.radius if dy == 0 else max(1, tree.radius - 1)
            for dz in range(-cur_r, cur_r + 1):
                for dx in range(-cur_r, cur_r + 1):
                    if cur_r > 1 and abs(dx) == cur_r and abs(dz) == cur_r:
                        continue
                    set_air(x + dx, top + dy, z + dz, tree.leaves)

    elif shape in ("mushroom", "toadstool"):
        # A stalk with a flat cap. The underside is only the rim, so the stalk stays visible.
        for i in range(1, trunk + 1):
            set_trunk(x, ground + i, z, tree.trunk)
        top = ground + trunk
        for dy in range(-tree.leaf_down, tree.leaf_up + 1):
            cur_r = tree.radius if dy <= 0 else max(1, tree.radius - dy)
            for dz in range(-cur_r, cur_r + 1):
                for dx in range(-cur_r, cur_r + 1):
                    if dx == 0 and dz == 0 and dy <= 0:
                        continue
                    if abs(dx) == cur_r and abs(dz) == cur_r:
                        continue
                    if dy < 0 and max(abs(dx), abs(dz)) < max(1, cur_r - 1):
                        continue
                    set_air(x + dx, top + dy, z + dz, tree.leaves)

    else:
        # Default "blob" / standard oak shape
        for i in range(1, trunk + 1):
            set_trunk(x, ground + i, z, tree.trunk)
        top = ground + trunk
        for dy in range(-tree.leaf_down, tree.leaf_up + 1):
            for dz in range(-tree.radius, tree.radius + 1):
                for dx in range(-tree.radius, tree.radius + 1):
                    if dx == 0 and dz == 0 and dy <= 0:
                        continue
                    manhattan = abs(dx) + abs(dz) + abs(dy)
                    if dy == tree.leaf_up and (abs(dx) > tree.top_radius or abs(dz) > tree.top_radius):
                        continue
                    if tree.skip_corners and abs(dx) == tree.radius and abs(dz) == tree.radius:
                        continue
                    if manhattan > tree.max_manhattan:
                        continue
                    if manhattan > tree.thin_above and hash2(x + dx + 3, z + dz + dy * 9, seed) > tree.thin_threshold:
                        continue
                    set_air(x + dx, top + dy, z + dz, tree.leaves)

    return blocks


def _limit_vein_size(mask, noise, max_size):
    try:
        from scipy.ndimage import label

        labeled, num_features = label(mask)
    except ImportError:
        labeled, num_features = _label_mask(mask)

    if num_features == 0:
        return mask

    result = np.zeros_like(mask)
    shape = mask.shape
    for feat in range(1, num_features + 1):
        indices = np.where(labeled == feat)
        count = len(indices[0])
        if count <= max_size:
            result[indices] = True
        else:
            feat_noise = noise[indices]
            best_local_idx = int(np.argmax(feat_noise))
            seed = (int(indices[0][best_local_idx]), int(indices[1][best_local_idx]), int(indices[2][best_local_idx]))
            visited = {seed}
            queue = [seed]
            while queue and len(visited) < max_size:
                cy, cz, cx = queue.pop(0)
                for dy, dz, dx in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)):
                    ny, nz, nx = cy + dy, cz + dz, cx + dx
                    if 0 <= ny < shape[0] and 0 <= nz < shape[1] and 0 <= nx < shape[2]:
                        if labeled[ny, nz, nx] == feat and (ny, nz, nx) not in visited:
                            visited.add((ny, nz, nx))
                            queue.append((ny, nz, nx))
                            if len(visited) >= max_size:
                                break
            for vy, vz, vx in visited:
                result[vy, vz, vx] = True
    return result


def _label_mask(mask):
    labeled = np.zeros_like(mask, dtype=np.int32)
    cur_label = 0
    shape = mask.shape
    for y in range(shape[0]):
        for z in range(shape[1]):
            for x in range(shape[2]):
                if mask[y, z, x] and labeled[y, z, x] == 0:
                    cur_label += 1
                    queue = [(y, z, x)]
                    labeled[y, z, x] = cur_label
                    while queue:
                        cy, cz, cx = queue.pop(0)
                        for dy, dz, dx in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)):
                            ny, nz, nx = cy + dy, cz + dz, cx + dx
                            if 0 <= ny < shape[0] and 0 <= nz < shape[1] and 0 <= nx < shape[2]:
                                if mask[ny, nz, nx] and labeled[ny, nz, nx] == 0:
                                    labeled[ny, nz, nx] = cur_label
                                    queue.append((ny, nz, nx))
    return labeled, cur_label


class World:
    def __init__(self, seed=0, store=None, caves=None, biomes=None, ores=None, day_time=1000.0, features=None, spawn_point=None, underground_biomes=None, load_entities=True, dimension="overworld", structures=None, world_type=None):
        self.seed = int(seed)
        self.store = store
        self.day_time = float(day_time)
        self.night_skip = True
        self.sleep_vote = 1.0
        self.dimension = str(dimension or "overworld")
        self.clock_slave = False
        self.weather = None
        self.weather_at = 0.0
        from server.world_types import resolve_world_type

        self.world_type = resolve_world_type(world_type)
        if self.world_type.generator == "flat" and self.dimension != "skylands":
            if caves is None:
                caves = ()
            if features is None:
                features = ()
            if underground_biomes is None:
                underground_biomes = ()
        if self.dimension == "skylands":
            from server.skylands import SKYLANDS_BIOMES

            self.caves = () if caves is None else tuple(caves)
            self.biomes = SKYLANDS_BIOMES if biomes is None else tuple(biomes)
            self.ores = load_ores(ASSETS / "ores" / "skylands") if ores is None else tuple(ores)
        else:
            self.caves = load_caves() if caves is None else tuple(caves)
            self.biomes = BIOMES if biomes is None else tuple(biomes)
            self.ores = load_ores() if ores is None else tuple(ores)
        from server.features import FEATURES, load_features
        from server.structures import structures_for_world_type
        from server.underground_biomes import load_underground_biomes

        if self.dimension == "skylands":
            self.features = () if features is None else tuple(features)
            self.underground_biomes = () if underground_biomes is None else tuple(underground_biomes)
        else:
            self.features = FEATURES if features is None else tuple(features)
            self.underground_biomes = load_underground_biomes() if underground_biomes is None else tuple(underground_biomes)
        if structures is None:
            self.structures = structures_for_world_type(self.world_type)
        else:
            self.structures = tuple(structures)
        self.chunks = {}
        self.dirty = set()
        self.modified = set()
        # When False the world only stores voxel data for block changes; the
        # simulation side effects (falling blocks, fluids, drops, support
        # checks, ...) are skipped. Multiplayer clients set this to False so
        # the server remains the single authority and clients don't create
        # phantom blocks/entities from locally simulated changes.
        self.simulate_blocks = True
        self.columns = set()
        self.column_max = {}
        self.players = {}
        self.remote_players = {}
        self.entities = []
        self.pending_hurts = []
        # Optional hook so a host (the multiplayer server) can announce new
        # entities as soon as they are created, regardless of which phase of
        # the tick spawned them.
        self.on_entity_spawn = None
        self.furnaces = {}
        self._spawn_point = None
        if spawn_point is not None:
            self.spawn_point = spawn_point
        from server.fluid import FluidSystem

        self.fluid = FluidSystem(self)
        from server.lighting import LightingSystem

        self.lighting = LightingSystem(self)
        from server.spawner import MobSpawner

        self.spawner = MobSpawner(self)
        from server.leaf_decay import LeafDecaySystem

        self.leaf_decay = LeafDecaySystem(self)
        from server.transformations import TransformationSystem

        self.transformations = TransformationSystem(self)
        from server.saplings import SaplingGrowthSystem

        self.saplings = SaplingGrowthSystem(self)
        from server.crops import CropGrowthSystem

        self.crops = CropGrowthSystem(self)
        from server.lichen import LichenGrowthSystem

        self.lichen = LichenGrowthSystem(self)
        from server.fire import FireSystem

        self.fire = FireSystem(self)
        from server.pit_kiln import PitKilnSystem

        self.pit_kilns = PitKilnSystem(self)
        from server.mortar import MortarSystem

        self.mortars = MortarSystem(self)
        from server.chest import ChestSystem

        self.chests = ChestSystem(self)
        from server.structure_markers import StructureMarkerSystem

        self.structure_markers = StructureMarkerSystem(self)
        from server.brewing import BrewingSystem

        self.brewing = BrewingSystem(self)
        from server.snow import SnowSystem

        self.snow = SnowSystem(self)
        self._singleplayer_player = None
        if load_entities and self.store is not None:
            self.load_entities()

    def advance_time(self, dt):
        """Advance world time by dt seconds (20 ticks per second, 24000 ticks per day cycle)."""
        if getattr(self, "clock_slave", False):
            return
        self.day_time = (self.day_time + dt * 20.0) % 24000.0

    def is_night(self):
        """Returns True if it is nightfall / night (day_time between 12000 and 24000)."""
        t = self.day_time % 24000.0
        return 12000.0 <= t <= 24000.0

    def get_sky_light_level(self):
        """Returns the current world-wide skylight level (7.0 to 15.0) based on day_time."""
        t = (self.day_time / 24000.0) % 1.0
        alpha = 2.0 * math.pi * (t - 0.25)
        sun_height = math.cos(alpha)
        transition = max(0.0, min(1.0, (sun_height + 0.15) / 0.30))
        s = transition * transition * (3.0 - 2.0 * transition)
        return 7.0 + 8.0 * s

    def get_sky_intensity(self):
        """Returns the current sky intensity multiplier (7/15 to 1.0)."""
        return self.get_sky_light_level() / 15.0

    def get_current_skylight(self, x, y, z):
        """Returns the effective skylight (0 to 15) at (x, y, z) scaled by the current day/night cycle."""
        raw = self.get_skylight(x, y, z)
        return int(round(raw * self.get_sky_intensity()))

    def get_skylight(self, x, y, z):
        if getattr(self, "lighting", None) is not None:
            return self.lighting.get_skylight(x, y, z)
        return 15

    def get_blocklight(self, x, y, z):
        if getattr(self, "lighting", None) is not None:
            return self.lighting.get_blocklight(x, y, z)
        return (0, 0, 0, 0, 0)

    def get_light(self, x, y, z):
        if getattr(self, "lighting", None) is not None:
            res = dict(self.lighting.get_light(x, y, z))
            res["current_sky"] = self.get_current_skylight(x, y, z)
            return res
        return {
            "sky": 15,
            "current_sky": int(round(15 * self.get_sky_intensity())),
            "block": (0, 0, 0, 0, 0),
            "r": 0,
            "g": 0,
            "b": 0,
            "uv": 0,
            "ir": 0,
        }

    def set_blocklight(self, x, y, z, r, g, b, uv=0, ir=0):
        if getattr(self, "lighting", None) is not None:
            return self.lighting.set_blocklight(x, y, z, r, g, b, uv, ir)

    def get_furnace(self, x, y, z):
        return self.furnaces.get((int(x), int(y), int(z)))

    def get_or_create_furnace(self, x, y, z, block_id=None):
        key = (int(x), int(y), int(z))
        if key not in self.furnaces:
            from server.furnace import Furnace

            b_id = block_id or self.get_block(*key)
            self.furnaces[key] = Furnace(key[0], key[1], key[2], block_id=b_id)
        elif block_id is not None:
            self.furnaces[key].block_id = str(block_id)
        return self.furnaces[key]

    def update_pit_kilns(self, dt):
        kilns = getattr(self, "pit_kilns", None)
        if kilns is not None:
            kilns.update(dt)

    def update_furnaces(self, dt):
        for furnace in list(self.furnaces.values()):
            was_lit = furnace.is_lit
            furnace.tick(dt)
            if furnace.is_lit != was_lit and getattr(self, "lighting", None) is not None:
                self.lighting.on_block_changed(
                    furnace.x, furnace.y, furnace.z,
                    was_emitter=True,
                    light_decreased=not furnace.is_lit,
                )

    def update_brewing(self, dt):
        brewing = getattr(self, "brewing", None)
        if brewing is not None:
            brewing.update(dt)

    def update_fluids(self, dt):
        fluid = getattr(self, "fluid", None)
        if fluid is None:
            return []
        lighting = getattr(self, "lighting", None)
        if lighting is not None:
            lighting.begin_batch()
        try:
            return fluid.update(dt)
        finally:
            if lighting is not None:
                lighting.end_batch()
                lighting.drain_pending_light(1)

    def update_leaves(self, dt):
        if getattr(self, "leaf_decay", None) is not None:
            return self.leaf_decay.update(dt)
        return []

    def update_transformations(self, dt):
        if getattr(self, "transformations", None) is not None:
            return self.transformations.update(dt)
        return []

    def update_snow(self, dt):
        snow = getattr(self, "snow", None)
        if snow is None:
            return []
        return snow.update(dt)

    def update_saplings(self, dt):
        if getattr(self, "saplings", None) is not None:
            return self.saplings.update(dt)
        return []

    def update_crops(self, dt):
        if getattr(self, "crops", None) is not None:
            return self.crops.update(dt)
        return []

    def update_lichen(self, dt):
        lichen = getattr(self, "lichen", None)
        if lichen is None:
            return []
        return lichen.update(dt)

    def update_fire(self, dt):
        fire = getattr(self, "fire", None)
        if fire is None:
            return []
        lighting = getattr(self, "lighting", None)
        if lighting is not None:
            lighting.begin_batch()
        # One tree can turn dozens of leaves into flames. Recomputing light on
        # every cell is the hitch; the batch relights each section once.
        self._fire_light_batch = True
        try:
            return fire.update(dt)
        finally:
            self._fire_light_batch = False
            if lighting is not None:
                lighting.end_batch()
                lighting.drain_pending_light(1)

    def _notify_entity_spawn(self, entity):
        callback = getattr(self, "on_entity_spawn", None)
        if callback is not None:
            callback(entity)

    def harvest_bush(self, x, y, z):
        """Pick a ripe bush. Returns the dropped (item, count) pairs."""
        crops = getattr(self, "crops", None)
        if crops is None or not hasattr(crops, "harvest"):
            return ()
        drops = crops.harvest(x, y, z)
        for item_id, count in drops:
            if item_id and count > 0:
                self.spawn_item(item_id, count=count, pos=(x + 0.5, y + 0.45, z + 0.5), vel=(0.0, 2.2, 0.0), pickup_delay=0.2)
        return drops

    def spawn_item(self, item, count=1, pos=None, vel=None, despawn_timer=300.0, pickup_delay=0.0, damage=0):
        from server.entity import ItemEntity

        entity = ItemEntity(item, count=count, pos=pos, vel=vel, despawn_timer=despawn_timer, pickup_delay=pickup_delay, damage=damage)
        self.entities.append(entity)
        self._notify_entity_spawn(entity)
        return entity

    def spawn_falling_block(self, block_id, pos=None, vel=None):
        from server.entity import FallingBlockEntity

        entity = FallingBlockEntity(block_id, pos=pos, vel=vel)
        self.entities.append(entity)
        self._notify_entity_spawn(entity)
        return entity

    def spawn_mob(self, mob_or_type, pos=None, vel=None, yaw=0.0, pitch=0.0, baby=False, after_init=None):
        from server.entity import AssetMob, Cow, DesertSkeleton, DesertSpider, DesertZombie, Mob, Pig, Sheep, Skeleton, Spider, Zombie
        from server.mobs import MOBS

        spawned_new = not isinstance(mob_or_type, (Mob, Pig, Sheep, Zombie, Spider, Cow))
        if not spawned_new:
            mob = mob_or_type
            if pos is not None:
                mob.pos = list(pos)
        elif str(mob_or_type) == "pig":
            mob = Pig(pos=pos, vel=vel, yaw=yaw, pitch=pitch)
        elif str(mob_or_type) == "cow":
            mob = Cow(pos=pos, vel=vel, yaw=yaw, pitch=pitch)
        elif str(mob_or_type) == "sheep":
            mob = Sheep(pos=pos, vel=vel, yaw=yaw, pitch=pitch)
        elif str(mob_or_type) == "zombie":
            mob = Zombie(pos=pos, vel=vel, yaw=yaw, pitch=pitch)
        elif str(mob_or_type) == "desert_zombie":
            mob = DesertZombie(pos=pos, vel=vel, yaw=yaw, pitch=pitch)
        elif str(mob_or_type) == "spider":
            mob = Spider(pos=pos, vel=vel, yaw=yaw, pitch=pitch)
        elif str(mob_or_type) == "arcane_arachnid":
            mob = Spider(
                pos=pos,
                vel=vel,
                yaw=yaw,
                pitch=pitch,
                health=18.0,
                max_health=18.0,
                mob_type="arcane_arachnid",
                name="Arcane Arachnid",
            )
        elif str(mob_or_type) == "desert_spider":
            mob = DesertSpider(pos=pos, vel=vel, yaw=yaw, pitch=pitch)
        elif str(mob_or_type) == "skeleton":
            mob = Skeleton(pos=pos, vel=vel, yaw=yaw, pitch=pitch)
        elif str(mob_or_type) == "desert_skeleton":
            mob = DesertSkeleton(pos=pos, vel=vel, yaw=yaw, pitch=pitch)
        elif str(mob_or_type) in MOBS:
            mob = AssetMob(str(mob_or_type), pos=pos, vel=vel, yaw=yaw, pitch=pitch)
        else:
            return None
        if after_init is not None:
            after_init(mob)
        if spawned_new and hasattr(mob, "ensure_instance"):
            mob.ensure_instance()
        if baby and hasattr(mob, "make_baby"):
            mob.make_baby()
        mob.world = self
        from server.arcana import bind_creature

        bind_creature(mob, self)
        self.entities.append(mob)
        self._notify_entity_spawn(mob)
        return mob

    def spawn_arrow(self, arrow_id, pos=None, vel=None, damage=1.0, power=1.0, gravity=12.0, effects=(), owner="", age=0.0, recoverable=True, knockback=5.5, potion_id="", splash_radius=3.0):
        from server.entity import ArrowEntity

        entity = ArrowEntity(
            arrow_id,
            pos=pos,
            vel=vel,
            damage=damage,
            power=power,
            gravity=gravity,
            effects=effects,
            owner=owner,
            age=age,
            recoverable=recoverable,
            knockback=knockback,
            potion_id=potion_id,
            splash_radius=splash_radius,
        )
        self.entities.append(entity)
        self._notify_entity_spawn(entity)
        return entity

    def hit_block_with_item(self, x, y, z, item_id, rng=None):
        import random
        from server.loot import load_loot_table, roll_loot_table
        from server.recipes import find_block_hit_recipe

        if rng is None:
            rng = random
        block_id = self.get_block(x, y, z)
        recipe = find_block_hit_recipe(item_id, block_id)
        if recipe is None:
            return False, [], False

        roll = rng.random()
        if roll <= recipe.chance:
            drops = []
            if recipe.loot_table:
                table = load_loot_table(recipe.loot_table)
                if table:
                    context = {"block_id": block_id, "held_item": item_id, "random": rng}
                    drops = roll_loot_table(table, context)
            elif recipe.result:
                drops = [(recipe.result, recipe.count)]
            return True, drops, recipe.consume_item
        return False, [], False

    def check_falling(self, x, y, z):
        if not getattr(self, "simulate_blocks", True):
            return None
        if y <= 0 or y >= WORLD_HEIGHT:
            return None
        block_id = self.get_block(x, y, z)
        if not block_id or block_id == "air":
            return None
        from server.blocks import BLOCKS

        block = BLOCKS.get(block_id)
        if block is None or not getattr(block, "gravity", False):
            return None

        # Check if unsupported below
        below_id = self.get_block(x, y - 1, z)
        below_block = BLOCKS.get(below_id)
        # Air, empty, or non-solid (like water) cannot support falling blocks
        if below_id in ("", "air", None) or (below_block is not None and not below_block.solid):
            cx, cy, cz = self.chunk_key(x, y, z)
            chunk = self.chunks.get((cx, cy, cz))
            if chunk is not None:
                lx = x - cx * CHUNK_SIZE
                ly = y - cy * CHUNK_SIZE
                lz = z - cz * CHUNK_SIZE
                above_id = self.get_block(x, y + 1, z)
                from server.fluid import is_fluid

                replacement_id = above_id if is_fluid(above_id) else AIR
                chunk.data[ly, lz, lx] = block_index(replacement_id)
                self.modified.add((cx, cy, cz))
                self.mark_dirty(cx, cy, cz)
                if lx == 0:
                    self.mark_dirty(cx - 1, cy, cz)
                if lx == CHUNK_SIZE - 1:
                    self.mark_dirty(cx + 1, cy, cz)
                if ly == 0:
                    self.mark_dirty(cx, cy - 1, cz)
                if ly == CHUNK_SIZE - 1:
                    self.mark_dirty(cx, cy + 1, cz)
                if lz == 0:
                    self.mark_dirty(cx, cy, cz - 1)
                if lz == CHUNK_SIZE - 1:
                    self.mark_dirty(cx, cy, cz + 1)
                if getattr(self, "lighting", None) is not None:
                    self.lighting.on_block_changed(x, y, z)
                if getattr(self, "fluid", None) is not None:
                    self.fluid.schedule(x, y, z)
                # The block is removed here directly (rather than via
                # set_block) to avoid re-entering the falling-block scan, so
                # broadcast the removal explicitly or clients keep a phantom
                # block where the falling block started.
                if getattr(self, "on_block_set", None) is not None:
                    self.on_block_set(x, y, z, replacement_id)
            return self.spawn_falling_block(block_id, pos=[x + 0.5, float(y), z + 0.5])
        return None

    def notify_neighbors_falling(self, x, y, z):
        if not getattr(self, "simulate_blocks", True):
            return
        if getattr(self, "_in_falling_update", False):
            return
        self._in_falling_update = True
        try:
            from collections import deque

            queue = deque([(x, y, z), (x, y + 1, z), (x, y - 1, z), (x + 1, y, z), (x - 1, y, z), (x, y, z + 1), (x, y, z - 1)])
            seen = set()
            while queue:
                qx, qy, qz = queue.popleft()
                if (qx, qy, qz) in seen:
                    continue
                seen.add((qx, qy, qz))
                fell = self.check_falling(qx, qy, qz)
                if fell is not None:
                    queue.append((qx, qy + 1, qz))
        finally:
            self._in_falling_update = False

    def remove_entity(self, entity_id):
        self.entities = [e for e in self.entities if e.id != int(entity_id)]

    def update_entities(self, dt):
        from server.entity import ItemEntity

        if getattr(self, "spawner", None) is not None:
            self.spawner.update(dt)

        alive = []
        for entity in self.entities:
            entity.update(dt, self)
            is_alive = getattr(entity, "alive", True)
            despawn_ok = getattr(entity, "despawn_timer", 1.0) > 0
            count_ok = getattr(entity, "count", 1) > 0
            if is_alive and despawn_ok and count_ok:
                alive.append(entity)
        # Try merging nearby identical items
        for i in range(len(alive)):
            if not isinstance(alive[i], ItemEntity) or alive[i].count <= 0:
                continue
            for j in range(i + 1, len(alive)):
                if not isinstance(alive[j], ItemEntity) or alive[i].count <= 0:
                    continue
                if alive[j].count > 0:
                    alive[i].try_merge(alive[j])
        self.entities = [e for e in alive if getattr(e, "count", 1) > 0 and getattr(e, "alive", True)]

    def register_player(self, player):
        if not player.uuid:
            raise ValueError("player needs a uuid")
        self.players[player.uuid] = player
        from server.arcana import bind_creature

        bind_creature(player, self)
        return player

    def unregister_player(self, player_id):
        return self.players.pop(str(player_id), None)

    def chunk_key(self, x, y, z):
        return (x // CHUNK_SIZE, y // CHUNK_SIZE, z // CHUNK_SIZE)

    def chunk_at(self, x, y, z):
        if y < 0 or y >= WORLD_HEIGHT:
            return None
        return self.chunks.get(self.chunk_key(x, y, z))

    def get_block(self, x, y, z):
        chunk = self.chunk_at(x, y, z)
        if chunk is None:
            return AIR
        lx = x - chunk.cx * CHUNK_SIZE
        ly = y - chunk.cy * CHUNK_SIZE
        lz = z - chunk.cz * CHUNK_SIZE
        block = block_from_index(chunk.data[ly, lz, lx])
        return block.id if block is not None else AIR

    def get_block_obj(self, x, y, z):
        """Return the Block object at (x, y, z), or None if chunk missing."""
        chunk = self.chunk_at(x, y, z)
        if chunk is None:
            return None
        lx = x - chunk.cx * CHUNK_SIZE
        ly = y - chunk.cy * CHUNK_SIZE
        lz = z - chunk.cz * CHUNK_SIZE
        return block_from_index(chunk.data[ly, lz, lx])

    def get_sub_cell(self, x, y, z):
        """Return the SubCell at (x, y, z), or None."""
        cx, cy, cz = self.chunk_key(x, y, z)
        chunk = self.chunks.get((cx, cy, cz))
        if chunk is None:
            return None
        lx = x - cx * CHUNK_SIZE
        ly = y - cy * CHUNK_SIZE
        lz = z - cz * CHUNK_SIZE
        return chunk.sub_cells.get((lx, ly, lz))

    def set_sub_cell(self, x, y, z, sub_cell):
        """Set or update a SubCell at world coordinates (x, y, z).
        If sub_cell is None or empty, sets the cell to AIR.
        If all 8 octants are the same material, collapses to a full block.
        """
        cx, cy, cz = self.chunk_key(x, y, z)
        chunk = self.chunks.get((cx, cy, cz))
        if chunk is None:
            return False
        lx = x - cx * CHUNK_SIZE
        ly = y - cy * CHUNK_SIZE
        lz = z - cz * CHUNK_SIZE
        if sub_cell is None or sub_cell.is_empty():
            chunk.sub_cells.pop((lx, ly, lz), None)
            return self.set_block(x, y, z, AIR)

        chunk.sub_cells[(lx, ly, lz)] = sub_cell
        self.mark_dirty(cx, cy, cz)
        if lx == 0:
            self.mark_dirty(cx - 1, cy, cz)
        if lx == CHUNK_SIZE - 1:
            self.mark_dirty(cx + 1, cy, cz)
        if ly == 0:
            self.mark_dirty(cx, cy - 1, cz)
        if ly == CHUNK_SIZE - 1:
            self.mark_dirty(cx, cy + 1, cz)
        if lz == 0:
            self.mark_dirty(cx, cy, cz - 1)
        if lz == CHUNK_SIZE - 1:
            self.mark_dirty(cx, cy, cz + 1)
        self.modified.add((cx, cy, cz))

        was_lit_furnace = False
        if (x, y, z) in self.furnaces:
            has_furnace = False
            for oct_mat in sub_cell.octants:
                if oct_mat:
                    b = BLOCKS.get(oct_mat)
                    if b and (b.id == "furnace" or getattr(b, "base_id", "") == "furnace" or getattr(b, "station", None) == "furnace"):
                        has_furnace = True
                        break
            if not has_furnace:
                furnace = self.furnaces.pop((x, y, z), None)
                if furnace:
                    was_lit_furnace = getattr(furnace, "is_lit", False)
                    from server.stacks import stack_count, stack_id

                    for stack in (furnace.input, furnace.fuel, furnace.output):
                        sid = stack_id(stack)
                        scnt = stack_count(stack)
                        if sid and scnt > 0:
                            self.spawn_item(sid, count=scnt, pos=(x + 0.5, y + 0.5, z + 0.5))

        if int(chunk.data[ly, lz, lx]) != block_index(SUB_CELL_BLOCK):
            return self.set_block(x, y, z, SUB_CELL_BLOCK)

        if getattr(self, "lighting", None) is not None:
            self.lighting.on_block_changed(
                x, y, z,
                was_emitter=was_lit_furnace,
                light_decreased=was_lit_furnace,
            )
        if getattr(self, "on_block_set", None) is not None:
            self.on_block_set(x, y, z, SUB_CELL_BLOCK)
        return True

    def is_solid(self, x, y, z):
        blk_id = self.get_block(x, y, z)
        if blk_id == SUB_CELL_BLOCK or is_sub_cell(blk_id):
            sub = self.get_sub_cell(x, y, z)
            return sub is not None and not sub.is_empty()
        block = BLOCKS.get(blk_id)
        return block is not None and block.solid

    def is_solid_for_water_flow(self, x, y, z, flow_dir):
        """Check if a block is solid for water flow, considering facing direction on vertical slabs.

        flow_dir: tuple (nx, ny, nz) of the water's approach direction into the block.
        Returns True if water is blocked, False if water can flow through.
        For vertical slabs, water approaching the solid back face (facing) is blocked.
        """
        block = BLOCKS.get(self.get_block(x, y, z))
        if block is None or not block.solid:
            return False

        # A double vertical slab fills the cell and blocks water everywhere.
        if get_double_vertical_slab_info(block) is not None:
            return True

        # Special handling for vertical slabs
        if is_vertical_slab(block):
            # Get the slab's facing direction from its properties
            facing = block.properties.get("facing", None)
            if facing in ("north", "south", "east", "west"):
                nx, ny, nz = flow_dir
                if nx == 1:
                    hit_face = "east"
                elif nx == -1:
                    hit_face = "west"
                elif nz == 1:
                    hit_face = "south"
                elif nz == -1:
                    hit_face = "north"
                elif ny == 1:
                    hit_face = "up"
                elif ny == -1:
                    hit_face = "down"
                else:
                    hit_face = None

                # Approaching from the solid back face is blocked
                if hit_face == facing:
                    return True

                # Open front and sides allow water flow
                return False

        from server.fluid import lets_fluid_through

        dx, dy, dz = flow_dir if flow_dir is not None else (0, 0, 0)
        if lets_fluid_through(self, x, y, z, dx, dy, dz):
            return False

        return True

    def blocks_movement(self, x, y, z):
        if y < 0:
            return getattr(self, "dimension", "overworld") != "skylands"
        if y >= WORLD_HEIGHT:
            return False
        cx, cy, cz = self.chunk_key(x, y, z)
        if (cx, cy, cz) in self.chunks:
            return self.is_solid(x, y, z)
        column = (cx, cz)
        if column not in self.columns:
            return True
        if cy > self.column_max[column]:
            return False
        return True

    def get_collision_boxes(self, x, y, z):
        if y < 0:
            if getattr(self, "dimension", "overworld") == "skylands":
                return []
            return [(float(x), float(y), float(z), float(x + 1), float(y + 1), float(z + 1))]
        if y >= WORLD_HEIGHT:
            return []
        cx, cy, cz = self.chunk_key(x, y, z)
        if (cx, cy, cz) not in self.chunks:
            return [(float(x), float(y), float(z), float(x + 1), float(y + 1), float(z + 1))] if self.blocks_movement(x, y, z) else []

        block_id = self.get_block(x, y, z)
        if not block_id or block_id == AIR:
            return []

        if block_id == SUB_CELL_BLOCK or is_sub_cell(block_id):
            sub = self.get_sub_cell(x, y, z)
            if sub is not None:
                return sub.bounding_boxes(float(x), float(y), float(z))
            return []

        b_obj = BLOCKS.get(block_id)
        if b_obj is None or not b_obj.solid:
            return []

        layers = int((b_obj.properties or {}).get("snow_layers") or 0)
        if layers > 0:
            height = min(1.0, layers / 8.0)
            return [(float(x), float(y), float(z), float(x + 1), float(y) + height, float(z + 1))]

        from server.blocks import (
            door_bounds,
            fence_collision_boxes,
            fence_gate_collision_boxes,
            get_door_info,
            get_fence_gate_info,
            get_offset_info,
            get_offset_torch_info,
            get_slab_info,
            get_trapdoor_info,
            get_vertical_slab_info,
            get_vertical_slab_offset_info,
            is_fence,
            is_fence_gate,
            is_wall,
            trapdoor_bounds,
            vertical_slab_bounds,
            vertical_slab_offset_bounds,
            wall_collision_boxes,
        )

        t_info = get_offset_torch_info(b_obj)
        if t_info is not None:
            if t_info["capped"]:
                return [(float(x), float(y) + 0.5, float(z), float(x + 1), float(y + 1), float(z + 1))]
            return []

        v_off_info = get_vertical_slab_offset_info(b_obj) if b_obj is not None else None
        if v_off_info is not None:
            v_box = vertical_slab_offset_bounds(x, y, z, v_off_info["facing"])
            if v_off_info["capped"]:
                return [
                    v_box,
                    (float(x), float(y) + 0.5, float(z), float(x + 1), float(y) + 1.0, float(z + 1)),
                ]
            return [v_box]

        o_info = get_offset_info(b_obj)
        if o_info is not None:
            if o_info["capped"]:
                return [(float(x), float(y) - 0.5, float(z), float(x + 1), float(y) + 1.0, float(z + 1))]
            return [(float(x), float(y) - 0.5, float(z), float(x + 1), float(y) + 0.5, float(z + 1))]

        info = get_slab_info(b_obj)
        if info is not None:
            if info["half"] == "bottom":
                return [(float(x), float(y), float(z), float(x + 1), float(y) + 0.5, float(z + 1))]
            elif info["half"] == "top":
                return [(float(x), float(y) + 0.5, float(z), float(x + 1), float(y + 1), float(z + 1))]
            else:
                return [(float(x), float(y), float(z), float(x + 1), float(y + 1), float(z + 1))]

        v_info = get_vertical_slab_info(b_obj)
        if v_info is not None:
            return [vertical_slab_bounds(x, y, z, v_info["facing"])]

        d_info = get_door_info(b_obj)
        if d_info is not None:
            return [door_bounds(x, y, z, d_info["facing"], d_info["open"], d_info.get("hinge", "left"))]

        td_info = get_trapdoor_info(b_obj)
        if td_info is not None:
            return [trapdoor_bounds(x, y, z, td_info["half"], td_info["facing"], td_info["open"])]

        if is_fence(b_obj):
            return fence_collision_boxes(self, x, y, z)

        if is_fence_gate(b_obj):
            return fence_gate_collision_boxes(self, x, y, z)

        if is_wall(b_obj):
            return wall_collision_boxes(self, x, y, z)

        from server.blocks import is_stairs, stair_collision_boxes, is_dripstone, dripstone_collision_boxes
        if is_stairs(b_obj):
            return stair_collision_boxes(self, x, y, z, b_obj)

        if is_dripstone(b_obj):
            return dripstone_collision_boxes(self, x, y, z, b_obj)

        from server.blocks import cocoon_bed_bounds, get_cocoon_info

        if get_cocoon_info(b_obj) is not None:
            return [cocoon_bed_bounds(x, y, z)]

        return [(float(x), float(y), float(z), float(x + 1), float(y + 1), float(z + 1))]

    def collides_box(self, min_x, min_y, min_z, max_x, max_y, max_z):
        ix0 = math.floor(min_x)
        ix1 = math.floor(max_x - 1e-6)
        iy0 = math.floor(min_y)
        iy1 = math.floor(max_y - 1e-6)
        iz0 = math.floor(min_z)
        iz1 = math.floor(max_z - 1e-6)

        for y in range(iy0 - 1, iy1 + 2):
            for z in range(iz0, iz1 + 1):
                for x in range(ix0, ix1 + 1):
                    boxes = self.get_collision_boxes(x, y, z)
                    for bx0, by0, bz0, bx1, by1, bz1 in boxes:
                        if max_x > bx0 and min_x < bx1 and max_y > by0 and min_y < by1 and max_z > bz0 and min_z < bz1:
                            return True
        return False

    def is_opaque(self, x, y, z):
        return self.get_block(x, y, z) != AIR

    def column_top(self, x, z):
        cx = x // CHUNK_SIZE
        cz = z // CHUNK_SIZE
        lx = x - cx * CHUNK_SIZE
        lz = z - cz * CHUNK_SIZE
        found = False
        for cy in range(SECTION_COUNT - 1, -1, -1):
            chunk = self.chunks.get((cx, cy, cz))
            if chunk is None:
                continue
            found = True
            column = chunk.data[:, lz, lx]
            for ly in range(CHUNK_SIZE - 1, -1, -1):
                block = block_from_index(column[ly])
                if block is not None and block.solid:
                    return cy * CHUNK_SIZE + ly
        if not found:
            if getattr(self, "dimension", "overworld") == "skylands":
                from server.skylands import island_top

                return island_top(x, z, self.seed)
            world_type = getattr(self, "world_type", None)
            if world_type is not None and getattr(world_type, "generator", "") == "flat":
                return int(world_type.surface_y)
            return terrain_height(x, z, self.seed, self.biomes)
        return 0

    def get_biome(self, x, y=None, z=None):
        """Return the biome at (x, z) or 3D biome at (x, y, z)."""
        if z is None:
            x, z, y = x, y, None
        return biome_at(
            x, z, self.seed, self.biomes, y=y, underground_biomes=self.underground_biomes
        )

    def set_block(self, x, y, z, block_id, simulate=None):
        if simulate is None:
            simulate = getattr(self, "simulate_blocks", True)
        if y <= 0 or y >= WORLD_HEIGHT:
            return False
        if block_id in ("", AIR, None):
            stored = 0
        elif block_id not in BLOCKS:
            return False
        else:
            stored = block_index(block_id)
        cx, cy, cz = self.chunk_key(x, y, z)
        chunk = self.chunks.get((cx, cy, cz))
        if chunk is None:
            return False
        lx = x - cx * CHUNK_SIZE
        ly = y - cy * CHUNK_SIZE
        lz = z - cz * CHUNK_SIZE
        if block_id != SUB_CELL_BLOCK:
            chunk.sub_cells.pop((lx, ly, lz), None)
        if int(chunk.data[ly, lz, lx]) == stored:
            return False
        old_idx = int(chunk.data[ly, lz, lx])
        old_block = block_from_index(old_idx)
        was_lit_furnace = False
        is_old_furnace = (
            (old_block and (old_block.id == "furnace" or getattr(old_block, "base_id", "") == "furnace" or getattr(old_block, "station", None) == "furnace"))
            or (x, y, z) in self.furnaces
        )
        if is_old_furnace:
            furnace = self.furnaces.pop((x, y, z), None)
            if furnace:
                was_lit_furnace = getattr(furnace, "is_lit", False)
                if simulate:
                    from server.stacks import stack_count, stack_id

                    for stack in (furnace.input, furnace.fuel, furnace.output):
                        sid = stack_id(stack)
                        scnt = stack_count(stack)
                        if sid and scnt > 0:
                            self.spawn_item(sid, count=scnt, pos=(x + 0.5, y + 0.5, z + 0.5))
        if old_block is not None and old_block.id == "pit_kiln" and getattr(self, "pit_kilns", None) is not None:
            self.pit_kilns.break_at(x, y, z, spawn=bool(simulate))
        if (
            old_block is not None
            and (
                old_block.id == "mortar_and_pestle"
                or getattr(old_block, "base_id", "") == "mortar_and_pestle"
                or getattr(old_block, "station", None) == "mortar"
            )
            and getattr(self, "mortars", None) is not None
        ):
            self.mortars.break_at(x, y, z, spawn=bool(simulate))
        from server.chest import is_chest_block

        if old_block is not None and is_chest_block(old_block) and getattr(self, "chests", None) is not None:
            self.chests.break_at(x, y, z, spawn=bool(simulate))
        if simulate and old_block and getattr(old_block, "fluid_breakable", False):
            from server.fluid import is_fluid, is_water

            if is_water(block_id) or is_fluid(block_id):
                from server.loot import get_block_drops

                drops = get_block_drops(old_block)
                for drop_id, count in drops:
                    if count > 0:
                        self.spawn_item(drop_id, count=count, pos=(x + 0.5, y + 0.2, z + 0.5))
        chunk.data[ly, lz, lx] = stored
        self.modified.add((cx, cy, cz))
        self.mark_dirty(cx, cy, cz)
        if lx == 0:
            self.mark_dirty(cx - 1, cy, cz)
        if lx == CHUNK_SIZE - 1:
            self.mark_dirty(cx + 1, cy, cz)
        if ly == 0:
            self.mark_dirty(cx, cy - 1, cz)
        if ly == CHUNK_SIZE - 1:
            self.mark_dirty(cx, cy + 1, cz)
        if lz == 0:
            self.mark_dirty(cx, cy, cz - 1)
        if lz == CHUNK_SIZE - 1:
            self.mark_dirty(cx, cy, cz + 1)
        if getattr(self, "lighting", None) is not None:
            from server.lighting import _get_luts

            op_lut, em_lut = _get_luts()
            old_em = em_lut[old_idx]
            new_em = em_lut[stored]
            if was_lit_furnace or op_lut[old_idx] != op_lut[stored] or np.any(old_em != new_em):
                light_decreased = bool(was_lit_furnace or np.any(old_em > new_em))
                was_emitter = bool(light_decreased or np.any(old_em > 0) or np.any(new_em > 0))
                opacity_delta = int(op_lut[stored]) - int(op_lut[old_idx])
                # Fluids only nudge opacity. Rebuilding every lit section for
                # that nudge is what stuttered while lava spread.
                full_relight = light_decreased or abs(opacity_delta) > 2
                if getattr(self, "_fire_light_batch", False):
                    # New flames relight the edited section only. A flame going
                    # out has to clear the neighborhood, or the glow stays in
                    # the chunks it spilled into.
                    self.lighting.on_block_changed(
                        x, y, z,
                        was_emitter=True,
                        light_decreased=light_decreased,
                        full_relight=light_decreased,
                    )
                else:
                    self.lighting.on_block_changed(
                        x, y, z,
                        was_emitter=was_emitter,
                        light_decreased=light_decreased,
                        full_relight=full_relight,
                    )
        if getattr(self, "on_block_set", None) is not None:
            self.on_block_set(x, y, z, block_id if block_id not in ("", None) else AIR)
        if (
            old_block is not None
            and getattr(old_block, "id", "") == "skylands_portal_frame"
            and block_id != "skylands_portal_frame"
        ):
            from server.portal import extinguish_around

            extinguish_around(self, x, y, z)
        from server.structure_markers import marker_kind

        old_kind = marker_kind(old_block.id) if old_block is not None else None
        new_kind = marker_kind(block_id)
        if old_kind and old_kind != new_kind:
            if getattr(self, "structure_markers", None) is not None:
                self.structure_markers.break_at(x, y, z)
        if new_kind and getattr(self, "structure_markers", None) is not None:
            self.structure_markers.sync_block(x, y, z, block_id=block_id)
        if not simulate:
            return True
        is_furnace = block_id == "furnace" or (block_id in BLOCKS and (getattr(BLOCKS[block_id], "base_id", "") == "furnace" or getattr(BLOCKS[block_id], "station", None) == "furnace"))
        if is_furnace:
            self.get_or_create_furnace(x, y, z)
        if is_chest_block(block_id) and getattr(self, "chests", None) is not None:
            self.chests.get_or_create(x, y, z, block_id=block_id)
        if getattr(self, "fluid", None) is not None:
            self.fluid.schedule(x, y, z)
        if getattr(self, "leaf_decay", None) is not None and old_block:
            from server.tags import has_block_tag
            new_props = getattr(BLOCKS.get(block_id), "properties", None) or {}
            became_fire = bool(new_props.get("fire"))
            if has_block_tag(old_block.id, "logs") or "log" in old_block.id:
                self.leaf_decay.schedule_neighbors(x, y, z, radius=5)
            elif (
                not became_fire
                and (has_block_tag(old_block.id, "leaves") or "leaves" in old_block.id)
            ):
                self.leaf_decay.schedule_neighbors(x, y, z, radius=2)
        if getattr(self, "saplings", None) is not None:
            self.saplings.on_block_set(x, y, z, block_id if block_id not in ("", None) else AIR)
        if getattr(self, "crops", None) is not None:
            self.crops.on_block_set(x, y, z, block_id if block_id not in ("", None) else AIR)
        if getattr(self, "fire", None) is not None:
            self.fire.on_block_set(x, y, z, block_id if block_id not in ("", None) else AIR)
        if simulate and old_block:
            from server.blocks import cocoon_partner_pos, get_cocoon_info, get_door_info, get_tall_plant_info
            old_cocoon = get_cocoon_info(old_block)
            if old_cocoon is not None and (block_id in ("", AIR, None) or get_cocoon_info(block_id) is None):
                px, py, pz = cocoon_partner_pos(x, y, z, old_cocoon)
                partner = get_cocoon_info(self.get_block(px, py, pz))
                if (
                    partner is not None
                    and partner["facing"] == old_cocoon["facing"]
                    and partner["half"] != old_cocoon["half"]
                ):
                    self.set_block(px, py, pz, AIR)
            old_d_info = get_door_info(old_block)
            if old_d_info is not None and (block_id in ("", AIR, None) or get_door_info(block_id) is None):
                other_y = y + 1 if old_d_info["half"] == "lower" else y - 1
                if 0 < other_y < WORLD_HEIGHT:
                    other_block = self.get_block(x, other_y, z)
                    other_info = get_door_info(other_block)
                    if other_info is not None and other_info["base_id"] == old_d_info["base_id"]:
                        self.set_block(x, other_y, z, AIR)
            old_tp_info = get_tall_plant_info(old_block)
            new_tp_info_chk = get_tall_plant_info(block_id)
            if old_tp_info is not None and (
                block_id in ("", AIR, None)
                or new_tp_info_chk is None
                or new_tp_info_chk["base_id"] != old_tp_info["base_id"]
            ):
                other_y = y + 1 if old_tp_info["half"] == "lower" else y - 1
                expected_other = old_tp_info["upper"] if old_tp_info["half"] == "lower" else old_tp_info["lower"]
                if 0 < other_y < WORLD_HEIGHT and self.get_block(x, other_y, z) == expected_other:
                    self.set_block(x, other_y, z, AIR)

        if simulate and block_id not in ("", AIR, None):
            from server.blocks import get_tall_plant_info
            new_tp_info = get_tall_plant_info(block_id)
            if new_tp_info is not None and new_tp_info["half"] == "lower" and y + 1 < WORLD_HEIGHT:
                if self.get_block(x, y + 1, z) in ("", AIR, None):
                    self.set_block(x, y + 1, z, new_tp_info["upper"], simulate=False)

        self.notify_neighbors_falling(x, y, z)
        self.check_plant_support(x, y + 1, z)
        self.check_door_support(x, y + 1, z)
        for tx, ty, tz in (
            (x, y + 1, z),
            (x, y - 1, z),
            (x + 1, y, z),
            (x - 1, y, z),
            (x, y, z + 1),
            (x, y, z - 1),
        ):
            self.check_torch_support(tx, ty, tz)
            self.check_vine_support(tx, ty, tz)
        return True

    def check_door_support(self, x, y, z):
        if y <= 0 or y >= WORLD_HEIGHT:
            return
        d_id = self.get_block(x, y, z)
        if not d_id or d_id == AIR:
            return
        from server.blocks import BLOCKS, get_door_info
        d_info = get_door_info(d_id)
        if d_info is not None and d_info["half"] == "lower":
            if not self.is_solid(x, y - 1, z):
                from server.loot import get_block_drops
                drops = get_block_drops(BLOCKS.get(d_info["base_id"]))
                for drop_id, count in drops:
                    if count > 0:
                        self.spawn_item(drop_id, count=count, pos=(x + 0.5, y + 0.5, z + 0.5))
                self.set_block(x, y, z, AIR)

    def check_vine_support(self, x, y, z):
        if y <= 0 or y >= WORLD_HEIGHT:
            return
        from server.blocks import BLOCKS, vine_block_id, vine_info, vine_supported_mask
        from server.loot import get_block_drops

        info = vine_info(self.get_block(x, y, z))
        if info is None or info["mask"] == 0:
            return
        kept = vine_supported_mask(self, x, y, z, info["mask"])
        if kept == info["mask"]:
            return
        if kept == 0:
            drops = get_block_drops(BLOCKS.get(info["base_id"]))
            for drop_id, count in drops:
                if count > 0:
                    self.spawn_item(drop_id, count=count, pos=(x + 0.5, y + 0.2, z + 0.5))
            self.set_block(x, y, z, AIR)
            return
        self.set_block(x, y, z, vine_block_id(info["base_id"], kept))

    def check_torch_support(self, x, y, z):
        if y <= 0 or y >= WORLD_HEIGHT:
            return
        t_id = self.get_block(x, y, z)
        if not t_id or t_id == AIR:
            return
        from server.blocks import BLOCKS, can_support_torch, is_torch

        b_obj = BLOCKS.get(t_id)
        if b_obj is None or not is_torch(b_obj):
            return
        mount = b_obj.properties.get("mount", "up")
        if mount in ("up", "up_offset"):
            support_id = self.get_block(x, y - 1, z)
        else:
            offsets = {
                "east": (-1, 0),
                "west": (1, 0),
                "south": (0, -1),
                "north": (0, 1),
            }
            dx, dz = offsets.get(mount, (0, 0))
            support_id = self.get_block(x + dx, y, z + dz)
        if not can_support_torch(support_id, mount):
            from server.blocks import get_offset_torch_info
            from server.loot import get_block_drops

            t_info = get_offset_torch_info(b_obj)
            if t_info is not None and t_info["capped"]:
                torch_obj = BLOCKS.get(t_info["base_id"], b_obj)
                drops = get_block_drops(torch_obj)
                for drop_id, count in drops:
                    if count > 0:
                        self.spawn_item(drop_id, count=count, pos=(x + 0.5, y + 0.0, z + 0.5))
                self.set_block(x, y, z, f"{t_info['top_slab']}_top")
            else:
                drops = get_block_drops(b_obj)
                for drop_id, count in drops:
                    if count > 0:
                        self.spawn_item(drop_id, count=count, pos=(x + 0.5, y + 0.2, z + 0.5))
                self.set_block(x, y, z, AIR)

    def check_plant_support(self, x, y, z):
        if y <= 0 or y >= WORLD_HEIGHT:
            return
        above_id = self.get_block(x, y, z)
        if not above_id or above_id == AIR:
            return
        from server.blocks import BLOCKS, can_sustain_plant, get_tall_plant_info

        b_obj = BLOCKS.get(above_id)
        if b_obj is None:
            return
        tp_info = get_tall_plant_info(b_obj)
        if tp_info is not None and tp_info["half"] == "upper":
            ground_id = self.get_block(x, y - 1, z)
            if ground_id != tp_info["lower"]:
                from server.loot import get_block_drops

                drops = get_block_drops(b_obj)
                for drop_id, count in drops:
                    if count > 0:
                        self.spawn_item(drop_id, count=count, pos=(x + 0.5, y + 0.2, z + 0.5))
                self.set_block(x, y, z, AIR)
            return
        if (
            getattr(b_obj, "requires_soil", False)
            or getattr(b_obj, "plant", False)
            or b_obj.valid_ground is not None
            or above_id in ("tall_grass", "fern", "rose", "dandelion")
        ):
            ground_id = self.get_block(x, y - 1, z)
            if not can_sustain_plant(ground_id, b_obj):
                from server.loot import get_block_drops

                drops = get_block_drops(b_obj)
                for drop_id, count in drops:
                    if count > 0:
                        self.spawn_item(drop_id, count=count, pos=(x + 0.5, y + 0.2, z + 0.5))
                self.set_block(x, y, z, AIR)

    def mark_dirty(self, cx, cy, cz):
        key = (cx, cy, cz)
        if key in self.chunks:
            self.dirty.add(key)

    def take_dirty(self, limit=None, player_pos=None):
        if limit is None:
            keys = list(self.dirty)
            self.dirty.clear()
            return keys
        if not self.dirty:
            return []
        keys = list(self.dirty)
        if player_pos is not None:
            pcx = int(player_pos[0] // CHUNK_SIZE)
            pcy = int(player_pos[1] // CHUNK_SIZE)
            pcz = int(player_pos[2] // CHUNK_SIZE)
            keys.sort(key=lambda k: (k[0] - pcx) ** 2 + (k[1] - pcy) ** 2 + (k[2] - pcz) ** 2)
        taken = keys[:limit]
        for key in taken:
            self.dirty.discard(key)
        return taken

    def load_span(self, cx, cy, cz):
        cy = min(SECTION_COUNT - 1, max(0, int(cy)))
        layers = 0
        for dy in range(-VERTICAL_RADIUS, VERTICAL_RADIUS + 1):
            if 0 <= cy + dy < SECTION_COUNT:
                layers += 1
        return layers * (LOAD_RADIUS * 2 + 1) ** 2

    def evict_distant(self, centers):
        """Evict chunks that are outside UNLOAD_RADIUS from all centers and return removed keys."""
        parsed = [
            (int(c[0]), min(SECTION_COUNT - 1, max(0, int(c[1]))), int(c[2]))
            for c in centers
            if c is not None
        ]
        if not parsed:
            return []

        removed = []
        for key, chunk in list(self.chunks.items()):
            retained = any(
                abs(chunk.cx - cx) <= UNLOAD_RADIUS
                and abs(chunk.cz - cz) <= UNLOAD_RADIUS
                and abs(chunk.cy - cy) <= VERTICAL_UNLOAD
                for cx, cy, cz in parsed
            )
            if not retained:
                self.evict_chunk(key)
                removed.append(key)
        return removed

    def missing_chunks(self, centers, limit=None, exclude=None):
        """Return missing chunk keys within LOAD_RADIUS of centers, ordered closest first."""
        parsed = [
            (int(c[0]), min(SECTION_COUNT - 1, max(0, int(c[1]))), int(c[2]))
            for c in centers
            if c is not None
        ]
        if not parsed:
            return []

        candidates = set()
        for cx, cy, cz in parsed:
            for dy in range(-VERTICAL_RADIUS, VERTICAL_RADIUS + 1):
                ty = cy + dy
                if ty < 0 or ty >= SECTION_COUNT:
                    continue
                for dz in range(-LOAD_RADIUS, LOAD_RADIUS + 1):
                    for dx in range(-LOAD_RADIUS, LOAD_RADIUS + 1):
                        candidates.add((cx + dx, ty, cz + dz))

        ex = set(exclude) if exclude else set()
        missing = []
        for cand in candidates:
            if cand in self.chunks or cand in ex:
                continue
            cand_dist = min(
                (cand[0] - cx) ** 2 + (cand[2] - cz) ** 2
                for cx, cy, cz in parsed
            )
            metric = (cand_dist, -cand[1])
            missing.append((metric, cand))

        missing.sort(key=lambda item: item[0])
        result = [item[1] for item in missing]
        if limit is not None:
            return result[:limit]
        return result

    def sync_players(self, centers):
        """Sync chunks around multiple player chunk centers [(cx, cy, cz), ...].

        Evicts chunks that are outside UNLOAD_RADIUS from ALL player centers.
        Loads the closest missing chunk within LOAD_RADIUS of ANY player center.
        """
        removed = self.evict_distant(centers)
        missing = self.missing_chunks(centers, limit=1)
        built = missing[0] if missing else None
        if built is not None:
            self.load_chunk(*built)
        return built, removed

    def start_background_generator(self, max_workers=None, use_processes=True):
        """Start a process or thread pool for background world generation."""
        if getattr(self, "_gen_executor", None) is not None:
            return
        if max_workers is None:
            import os
            cpu = os.cpu_count() or 2
            max_workers = min(4, max(2, cpu // 2))

        self._gen_pending = set()
        self._gen_futures = {}
        self._gen_results = queue.Queue()
        self._gen_use_processes = use_processes

        if use_processes:
            try:
                import multiprocessing
                from concurrent.futures import ProcessPoolExecutor
                store_folder = (
                    str(self.store.folder)
                    if self.store is not None and hasattr(self.store, "folder")
                    else None
                )
                ctx = multiprocessing.get_context("spawn")
                self._gen_executor = ProcessPoolExecutor(
                    max_workers=max_workers,
                    mp_context=ctx,
                    initializer=_init_world_gen_worker,
                    initargs=(
                        self.seed,
                        store_folder,
                        self.caves,
                        self.biomes,
                        self.ores,
                        self.features,
                        self.underground_biomes,
                        getattr(self, "dimension", "overworld"),
                        getattr(getattr(self, "world_type", None), "id", "default"),
                    ),
                )
            except Exception:
                self._gen_use_processes = False
                self._gen_executor = ThreadPoolExecutor(
                    max_workers=max_workers,
                    thread_name_prefix="world-gen",
                )
        else:
            self._gen_executor = ThreadPoolExecutor(
                max_workers=max_workers,
                thread_name_prefix="world-gen",
            )

    def stop_background_generator(self):
        """Stop the background world generation executor."""
        if getattr(self, "_gen_executor", None) is not None:
            if hasattr(self, "_gen_pending"):
                self._gen_pending.clear()
            if hasattr(self, "_gen_futures"):
                for f in list(self._gen_futures.keys()):
                    f.cancel()
                self._gen_futures.clear()
            try:
                self._gen_executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                try:
                    self._gen_executor.shutdown(wait=False)
                except Exception:
                    pass
            self._gen_executor = None

    def request_chunks(self, centers, max_in_flight=16):
        """Schedule generation of missing chunks around centers off the main thread."""
        if getattr(self, "_gen_executor", None) is None:
            self.start_background_generator()
        parsed_centers = [
            (int(c[0]), min(SECTION_COUNT - 1, max(0, int(c[1]))), int(c[2]))
            for c in centers
            if c is not None
        ]
        if not parsed_centers:
            return []

        # Cancel futures that have moved far outside UNLOAD_RADIUS from all centers
        for fut, cand in list(self._gen_futures.items()):
            if not fut.done():
                retained = any(
                    abs(cand[0] - cx) <= UNLOAD_RADIUS
                    and abs(cand[2] - cz) <= UNLOAD_RADIUS
                    and abs(cand[1] - cy) <= VERTICAL_UNLOAD
                    for cx, cy, cz in parsed_centers
                )
                if not retained:
                    if fut.cancel():
                        self._gen_pending.discard(cand)
                        self._gen_futures.pop(fut, None)

        slots = max_in_flight - len(self._gen_futures)
        if slots <= 0:
            return []

        missing = self.missing_chunks(parsed_centers, limit=slots, exclude=self._gen_pending)
        requested = []
        is_proc = getattr(self, "_gen_use_processes", False)

        for cand in missing:
            self._gen_pending.add(cand)
            requested.append(cand)

            if is_proc:
                fut = self._gen_executor.submit(_worker_generate_chunk, *cand)
            else:
                def _thread_task(c=cand, w=self):
                    try:
                        return c, w.load_chunk(*c, remember=False)
                    except Exception:
                        return c, None
                fut = self._gen_executor.submit(_thread_task)

            def _on_done(f, q=self._gen_results, pending=self._gen_pending, key=cand):
                try:
                    if not f.cancelled():
                        c, chunk = f.result()
                        q.put((c, chunk))
                    else:
                        pending.discard(key)
                except Exception:
                    pending.discard(key)

            fut.add_done_callback(_on_done)
            self._gen_futures[fut] = cand
        return requested

    def poll_generated_chunks(self, max_count=16, centers=None):
        """Commit chunks generated off-thread to the world, returning list of newly committed keys."""
        if getattr(self, "_gen_results", None) is None:
            return []
        for f in list(self._gen_futures.keys()):
            if f.done():
                self._gen_futures.pop(f, None)

        parsed_centers = None
        if centers:
            parsed_centers = [
                (int(c[0]), min(SECTION_COUNT - 1, max(0, int(c[1]))), int(c[2]))
                for c in centers
                if c is not None
            ]

        committed = []
        count = 0
        while not self._gen_results.empty() and count < max_count:
            try:
                cand, chunk = self._gen_results.get_nowait()
            except queue.Empty:
                break
            self._gen_pending.discard(cand)
            if chunk is None:
                continue
            key = (chunk.cx, chunk.cy, chunk.cz)
            if key in self.chunks:
                continue
            if parsed_centers:
                retained = any(
                    abs(chunk.cx - cx) <= UNLOAD_RADIUS
                    and abs(chunk.cz - cz) <= UNLOAD_RADIUS
                    and abs(chunk.cy - cy) <= VERTICAL_UNLOAD
                    for cx, cy, cz in parsed_centers
                )
                if not retained:
                    continue
            self.commit_chunk(chunk)
            committed.append(key)
            count += 1
        return committed

    def sync_all_players(self):
        centers = [self.chunk_key(*p.pos) for p in self.players.values() if getattr(p, "pos", None)]
        return self.sync_players(centers)

    def sync(self, cx, cy, cz):
        return self.sync_players([(cx, cy, cz)])

    def evict_chunk(self, key):
        chunk = self.chunks.get(key)
        if chunk is None:
            return
        if self.store is not None and key in self.modified:
            self.store.write_chunk(chunk)
            self.modified.discard(key)
        del self.chunks[key]
        self.dirty.discard(key)
        self._note_evicted(chunk.cx, chunk.cy, chunk.cz)

    def load_entities(self):
        if self.store is None or not hasattr(self.store, "read_meta"):
            return
        from server.entity import entity_from_dict

        data = self.store.read_meta("entities.json")
        if isinstance(data, list):
            self.entities = []
            for ed in data:
                if not isinstance(ed, dict):
                    continue
                try:
                    ent = entity_from_dict(ed)
                    if ent is not None:
                        ent.world = self
                        self.entities.append(ent)
                except Exception:
                    pass

    def save_entities(self):
        if self.store is None or not hasattr(self.store, "write_meta"):
            return
        data = [
            e.to_dict()
            for e in self.entities
            if getattr(e, "alive", True)
            and getattr(e, "count", 1) > 0
            and getattr(e, "despawn_timer", 1.0) > 0
            and hasattr(e, "to_dict")
        ]
        self.store.write_meta("entities.json", data)

    def flush(self):
        if self.store is not None:
            for key in list(self.modified):
                chunk = self.chunks.get(key)
                if chunk is not None:
                    self.store.write_chunk(chunk)
                self.modified.discard(key)
            self.save_entities()
        if getattr(self, "saplings", None) is not None:
            self.saplings.save()
        if getattr(self, "crops", None) is not None:
            self.crops.save()
        if getattr(self, "pit_kilns", None) is not None:
            self.pit_kilns.save()
        if getattr(self, "mortars", None) is not None:
            self.mortars.save()
        if getattr(self, "chests", None) is not None:
            self.chests.save()
        if getattr(self, "structure_markers", None) is not None:
            self.structure_markers.save()

    def commit_chunk(self, chunk):
        if chunk is None:
            return None
        key = (chunk.cx, chunk.cy, chunk.cz)
        if key in self.chunks:
            return self.chunks[key]
        self._remember(chunk)
        return chunk

    def load_chunk(self, cx, cy, cz, remember=True):
        if cy < 0 or cy >= SECTION_COUNT:
            return None
        key = (cx, cy, cz)
        if key in self.chunks:
            return self.chunks[key]
        if self.store is not None:
            data = self.store.read_chunk(cx, cy, cz)
            if data is not None:
                chunk = Chunk(cx, cy, cz)
                chunk.sub_cells = dict(getattr(data, "sub_cells", {}))
                chunk.data[:, :, :] = data
                if remember:
                    self._remember(chunk)
                return chunk
        return self.generate_chunk(cx, cy, cz, remember=remember)

    def generate_column(self, cx, cz):
        return [self.generate_chunk(cx, cy, cz) for cy in range(SECTION_COUNT)]

    def generate_chunk(self, cx, cy, cz, remember=True):
        if getattr(self, "dimension", "overworld") == "skylands":
            from server.skylands import generate_skylands_chunk

            return generate_skylands_chunk(self, cx, cy, cz, remember=remember)
        world_type = getattr(self, "world_type", None)
        if world_type is not None and getattr(world_type, "generator", "noise") == "flat":
            return self._generate_flat_chunk(cx, cy, cz, remember=remember)
        chunk = Chunk(cx, cy, cz)
        x0 = cx * CHUNK_SIZE
        y0 = cy * CHUNK_SIZE
        z0 = cz * CHUNK_SIZE
        margin = TREE_MARGIN
        span = np.arange(-margin, CHUNK_SIZE + margin)
        zz, xx = np.meshgrid(z0 + span, x0 + span, indexing="ij")
        heights = terrain_grid(xx, zz, self.seed, self.biomes)

        def sample(lx, lz):
            return int(heights[lz + margin, lx + margin])

        data = chunk.data
        stone = block_index(STONE)
        levels = np.arange(y0, y0 + CHUNK_SIZE, dtype=np.int16).reshape(CHUNK_SIZE, 1, 1)
        surface = heights[margin : margin + CHUNK_SIZE, margin : margin + CHUNK_SIZE]
        tops = surface.reshape(1, CHUNK_SIZE, CHUNK_SIZE)
        biome_indices, catalog = biome_index_grid(xx, zz, self.seed, self.biomes)
        here = biome_indices[margin : margin + CHUNK_SIZE, margin : margin + CHUNK_SIZE]
        depth = np.array([biome.soil_depth for biome in catalog], dtype=np.int16)[here]
        sub_depth = np.array([biome.subsoil_depth for biome in catalog], dtype=np.int16)[here]
        filled = levels <= tops
        soil_top = tops - depth.reshape(1, CHUNK_SIZE, CHUNK_SIZE)
        sub_top = soil_top - sub_depth.reshape(1, CHUNK_SIZE, CHUNK_SIZE)
        stone_mask = filled & ((levels == 0) | (levels < sub_top))
        top_mask = filled & (levels == tops) & (levels != 0)
        cover_mask = filled & ~stone_mask & ~top_mask

        # Elevation coordinates for 3D strata and underground biomes
        ys = np.arange(y0, y0 + CHUNK_SIZE, dtype=np.float64).reshape(CHUNK_SIZE, 1, 1)
        zs = np.arange(z0, z0 + CHUNK_SIZE, dtype=np.float64).reshape(1, CHUNK_SIZE, 1)
        xs = np.arange(x0, x0 + CHUNK_SIZE, dtype=np.float64).reshape(1, 1, CHUNK_SIZE)

        andesite = block_index("andesite") or stone
        diorite = block_index("diorite") or stone
        granite = block_index("granite") or stone
        marble = block_index("marble") or stone

        strata_noise = fbm3_grid(xs * 0.04, ys * 0.04, zs * 0.04, 1, self.seed + 109)
        eff_y = ys + (strata_noise - 0.5) * 8.0

        stone_data = np.full(data.shape, stone, dtype=data.dtype)
        stone_data[(eff_y >= 44) & ((ys % 4) < 2)] = andesite
        stone_data[(eff_y >= 30) & (eff_y < 44) & ((ys % 5) < 2)] = diorite
        stone_data[(eff_y >= 16) & (eff_y < 30) & ((ys % 4) < 2)] = granite
        stone_data[(eff_y < 16) & ((ys % 3) == 0)] = marble

        # 3D Underground Biomes
        ub_active = self._get_active_underground_biomes(x0, y0, z0, xs, ys, zs)
        for ub_id, (ub, ub_mask) in ub_active.items():
            st_idx = block_index(ub.default_stone) or stone
            stone_data[ub_mask] = st_idx
            if ub.stone_layers:
                for layer in ub.stone_layers:
                    ly_min = layer.get("min_y", 0)
                    ly_max = layer.get("max_y", WORLD_HEIGHT)
                    l_st = layer.get("stone", ub.default_stone)
                    l_idx = block_index(l_st)
                    if l_idx is not None:
                        l_mask = ub_mask & (ys >= ly_min) & (ys <= ly_max)
                        stone_data[l_mask] = l_idx
            elif getattr(ub, "stone_types", None) and len(ub.stone_types) > 1:
                st_indices = [block_index(st) for st in ub.stone_types if block_index(st) is not None]
                if len(st_indices) > 1:
                    st_noise = fbm3_grid(xs * 0.05, ys * 0.05, zs * 0.05, 1, self.seed + ub.seed_offset + 503)
                    st_choice = (st_noise * len(st_indices)).astype(np.int32) % len(st_indices)
                    for idx, s_idx in enumerate(st_indices):
                        stone_data[ub_mask & (st_choice == idx)] = s_idx

        # Bedrock/floor of the world (y == 0) is always solid base STONE
        if y0 == 0:
            stone_data[0, :, :] = stone

        data[stone_mask] = stone_data[stone_mask]
        for index, biome in enumerate(catalog):
            columns = here == index
            if not np.any(columns):
                continue
            data[cover_mask & columns & (levels >= soil_top)] = block_index(biome.soil)
            data[cover_mask & columns & (levels < soil_top)] = block_index(biome.subsoil)
            data[top_mask & columns] = block_index(biome.surface)
            if getattr(biome, "precipitation", "rain") == "snow":
                sy = surface - y0 + 1
                cover = columns & (surface > WATER_LEVEL) & (sy >= 0) & (sy < CHUNK_SIZE)
                if np.any(cover):
                    lz, lx = np.nonzero(cover)
                    data[np.asarray(sy[lz, lx], dtype=np.intp), lz, lx] = block_index("snow_layer")

        chunk_xx = xx[margin : margin + CHUNK_SIZE, margin : margin + CHUNK_SIZE]
        chunk_zz = zz[margin : margin + CHUNK_SIZE, margin : margin + CHUNK_SIZE]
        patch = fbm_grid(chunk_xx * 0.08 + 15.0, chunk_zz * 0.08 - 25.0, 2, self.seed + 313)
        patch_3d = patch.reshape(1, CHUNK_SIZE, CHUNK_SIZE)
        submerged = tops < WATER_LEVEL
        water_mask = (levels > tops) & (levels <= WATER_LEVEL)
        has_submerged = np.any(submerged)
        has_water = np.any(water_mask)
        near_water_edge = np.any((surface >= WATER_LEVEL) & (surface <= WATER_LEVEL + 1))

        if has_submerged or has_water or near_water_edge:
            from server.biomes import climate_grid
            chunk_clim = climate_grid(chunk_xx, chunk_zz, self.seed, self.biomes)

            from server.rivers import is_river_channel_grid
            in_river = is_river_channel_grid(chunk_xx, chunk_zz, self.seed, chunk_clim)

            if has_submerged:
                from server.rivers import river_bed_material_grid
                river_cols = submerged[0] & in_river
                if np.any(river_cols):
                    bed_mat = river_bed_material_grid(chunk_xx, chunk_zz, self.seed)
                    sand_idx = block_index(SAND)
                    mud_idx = block_index(MUD)
                    bed_idx_2d = np.where(bed_mat == MUD, mud_idx, sand_idx).astype(data.dtype)
                    bed_idx_3d = np.broadcast_to(bed_idx_2d.reshape(1, CHUNK_SIZE, CHUNK_SIZE), data.shape)
                    river_bed_mask = (top_mask | cover_mask) & river_cols.reshape(1, CHUNK_SIZE, CHUNK_SIZE)
                    data[river_bed_mask] = bed_idx_3d[river_bed_mask]

            clay_mask = (top_mask | cover_mask) & submerged & (patch_3d > 0.62)
            gravel_mask = (top_mask | cover_mask) & submerged & (patch_3d < 0.38)
            data[clay_mask] = block_index(CLAY)
            data[gravel_mask] = block_index(GRAVEL)

            # River edges: grass at the edge of the river becomes muddy_grass
            river_edge = in_river & (surface >= WATER_LEVEL) & (surface <= WATER_LEVEL + 1)
            if np.any(river_edge):
                grass_idx = block_index(GRASS)
                muddy_grass_idx = block_index(MUDDY_GRASS)
                edge_mask_3d = top_mask & river_edge.reshape(1, CHUNK_SIZE, CHUNK_SIZE)
                data[edge_mask_3d & (data == grass_idx)] = muddy_grass_idx

            if has_water:
                from server.rivers import river_water_type_grid
                water_types = river_water_type_grid(chunk_xx, chunk_zz, self.seed, chunk_clim, surface)
                w_idx_2d = np.full((CHUNK_SIZE, CHUNK_SIZE), block_index(SALT_WATER), dtype=data.dtype)
                water_idx = block_index(WATER)
                brackish_idx = block_index(BRACKISH_WATER)
                w_idx_2d[water_types == WATER] = water_idx
                w_idx_2d[water_types == BRACKISH_WATER] = brackish_idx
                w_idx_3d = np.broadcast_to(w_idx_2d, data.shape)
                data[water_mask] = w_idx_3d[water_mask]

        self._lay_island_beaches(data, catalog, here, levels, tops, surface)
        self._place_ores(data, x0, y0, z0, ub_active=ub_active)
        self._carve_caves(data, x0, y0, z0, heights, sub_top=sub_top, ub_active=ub_active)
        self._place_features(data, x0, y0, z0, heights, sample)

        blocked_below = np.zeros((CHUNK_SIZE, CHUNK_SIZE), dtype=bool)
        blocked_above = np.zeros((CHUNK_SIZE, CHUNK_SIZE), dtype=bool)
        for lz in range(-2, CHUNK_SIZE + 2):
            for lx in range(-2, CHUNK_SIZE + 2):
                wx = x0 + lx
                wz = z0 + lz
                decorator = self._cached_tree(wx, wz, sample, lx, lz)
                if decorator is None:
                    continue
                self._place_tree(
                    data,
                    lx,
                    lz,
                    sample(lx, lz),
                    wx,
                    wz,
                    y0,
                    decorator,
                    blocked_below=blocked_below,
                    blocked_above=blocked_above,
                )

        self._place_decorations(
            data,
            x0,
            y0,
            z0,
            sample,
            blocked_below=blocked_below,
            blocked_above=blocked_above,
        )

        if getattr(self, "structures", ()):
            from server.structures import place_structures

            place_structures(self, data, x0, y0, z0)

        if remember:
            self._remember(chunk)
        return chunk

    def _generate_flat_chunk(self, cx, cy, cz, remember=True):
        chunk = Chunk(cx, cy, cz)
        y0 = cy * CHUNK_SIZE
        column = self.world_type.column_indices()
        data = chunk.data
        for ly in range(CHUNK_SIZE):
            wy = y0 + ly
            if 0 <= wy < WORLD_HEIGHT:
                idx = column[wy]
                if idx:
                    data[ly, :, :] = idx
        if getattr(self, "structures", ()):
            from server.structures import place_structures

            place_structures(self, data, cx * CHUNK_SIZE, y0, cz * CHUNK_SIZE)
        if remember:
            self._remember(chunk)
        return chunk

    def _get_active_underground_biomes(self, x0, y0, z0, xs, ys, zs):
        active = {}
        if not getattr(self, "underground_biomes", None):
            return active
        y1 = y0 + CHUNK_SIZE - 1
        locked = []
        for ub in self.underground_biomes:
            if not ub.enabled or y0 > ub.max_y or y1 < ub.min_y:
                continue
            if getattr(ub, "surface_biomes", ()):
                locked.append(ub)
                continue
            noise = fbm3_grid(
                xs * ub.scale,
                ys * ub.scale,
                zs * ub.scale,
                ub.octaves,
                self.seed + ub.seed_offset,
            )
            mask = (noise >= ub.threshold) & (ys >= ub.min_y) & (ys <= ub.max_y)
            if np.any(mask):
                active[ub.id] = (ub, mask)
        # A surface-locked biome replaces whatever noise biome was under that island.
        for ub in locked:
            from server.biomes import biome_index_grid

            span = np.arange(CHUNK_SIZE)
            zz, xx = np.meshgrid(z0 + span, x0 + span, indexing="ij")
            indices, catalog = biome_index_grid(xx, zz, self.seed, self.biomes)
            wanted = np.zeros(indices.shape, dtype=bool)
            allowed = set(ub.surface_biomes)
            for index, biome in enumerate(catalog):
                if biome.id in allowed:
                    wanted |= indices == index
            if not np.any(wanted):
                continue
            columns = wanted.reshape(1, CHUNK_SIZE, CHUNK_SIZE)
            mask = columns & (ys >= ub.min_y) & (ys <= ub.max_y)
            if not ub.always:
                noise = fbm3_grid(
                    xs * ub.scale,
                    ys * ub.scale,
                    zs * ub.scale,
                    ub.octaves,
                    self.seed + ub.seed_offset,
                )
                mask = mask & (noise >= ub.threshold)
            if np.any(mask):
                active[ub.id] = (ub, mask)
        return active

    def _lay_island_beaches(self, data, catalog, here, levels, tops, surface):
        """Swap the low rim of an island for the beach blocks named in its asset."""
        for index, biome in enumerate(catalog):
            beach = (getattr(biome, "island", None) or {}).get("beach")
            if not beach:
                continue
            shore = (here == index) & (surface <= (WATER_LEVEL + int(beach["margin"])))
            if not np.any(shore):
                continue
            depth = int(beach["soil_depth"])
            sub_depth = int(beach["subsoil_depth"])
            sand = block_index(beach["surface"])
            soil = block_index(beach["soil"])
            sub = block_index(beach["subsoil"])
            col = shore.reshape(1, CHUNK_SIZE, CHUNK_SIZE)
            sand_floor = tops - depth
            sub_floor = sand_floor - sub_depth
            filled = levels <= tops
            data[col & (levels == tops) & (levels > 0)] = sand
            data[col & filled & (levels < tops) & (levels >= sand_floor) & (levels > 0)] = soil
            if sub_depth:
                data[col & filled & (levels < sand_floor) & (levels >= sub_floor) & (levels > 0)] = sub

    def _place_ores(self, data, x0, y0, z0, exclude_mask=None, ub_active=None):
        if not self.ores:
            return
        y1 = y0 + CHUNK_SIZE - 1
        active = [ore for ore in self.ores if ore.enabled and ore.max_y >= y0 and ore.min_y <= y1]
        if not active:
            return
        ys = np.arange(y0, y0 + CHUNK_SIZE, dtype=np.float64).reshape(CHUNK_SIZE, 1, 1)
        zs = np.arange(z0, z0 + CHUNK_SIZE, dtype=np.float64).reshape(1, CHUNK_SIZE, 1)
        xs = np.arange(x0, x0 + CHUNK_SIZE, dtype=np.float64).reshape(1, 1, CHUNK_SIZE)
        for ore in active:
            target_map = getattr(ore, "target_blocks", None)
            if target_map:
                mapping = {}
                for t_name, b_name in target_map.items():
                    t_idx = block_index(t_name)
                    b_idx = block_index(b_name)
                    if t_idx is not None and b_idx is not None:
                        mapping[t_idx] = b_idx
                if not mapping:
                    continue
                target_indices = list(mapping.keys())
            else:
                mapping = None
                targets = ore.target if isinstance(ore.target, (list, tuple)) else (ore.target,)
                target_indices = [block_index(t) for t in targets if block_index(t) is not None]
                if not target_indices:
                    continue
                ore_index = block_index(ore.block)
                if ore_index is None:
                    continue
            target_mask = np.isin(data, target_indices)
            if exclude_mask is not None:
                target_mask = target_mask & ~exclude_mask
            if not np.any(target_mask):
                continue
            in_range = target_mask & (ys > 0) & (ys >= ore.min_y) & (ys <= ore.max_y)
            if not np.any(in_range):
                continue
            noise = fbm3_grid(
                xs * ore.scale,
                ys * ore.scale,
                zs * ore.scale,
                ore.octaves,
                self.seed + ore.seed_offset,
            )
            mask = in_range & (noise > ore.threshold)
            if ore.max_vein_size > 0 and np.any(mask):
                mask = _limit_vein_size(mask, noise, ore.max_vein_size)
            if mapping:
                for t_idx, b_idx in mapping.items():
                    sub = mask & (data == t_idx)
                    if np.any(sub):
                        data[sub] = b_idx
            else:
                data[mask] = ore_index

        # Custom ores defined in underground biomes
        if ub_active:
            water = block_index(WATER)
            salt_water = block_index(SALT_WATER)
            for ub_id, (ub, ub_mask) in ub_active.items():
                if not getattr(ub, "ores", None):
                    continue
                def_st = ub.default_stone
                def_st_idx = block_index(def_st)
                for ore_entry in ub.ores:
                    if isinstance(ore_entry, str):
                        ore_b_idx = block_index(ore_entry)
                        target_indices = [def_st_idx] if def_st_idx is not None else []
                        scale = 0.12
                        threshold = 0.60
                        octaves = 2
                        s_offset = (abs(hash(ore_entry)) % 5000)
                        ore_min_y = ub.min_y
                        ore_max_y = ub.max_y
                        matching_ores = [
                            o for o in self.ores
                            if not o.id.startswith(("0", "1", "2", "3", "4", "5", "6", "7", "8", "9"))
                            and (
                                o.id in ore_entry
                                or ore_entry.endswith(f"_{o.id}")
                                or ore_entry.endswith(f"_{o.id}_ore")
                                or (getattr(o, "block", "") and o.block in ore_entry)
                            )
                        ]
                        matching_ores.sort(key=lambda o: len(o.id), reverse=True)
                        if matching_ores:
                            m_ore = matching_ores[0]
                            if ore_b_idx is None:
                                if getattr(m_ore, "target_blocks", None) and def_st in m_ore.target_blocks:
                                    ore_b_idx = block_index(m_ore.target_blocks[def_st])
                                else:
                                    ore_b_idx = block_index(m_ore.block)
                                scale = m_ore.scale
                                threshold = m_ore.threshold
                                octaves = m_ore.octaves
                                s_offset = m_ore.seed_offset
                            ore_min_y = max(ub.min_y, getattr(m_ore, "min_y", ub.min_y))
                            ore_max_y = min(ub.max_y, getattr(m_ore, "max_y", ub.max_y))
                        if ore_b_idx is None:
                            continue
                        in_range = ub_mask & (data != 0) & (data != water) & (data != salt_water) & (ys >= ore_min_y) & (ys <= ore_max_y)
                        if target_indices:
                            in_range &= np.isin(data, target_indices)
                        if not np.any(in_range):
                            continue
                        noise = fbm3_grid(
                            xs * scale,
                            ys * scale,
                            zs * scale,
                            octaves,
                            self.seed + ub.seed_offset + s_offset,
                        )
                        mask = in_range & (noise > threshold)
                        if np.any(mask):
                            data[mask] = ore_b_idx
                    elif isinstance(ore_entry, dict):
                        b_name = ore_entry.get("block")
                        ore_b_idx = block_index(b_name) if b_name else None
                        if ore_b_idx is None:
                            continue
                        t_name = ore_entry.get("target", def_st)
                        t_list = t_name if isinstance(t_name, (list, tuple)) else [t_name]
                        target_indices = [block_index(t) for t in t_list if block_index(t) is not None]
                        scale = float(ore_entry.get("scale", 0.12))
                        threshold = float(ore_entry.get("threshold", 0.60))
                        octaves = int(ore_entry.get("octaves", 2))
                        s_offset = int(ore_entry.get("seed_offset", 101))
                        d_min_y = max(ub.min_y, ore_entry.get("min_y", ub.min_y))
                        d_max_y = min(ub.max_y, ore_entry.get("max_y", ub.max_y))
                        in_range = ub_mask & (data != 0) & (data != water) & (data != salt_water) & (ys >= d_min_y) & (ys <= d_max_y)
                        if target_indices:
                            in_range &= np.isin(data, target_indices)
                        if not np.any(in_range):
                            continue
                        noise = fbm3_grid(
                            xs * scale,
                            ys * scale,
                            zs * scale,
                            octaves,
                            self.seed + ub.seed_offset + s_offset,
                        )
                        mask = in_range & (noise > threshold)
                        if np.any(mask):
                            data[mask] = ore_b_idx

    def _carve_caves(self, data, x0, y0, z0, heights, sub_top=None, ub_active=None):
        has_ub_caves = bool(ub_active and any(getattr(ub, "cave_generation", None) for ub, _ in ub_active.values()))
        if not self.caves and not has_ub_caves:
            return
        y1 = y0 + CHUNK_SIZE - 1
        active = [cave for cave in self.caves if cave.enabled and cave.max_y >= y0 and cave.min_y <= y1]
        ys = np.arange(y0, y0 + CHUNK_SIZE, dtype=np.float64).reshape(CHUNK_SIZE, 1, 1)
        zs = np.arange(z0, z0 + CHUNK_SIZE, dtype=np.float64).reshape(1, CHUNK_SIZE, 1)
        xs = np.arange(x0, x0 + CHUNK_SIZE, dtype=np.float64).reshape(1, 1, CHUNK_SIZE)
        surface = heights[TREE_MARGIN : TREE_MARGIN + CHUNK_SIZE, TREE_MARGIN : TREE_MARGIN + CHUNK_SIZE]
        tops = surface.reshape(1, CHUNK_SIZE, CHUNK_SIZE)
        is_water_col = tops <= WATER_LEVEL
        water = block_index(WATER)
        salt_water = block_index(SALT_WATER)
        if sub_top is not None:
            safe_stone_ceiling = sub_top - 2
            needs_safe_depth = is_water_col | (tops <= WATER_LEVEL + 4)
        total_opened = np.zeros(data.shape, dtype=bool)
        for cave in active:
            noise = fbm3_grid(
                xs * cave.horizontal_scale,
                ys * cave.vertical_scale,
                zs * cave.horizontal_scale,
                cave.octaves,
                self.seed + cave.seed_offset,
            )
            if cave.style == "tunnel":
                opened = np.abs(noise - 0.5) < cave.thickness
            else:
                opened = noise > cave.threshold
            opened &= (ys > 0) & (ys >= cave.min_y) & (ys <= cave.max_y)
            normal_max_y = tops - cave.surface_margin
            if sub_top is not None:
                cave_safe_max = np.minimum(tops - np.maximum(cave.surface_margin, 8), safe_stone_ceiling)
                max_y = np.where(needs_safe_depth, cave_safe_max, normal_max_y)
            else:
                max_y = np.where(
                    is_water_col,
                    tops - np.maximum(cave.surface_margin, 8),
                    normal_max_y,
                )
            opened &= ys <= max_y
            if cave.mask_scale > 0:
                mask = fbm_grid(xs * cave.mask_scale, zs * cave.mask_scale, 2, self.seed + cave.seed_offset + 4096)
                opened &= mask > cave.mask_threshold
            if cave.breach_threshold > 0:
                near_surface = ys > (tops - cave.breach_depth)
                breach = fbm3_grid(
                    xs * cave.breach_scale,
                    ys * cave.breach_scale,
                    zs * cave.breach_scale,
                    1,
                    self.seed + cave.seed_offset + 77,
                )
                safe_mask = needs_safe_depth if sub_top is not None else is_water_col
                opened &= ~near_surface | ((breach > cave.breach_threshold) & ~safe_mask)

            # Cave threshold modifier from underground biomes
            if ub_active:
                for ub_id, (ub, ub_mask) in ub_active.items():
                    if getattr(ub, "cave_generation", None) and isinstance(ub.cave_generation, dict):
                        c_mod = ub.cave_generation.get("carve_threshold_modifier")
                        if c_mod:
                            if cave.style == "tunnel":
                                extra_thick = -float(c_mod) * 0.1
                                opened |= ub_mask & (np.abs(noise - 0.5) < (cave.thickness + extra_thick)) & (ys > 0) & (ys <= max_y)
                            else:
                                opened |= ub_mask & (noise > (cave.threshold + float(c_mod))) & (ys > 0) & (ys <= max_y)

            carve_mask = opened & (data != 0) & (data != water) & (data != salt_water)
            data[carve_mask] = 0
            total_opened |= carve_mask

        # Custom cave generators defined in underground biomes
        if ub_active:
            for ub_id, (ub, ub_mask) in ub_active.items():
                if not getattr(ub, "cave_generation", None):
                    continue
                gens = ub.cave_generation if isinstance(ub.cave_generation, (list, tuple)) else [ub.cave_generation]
                for cg in gens:
                    if not isinstance(cg, dict):
                        continue
                    cg_style = cg.get("style", "cavern")
                    h_scale = float(cg.get("horizontal_scale", cg.get("scale", 0.03)))
                    v_scale = float(cg.get("vertical_scale", cg.get("scale", 0.035)))
                    octaves = int(cg.get("octaves", 2))
                    s_off = int(cg.get("seed_offset", 71))
                    cg_min_y = int(cg.get("min_y", ub.min_y))
                    cg_max_y = int(cg.get("max_y", ub.max_y))
                    c_noise = fbm3_grid(
                        xs * h_scale,
                        ys * v_scale,
                        zs * h_scale,
                        octaves,
                        self.seed + ub.seed_offset + s_off,
                    )
                    if cg_style == "tunnel":
                        thick = float(cg.get("thickness", 0.03))
                        ub_opened = np.abs(c_noise - 0.5) < thick
                    else:
                        thresh = float(cg.get("threshold", 0.52))
                        ub_opened = c_noise > thresh

                    ub_opened &= ub_mask & (ys > 0) & (ys >= cg_min_y) & (ys <= cg_max_y)
                    ub_opened &= (ys <= (tops - 4))
                    carve_mask = ub_opened & (data != 0) & (data != water) & (data != salt_water)
                    data[carve_mask] = 0
                    total_opened |= carve_mask

        if ub_active and np.any(total_opened):
            self._decorate_cave_features(data, x0, y0, z0, total_opened, ub_active)

    def _decorate_cave_features(self, data, x0, y0, z0, opened, ub_active):
        water = block_index(WATER)
        salt_water = block_index(SALT_WATER)
        for ub_id, (ub, ub_mask) in ub_active.items():
            opened_in_biome = opened & ub_mask
            if not np.any(opened_in_biome):
                continue

            # Cave fill (floors / ceilings)
            if ub.cave_fill:
                fl_block = ub.cave_fill.get("floor")
                if fl_block:
                    fl_idx = block_index(fl_block)
                    if fl_idx is not None:
                        for ly in range(1, CHUNK_SIZE):
                            if y0 + ly - 1 == 0:
                                continue
                            is_fl = opened_in_biome[ly] & (data[ly - 1] != 0) & (data[ly - 1] != water) & (data[ly - 1] != salt_water)
                            if np.any(is_fl):
                                data[ly - 1, is_fl] = fl_idx

                cl_block = ub.cave_fill.get("ceiling")
                if cl_block:
                    cl_idx = block_index(cl_block)
                    if cl_idx is not None:
                        for ly in range(0, CHUNK_SIZE - 1):
                            is_cl = opened_in_biome[ly] & (data[ly + 1] != 0) & (data[ly + 1] != water) & (data[ly + 1] != salt_water)
                            if np.any(is_cl):
                                data[ly + 1, is_cl] = cl_idx

            # Cave features
            for feat in ub.features:
                feat_type = feat.get("type")
                chance = feat.get("chance", 0.08)
                if feat_type == "stalactite":
                    st_idx = block_index(feat.get("block", "limestone_stalactite"))
                    if st_idx is None:
                        continue
                    max_len = feat.get("max_length", 2)
                    for ly in range(CHUNK_SIZE - 2, -1, -1):
                        is_ceil = (data[ly] == 0) & (data[ly + 1] != 0) & opened_in_biome[ly]
                        if not np.any(is_ceil):
                            continue
                        f_hash = hash2_grid(
                            np.int64(x0) + np.arange(CHUNK_SIZE, dtype=np.int64)[None, :],
                            np.int64(z0) + np.arange(CHUNK_SIZE, dtype=np.int64)[:, None],
                            int(self.seed + ly * 31 + 401),
                        )
                        place_mask = is_ceil & (f_hash < chance)
                        data[ly, place_mask] = st_idx
                        if max_len > 1 and ly > 0:
                            tip_mask = place_mask & (data[ly - 1] == 0) & (f_hash < chance * 0.4)
                            data[ly - 1, tip_mask] = st_idx

                elif feat_type == "stalagmite":
                    sm_idx = block_index(feat.get("block", "limestone_stalagmite"))
                    if sm_idx is None:
                        continue
                    max_len = feat.get("max_length", 2)
                    for ly in range(1, CHUNK_SIZE - 1):
                        is_fl = (data[ly] == 0) & (data[ly - 1] != 0) & opened_in_biome[ly]
                        if not np.any(is_fl):
                            continue
                        f_hash = hash2_grid(
                            np.int64(x0) + np.arange(CHUNK_SIZE, dtype=np.int64)[None, :],
                            np.int64(z0) + np.arange(CHUNK_SIZE, dtype=np.int64)[:, None],
                            int(self.seed + ly * 29 + 509),
                        )
                        place_mask = is_fl & (f_hash < chance)
                        data[ly, place_mask] = sm_idx
                        if max_len > 1 and ly < CHUNK_SIZE - 1:
                            tip_mask = place_mask & (data[ly + 1] == 0) & (f_hash < chance * 0.4)
                            data[ly + 1, tip_mask] = sm_idx

                elif feat_type == "crystal":
                    cr_blocks = [block_index(b) for b in feat.get("blocks", []) if block_index(b) is not None]
                    if not cr_blocks:
                        continue
                    num_cr = len(cr_blocks)
                    for ly in range(1, CHUNK_SIZE - 1):
                        is_mount = (data[ly] == 0) & ((data[ly - 1] != 0) | (data[ly + 1] != 0)) & opened_in_biome[ly]
                        if not np.any(is_mount):
                            continue
                        f_hash = hash2_grid(
                            np.int64(x0) + np.arange(CHUNK_SIZE, dtype=np.int64)[None, :],
                            np.int64(z0) + np.arange(CHUNK_SIZE, dtype=np.int64)[:, None],
                            int(self.seed + ly * 37 + 719),
                        )
                        place_mask = is_mount & (f_hash < chance)
                        if np.any(place_mask):
                            zs_idx, xs_idx = np.nonzero(place_mask)
                            for pz, px in zip(zs_idx, xs_idx):
                                chosen_cr = cr_blocks[int(f_hash[pz, px] * 1000) % num_cr]
                                data[ly, pz, px] = chosen_cr

                elif feat_type == "floor_patch":
                    p_idx = block_index(feat.get("block"))
                    if p_idx is None:
                        continue
                    for ly in range(1, CHUNK_SIZE):
                        if y0 + ly - 1 == 0:
                            continue
                        is_fl = opened_in_biome[ly] & (data[ly - 1] != 0) & (data[ly - 1] != water) & (data[ly - 1] != salt_water)
                        if not np.any(is_fl):
                            continue
                        f_hash = hash2_grid(
                            np.int64(x0) + np.arange(CHUNK_SIZE, dtype=np.int64)[None, :],
                            np.int64(z0) + np.arange(CHUNK_SIZE, dtype=np.int64)[:, None],
                            int(self.seed + ly * 43 + 613),
                        )
                        place_mask = is_fl & (f_hash < chance)
                        data[ly - 1, place_mask] = p_idx

                elif feat_type == "ceiling_attachment":
                    att_idx = block_index(feat.get("block"))
                    if att_idx is None:
                        continue
                    for ly in range(0, CHUNK_SIZE - 1):
                        is_ceil = (data[ly] == 0) & (data[ly + 1] != 0) & opened_in_biome[ly]
                        if not np.any(is_ceil):
                            continue
                        f_hash = hash2_grid(
                            np.int64(x0) + np.arange(CHUNK_SIZE, dtype=np.int64)[None, :],
                            np.int64(z0) + np.arange(CHUNK_SIZE, dtype=np.int64)[:, None],
                            int(self.seed + ly * 47 + 823),
                        )
                        place_mask = is_ceil & (f_hash < chance)
                        data[ly, place_mask] = att_idx

                elif feat_type == "floor_attachment":
                    att_idx = block_index(feat.get("block"))
                    if att_idx is None:
                        continue
                    for ly in range(1, CHUNK_SIZE):
                        is_fl = (data[ly] == 0) & (data[ly - 1] != 0) & opened_in_biome[ly]
                        if not np.any(is_fl):
                            continue
                        f_hash = hash2_grid(
                            np.int64(x0) + np.arange(CHUNK_SIZE, dtype=np.int64)[None, :],
                            np.int64(z0) + np.arange(CHUNK_SIZE, dtype=np.int64)[:, None],
                            int(self.seed + ly * 53 + 937),
                        )
                        place_mask = is_fl & (f_hash < chance)
                        data[ly, place_mask] = att_idx

    def _place_features(self, data, x0, y0, z0, heights, sample):
        if not self.features:
            return
        water_idx = block_index(WATER)
        for feat in self.features:
            if feat.type == "lake":
                cx = x0 // CHUNK_SIZE
                cz = z0 // CHUNK_SIZE
                for ncz in (cz - 1, cz, cz + 1):
                    for ncx in (cx - 1, cx, cx + 1):
                        orig_x = ncx * CHUNK_SIZE
                        orig_z = ncz * CHUNK_SIZE
                        roll = hash2(orig_x + 17, orig_z - 29, self.seed + 8888)
                        if roll > feat.chance:
                            continue
                        rel_cx = 4 + int(hash2(orig_x + 3, orig_z + 7, self.seed + 9999) * 8)
                        rel_cz = 4 + int(hash2(orig_x + 11, orig_z - 13, self.seed + 9999) * 8)
                        center_wx = orig_x + rel_cx
                        center_wz = orig_z + rel_cz
                        center_y = terrain_height(center_wx, center_wz, self.seed, self.biomes)
                        if center_y <= WATER_LEVEL + 1 or center_y >= WORLD_HEIGHT - 10:
                            continue
                        biome = biome_at(center_wx, center_wz, self.seed, self.biomes)
                        if feat.biomes and biome.id not in feat.biomes:
                            continue

                        r = feat.radius_min + int(
                            hash2(center_wx + 5, center_wz - 5, self.seed + 1234)
                            * (feat.radius_max - feat.radius_min + 1)
                        )
                        # Check flatness and suitability across lake footprint (lakes only generate exposed on surface)
                        diag = max(1, int(r * 0.7))
                        samples = [
                            terrain_height(center_wx + dx, center_wz + dz, self.seed, self.biomes)
                            for dx, dz in (
                                (0, 0), (r, 0), (-r, 0), (0, r), (0, -r),
                                (diag, diag), (-diag, -diag), (diag, -diag), (-diag, diag),
                            )
                        ]
                        min_h = min(samples)
                        max_h = max(samples)
                        if max_h - min_h > 4:
                            continue
                        water_y = min_h
                        if water_y <= WATER_LEVEL or water_y >= WORLD_HEIGHT - 10:
                            continue
                        if any(cave.opens(center_wx, water_y, center_wz, center_y, self.seed) for cave in self.caves):
                            continue

                        if center_wx + r + 3 < x0 or center_wx - r - 3 >= x0 + CHUNK_SIZE:
                            continue
                        if center_wz + r + 3 < z0 or center_wz - r - 3 >= z0 + CHUNK_SIZE:
                            continue
                        if y0 > max_h + 2 or y0 + CHUNK_SIZE <= water_y - feat.depth - 1:
                            continue

                        depth = feat.depth
                        for lz in range(CHUNK_SIZE):
                            wz = z0 + lz
                            dz = wz - center_wz
                            for lx in range(CHUNK_SIZE):
                                wx = x0 + lx
                                dx = wx - center_wx
                                dist = math.sqrt(dx * dx + dz * dz) / r
                                local_g = sample(lx, lz)
                                if dist <= 1.0:
                                    bowl_depth = max(1, round(depth * (1.0 - dist * dist)))
                                    floor_y = water_y - bowl_depth
                                    top_fill = min(water_y, local_g)

                                    for y in range(floor_y, top_fill + 1):
                                        if y0 <= y < y0 + CHUNK_SIZE:
                                            data[y - y0, lz, lx] = water_idx

                                    for y in range(top_fill + 1, local_g + 2):
                                        if y0 <= y < y0 + CHUNK_SIZE:
                                            data[y - y0, lz, lx] = 0

                                    bed_y = floor_y - 1
                                    if y0 <= bed_y < y0 + CHUNK_SIZE:
                                        bed_roll = hash2(wx, wz, self.seed + 5555)
                                        if bed_roll < 0.25:
                                            bed = CLAY
                                        elif bed_roll < 0.55:
                                            bed = GRAVEL
                                        else:
                                            bed = "dirt"
                                        data[bed_y - y0, lz, lx] = block_index(bed)

                                elif dist <= 1.45:
                                    shore_y = local_g
                                    if y0 <= shore_y < y0 + CHUNK_SIZE:
                                        shore_roll = hash2(wx, wz, self.seed + 7777)
                                        if dist <= 1.2 or shore_roll < 0.5:
                                            shore = "mud"
                                        else:
                                            shore = "muddy_grass"
                                        data[shore_y - y0, lz, lx] = block_index(shore)
                                        if y0 <= shore_y - 1 < y0 + CHUNK_SIZE:
                                            data[shore_y - 1 - y0, lz, lx] = block_index("mud")
            elif feat.type == "pool":
                if feat.chance > 0:
                    self._place_surface_pool(data, x0, y0, z0, feat, sample)
                if feat.underground_chance > 0:
                    self._place_underground_pool(data, x0, y0, z0, feat, sample)

    def _feature_salt(self, feat):
        return sum(ord(ch) for ch in feat.id) * 131

    def _place_surface_pool(self, data, x0, y0, z0, feat, sample):
        fluid_idx = block_index(feat.fluid)
        if fluid_idx is None:
            return
        salt = self._feature_salt(feat)
        cx = x0 // CHUNK_SIZE
        cz = z0 // CHUNK_SIZE
        for ncz in (cz - 1, cz, cz + 1):
            for ncx in (cx - 1, cx, cx + 1):
                orig_x = ncx * CHUNK_SIZE
                orig_z = ncz * CHUNK_SIZE
                roll = hash2(orig_x + 17, orig_z - 29, self.seed + salt)
                if roll > feat.chance:
                    continue
                rel_cx = 4 + int(hash2(orig_x + 3, orig_z + 7, self.seed + salt + 1) * 8)
                rel_cz = 4 + int(hash2(orig_x + 11, orig_z - 13, self.seed + salt + 2) * 8)
                center_wx = orig_x + rel_cx
                center_wz = orig_z + rel_cz
                center_y = terrain_height(center_wx, center_wz, self.seed, self.biomes)
                if center_y <= WATER_LEVEL + 1 or center_y >= WORLD_HEIGHT - 10:
                    continue
                biome = biome_at(center_wx, center_wz, self.seed, self.biomes)
                if feat.biomes and biome.id not in feat.biomes:
                    continue
                span = max(0, feat.radius_max - feat.radius_min)
                radius = feat.radius_min + int(hash2(center_wx + 5, center_wz - 5, self.seed + salt) * (span + 1))
                radius = max(1, radius)
                samples = [
                    terrain_height(center_wx + dx, center_wz + dz, self.seed, self.biomes)
                    for dx, dz in ((0, 0), (radius, 0), (-radius, 0), (0, radius), (0, -radius))
                ]
                if max(samples) - min(samples) > 3:
                    continue
                self._fill_pool_columns(
                    data, x0, y0, z0, feat, sample, center_wx, center_wz, min(samples), radius, fluid_idx, salt, surface=True
                )

    def _place_underground_pool(self, data, x0, y0, z0, feat, sample):
        fluid_idx = block_index(feat.fluid)
        if fluid_idx is None:
            return
        salt = self._feature_salt(feat) + 9000
        roll = hash2(x0 + 3, z0 - 5, self.seed + salt + y0)
        if roll > feat.underground_chance:
            return
        span = max(0, feat.radius_max - feat.radius_min)
        radius = max(1, feat.radius_min + int(hash2(x0, z0, self.seed + salt) * (span + 1)))
        inset = radius + 1
        if inset >= CHUNK_SIZE - inset:
            return
        floors = []
        for ly in range(1, CHUNK_SIZE - 1):
            wy = y0 + ly
            for lz in range(inset, CHUNK_SIZE - inset):
                for lx in range(inset, CHUNK_SIZE - inset):
                    if int(data[ly, lz, lx]) != 0:
                        continue
                    below = int(data[ly - 1, lz, lx])
                    if below == 0:
                        continue
                    ground = sample(lx, lz)
                    if wy >= ground - 5 or wy < 4:
                        continue
                    floors.append((lx, ly, lz))
        if not floors:
            return
        lx, ly, lz = floors[int(hash2(x0 + ly, z0, self.seed + salt) * len(floors)) % len(floors)]
        self._fill_pool_columns(
            data,
            x0,
            y0,
            z0,
            feat,
            sample,
            x0 + lx,
            z0 + lz,
            y0 + ly - 1,
            radius,
            fluid_idx,
            salt,
            surface=False,
        )

    def _fill_pool_columns(self, data, x0, y0, z0, feat, sample, center_wx, center_wz, surface_y, radius, fluid_idx, salt, surface):
        from server.fluid import is_fluid

        depth = max(1, int(feat.depth))
        beds = feat.bed_blocks or ("stone",)
        shores = feat.shore_blocks or ("stone",)
        for lz in range(CHUNK_SIZE):
            wz = z0 + lz
            dz = wz - center_wz
            for lx in range(CHUNK_SIZE):
                wx = x0 + lx
                dx = wx - center_wx
                dist = math.sqrt(dx * dx + dz * dz) / max(1, radius)
                if dist > 1.35:
                    continue
                if surface:
                    local_g = sample(lx, lz)
                    if dist <= 1.0:
                        bowl = max(1, round(depth * (1.0 - dist * dist)))
                        floor_y = surface_y - bowl
                        top_fill = min(surface_y, local_g)
                        for y in range(floor_y, top_fill + 1):
                            if y0 <= y < y0 + CHUNK_SIZE:
                                data[y - y0, lz, lx] = fluid_idx
                        for y in range(top_fill + 1, local_g + 2):
                            if y0 <= y < y0 + CHUNK_SIZE:
                                data[y - y0, lz, lx] = 0
                        bed_y = floor_y - 1
                        if y0 <= bed_y < y0 + CHUNK_SIZE:
                            bed = beds[int(hash2(wx, wz, self.seed + salt) * len(beds)) % len(beds)]
                            bed_idx = block_index(bed)
                            if bed_idx is not None:
                                data[bed_y - y0, lz, lx] = bed_idx
                    else:
                        shore_y = local_g
                        if y0 <= shore_y < y0 + CHUNK_SIZE:
                            shore = shores[int(hash2(wx, wz, self.seed + salt + 4) * len(shores)) % len(shores)]
                            shore_idx = block_index(shore)
                            if shore_idx is not None:
                                data[shore_y - y0, lz, lx] = shore_idx
                    continue
                bowl = max(1, round(depth * (1.0 - min(1.0, dist) * min(1.0, dist)))) if dist <= 1.0 else 0
                if bowl <= 0:
                    continue
                for step in range(bowl):
                    y = surface_y - step
                    if y0 <= y < y0 + CHUNK_SIZE:
                        current = block_from_index(int(data[y - y0, lz, lx]))
                        if current is not None and is_fluid(current.id) and current.id != feat.fluid:
                            continue
                        data[y - y0, lz, lx] = fluid_idx
                bed_y = surface_y - bowl
                if y0 <= bed_y < y0 + CHUNK_SIZE:
                    bed = beds[int(hash2(wx, wz, self.seed + salt) * len(beds)) % len(beds)]
                    bed_idx = block_index(bed)
                    if bed_idx is not None:
                        current = block_from_index(int(data[bed_y - y0, lz, lx]))
                        if current is None or not is_fluid(current.id):
                            data[bed_y - y0, lz, lx] = bed_idx

    def _remember(self, chunk):
        key = (chunk.cx, chunk.cy, chunk.cz)
        self.chunks[key] = chunk
        self.dirty.add(key)
        simulating = bool(getattr(self, "simulate_blocks", True))
        if simulating and getattr(self, "fire", None) is not None:
            self.fire.scan_chunk(chunk)
        column = (chunk.cx, chunk.cz)
        self.columns.add(column)
        if chunk.cy > self.column_max.get(column, -1):
            self.column_max[column] = chunk.cy
        for dcx, dcy, dcz in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            n_key = (chunk.cx + dcx, chunk.cy + dcy, chunk.cz + dcz)
            nch = self.chunks.get(n_key)
            if nch is not None and getattr(nch, "light_valid", False):
                nch.light_valid = False
            self.mark_dirty(*n_key)
        for ty in range(chunk.cy - 1, -1, -1):
            b_key = (chunk.cx, ty, chunk.cz)
            bch = self.chunks.get(b_key)
            if bch is not None and getattr(bch, "light_valid", False):
                bch.light_valid = False
                self.mark_dirty(*b_key)
        # Multiplayer clients only display the server's chunks. Scanning every
        # arrival for fires, crops, and structure loot stalls the return trip.
        if not simulating:
            return
        if getattr(self, "saplings", None) is not None:
            self.saplings.scan_chunk(key)
        if getattr(self, "crops", None) is not None:
            self.crops.scan_chunk(key)
        from server.structures import fill_structure_chests, fill_structure_data

        fill_structure_chests(self, chunk)
        fill_structure_data(self, chunk)
        self._reconcile_tall_plant_seams(chunk)

    def _tall_plant_index_maps(self):
        maps = getattr(self, "_cached_tp_maps", None)
        if maps is not None:
            return maps
        from server.blocks import BLOCKS, get_tall_plant_info

        lower_to_upper = {}
        upper_to_lower = {}
        for b_id in BLOCKS:
            info = get_tall_plant_info(b_id)
            if info is not None and info["half"] == "lower":
                l_idx = block_index(info["lower"])
                u_idx = block_index(info["upper"])
                if l_idx is not None and u_idx is not None:
                    lower_to_upper[int(l_idx)] = int(u_idx)
                    upper_to_lower[int(u_idx)] = int(l_idx)
        maps = (lower_to_upper, upper_to_lower)
        self._cached_tp_maps = maps
        return maps

    def _reconcile_tall_plant_seams(self, chunk):
        lower_chunk = self.chunks.get((chunk.cx, chunk.cy - 1, chunk.cz))
        if lower_chunk is not None:
            self._reconcile_tall_plant_seam_pair(lower_chunk, chunk)
        upper_chunk = self.chunks.get((chunk.cx, chunk.cy + 1, chunk.cz))
        if upper_chunk is not None:
            self._reconcile_tall_plant_seam_pair(chunk, upper_chunk)

    def _reconcile_tall_plant_seam_pair(self, lower_chunk, upper_chunk):
        lower_to_upper, upper_to_lower = self._tall_plant_index_maps()
        if not lower_to_upper:
            return
        lower_row = lower_chunk.data[CHUNK_SIZE - 1]
        upper_row = upper_chunk.data[0]
        lower_uniq = set(np.unique(lower_row).tolist())
        upper_uniq = set(np.unique(upper_row).tolist())
        if not (lower_uniq & lower_to_upper.keys()) and not (upper_uniq & upper_to_lower.keys()):
            return
        lower_dirty = False
        upper_dirty = False
        for lz in range(CHUNK_SIZE):
            for lx in range(CHUNK_SIZE):
                u_idx = int(upper_row[lz, lx])
                l_idx = int(lower_row[lz, lx])
                if u_idx in upper_to_lower:
                    if l_idx != upper_to_lower[u_idx]:
                        upper_row[lz, lx] = 0
                        upper_dirty = True
                elif l_idx in lower_to_upper:
                    exp_u = lower_to_upper[l_idx]
                    if u_idx == 0:
                        upper_row[lz, lx] = exp_u
                        upper_dirty = True
                    elif u_idx != exp_u:
                        lower_row[lz, lx] = 0
                        lower_dirty = True
        if lower_dirty:
            self.mark_dirty(lower_chunk.cx, lower_chunk.cy, lower_chunk.cz)
        if upper_dirty:
            self.mark_dirty(upper_chunk.cx, upper_chunk.cy, upper_chunk.cz)

    def _note_evicted(self, cx, cy, cz):
        remaining = [key[1] for key in self.chunks if key[0] == cx and key[2] == cz]
        column = (cx, cz)
        if not remaining:
            self.columns.discard(column)
            self.column_max.pop(column, None)
            return
        self.column_max[column] = max(remaining)

    def _cached_tree(self, x, z, sample, lx, lz):
        height = sample(lx, lz)
        decorator = _tree_site(
            x,
            z,
            height,
            self.seed,
            self.biomes,
            lambda px, pz: sample(lx + (px - x), lz + (pz - z)),
        )
        if decorator is None:
            return None
        # A redwood's other three trunk columns have to stay in this chunk.
        if str(getattr(decorator, "shape", "")).lower() == "redwood" and (
            x % CHUNK_SIZE == CHUNK_SIZE - 1 or z % CHUNK_SIZE == CHUNK_SIZE - 1
        ):
            return None
        if any(cave.opens(x, height, z, height, self.seed) for cave in self.caves):
            return None
        return decorator

    def _place_tree(self, data, lx, lz, ground, wx, wz, y0, tree, blocked_below=None, blocked_above=None):
        if 0 <= lx < CHUNK_SIZE and 0 <= lz < CHUNK_SIZE and y0 <= ground < y0 + CHUNK_SIZE:
            under = int(data[ground - y0, lz, lx])
            under_b = block_from_index(under)
            surface_id = under_b.id if under_b else ""
        else:
            # The stem stands in another chunk. Judge the same surface that
            # chunk will see, or its cap is left behind with nothing under it.
            surface_id = _column_surface(biome_at(wx, wz, self.seed, self.biomes), ground)
        if not _supports_tree(tree, surface_id):
            return

        x0 = wx - lx
        z0 = wz - lz
        leaves_index = block_index(tree.leaves)
        for bx, by, bz, block_id, replace in tree_blocks(tree, wx, ground, wz, self.seed):
            x = bx - x0
            z = bz - z0
            if x < 0 or z < 0 or x >= CHUNK_SIZE or z >= CHUNK_SIZE:
                continue
            if by <= 0 or by >= WORLD_HEIGHT:
                continue
            if by == y0 - 1:
                if blocked_below is not None:
                    blocked_below[z, x] = True
                continue
            if by == y0 + CHUNK_SIZE:
                if blocked_above is not None:
                    blocked_above[z, x] = True
                continue
            if by < y0 or by >= y0 + CHUNK_SIZE:
                continue
            if replace:
                cur = int(data[by - y0, z, x])
                if _trunk_can_replace(cur, leaves_index):
                    data[by - y0, z, x] = block_index(block_id)
            elif data[by - y0, z, x] == 0:
                data[by - y0, z, x] = block_index(block_id)

    def grow_tree(self, x, ground, z, tree):
        """Grow ``tree`` on top of the block at (x, ground, z), returning changed blocks."""
        changed = []
        leaves_id = tree.leaves
        if self.get_block(x, ground + 1, z) != AIR:
            self.set_block(x, ground + 1, z, AIR)

        def place(bx, by, bz, block_id, replace):
            if by <= 0 or by >= WORLD_HEIGHT:
                return
            key = self.chunk_key(bx, by, bz)
            if key not in self.chunks and self.load_chunk(*key) is None:
                return
            current = self.get_block(bx, by, bz)
            if replace:
                if current not in (AIR, leaves_id) and not _block_is_snow(current):
                    return
            elif current != AIR:
                return
            if self.set_block(bx, by, bz, block_id):
                changed.append((bx, by, bz, block_id))

        for bx, by, bz, block_id, replace in tree_blocks(tree, x, ground, z, self.seed):
            place(bx, by, bz, block_id, replace)
        return changed

    def _place_decorations(self, data, x0, y0, z0, sample, blocked_below=None, blocked_above=None):
        from server.blocks import get_tall_plant_info, is_vine

        for lz in range(CHUNK_SIZE):
            wz = z0 + lz
            for lx in range(CHUNK_SIZE):
                wx = x0 + lx
                gy = sample(lx, lz)
                dec_y = gy + 1
                is_upper_boundary = dec_y + 1 == y0
                if not is_upper_boundary and (dec_y < y0 or dec_y >= y0 + CHUNK_SIZE):
                    continue
                if gy < WATER_LEVEL:
                    continue
                if is_upper_boundary:
                    if data[0, lz, lx] != 0:
                        continue
                    if blocked_below is not None and blocked_below[lz, lx]:
                        continue
                elif data[dec_y - y0, lz, lx] != 0:
                    continue

                biome = biome_at(wx, wz, self.seed, self.biomes)
                decorations = getattr(biome, "decorations", ())
                if not decorations:
                    continue

                roll = hash2(wx, wz, self.seed + 9876)
                chosen = None
                chosen_dec = None
                accum = 0.0
                for dec in decorations:
                    accum += dec.chance
                    if roll < accum:
                        chosen_dec = dec
                        chosen = dec.pick_block(wx, wz, self.seed)
                        break
                if chosen is None:
                    continue

                tp_info = get_tall_plant_info(chosen)
                if is_upper_boundary:
                    if tp_info is None or tp_info["half"] != "lower":
                        continue
                    b_idx = block_index(chosen)
                    upper_idx = block_index(tp_info["upper"])
                    if b_idx is None or upper_idx is None:
                        continue
                    lower_chunk = self.chunks.get((x0 // CHUNK_SIZE, (y0 // CHUNK_SIZE) - 1, z0 // CHUNK_SIZE))
                    if lower_chunk is not None:
                        if lower_chunk.data[dec_y - (y0 - CHUNK_SIZE), lz, lx] != b_idx:
                            continue
                    else:
                        if any(cave.opens(wx, gy, wz, gy, self.seed) for cave in self.caves):
                            continue
                        if biome.surface not in chosen_dec.surfaces:
                            continue
                    data[0, lz, lx] = upper_idx
                    continue

                if gy >= y0:
                    surface_idx = data[gy - y0, lz, lx]
                    surface_block = block_from_index(surface_idx)
                    surface_id = surface_block.id if surface_block else ""
                else:
                    lower_chunk = self.chunks.get((x0 // CHUNK_SIZE, (y0 // CHUNK_SIZE) - 1, z0 // CHUNK_SIZE))
                    if lower_chunk is not None:
                        surface_idx = lower_chunk.data[gy - (y0 - CHUNK_SIZE), lz, lx]
                        surface_block = block_from_index(surface_idx)
                        surface_id = surface_block.id if surface_block else ""
                    else:
                        if any(cave.opens(wx, gy, wz, gy, self.seed) for cave in self.caves):
                            continue
                        surface_id = biome.surface

                if not surface_id or surface_id not in chosen_dec.surfaces:
                    continue

                b_idx = block_index(chosen)
                if b_idx is None:
                    continue
                if tp_info is not None and tp_info["half"] == "lower":
                    upper_idx = block_index(tp_info["upper"])
                    if upper_idx is None:
                        continue
                    if dec_y + 1 < y0 + CHUNK_SIZE:
                        if data[dec_y + 1 - y0, lz, lx] != 0:
                            continue
                        data[dec_y - y0, lz, lx] = b_idx
                        data[dec_y + 1 - y0, lz, lx] = upper_idx
                    else:
                        if blocked_above is not None and blocked_above[lz, lx]:
                            continue
                        upper_chunk = self.chunks.get((x0 // CHUNK_SIZE, (y0 // CHUNK_SIZE) + 1, z0 // CHUNK_SIZE))
                        if upper_chunk is not None and upper_chunk.data[0, lz, lx] not in (0, upper_idx):
                            continue
                        data[dec_y - y0, lz, lx] = b_idx
                elif is_vine(chosen):
                    from server.blocks import vine_bit_for_normal, vine_block_id

                    carpet = block_index(vine_block_id(chosen, 32))
                    if carpet is not None and y0 <= dec_y < y0 + CHUNK_SIZE and data[dec_y - y0, lz, lx] == 0:
                        data[dec_y - y0, lz, lx] = carpet
                    # A drop beside the column gets a sheet on that exposed face.
                    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx = lx + dx
                        nz = lz + dz
                        if nx < 0 or nz < 0 or nx >= CHUNK_SIZE or nz >= CHUNK_SIZE:
                            continue
                        if sample(nx, nz) >= gy:
                            continue
                        if y0 <= gy < y0 + CHUNK_SIZE and data[gy - y0, nz, nx] == 0:
                            sheet = block_index(vine_block_id(chosen, vine_bit_for_normal((dx, 0, dz))))
                            if sheet is not None:
                                data[gy - y0, nz, nx] = sheet
                                break
                elif chosen == "cactus":
                    c_height = 1 + int(hash2(wx, wz, self.seed + 777) * 3)
                    c_height = min(3, max(1, c_height))
                    for ch in range(c_height):
                        cy = dec_y + ch
                        if cy < y0 + CHUNK_SIZE:
                            if data[cy - y0, lz, lx] == 0:
                                data[cy - y0, lz, lx] = b_idx
                            else:
                                break
                else:
                    data[dec_y - y0, lz, lx] = b_idx

    @property
    def spawn_point(self):
        return self.get_spawn_point()

    @spawn_point.setter
    def spawn_point(self, value):
        if value is None:
            self._spawn_point = None
        elif isinstance(value, dict):
            x = float(value.get("x", 0.5))
            z = float(value.get("z", 0.5))
            y = value.get("y")
            if y is None:
                y = float(self.column_top(int(math.floor(x)), int(math.floor(z))) + 1)
            self._spawn_point = (float(x), float(y), float(z))
        else:
            vals = list(value)
            if len(vals) == 2:
                x, z = float(vals[0]), float(vals[1])
                y = float(self.column_top(int(math.floor(x)), int(math.floor(z))) + 1)
                self._spawn_point = (x, y, z)
            else:
                self._spawn_point = (float(vals[0]), float(vals[1]), float(vals[2]))

    def get_spawn_point(self):
        if self._spawn_point is None:
            sx, sz, sy = self.find_spawn()
            self._spawn_point = (float(sx) + 0.5, float(sy), float(sz) + 0.5)
        return self._spawn_point

    def set_spawn_point(self, x, y=None, z=None):
        if y is not None and z is None:
            z = y
            y = None
        fx = float(x)
        fz = float(z if z is not None else 0.0)
        if y is None:
            fy = float(self.column_top(int(math.floor(fx)), int(math.floor(fz))) + 1)
        else:
            fy = float(y)
        self._spawn_point = (fx, fy, fz)
        return self._spawn_point

    def find_spawn(self, origin_x=0, origin_z=0):
        if getattr(self, "dimension", "overworld") == "skylands":
            from server.skylands import find_skylands_spawn

            return find_skylands_spawn(self, origin_x, origin_z)
        world_type = getattr(self, "world_type", None)
        if world_type is not None and getattr(world_type, "generator", "") == "flat":
            return int(origin_x), int(origin_z), int(world_type.surface_y) + 1
        ox, oz = int(origin_x), int(origin_z)
        for radius in range(0, 33):
            for dz in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    if radius != 0 and max(abs(dx), abs(dz)) != radius:
                        continue
                    x, z = ox + dx, oz + dz
                    if self._clear_spawn(x, z):
                        return x, z, terrain_height(x, z, self.seed, self.biomes) + 1
        fallback = None
        for radius in range(40, 2049, 8):
            for step in range(-radius, radius + 1, 8):
                for dx, dz in ((step, -radius), (step, radius), (-radius, step), (radius, step)):
                    x, z = ox + dx, oz + dz
                    if self._clear_spawn(x, z):
                        return x, z, terrain_height(x, z, self.seed, self.biomes) + 1
                    if fallback is None and self._valid_spawn_biome_and_height(x, z):
                        fallback = (x, z, terrain_height(x, z, self.seed, self.biomes) + 1)
        if fallback is not None:
            return fallback
        return ox, oz, terrain_height(ox, oz, self.seed, self.biomes) + 1

    def _valid_spawn_biome_and_height(self, x, z):
        height = terrain_height(x, z, self.seed, self.biomes)
        if height < WATER_LEVEL:
            return False
        biome = biome_at(x, z, self.seed, self.biomes)
        if not getattr(biome, "valid_spawn", True):
            return False
        return True

    def _clear_spawn(self, x, z):
        if not self._valid_spawn_biome_and_height(x, z):
            return False
        height = terrain_height(x, z, self.seed, self.biomes)
        if _tree_site(x, z, height, self.seed, self.biomes, lambda px, pz: terrain_height(px, pz, self.seed, self.biomes)):
            return False
        for dz in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if _tree_site(
                    x + dx,
                    z + dz,
                    terrain_height(x + dx, z + dz, self.seed, self.biomes),
                    self.seed,
                    self.biomes,
                    lambda px, pz: terrain_height(px, pz, self.seed, self.biomes),
                ):
                    return False
                if abs(terrain_height(x + dx, z + dz, self.seed, self.biomes) - height) > 1:
                    return False
        return True

    def raycast(self, ox, oy, oz, dx, dy, dz, max_dist, fluids=False, solid_only=False):
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if length == 0:
            return None
        dx /= length
        dy /= length
        dz /= length
        x = math.floor(ox)
        y = math.floor(oy)
        z = math.floor(oz)
        step_x = 0 if dx == 0 else (1 if dx > 0 else -1)
        step_y = 0 if dy == 0 else (1 if dy > 0 else -1)
        step_z = 0 if dz == 0 else (1 if dz > 0 else -1)
        t_delta_x = math.inf if step_x == 0 else abs(1 / dx)
        t_delta_y = math.inf if step_y == 0 else abs(1 / dy)
        t_delta_z = math.inf if step_z == 0 else abs(1 / dz)
        t_max_x = math.inf if step_x == 0 else ((x + 1 - ox) / dx if step_x > 0 else (x - ox) / dx)
        t_max_y = math.inf if step_y == 0 else ((y + 1 - oy) / dy if step_y > 0 else (y - oy) / dy)
        t_max_z = math.inf if step_z == 0 else ((z + 1 - oz) / dz if step_z > 0 else (z - oz) / dz)
        nx = ny = nz = 0
        dist = 0.0
        limit = int(max_dist * 4) + 2
        for _ in range(limit):
            from server.fluid import is_fluid
            from server.blocks import (
                door_bounds,
                fence_gate_raycast_boxes,
                fence_raycast_boxes,
                cocoon_bed_bounds,
                get_cocoon_info,
                get_door_info,
                get_double_vertical_slab_info,
                get_offset_info,
                get_offset_torch_info,
                get_slab_info,
                get_trapdoor_info,
                get_vertical_slab_offset_info,
                get_vertical_slab_torch_info,
                is_fence,
                is_fence_gate,
                is_offset_block,
                is_offset_torch,
                is_slab,
                is_vertical_slab_offset,
                is_wall,
                trapdoor_bounds,
                vertical_slab_bounds,
                wall_raycast_boxes,
            )

            blk = self.get_block(x, y, z)
            above_blk = self.get_block(x, y + 1, z) if y + 1 < WORLD_HEIGHT else AIR
            above_is_v_offset = is_vertical_slab_offset(above_blk)
            above_is_offset = is_offset_block(above_blk) and not above_is_v_offset
            above_is_offset_torch = not solid_only and is_offset_torch(above_blk)

            if blk not in ("", AIR) or above_is_offset or above_is_v_offset or above_is_offset_torch:
                boxes = []
                if blk not in ("", AIR):
                    is_f = is_fluid(blk)
                    is_s = self.is_solid(x, y, z)
                    s_info = get_slab_info(blk)
                    o_info = get_offset_info(blk)
                    t_info = get_offset_torch_info(blk)
                    v_info = get_vertical_slab_info(blk)
                    v_off_info = get_vertical_slab_offset_info(blk)
                    dv_info = get_double_vertical_slab_info(blk)
                    bt_info = get_vertical_slab_torch_info(blk)

                    if is_s or (fluids and is_f) or (not solid_only and not is_f):
                        if blk == SUB_CELL_BLOCK or is_sub_cell(blk):
                            sub = self.get_sub_cell(x, y, z)
                            if sub is not None:
                                from server.sub_cell import OCTANT_COORDS

                                processed_indices = set()

                                # Check horizontal offset blocks (Z axis)
                                for soz in (0, 1):
                                    mat0 = sub.get_octant(0, 0, soz)
                                    if mat0 and all(sub.get_octant(cx, cy, soz) == mat0 for cx in (0, 1) for cy in (0, 1)):
                                        adj_z = z + (1 if soz == 1 else -1)
                                        adj_sub = self.get_sub_cell(x, y, adj_z)
                                        target_oz = 0 if soz == 1 else 1
                                        if adj_sub is not None and all(adj_sub.get_octant(cx, cy, target_oz) == mat0 for cx in (0, 1) for cy in (0, 1)):
                                            bz0 = float(z) + (0.5 if soz == 1 else -0.5)
                                            boxes.append(
                                                (
                                                    x, y, z,
                                                    f"sub_offz_{soz}",
                                                    (float(x), float(y), bz0, float(x + 1), float(y + 1), bz0 + 1.0),
                                                )
                                            )
                                            for cx in (0, 1):
                                                for cy in (0, 1):
                                                    processed_indices.add(cy * 4 + soz * 2 + cx)

                                # Check horizontal offset blocks (X axis)
                                for sox in (0, 1):
                                    mat0 = sub.get_octant(sox, 0, 0)
                                    if mat0 and all(sub.get_octant(sox, cy, cz) == mat0 for cy in (0, 1) for cz in (0, 1)):
                                        if all(cy * 4 + cz * 2 + sox not in processed_indices for cy in (0, 1) for cz in (0, 1)):
                                            adj_x = x + (1 if sox == 1 else -1)
                                            adj_sub = self.get_sub_cell(adj_x, y, z)
                                            target_ox = 0 if sox == 1 else 1
                                            if adj_sub is not None and all(adj_sub.get_octant(target_ox, cy, cz) == mat0 for cy in (0, 1) for cz in (0, 1)):
                                                bx0 = float(x) + (0.5 if sox == 1 else -0.5)
                                                boxes.append(
                                                    (
                                                        x, y, z,
                                                        f"sub_offx_{sox}",
                                                        (bx0, float(y), float(z), bx0 + 1.0, float(y + 1), float(z + 1)),
                                                    )
                                                )
                                                for cy in (0, 1):
                                                    for cz in (0, 1):
                                                        processed_indices.add(cy * 4 + cz * 2 + sox)

                                # Check vertical offset blocks (Y axis) before treating a
                                # same-material cell as a grid-aligned full cube. Stacked
                                # cobble offsets fill all 8 octants but still straddle y+0.5.
                                for soy in (0, 1):
                                    mat0 = sub.get_octant(0, soy, 0)
                                    if mat0 and all(sub.get_octant(cx, soy, cz) == mat0 for cx in (0, 1) for cz in (0, 1)):
                                        if all(soy * 4 + cz * 2 + cx not in processed_indices for cx in (0, 1) for cz in (0, 1)):
                                            adj_y = y + (1 if soy == 1 else -1)
                                            adj_sub = self.get_sub_cell(x, adj_y, z)
                                            target_oy = 0 if soy == 1 else 1
                                            if adj_sub is not None and all(
                                                adj_sub.get_octant(cx, target_oy, cz) == mat0 for cx in (0, 1) for cz in (0, 1)
                                            ):
                                                by0 = float(y) + (0.5 if soy == 1 else -0.5)
                                                boxes.append(
                                                    (
                                                        x,
                                                        y,
                                                        z,
                                                        f"sub_offy_{soy}",
                                                        (float(x), by0, float(z), float(x + 1), by0 + 1.0, float(z + 1)),
                                                    )
                                                )
                                                for cx in (0, 1):
                                                    for cz in (0, 1):
                                                        processed_indices.add(soy * 4 + cz * 2 + cx)

                                # Check if cell is completely full of a single material and not paired
                                if len(processed_indices) == 0 and all(sub.octants[i] == sub.octants[0] and sub.octants[i] != "" for i in range(8)):
                                    boxes.append(
                                        (
                                            x, y, z,
                                            "sub_full",
                                            (float(x), float(y), float(z), float(x + 1), float(y + 1), float(z + 1)),
                                        )
                                    )
                                    processed_indices.update(range(8))

                                # Check vertical slabs (Z axis)
                                for soz in (0, 1):
                                    mat0 = sub.get_octant(0, 0, soz)
                                    if mat0 and all(cy * 4 + soz * 2 + cx not in processed_indices for cx in (0, 1) for cy in (0, 1)):
                                        if all(sub.get_octant(cx, cy, soz) == mat0 for cx in (0, 1) for cy in (0, 1)):
                                            boxes.append(
                                                (
                                                    x, y, z,
                                                    f"sub_vslabz_{soz}",
                                                    (float(x), float(y), float(z) + soz * 0.5, float(x + 1), float(y + 1), float(z) + (soz + 1) * 0.5),
                                                )
                                            )
                                            for cx in (0, 1):
                                                for cy in (0, 1):
                                                    processed_indices.add(cy * 4 + soz * 2 + cx)

                                # Check vertical slabs (X axis)
                                for sox in (0, 1):
                                    mat0 = sub.get_octant(sox, 0, 0)
                                    if mat0 and all(cy * 4 + cz * 2 + sox not in processed_indices for cy in (0, 1) for cz in (0, 1)):
                                        if all(sub.get_octant(sox, cy, cz) == mat0 for cy in (0, 1) for cz in (0, 1)):
                                            boxes.append(
                                                (
                                                    x, y, z,
                                                    f"sub_vslabx_{sox}",
                                                    (float(x) + sox * 0.5, float(y), float(z), float(x) + (sox + 1) * 0.5, float(y + 1), float(z + 1)),
                                                )
                                            )
                                            for cy in (0, 1):
                                                for cz in (0, 1):
                                                    processed_indices.add(cy * 4 + cz * 2 + sox)

                                # Check horizontal slabs (Y axis)
                                for soy in (0, 1):
                                    mat0 = sub.get_octant(0, soy, 0)
                                    if mat0 and all(soy * 4 + cz * 2 + cx not in processed_indices for cx in (0, 1) for cz in (0, 1)):
                                        if all(sub.get_octant(cx, soy, cz) == mat0 for cx in (0, 1) for cz in (0, 1)):
                                            boxes.append(
                                                (
                                                    x, y, z,
                                                    f"sub_slaby_{soy}",
                                                    (float(x), float(y) + soy * 0.5, float(z), float(x + 1), float(y) + (soy + 1) * 0.5, float(z + 1)),
                                                )
                                            )
                                            for cx in (0, 1):
                                                for cz in (0, 1):
                                                    processed_indices.add(soy * 4 + cz * 2 + cx)

                                # Remaining individual octants
                                for idx, block_id in enumerate(sub.octants):
                                    if not block_id or idx in processed_indices:
                                        continue
                                    sub_x, sub_y, sub_z = OCTANT_COORDS[idx]
                                    bx0 = float(x) + sub_x * 0.5
                                    by0 = float(y) + sub_y * 0.5
                                    bz0 = float(z) + sub_z * 0.5
                                    boxes.append(
                                        (
                                            x,
                                            y,
                                            z,
                                            f"sub_{sub_x}_{sub_y}_{sub_z}",
                                            (bx0, by0, bz0, bx0 + 0.5, by0 + 0.5, bz0 + 0.5),
                                        )
                                    )
                        b_obj = BLOCKS.get(blk)
                        if t_info is not None:
                            if not solid_only and b_obj is not None and b_obj.elements:
                                torch_els = [
                                    element
                                    for element in b_obj.elements
                                    if float(element["from"][1]) < 8.0
                                ] or list(b_obj.elements)
                                fx0 = min(float(element["from"][0]) for element in torch_els)
                                fy0 = min(float(element["from"][1]) for element in torch_els)
                                fz0 = min(float(element["from"][2]) for element in torch_els)
                                fx1 = max(float(element["to"][0]) for element in torch_els)
                                fy1 = max(float(element["to"][1]) for element in torch_els)
                                fz1 = max(float(element["to"][2]) for element in torch_els)
                                boxes.append(
                                    (
                                        x,
                                        y,
                                        z,
                                        "offset_torch",
                                        (
                                            float(x) + max(0.0, (fx0 - 1.0) / 16.0),
                                            float(y) + (fy0 / 16.0),
                                            float(z) + max(0.0, (fz0 - 1.0) / 16.0),
                                            float(x) + min(1.0, (fx1 + 1.0) / 16.0),
                                            float(y) + min(1.0, (fy1 + 1.0) / 16.0),
                                            float(z) + min(1.0, (fz1 + 1.0) / 16.0),
                                        ),
                                    )
                                )
                            if t_info["capped"]:
                                boxes.append(
                                    (
                                        x,
                                        y,
                                        z,
                                        "top",
                                        (float(x), float(y) + 0.5, float(z), float(x + 1), float(y + 1), float(z + 1)),
                                    )
                                )
                        elif v_off_info is not None:
                            v_box = vertical_slab_offset_bounds(x, y, z, v_off_info["facing"])
                            boxes.append((x, y, z, "vertical_offset", v_box))
                            if v_off_info["capped"]:
                                boxes.append(
                                    (
                                        x,
                                        y,
                                        z,
                                        "top",
                                        (float(x), float(y) + 0.5, float(z), float(x + 1), float(y + 1), float(z + 1)),
                                    )
                                )
                        elif dv_info is not None:
                            if o_info is not None:
                                boxes.append(
                                    (
                                        x,
                                        y,
                                        z,
                                        "vertical_positive",
                                        vertical_slab_offset_bounds(x, y, z, dv_info["positive_facing"]),
                                    )
                                )
                                boxes.append(
                                    (
                                        x,
                                        y,
                                        z,
                                        "vertical_negative",
                                        vertical_slab_offset_bounds(x, y, z, dv_info["negative_facing"]),
                                    )
                                )
                                if o_info["capped"]:
                                    boxes.append(
                                        (
                                            x,
                                            y,
                                            z,
                                            "top",
                                            (float(x), float(y) + 0.5, float(z), float(x + 1), float(y + 1), float(z + 1)),
                                        )
                                    )
                            else:
                                boxes.append(
                                    (
                                        x,
                                        y,
                                        z,
                                        "vertical_positive",
                                        vertical_slab_bounds(x, y, z, dv_info["positive_facing"]),
                                    )
                                )
                                boxes.append(
                                    (
                                        x,
                                        y,
                                        z,
                                        "vertical_negative",
                                        vertical_slab_bounds(x, y, z, dv_info["negative_facing"]),
                                    )
                                )
                        elif o_info is not None:
                            boxes.append(
                                (
                                    x,
                                    y,
                                    z,
                                    "offset",
                                    (float(x), float(y) - 0.5, float(z), float(x + 1), float(y) + 0.5, float(z + 1)),
                                )
                            )
                            if o_info["capped"]:
                                boxes.append(
                                    (
                                        x,
                                        y,
                                        z,
                                        "top",
                                        (float(x), float(y) + 0.5, float(z), float(x + 1), float(y + 1), float(z + 1)),
                                    )
                                )
                        elif s_info is not None:
                            if s_info["double"]:
                                boxes.append(
                                    (
                                        x,
                                        y,
                                        z,
                                        "bottom",
                                        (float(x), float(y), float(z), float(x + 1), float(y) + 0.5, float(z + 1)),
                                    )
                                )
                                boxes.append(
                                    (
                                        x,
                                        y,
                                        z,
                                        "top",
                                        (float(x), float(y) + 0.5, float(z), float(x + 1), float(y + 1), float(z + 1)),
                                    )
                                )
                            elif s_info["half"] == "bottom":
                                boxes.append(
                                    (
                                        x,
                                        y,
                                        z,
                                        "bottom",
                                        (float(x), float(y), float(z), float(x + 1), float(y) + 0.5, float(z + 1)),
                                    )
                                )
                            elif s_info["half"] == "top":
                                boxes.append(
                                    (
                                        x,
                                        y,
                                        z,
                                        "top",
                                        (float(x), float(y) + 0.5, float(z), float(x + 1), float(y + 1), float(z + 1)),
                                    )
                                )
                        elif bt_info is not None:
                            boxes.append(
                                (
                                    x,
                                    y,
                                    z,
                                    "vertical",
                                    vertical_slab_bounds(x, y, z, bt_info["facing"]),
                                )
                            )
                            torch_els = [
                                element
                                for element in (b_obj.elements if b_obj is not None else ())
                                if element.get("part") == "torch"
                            ]
                            if torch_els:
                                fx0 = min(float(element["from"][0]) for element in torch_els)
                                fy0 = min(float(element["from"][1]) for element in torch_els)
                                fz0 = min(float(element["from"][2]) for element in torch_els)
                                fx1 = max(float(element["to"][0]) for element in torch_els)
                                fy1 = max(float(element["to"][1]) for element in torch_els)
                                fz1 = max(float(element["to"][2]) for element in torch_els)
                                boxes.append(
                                    (
                                        x,
                                        y,
                                        z,
                                        "torch_back",
                                        (
                                            float(x) + fx0 / 16.0,
                                            float(y) + fy0 / 16.0,
                                            float(z) + fz0 / 16.0,
                                            float(x) + fx1 / 16.0,
                                            float(y) + fy1 / 16.0,
                                            float(z) + fz1 / 16.0,
                                        ),
                                    )
                                )
                        elif v_info is not None:
                            boxes.append(
                                (
                                    x,
                                    y,
                                    z,
                                    "vertical",
                                    vertical_slab_bounds(x, y, z, v_info["facing"]),
                                )
                            )
                        elif (d_info := get_door_info(b_obj)) is not None:
                            boxes.append(
                                (
                                    x,
                                    y,
                                    z,
                                    d_info["half"],
                                    door_bounds(x, y, z, d_info["facing"], d_info["open"], d_info.get("hinge", "left")),
                                )
                            )
                        elif (td_info := get_trapdoor_info(b_obj)) is not None:
                            boxes.append(
                                (
                                    x,
                                    y,
                                    z,
                                    td_info["half"],
                                    trapdoor_bounds(x, y, z, td_info["half"], td_info["facing"], td_info["open"]),
                                )
                            )
                        elif is_fence(b_obj):
                            for r_box in fence_raycast_boxes(self, x, y, z):
                                boxes.append(r_box)
                        elif is_fence_gate(b_obj):
                            for r_box in fence_gate_raycast_boxes(self, x, y, z):
                                boxes.append(r_box)
                        elif is_wall(b_obj):
                            for r_box in wall_raycast_boxes(self, x, y, z):
                                boxes.append(r_box)
                        elif (from_blocks := __import__('server.blocks', fromlist=['is_stairs', 'stair_raycast_boxes'])).is_stairs(b_obj):
                            for r_box in from_blocks.stair_raycast_boxes(self, x, y, z, b_obj):
                                boxes.append(r_box)
                        elif (from_drip := __import__('server.blocks', fromlist=['is_dripstone', 'dripstone_raycast_boxes'])).is_dripstone(b_obj):
                            for r_box in from_drip.dripstone_raycast_boxes(self, x, y, z, b_obj):
                                boxes.append(r_box)
                        elif b_obj is not None and b_obj.properties.get("torch") and b_obj.elements:
                            fx0 = min(float(element["from"][0]) for element in b_obj.elements)
                            fy0 = min(float(element["from"][1]) for element in b_obj.elements)
                            fz0 = min(float(element["from"][2]) for element in b_obj.elements)
                            fx1 = max(float(element["to"][0]) for element in b_obj.elements)
                            fy1 = max(float(element["to"][1]) for element in b_obj.elements)
                            fz1 = max(float(element["to"][2]) for element in b_obj.elements)
                            boxes.append(
                                (
                                    x,
                                    y,
                                    z,
                                    "full",
                                    (
                                        float(x) + max(0.0, (fx0 - 1.0) / 16.0),
                                        float(y) + (fy0 / 16.0 if fy0 < 0.0 else max(0.0, fy0 / 16.0)),
                                        float(z) + max(0.0, (fz0 - 1.0) / 16.0),
                                        float(x) + min(1.0, (fx1 + 1.0) / 16.0),
                                        float(y) + min(1.0, (fy1 + 1.0) / 16.0),
                                        float(z) + min(1.0, (fz1 + 1.0) / 16.0),
                                    ),
                                )
                            )
                        elif blk == SUB_CELL_BLOCK or is_sub_cell(blk):
                            pass
                        elif get_cocoon_info(b_obj) is not None:
                            boxes.append((x, y, z, "bed", cocoon_bed_bounds(x, y, z)))
                        else:
                            boxes.append(
                                (
                                    x,
                                    y,
                                    z,
                                    "full",
                                    (float(x), float(y), float(z), float(x + 1), float(y + 1), float(z + 1)),
                                )
                            )

                if above_is_v_offset:
                    v_off_above = get_vertical_slab_offset_info(above_blk)
                    if v_off_above is not None:
                        v_box_above = vertical_slab_offset_bounds(x, y + 1, z, v_off_above["facing"])
                        boxes.append((x, y + 1, z, "vertical_offset", v_box_above))
                elif above_is_offset:
                    above_dv = get_double_vertical_slab_info(above_blk)
                    if above_dv is not None:
                        boxes.append((x, y + 1, z, "vertical_positive", vertical_slab_offset_bounds(x, y + 1, z, above_dv["positive_facing"])))
                        boxes.append((x, y + 1, z, "vertical_negative", vertical_slab_offset_bounds(x, y + 1, z, above_dv["negative_facing"])))
                    else:
                        boxes.append(
                            (
                                x,
                                y + 1,
                                z,
                                "offset",
                                (float(x), float(y) + 0.5, float(z), float(x + 1), float(y) + 1.5, float(z + 1)),
                            )
                        )
                elif above_is_offset_torch:
                    above_obj = BLOCKS.get(above_blk)
                    if above_obj is not None and above_obj.elements:
                        torch_els = [
                            element
                            for element in above_obj.elements
                            if float(element["from"][1]) < 8.0
                        ] or list(above_obj.elements)
                        fx0 = min(float(element["from"][0]) for element in torch_els)
                        fy0 = min(float(element["from"][1]) for element in torch_els)
                        fz0 = min(float(element["from"][2]) for element in torch_els)
                        fx1 = max(float(element["to"][0]) for element in torch_els)
                        fy1 = max(float(element["to"][1]) for element in torch_els)
                        fz1 = max(float(element["to"][2]) for element in torch_els)
                        boxes.append(
                            (
                                x,
                                y + 1,
                                z,
                                "offset_torch",
                                (
                                    float(x) + max(0.0, (fx0 - 1.0) / 16.0),
                                    float(y + 1) + (fy0 / 16.0),
                                    float(z) + max(0.0, (fz0 - 1.0) / 16.0),
                                    float(x) + min(1.0, (fx1 + 1.0) / 16.0),
                                    float(y + 1) + min(1.0, (fy1 + 1.0) / 16.0),
                                    float(z) + min(1.0, (fz1 + 1.0) / 16.0),
                                ),
                            )
                        )

                if boxes:
                    closest_hit = None
                    for tx, ty, tz, box_part, (bx0, by0, bz0, bx1, by1, bz1) in boxes:
                        hit_res = _intersect_ray_box(ox, oy, oz, dx, dy, dz, bx0, by0, bz0, bx1, by1, bz1)
                        if hit_res is not None:
                            t_hit, hx, hy, hz, b_norm = hit_res
                            if t_hit <= max_dist:
                                if closest_hit is None or t_hit < closest_hit[0]:
                                    closest_hit = (
                                        t_hit,
                                        hx,
                                        hy,
                                        hz,
                                        b_norm,
                                        tx,
                                        ty,
                                        tz,
                                        box_part,
                                        (bx0, by0, bz0, bx1, by1, bz1),
                                    )

                    if closest_hit is not None:
                        t_hit, hx, hy, hz, b_norm, tx, ty, tz, box_part, part_box = closest_hit
                        loc_y = hy - ty
                        if box_part.startswith("sub_") or box_part in (
                            "bottom",
                            "top",
                            "offset",
                            "offset_torch",
                            "vertical_positive",
                            "vertical_negative",
                            "torch_back",
                        ):
                            slab_half = box_part
                        else:
                            slab_half = "bottom" if loc_y < 0.5 else "top"
                        hit_info = {
                            "x": tx,
                            "y": ty,
                            "z": tz,
                            "nx": b_norm[0],
                            "ny": b_norm[1],
                            "nz": b_norm[2],
                            "dist": t_hit,
                            "hit_x": hx,
                            "hit_y": hy,
                            "hit_z": hz,
                            "local_y": loc_y,
                            "slab_half": slab_half,
                            "box": part_box,
                        }
                        if box_part.startswith("sub_"):
                            pts = box_part.split("_")
                            if len(pts) == 4 and pts[1].isdigit():
                                hit_info["octant"] = (int(pts[1]), int(pts[2]), int(pts[3]))
                            elif len(pts) == 3 and pts[2].isdigit():
                                ox = max(0, min(1, int(math.floor((hx - tx - b_norm[0] * 1e-4) * 2.0))))
                                oy = max(0, min(1, int(math.floor((hy - ty - b_norm[1] * 1e-4) * 2.0))))
                                oz = max(0, min(1, int(math.floor((hz - tz - b_norm[2] * 1e-4) * 2.0))))
                                if "offz" in pts[1] or "vslabz" in pts[1]:
                                    oz = int(pts[2])
                                elif "offx" in pts[1] or "vslabx" in pts[1]:
                                    ox = int(pts[2])
                                elif "offy" in pts[1] or "slaby" in pts[1]:
                                    oy = int(pts[2])
                                hit_info["octant"] = (ox, oy, oz)
                            else:
                                ox = max(0, min(1, int(math.floor((hx - tx - b_norm[0] * 1e-4) * 2.0))))
                                oy = max(0, min(1, int(math.floor((hy - ty - b_norm[1] * 1e-4) * 2.0))))
                                oz = max(0, min(1, int(math.floor((hz - tz - b_norm[2] * 1e-4) * 2.0))))
                                hit_info["octant"] = (ox, oy, oz)
                        return hit_info
            if t_max_x <= t_max_y and t_max_x <= t_max_z:
                if t_max_x > max_dist:
                    return None
                x += step_x
                dist = t_max_x
                t_max_x += t_delta_x
                nx, ny, nz = -step_x, 0, 0
            elif t_max_y <= t_max_z:
                if t_max_y > max_dist:
                    return None
                y += step_y
                dist = t_max_y
                t_max_y += t_delta_y
                nx, ny, nz = 0, -step_y, 0
            else:
                if t_max_z > max_dist:
                    return None
                z += step_z
                dist = t_max_z
                t_max_z += t_delta_z
                nx, ny, nz = 0, 0, -step_z
        return None

    def raycast_entity(self, ox, oy, oz, dx, dy, dz, max_dist=4.0):
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if length == 0:
            return None
        ndx, ndy, ndz = dx / length, dy / length, dz / length

        # Check if a solid block is closer than entity hit
        block_hit = self.raycast(ox, oy, oz, ndx, ndy, ndz, max_dist, solid_only=True)
        best_t = float(block_hit["dist"]) if block_hit is not None else float(max_dist)
        best_entity = None

        for entity in self.entities:
            if not getattr(entity, "is_mob", False) or not getattr(entity, "alive", True):
                continue

            r = float(getattr(entity, "radius", 0.45))
            h = float(getattr(entity, "height", 0.9))
            min_x, max_x = entity.pos[0] - r, entity.pos[0] + r
            min_y, max_y = entity.pos[1], entity.pos[1] + h
            min_z, max_z = entity.pos[2] - r, entity.pos[2] + r

            tmin = 0.0
            tmax = best_t

            # X slab
            if abs(ndx) > 1e-8:
                tx1 = (min_x - ox) / ndx
                tx2 = (max_x - ox) / ndx
                tmin = max(tmin, min(tx1, tx2))
                tmax = min(tmax, max(tx1, tx2))
            elif ox < min_x or ox > max_x:
                continue

            # Y slab
            if abs(ndy) > 1e-8:
                ty1 = (min_y - oy) / ndy
                ty2 = (max_y - oy) / ndy
                tmin = max(tmin, min(ty1, ty2))
                tmax = min(tmax, max(ty1, ty2))
            elif oy < min_y or oy > max_y:
                continue

            # Z slab
            if abs(ndz) > 1e-8:
                tz1 = (min_z - oz) / ndz
                tz2 = (max_z - oz) / ndz
                tmin = max(tmin, min(tz1, tz2))
                tmax = min(tmax, max(tz1, tz2))
            elif oz < min_z or oz > max_z:
                continue

            if tmax >= tmin and tmin < best_t:
                best_t = tmin
                best_entity = entity

        return best_entity

    def close(self):
        self.stop_background_generator()
        if hasattr(self, "lighting") and hasattr(self.lighting, "close"):
            self.lighting.close()

    def __del__(self):
        try:
            self.stop_background_generator()
        except Exception:
            pass


_worker_world = None


def _init_world_gen_worker(seed, store_folder=None, caves=None, biomes=None, ores=None, features=None, underground_biomes=None, dimension="overworld", world_type="default"):
    global _worker_world
    store = None
    if store_folder is not None:
        from server.storage import ChunkStore
        store = ChunkStore(store_folder)
    _worker_world = World(
        seed=seed,
        store=store,
        caves=caves,
        biomes=biomes,
        ores=ores,
        features=features,
        underground_biomes=underground_biomes,
        load_entities=False,
        dimension=dimension,
        world_type=world_type,
    )
    _worker_world.simulate_blocks = False


def _worker_generate_chunk(cx, cy, cz):
    global _worker_world
    if _worker_world is None:
        return (cx, cy, cz), None
    try:
        chunk = _worker_world.load_chunk(cx, cy, cz, remember=False)
        return (cx, cy, cz), chunk
    except Exception:
        return (cx, cy, cz), None



