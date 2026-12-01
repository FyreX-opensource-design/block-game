import functools
import json
import re
from pathlib import Path

import numpy as np

from server.blocks import ASSETS, BLOCKS
from server.decorations import DECORATIONS, DecorationFeature, decoration_from_mapping
from server.lua import load_table
from server.noise import fbm, fbm_grid
from server.trees import DECORATORS

_ID = re.compile(r"[a-z0-9_]+")

TEMP_SCALE = 0.0015
TEMP_WARP_SCALE = 0.0010
TEMP_WARP_AMP = 60.0
TEMP_SEED_OFFSET = 1000


@functools.lru_cache(maxsize=262144)
def _cached_temperature_at(x, z, seed):
    fx = float(x)
    fz = float(z)
    wx = fx + fbm(fx * TEMP_WARP_SCALE + 18.3, fz * TEMP_WARP_SCALE - 42.1, 2, seed + TEMP_SEED_OFFSET + 1) * TEMP_WARP_AMP
    wz = fz + fbm(fx * TEMP_WARP_SCALE - 31.7, fz * TEMP_WARP_SCALE + 57.4, 2, seed + TEMP_SEED_OFFSET + 2) * TEMP_WARP_AMP
    raw = fbm(wx * TEMP_SCALE, wz * TEMP_SCALE, 3, seed + TEMP_SEED_OFFSET)
    return float(np.clip((raw - 0.22) / 0.58, 0.0, 1.0))


def temperature_at(x, z, seed):
    """Return a continuous scalar temperature in [0.0, 1.0] for coordinate (x, z)."""
    return _cached_temperature_at(int(x), int(z), int(seed))


def temperature_grid(xx, zz, seed):
    """Return a 2D continuous array of temperature values in [0.0, 1.0] for grid (xx, zz)."""
    wx = xx + fbm_grid(xx * TEMP_WARP_SCALE + 18.3, zz * TEMP_WARP_SCALE - 42.1, 2, seed + TEMP_SEED_OFFSET + 1) * TEMP_WARP_AMP
    wz = zz + fbm_grid(xx * TEMP_WARP_SCALE - 31.7, zz * TEMP_WARP_SCALE + 57.4, 2, seed + TEMP_SEED_OFFSET + 2) * TEMP_WARP_AMP
    raw = fbm_grid(wx * TEMP_SCALE, wz * TEMP_SCALE, 3, seed + TEMP_SEED_OFFSET)
    return np.clip((raw - 0.22) / 0.58, 0.0, 1.0)


def can_biomes_touch(b1, b2):
    """Return True if biomes b1 and b2 are compatible to generate adjacent to each other.
    
    Checks both explicit touching/adjacent_to declarations and temperature range compatibility.
    """
    if b1.id == b2.id:
        return True
    if b1.touching is not None:
        b2_ids = {b2.id, getattr(b2, "variant_of", None)}
        if not (b2_ids & set(b1.touching)):
            return False
    if b2.touching is not None:
        b1_ids = {b1.id, getattr(b1, "variant_of", None)}
        if not (b1_ids & set(b2.touching)):
            return False
    if b1.temperature is not None and b2.temperature is not None:
        t1_min, t1_max = b1.temperature
        t2_min, t2_max = b2.temperature
        if t1_max < t2_min or t2_max < t1_min:
            return False
    return True


class Biome:
    def __init__(
        self,
        biome_id,
        surface,
        soil,
        soil_depth,
        tree_chance,
        ceiling,
        scale,
        octaves,
        seed_offset,
        trees,
        source,
        decorations=(),
        height_offset=0.0,
        height_scale=1.0,
        cliff=False,
        cliff_step=0.0,
        blend=None,
        name=None,
        grass_color=None,
        foliage_color=None,
        colors=None,
        inland=None,
        transition=None,
        transition_ceiling=None,
        transition_width=None,
        floor=None,
        floor_detail=None,
        curve="smoothstep",
        min_size=0.0,
        valid_spawn=None,
        variant_of=None,
        variant_noise=None,
        coast=None,
        variants=(),
        subsoil=None,
        subsoil_depth=0.0,
        temperature=None,
        touching=None,
        rainfall=None,
        island=None,
        precipitation="rain",
        priority=0,
    ):
        self.id = biome_id
        self.name = str(name or biome_id.replace("_", " ").title())
        self.surface = surface
        self.soil = soil
        self.soil_depth = soil_depth
        self.tree_chance = tree_chance
        self.ceiling = ceiling
        self.scale = scale
        self.octaves = octaves
        self.seed_offset = seed_offset
        self.trees = trees
        self.source = source
        self.decorations = tuple(decorations)
        self.height_offset = float(height_offset)
        self.height_scale = float(height_scale)
        self.cliff = bool(cliff)
        self.cliff_step = float(cliff_step)
        self.transition = dict(transition or {})
        self.min_size = float(min_size)
        self.valid_spawn = True if valid_spawn is None else bool(valid_spawn)
        self.variant_of = variant_of
        self.variant_noise = dict(variant_noise or {})
        self.coast = dict(coast or {})
        self.variants = tuple(variants)
        self.subsoil = subsoil
        self.subsoil_depth = float(subsoil_depth)
        self.temperature = tuple(temperature) if temperature is not None else None
        self.touching = tuple(touching) if touching is not None else None
        self.rainfall = None if rainfall is None else float(rainfall)
        self.precipitation = str(precipitation or "rain")
        self.island = dict(island) if island else None
        self.priority = int(priority)

        trans_blend = self.transition.get("blend")
        actual_blend = blend if blend is not None else trans_blend
        self.blend = float(actual_blend) if actual_blend is not None else (0.012 if self.cliff else 0.08)

        if inland is not None:
            self.inland = bool(inland)
        elif "inland" in self.transition:
            self.inland = bool(self.transition["inland"])
        else:
            self.inland = not (biome_id in ("ocean", "beach"))

        tc = transition_ceiling if transition_ceiling is not None else self.transition.get("ceiling")
        self.transition_ceiling = float(tc) if tc is not None else None

        tw = transition_width if transition_width is not None else self.transition.get("width")
        self.transition_width = float(tw) if tw is not None else None

        fl = floor if floor is not None else self.transition.get("floor")
        self.floor = float(fl) if fl is not None else None

        fd = floor_detail if floor_detail is not None else self.transition.get("floor_detail")
        self.floor_detail = float(fd) if fd is not None else None

        c_name = curve if curve != "smoothstep" else (self.transition.get("curve") or "smoothstep")
        self.curve = str(c_name).lower()

        self.grass_color = parse_color(grass_color, default=(0.51, 0.72, 0.29))
        self.foliage_color = parse_color(foliage_color, default=self.grass_color)
        self.colors = dict(colors or {})
        self.colors["grass"] = self.grass_color
        self.colors["foliage"] = self.foliage_color

    def get_color(self, tint_type="grass"):
        return self.colors.get(tint_type, self.grass_color)

    def coast_noise_params(self):
        noise = self.coast.get("noise", {})
        return {
            "scale": float(noise.get("scale", 0.018)),
            "octaves": int(noise.get("octaves", 3)),
            "seed_offset": int(noise.get("seed_offset", 7331)),
            "offset": tuple(noise.get("offset", (7.3, -11.9))),
        }

    def _variant_value(self, x, z, seed):
        cfg = self.variant_noise
        scale = float(cfg.get("scale", 0.018))
        octaves = int(cfg.get("octaves", 3))
        seed_offset = int(cfg.get("seed_offset", 7331))
        offset = cfg.get("offset", (7.3, -11.9))
        ox, oz = float(offset[0]), float(offset[1])
        return fbm(x * scale + ox, z * scale + oz, octaves, seed + seed_offset)

    def variant_noise_grid(self, x, z, seed):
        cfg = self.variant_noise
        shape = np.broadcast(x, z).shape
        if not cfg:
            return np.zeros(shape, dtype=np.float64)
        scale = float(cfg.get("scale", 0.018))
        octaves = int(cfg.get("octaves", 3))
        seed_offset = int(cfg.get("seed_offset", 7331))
        offset = cfg.get("offset", (7.3, -11.9))
        ox, oz = float(offset[0]), float(offset[1])
        return fbm_grid(x * scale + ox, z * scale + oz, octaves, seed + seed_offset)

    def matches_temperature(self, temp):
        if self.temperature is None:
            return True
        min_t, max_t = self.temperature
        if max_t >= 1.0:
            return min_t <= temp <= 1.0001
        return min_t <= temp < max_t

    def temperature_mask_grid(self, temp_grid):
        if self.temperature is None:
            return np.ones(temp_grid.shape, dtype=bool)
        min_t, max_t = self.temperature
        if max_t >= 1.0:
            return (temp_grid >= min_t) & (temp_grid <= 1.0001)
        return (temp_grid >= min_t) & (temp_grid < max_t)

    def matches(self, x, z, seed):
        if self.temperature is not None:
            t = temperature_at(x, z, seed)
            if not self.matches_temperature(t):
                return False
        if not self.variant_noise:
            return self.temperature is not None
        value = self._variant_value(x, z, seed)
        threshold = float(self.variant_noise.get("threshold", 0.5))
        if bool(self.variant_noise.get("above", True)):
            return value >= threshold
        return value <= threshold

    def variant_mask_grid(self, x, z, seed, temp_grid=None, climate_grid=None):
        shape = np.broadcast(x, z).shape
        if self.temperature is not None:
            if temp_grid is None:
                temp_grid = temperature_grid(x, z, seed)
            temp_mask = self.temperature_mask_grid(temp_grid)
        else:
            temp_mask = np.ones(shape, dtype=bool)

        cfg = self.variant_noise
        if not cfg:
            if self.temperature is not None:
                return temp_mask
            return np.zeros(shape, dtype=bool)

        value = self.variant_noise_grid(x, z, seed)
        threshold = float(cfg.get("threshold", 0.5))
        if bool(cfg.get("above", True)):
            noise_mask = value >= threshold
        else:
            noise_mask = value <= threshold

        result = temp_mask & noise_mask
        # Island variants must be surrounded by the parent biome, not at a boundary.
        if self.island and climate_grid is not None:
            margin = 0.01
            result &= climate_grid < (self.parent_ceiling - margin)
        return result

    def variant_at(self, x, z, seed, climate=None):
        # Snow covers the whole cold region, including cells another variant would claim.
        # A higher priority then claims its mask before the remaining variants.
        for variant in _variant_order(self.variants):
            if not variant.matches(x, z, seed):
                continue
            # Island variants must be surrounded by the parent biome, not a boundary.
            if variant.island:
                if climate is None:
                    climate = climate_at(x, z, seed, biomes=[self])
                margin = 0.01
                if climate >= (self.ceiling - margin):
                    continue
            return variant
        return self


def parse_color(val, default=(0.51, 0.72, 0.29)):
    if val is None:
        return default
    if isinstance(val, (tuple, list)):
        if len(val) >= 3:
            r, g, b = float(val[0]), float(val[1]), float(val[2])
            if r > 1.0 or g > 1.0 or b > 1.0:
                r, g, b = r / 255.0, g / 255.0, b / 255.0
            return (r, g, b)
        return default
    if isinstance(val, int):
        return (((val >> 16) & 0xFF) / 255.0, ((val >> 8) & 0xFF) / 255.0, (val & 0xFF) / 255.0)
    if isinstance(val, str):
        s = val.strip().lstrip("#")
        if len(s) == 6:
            try:
                return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)
            except ValueError:
                pass
    return default


def load_biomes(folder=None, trees=None, decorations=None):
    root = Path(folder) if folder is not None else ASSETS / "biomes"
    if not root.is_dir():
        return ()
    catalog = {tree.id: tree for tree in (DECORATORS if trees is None else trees)}
    dec_catalog = {dec.id: dec for dec in (DECORATIONS if decorations is None else decorations)}
    biomes = []
    seen = set()
    for path in sorted(root.iterdir()):
        fields = _read_file(path)
        if fields is None:
            continue
        biome = biome_from_mapping(fields, path, catalog, dec_catalog)
        if biome.id in seen:
            raise ValueError(f"{path}: duplicate biome id {biome.id}")
        seen.add(biome.id)
        biomes.append(biome)
    if not biomes:
        return ()
    by_id = {biome.id: biome for biome in biomes}
    base = [biome for biome in biomes if biome.variant_of is None]
    variants = [biome for biome in biomes if biome.variant_of is not None]
    if not base:
        raise ValueError("at least one biome must not be a variant")
    for variant in variants:
        parent = by_id.get(variant.variant_of)
        if parent is None:
            raise ValueError(f"{variant.source}: unknown variant_of biome {variant.variant_of}")
        if parent.variant_of is not None:
            raise ValueError(f"{variant.source}: variant_of must point at a base biome")
        if not variant.variant_noise and variant.temperature is None:
            raise ValueError(f"{variant.source}: variant biomes need variant_noise or temperature")
        if variant.ceiling != parent.ceiling:
            raise ValueError(f"{variant.source}: variant ceiling must match {parent.id}")
        variant.parent_ceiling = parent.ceiling
        if (variant.scale, variant.octaves, variant.seed_offset) != (parent.scale, parent.octaves, parent.seed_offset):
            raise ValueError(f"{variant.source}: variants must share their parent's climate noise")
        if variant.temperature is None and parent.temperature is not None:
            variant.temperature = parent.temperature
        if variant.touching is None and parent.touching is not None:
            variant.touching = parent.touching
        if not variant.coast:
            variant.coast = dict(parent.coast)
        if variant.variant_noise:
            noise = dict(variant.variant_noise)
            uses_cliff = bool(noise.pop("coast_cliff", False))
            parent_noise = parent.coast.get("noise", {}) if parent.coast else {}
            defaults = {
                "scale": parent_noise.get("scale", 0.018),
                "octaves": parent_noise.get("octaves", 3),
                "seed_offset": parent_noise.get("seed_offset", 7331),
                "offset": parent_noise.get("offset", (7.3, -11.9)),
            }
            for key, value in defaults.items():
                noise.setdefault(key, value)
            if uses_cliff:
                cliff = parent.coast.get("cliff")
                if not cliff:
                    raise ValueError(f"{variant.source}: coast_cliff requires {parent.id} to define coast.cliff")
                # Match the boundary where the parent's smoothstep cliff factor
                # crosses 0.5 so surface and terrain agree.
                threshold = float(cliff.get("threshold", 0.42))
                blend = float(cliff.get("blend", 0.10))
                noise["threshold"] = threshold - 0.5 * blend
                noise["above"] = False
            variant.variant_noise = noise
        parent.variants = parent.variants + (variant,)
    for biome in base:
        biome.variants = tuple(sorted(biome.variants, key=lambda item: item.id))

    ordered = tuple(sorted(base, key=lambda biome: (biome.ceiling, biome.id)))
    first = ordered[0]
    for earlier, later in zip(ordered, ordered[1:]):
        if earlier.ceiling >= later.ceiling:
            raise ValueError(f"{later.source}: biome bands must climb")
    if ordered[-1].ceiling < 1:
        raise ValueError("the highest biome band must reach 1")
    for biome in ordered[1:]:
        if (biome.scale, biome.octaves, biome.seed_offset) != (first.scale, first.octaves, first.seed_offset):
            raise ValueError(f"{biome.source}: biomes must share one climate noise")
    return ordered


def _wild_crop_decorations(biome_id):
    """Wild crop plants whose crop file lists this biome."""
    from server.crop_data import wild_plants

    features = []
    for plant in wild_plants():
        if biome_id not in plant.biomes:
            continue
        features.append(
            DecorationFeature(
                plant.block,
                ((plant.block, 1.0),),
                chance=plant.chance,
                surfaces=plant.surfaces,
                seed_offset=plant.seed_offset,
                source=plant.block,
            )
        )
    return features


def biome_from_mapping(fields, source, trees, decorations=None):
    if not isinstance(fields, dict):
        raise ValueError(f"{source}: biome file must be an object")
    if decorations is None:
        decorations = {dec.id: dec for dec in DECORATIONS}
    biome_id = fields.get("id")
    if not isinstance(biome_id, str) or _ID.fullmatch(biome_id) is None:
        raise ValueError(f"{source}: biome id must be a lowercase name")
    surface = _block(fields.get("surface", "grass"), "surface", source)
    soil = _block(fields.get("soil", "dirt"), "soil", source)
    soil_depth = _whole(fields.get("soil_depth", 3), "soil_depth", source)
    tree_chance = _number(fields.get("tree_chance", 0), "tree_chance", source)
    ceiling = _number(fields["ceiling"], "ceiling", source) if "ceiling" in fields else None
    if ceiling is None:
        raise ValueError(f"{source}: ceiling must be a number")
    scale = _number(fields.get("scale", 0.006), "scale", source)
    octaves = _whole(fields.get("octaves", 2), "octaves", source)
    seed_offset = _whole(fields.get("seed_offset", 0), "seed_offset", source)
    names = fields.get("trees", [])
    if isinstance(names, str) or not isinstance(names, list) or any(not isinstance(name, str) for name in names):
        raise ValueError(f"{source}: trees must be a list of tree ids")
    resolved = []
    for name in names:
        if name not in trees:
            raise ValueError(f"{source}: unknown tree {name}")
        if name not in {tree.id for tree in resolved}:
            resolved.append(trees[name])
    if soil_depth < 1:
        raise ValueError(f"{source}: soil_depth must be at least 1")
    if not 0 <= tree_chance <= 1 or not 0 < ceiling <= 1:
        raise ValueError(f"{source}: tree_chance and ceiling must stay between 0 and 1")
    if scale <= 0 or octaves < 1 or octaves > 5:
        raise ValueError(f"{source}: climate noise must stay positive")

    raw_decs = fields.get("decorations", [])
    resolved_decs = []
    if isinstance(raw_decs, list):
        for item in raw_decs:
            if isinstance(item, str):
                if item not in decorations:
                    raise ValueError(f"{source}: unknown decoration {item}")
                resolved_decs.append(decorations[item])
            elif isinstance(item, dict):
                if "feature" in item or ("id" in item and item["id"] in decorations):
                    fid = item.get("feature") or item.get("id")
                    base_dec = decorations[fid]
                    dec_chance = _number(item.get("chance", base_dec.chance), "chance", source)
                    dec_surfaces = item.get("surfaces", base_dec.surfaces)
                    dec_seed_offset = _whole(item.get("seed_offset", base_dec.seed_offset), "seed_offset", source)
                    resolved_decs.append(
                        DecorationFeature(
                            base_dec.id,
                            base_dec.blocks,
                            chance=dec_chance,
                            surfaces=dec_surfaces,
                            seed_offset=dec_seed_offset,
                            source=f"{source}:{base_dec.id}",
                        )
                    )
                else:
                    if "id" not in item:
                        item = dict(item)
                        item["id"] = f"{biome_id}_dec_{len(resolved_decs)}"
                    resolved_decs.append(decoration_from_mapping(item, source))
            elif isinstance(item, DecorationFeature):
                resolved_decs.append(item)
            else:
                raise ValueError(f"{source}: decorations must be a list of decoration names or definitions")
    elif raw_decs:
        raise ValueError(f"{source}: decorations must be a list")

    height_offset = _number(fields.get("height_offset", 0.0), "height_offset", source)
    height_scale = _number(fields.get("height_scale", 1.0), "height_scale", source)
    cliff = bool(fields.get("cliff", False))
    cliff_step = _number(fields.get("cliff_step", 0.0), "cliff_step", source)
    blend = _number(fields["blend"], "blend", source) if "blend" in fields else None

    raw_subsoil = fields.get("subsoil")
    subsoil = _block(raw_subsoil, "subsoil", source) if raw_subsoil is not None else _block(soil, "soil", source)
    raw_subsoil_depth = fields.get("subsoil_depth")
    subsoil_depth = _whole(raw_subsoil_depth, "subsoil_depth", source) if raw_subsoil_depth is not None else 0
    if subsoil_depth < 0:
        raise ValueError(f"{source}: subsoil_depth must be non-negative")

    trans_map = fields.get("transition")
    if trans_map is not None and not isinstance(trans_map, dict):
        raise ValueError(f"{source}: transition must be an object")
    trans = dict(trans_map or {})

    inland_val = fields.get("inland") if "inland" in fields else trans.get("inland")
    trans_ceiling = fields.get("transition_ceiling") or trans.get("ceiling")
    trans_width = fields.get("transition_width") or trans.get("width")
    floor_val = fields.get("floor") or trans.get("floor")
    floor_detail_val = fields.get("floor_detail") or trans.get("floor_detail")
    curve_val = fields.get("curve") or trans.get("curve", "smoothstep")
    raw_min_size = fields.get("min_size", fields.get("min_biome_size", trans.get("min_size", 0.0)))
    min_size = _number(raw_min_size, "min_size", source) if raw_min_size is not None else 0.0
    if min_size < 0:
        raise ValueError(f"{source}: min_size must be non-negative")

    raw_valid_spawn = fields.get("valid_spawn", fields.get("can_spawn", fields.get("spawnable", None)))
    if raw_valid_spawn is not None and not isinstance(raw_valid_spawn, bool):
        raise ValueError(f"{source}: valid_spawn must be a boolean")

    variant_of = fields.get("variant_of")
    if variant_of is not None and (not isinstance(variant_of, str) or _ID.fullmatch(variant_of) is None):
        raise ValueError(f"{source}: variant_of must be a biome id")
    priority = _whole(fields.get("priority", 0), "priority", source)
    if priority < 0:
        raise ValueError(f"{source}: priority must be non-negative")

    raw_variant_noise = fields.get("variant_noise")
    if raw_variant_noise is not None and not isinstance(raw_variant_noise, dict):
        raise ValueError(f"{source}: variant_noise must be an object")
    variant_noise = dict(raw_variant_noise or {})
    island = _island(fields.get("island"), source)

    raw_coast = fields.get("coast")
    if raw_coast is not None and not isinstance(raw_coast, dict):
        raise ValueError(f"{source}: coast must be an object")
    coast = dict(raw_coast or {})

    if blend is None and "blend" in trans:
        blend = _number(trans["blend"], "blend", source)
    if not cliff and "cliff" in trans:
        cliff = bool(trans["cliff"])
    if cliff_step == 0.0 and ("step" in trans or "cliff_step" in trans):
        cliff_step = _number(trans.get("cliff_step") or trans.get("step"), "cliff_step", source)

    name = fields.get("name")
    grass_color = parse_color(fields.get("grass_color"), default=None)
    foliage_color = parse_color(fields.get("foliage_color"), default=grass_color)
    raw_colors = fields.get("colors")
    colors = {}
    if isinstance(raw_colors, dict):
        for k, v in raw_colors.items():
            colors[k] = parse_color(v)

    raw_temp = fields.get("temperature", fields.get("temp"))
    temperature = None
    if raw_temp is not None:
        if isinstance(raw_temp, (list, tuple)) and len(raw_temp) == 2:
            temperature = (_number(raw_temp[0], "temperature[0]", source), _number(raw_temp[1], "temperature[1]", source))
        elif isinstance(raw_temp, dict):
            min_t = _number(raw_temp.get("min", 0.0), "temperature.min", source)
            max_t = _number(raw_temp.get("max", 1.0), "temperature.max", source)
            temperature = (min_t, max_t)
        else:
            raise ValueError(f"{source}: temperature must be [min, max] or an object with min and max")

    raw_precip = fields.get("precipitation", "rain")
    if raw_precip not in ("rain", "snow"):
        raise ValueError(f"{source}: precipitation must be rain or snow")

    raw_rainfall = fields.get("rainfall")
    rainfall = None
    if raw_rainfall is not None:
        rainfall = _number(raw_rainfall, "rainfall", source)
        if rainfall < 0.0 or rainfall > 2.0:
            raise ValueError(f"{source}: rainfall must be between 0 and 2")

    raw_touching = fields.get("touching", fields.get("adjacent_to"))
    touching = None
    if raw_touching is not None:
        if isinstance(raw_touching, str):
            touching = (raw_touching,)
        elif isinstance(raw_touching, (list, tuple)):
            touching = tuple(str(x) for x in raw_touching)
        else:
            raise ValueError(f"{source}: touching must be a list of biome ids")

    resolved_decs.extend(_wild_crop_decorations(biome_id))

    return Biome(
        biome_id,
        surface,
        soil,
        soil_depth,
        tree_chance,
        ceiling,
        scale,
        octaves,
        seed_offset,
        tuple(resolved),
        str(source),
        decorations=tuple(resolved_decs),
        height_offset=height_offset,
        height_scale=height_scale,
        cliff=cliff,
        cliff_step=cliff_step,
        blend=blend,
        name=name,
        grass_color=grass_color,
        foliage_color=foliage_color,
        colors=colors,
        inland=inland_val,
        transition=trans,
        transition_ceiling=trans_ceiling,
        transition_width=trans_width,
        floor=floor_val,
        floor_detail=floor_detail_val,
        curve=curve_val,
        min_size=min_size,
        valid_spawn=raw_valid_spawn,
        variant_of=variant_of,
        variant_noise=variant_noise,
        coast=coast,
        subsoil=subsoil,
        subsoil_depth=subsoil_depth,
        temperature=temperature,
        touching=touching,
        rainfall=rainfall,
        island=island,
        precipitation=raw_precip,
        priority=priority,
    )


@functools.lru_cache(maxsize=64)
def _biome_climate_params(biomes_tuple):
    if not biomes_tuple:
        return 0.006, 0.0, (), ()
    b0 = biomes_tuple[0]
    s = float(b0.scale)
    c = tuple(float(b.ceiling) for b in biomes_tuple)
    pos_sizes = [float(getattr(b, "min_size", 0.0)) for b in biomes_tuple if getattr(b, "min_size", 0.0) > 0.0]
    if not pos_sizes:
        return s, 0.0, c, c

    g0 = 0.36
    n = len(biomes_tuple)
    dc = [c[0]] + [c[i] - c[i - 1] for i in range(1, n)]
    m = [max(0.0, float(getattr(b, "min_size", 0.0))) for b in biomes_tuple]

    if n >= 3:
        interior_span = max(1e-6, c[n - 2] - c[0])
        req = [max(dc[i], m[i] * g0 * s) for i in range(1, n - 1)]
        req_sum = sum(req)
        c0_eff = max(0.05, min(dc[0], 0.12))
        cn_eff = max(0.05, min(dc[n - 1], 0.10))
        stretch = max(
            1.0,
            req_sum / interior_span,
            (m[0] * g0 * s) / c0_eff,
            (m[n - 1] * g0 * s) / cn_eff,
        )
        r = [0.0] * n
        r[0] = c[0]
        cur = c[0]
        for idx, i in enumerate(range(1, n - 1)):
            cur += interior_span * (req[idx] / req_sum)
            r[i] = cur
        r[n - 1] = c[n - 1]
    elif n == 2:
        w0 = max(dc[0], m[0] * g0 * s)
        w1 = max(dc[1], m[1] * g0 * s)
        total_span = max(1e-6, c[1])
        stretch = max(1.0, (w0 + w1) / total_span)
        r = [total_span * (w0 / (w0 + w1)), c[1]]
    else:
        stretch = max(1.0, m[0] * g0 * s)
        r = [c[0]]

    s_eff = s / stretch
    d = min(14.0, 0.45 * (sum(pos_sizes) / len(pos_sizes)))
    return s_eff, d, tuple(r), c


def _remap_climate_scalar(val, r_tuple, c_tuple):
    if r_tuple == c_tuple:
        return val
    prev_r = 0.0
    prev_c = 0.0
    n = len(r_tuple)
    for i in range(n):
        ri = r_tuple[i]
        ci = c_tuple[i]
        if val <= ri or i == n - 1:
            span_r = max(1e-9, ri - prev_r)
            t = (val - prev_r) / span_r
            return prev_c + t * (ci - prev_c)
        prev_r = ri
        prev_c = ci
    return val


def _remap_climate_grid(grid, r_tuple, c_tuple):
    if r_tuple == c_tuple:
        return grid
    xp = (0.0,) + r_tuple
    fp = (0.0,) + c_tuple
    return np.interp(grid, xp, fp)


def _median3_scalar(a, b, c):
    if a > b:
        a, b = b, a
    if b > c:
        b = a if a > c else c
    return b


def _median3_grid(a, b, c):
    ab_min = np.minimum(a, b)
    ab_max = np.maximum(a, b)
    return np.maximum(ab_min, np.minimum(ab_max, c))


def climate_grid(x, z, seed, biomes):
    biomes_tuple = tuple(biomes)
    biome = biomes_tuple[0]
    s_eff, d, r_tuple, c_tuple = _biome_climate_params(biomes_tuple)
    f_seed = int(seed) + biome.seed_offset
    if d <= 0.0:
        raw = fbm_grid(x * s_eff, z * s_eff, biome.octaves, f_seed)
        return _remap_climate_grid(raw, r_tuple, c_tuple)

    c0 = fbm_grid(x * s_eff, z * s_eff, biome.octaves, f_seed)
    cx1 = fbm_grid((x - d) * s_eff, z * s_eff, biome.octaves, f_seed)
    cx2 = fbm_grid((x + d) * s_eff, z * s_eff, biome.octaves, f_seed)
    cz1 = fbm_grid(x * s_eff, (z - d) * s_eff, biome.octaves, f_seed)
    cz2 = fbm_grid(x * s_eff, (z + d) * s_eff, biome.octaves, f_seed)
    med_x = _median3_grid(cx1, c0, cx2)
    raw = _median3_grid(cz1, med_x, cz2)
    return _remap_climate_grid(raw, r_tuple, c_tuple)


@functools.lru_cache(maxsize=262144)
def _cached_climate_at(x, z, seed, biomes_tuple):
    biome = biomes_tuple[0]
    s_eff, d, r_tuple, c_tuple = _biome_climate_params(biomes_tuple)
    f_seed = seed + biome.seed_offset
    fx = float(x)
    fz = float(z)
    if d <= 0.0:
        raw = fbm(fx * s_eff, fz * s_eff, biome.octaves, f_seed)
        return _remap_climate_scalar(raw, r_tuple, c_tuple)

    c0 = fbm(fx * s_eff, fz * s_eff, biome.octaves, f_seed)
    cx1 = fbm((fx - d) * s_eff, fz * s_eff, biome.octaves, f_seed)
    cx2 = fbm((fx + d) * s_eff, fz * s_eff, biome.octaves, f_seed)
    cz1 = fbm(fx * s_eff, (fz - d) * s_eff, biome.octaves, f_seed)
    cz2 = fbm(fx * s_eff, (fz + d) * s_eff, biome.octaves, f_seed)
    med_x = _median3_scalar(cx1, c0, cx2)
    raw = _median3_scalar(cz1, med_x, cz2)
    return _remap_climate_scalar(raw, r_tuple, c_tuple)


def climate_at(x, z, seed, biomes):
    return _cached_climate_at(int(x), int(z), int(seed), tuple(biomes))


def biome_at(x, z, seed, biomes, y=None, underground_biomes=None):
    if y is not None and underground_biomes:
        from server.underground_biomes import underground_biome_at
        ub = underground_biome_at(x, y, z, seed, underground_biomes)
        if ub is not None:
            return ub
    if y is not None:
        from server.rivers import river_biome_at
        rb = river_biome_at(x, y, z, seed, biomes)
        if rb is not None:
            return rb
    return placed_biome(x, z, seed, biomes)


def pick_biome(sample, biomes):
    for biome in biomes:
        if sample <= biome.ceiling:
            return biome
    return biomes[-1]


def all_biomes(biomes):
    result = []
    for biome in biomes:
        result.append(biome)
        result.extend(biome.variants)
    return tuple(result)


def _variant_order(variants):
    """Snow wins first, then a higher priority, then the remaining variants by id."""
    return sorted(
        variants,
        key=lambda variant: (
            getattr(variant, "precipitation", "rain") != "snow",
            -int(getattr(variant, "priority", 0) or 0),
            variant.id,
        ),
    )


def _parent_id(biome):
    return biome.variant_of or biome.id


def _warm_variant(biome):
    temperature = biome.temperature
    return temperature is not None and temperature[0] >= 0.5


def _bridge_targets(biomes):
    """Cross-band targets and the climate line where plains and forest meet."""
    cold = arctic = redwood = spruce = birch = None
    savanna = desert = savanna_hills = desert_hills = None
    forest_base = pine_base = None
    plains_ceiling = highland_ceiling = None
    for biome in biomes:
        if biome.id == "plains":
            plains_ceiling = biome.ceiling
            for variant in biome.variants:
                if variant.id == "cold_plains":
                    cold = variant
                elif variant.id == "savanna":
                    savanna = variant
                elif variant.id == "desert":
                    desert = variant
        elif biome.id == "highland_plains":
            highland_ceiling = biome.ceiling
            for variant in biome.variants:
                if variant.id == "savanna_hills":
                    savanna_hills = variant
                elif variant.id == "desert_hills":
                    desert_hills = variant
        elif biome.id == "forest":
            forest_base = biome
            for variant in biome.variants:
                if variant.id == "arctic_forest":
                    arctic = variant
                elif variant.id == "redwood_forest":
                    redwood = variant
                elif variant.id == "spruce_forest":
                    spruce = variant
                elif variant.id == "birch_forest":
                    birch = variant
        elif biome.id == "pine_forest":
            pine_base = biome
    midpoint = None
    if plains_ceiling is not None and highland_ceiling is not None:
        midpoint = (plains_ceiling + highland_ceiling) * 0.5
    return (
        cold,
        arctic,
        redwood,
        spruce,
        birch,
        savanna,
        desert,
        savanna_hills,
        desert_hills,
        forest_base,
        pine_base,
        midpoint,
    )


def _bridge_point(x, z, seed, biomes, chosen, sample):
    """Join warm, snow, and wooded regions across adjacent climate bands."""
    (
        cold,
        arctic,
        redwood,
        spruce,
        birch,
        savanna,
        desert,
        savanna_hills,
        desert_hills,
        forest_base,
        pine_base,
        midpoint,
    ) = _bridge_targets(biomes)
    parent = _parent_id(chosen)
    broad_region = (
        cold is not None
        and bool(cold.variant_noise)
        and cold._variant_value(x, z, seed) >= float(cold.variant_noise.get("threshold", 0.5))
    )

    if parent == "lowland_plains" or (
        parent == "highland_plains" and broad_region and midpoint is not None and sample <= midpoint
    ):
        if desert is not None and desert.matches(x, z, seed):
            return desert
        if savanna is not None and savanna.matches(x, z, seed):
            return savanna

    if parent in ("forest", "pine_forest"):
        if broad_region:
            if desert_hills is not None and desert_hills.matches(x, z, seed):
                return desert_hills
            if savanna_hills is not None and savanna_hills.matches(x, z, seed):
                return savanna_hills
        elif chosen.id == "forest" and pine_base is not None and spruce is not None and spruce.variant_noise:
            if spruce._variant_value(x, z, seed) <= float(spruce.variant_noise.get("threshold", 0.48)):
                return pine_base
        elif chosen.id == "pine_forest" and forest_base is not None and birch is not None and birch.variant_noise:
            if birch._variant_value(x, z, seed) >= float(birch.variant_noise.get("threshold", 0.48)):
                return forest_base

    if cold is not None and arctic is not None and midpoint is not None and not _warm_variant(chosen):
        if parent in ("lowland_plains", "highland_plains") and cold.matches(x, z, seed):
            if parent == "lowland_plains" or sample <= midpoint:
                return cold
            return arctic

    if parent == "pine_forest":
        if redwood is not None and redwood.matches(x, z, seed):
            return redwood
        if arctic is not None and arctic.matches(x, z, seed):
            return arctic
        if spruce is not None and spruce.matches(x, z, seed):
            return spruce

    return chosen


def placed_biome(x, z, seed, biomes, sample=None):
    """Surface biome, including snow and redwood regions that cross a climate band."""
    if sample is None:
        sample = climate_at(x, z, seed, biomes)
    chosen = pick_biome(sample, biomes).variant_at(x, z, seed, climate=sample)
    return _bridge_point(x, z, seed, biomes, chosen, sample)


def biome_index_grid(x, z, seed, biomes):
    """Return a grid of indices into ``all_biomes(biomes)`` for each coordinate."""
    biomes = tuple(biomes)
    catalog = all_biomes(biomes)
    index_by_id = {biome.id: index for index, biome in enumerate(catalog)}
    climate = climate_grid(x, z, seed, biomes)
    # Every temperature-gated variant used to rebuild this same field.
    temp_grid = None
    if any(variant.temperature is not None for biome in biomes for variant in biome.variants):
        temp_grid = temperature_grid(x, z, seed)
    grid = np.full(climate.shape, index_by_id[biomes[-1].id], dtype=np.int16)
    assigned = np.zeros(climate.shape, dtype=bool)
    for biome in biomes:
        mask = (climate <= biome.ceiling) & ~assigned
        grid[mask] = index_by_id[biome.id]
        assigned |= mask
    for base in biomes:
        base_index = index_by_id[base.id]
        ordinary = [
            variant
            for variant in _variant_order(base.variants)
            if getattr(variant, "precipitation", "rain") != "snow"
        ]
        snowed = [variant for variant in base.variants if getattr(variant, "precipitation", "rain") == "snow"]
        for variant in ordinary:
            mask = (grid == base_index) & variant.variant_mask_grid(x, z, seed, temp_grid, climate_grid=climate)
            grid[mask] = index_by_id[variant.id]
        if not snowed:
            continue
        owned = grid == base_index
        for variant in base.variants:
            owned |= grid == index_by_id[variant.id]
        for variant in snowed:
            mask = owned & variant.variant_mask_grid(x, z, seed, temp_grid, climate_grid=climate)
            grid[mask] = index_by_id[variant.id]
            owned &= ~mask
    _bridge_grid(grid, catalog, index_by_id, x, z, seed, biomes, climate, temp_grid)
    return grid, catalog


def _bridge_grid(grid, catalog, index_by_id, x, z, seed, biomes, climate, temp_grid=None):
    """Same cross-band join as ``placed_biome``, for a whole chunk."""
    (
        cold,
        arctic,
        redwood,
        spruce,
        birch,
        savanna,
        desert,
        savanna_hills,
        desert_hills,
        forest_base,
        pine_base,
        midpoint,
    ) = _bridge_targets(biomes)

    broad_mask = (
        cold.variant_noise_grid(x, z, seed) >= float(cold.variant_noise.get("threshold", 0.5))
        if (cold is not None and cold.variant_noise)
        else np.zeros(climate.shape, dtype=bool)
    )
    lowland_all = [index_by_id[biome.id] for biome in catalog if _parent_id(biome) == "lowland_plains"]
    highland_all = [index_by_id[biome.id] for biome in catalog if _parent_id(biome) == "highland_plains"]
    forest_all = [index_by_id[biome.id] for biome in catalog if _parent_id(biome) == "forest"]
    pine_all = [index_by_id[biome.id] for biome in catalog if _parent_id(biome) == "pine_forest"]

    warm_low = np.isin(grid, lowland_all) if lowland_all else np.zeros(climate.shape, dtype=bool)
    if highland_all and midpoint is not None:
        warm_low = warm_low | (np.isin(grid, highland_all) & broad_mask & (climate <= midpoint))
    if np.any(warm_low):
        if desert is not None:
            grid[warm_low & desert.variant_mask_grid(x, z, seed, temp_grid, climate_grid=climate)] = index_by_id[desert.id]
        if savanna is not None:
            grid[warm_low & savanna.variant_mask_grid(x, z, seed, temp_grid, climate_grid=climate)] = index_by_id[savanna.id]

    if forest_all or pine_all:
        warm_high = np.isin(grid, forest_all + pine_all) & broad_mask
        if np.any(warm_high):
            if desert_hills is not None:
                grid[warm_high & desert_hills.variant_mask_grid(x, z, seed, temp_grid, climate_grid=climate)] = index_by_id[desert_hills.id]
            if savanna_hills is not None:
                grid[warm_high & savanna_hills.variant_mask_grid(x, z, seed, temp_grid, climate_grid=climate)] = index_by_id[savanna_hills.id]
        if pine_base is not None and spruce is not None and spruce.variant_noise and "forest" in index_by_id:
            rem_forest = (grid == index_by_id["forest"]) & ~broad_mask
            if np.any(rem_forest):
                sp_mask = spruce.variant_noise_grid(x, z, seed) <= float(spruce.variant_noise.get("threshold", 0.48))
                grid[rem_forest & sp_mask] = index_by_id[pine_base.id]
        if forest_base is not None and birch is not None and birch.variant_noise and "pine_forest" in index_by_id:
            rem_pine = (grid == index_by_id["pine_forest"]) & ~broad_mask
            if np.any(rem_pine):
                bi_mask = birch.variant_noise_grid(x, z, seed) >= float(birch.variant_noise.get("threshold", 0.48))
                grid[rem_pine & bi_mask] = index_by_id[forest_base.id]

    if cold is not None and arctic is not None and midpoint is not None:
        snow = cold.variant_mask_grid(x, z, seed, temp_grid, climate_grid=climate)
        lowland = []
        highland = []
        for biome in catalog:
            if _warm_variant(biome):
                continue
            parent = _parent_id(biome)
            if parent == "lowland_plains":
                lowland.append(index_by_id[biome.id])
            elif parent == "highland_plains":
                highland.append(index_by_id[biome.id])
        if lowland:
            grid[np.isin(grid, lowland) & snow] = index_by_id[cold.id]
        if highland:
            host = np.isin(grid, highland) & snow
            grid[host & (climate <= midpoint)] = index_by_id[cold.id]
            grid[host & (climate > midpoint)] = index_by_id[arctic.id]

    if pine_all:
        in_pine = np.isin(grid, pine_all)
        if spruce is not None:
            grid[in_pine & spruce.variant_mask_grid(x, z, seed, temp_grid, climate_grid=climate)] = index_by_id[spruce.id]
        if arctic is not None:
            grid[in_pine & arctic.variant_mask_grid(x, z, seed, temp_grid, climate_grid=climate)] = index_by_id[arctic.id]
        if redwood is not None:
            grid[in_pine & redwood.variant_mask_grid(x, z, seed, temp_grid, climate_grid=climate)] = index_by_id[redwood.id]


def _island(raw, source):
    """Land that rises out of a parent ocean band. Absent means no lift."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: island must be an object")
    shore = _number(raw.get("shore", 0.05), "island.shore", source)
    core = _number(raw.get("core", 0.08), "island.core", source)
    crest = _number(raw.get("crest", 2), "island.crest", source)
    rise = _number(raw.get("rise", 0), "island.rise", source)
    edge = raw.get("edge")
    fade = raw.get("fade")
    if shore < 0 or core <= 0 or crest < 0 or rise < 0:
        raise ValueError(f"{source}: island sizes must stay positive")
    island = {"shore": shore, "core": core, "crest": crest, "rise": rise}
    if edge is not None:
        island["edge"] = _number(edge, "island.edge", source)
    relief = raw.get("relief")
    if relief is not None:
        island["relief"] = _number(relief, "island.relief", source)
        if island["relief"] < 0:
            raise ValueError(f"{source}: island.relief must stay positive")
    relief_scale = raw.get("relief_scale")
    if relief_scale is not None:
        island["relief_scale"] = _number(relief_scale, "island.relief_scale", source)
        if island["relief_scale"] <= 0:
            raise ValueError(f"{source}: island.relief_scale must stay positive")
    if fade is not None:
        island["fade"] = _number(fade, "island.fade", source)
        if island["fade"] <= 0:
            raise ValueError(f"{source}: island.fade must stay positive")
    beach = _island_beach(raw.get("beach"), source)
    if beach is not None:
        island["beach"] = beach
    return island


def _island_beach(raw, source):
    """Sand ring on the low part of an island. Absent means the whole island uses its surface."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: island.beach must be an object")
    surface = _block(raw.get("surface"), "beach.surface", source)
    soil = _block(raw.get("soil", surface), "beach.soil", source)
    subsoil = _block(raw.get("subsoil", soil), "beach.subsoil", source)
    soil_depth = _whole(raw.get("soil_depth", 3), "beach.soil_depth", source)
    subsoil_depth = _whole(raw.get("subsoil_depth", 3), "beach.subsoil_depth", source)
    margin = _whole(raw.get("margin", 1), "beach.margin", source)
    if soil_depth < 1 or subsoil_depth < 0 or margin < 0:
        raise ValueError(f"{source}: beach depths must stay positive")
    return {
        "surface": surface,
        "soil": soil,
        "subsoil": subsoil,
        "soil_depth": soil_depth,
        "subsoil_depth": subsoil_depth,
        "margin": margin,
    }


def _read_file(path):
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix == ".lua":
        return load_table(path)
    return None


def _block(value, name, source):
    if not isinstance(value, str) or value not in BLOCKS:
        raise ValueError(f"{source}: {name} must be a block")
    return value


def _whole(value, name, source):
    number = _number(value, name, source)
    if int(number) != number:
        raise ValueError(f"{source}: {name} must be a whole number")
    return int(number)


def _number(value, name, source):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{source}: {name} must be a number")
    return float(value)


BIOMES = load_biomes()
