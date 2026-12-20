# Block Game - Asset Creation Guide (JSON & Lua)

Block Game features a data-driven content pipeline. Assets can be defined using standard **JSON** files or lightweight **Lua** scripts.

The Lua loader uses native C bindings (`liblua.so.5.5` via ctypes) to execute and extract table definitions directly into game dictionaries and lists.

---

## 1. Dual Format Support: JSON vs Lua

Any file in the asset directories can be authored either in `.json` or `.lua`:

| Format | File Extension | Syntax Style | Advantages |
| :--- | :--- | :--- | :--- |
| **JSON** | `.json` | Standard JSON object `{ ... }` | Strict schemas, ubiquitous tooling |
| **Lua** | `.lua` | `return { ... }` table | Inline math, comments, flexible syntax |

### Lua File Rule
A `.lua` file must return a single top-level table:
```lua
return {
  id = "my_asset",
  property = 123,
  tags = { "tag1", "tag2" },
}
```

---

## 2. Biomes (`assets/biomes/`)

Defines climate noise thresholds, terrain heights, surface/subsurface layers, trees, decorations, and grass colors.

### Fields
- `id` (string, required): Lowercase identifier matching filename.
- `ceiling` (float, required): Climate noise threshold (between 0.0 and 1.0). Biome bands climb in ascending order.
- `surface` (string): Block ID for surface layer (default `"grass"`).
- `soil` (string): Block ID for subsurface layers (default `"dirt"`). For sandy beaches this is `sand`, with `sandstone` below via `subsoil`.
- `soil_depth` (int): Number of soil layers below surface (default `3`).
- `subsoil` (string, optional): Block ID for deeper subsurface layers below the soil layers (default: the `soil` block itself).
- `subsoil_depth` (int, optional): Number of subsoil layers below the soil layers (default `0`). Sandy beaches use `sandstone` here.
- `scale` (float): Climate noise scale (must match across all biomes, typically `0.006`).
- `octaves` (int): Climate noise octaves (typically `2`).
- `seed_offset` (int): Offset added to world seed (typically `90`).
- `tree_chance` (float): Probability per surface block to spawn a tree (0.0 to 1.0).
- `trees` (list of strings): Tree IDs available in this biome (e.g. `["oak", "pine"]`).
- `decorations` (list): Decoration features or IDs (e.g. `["tall_grass", "fern", "rose"]`).
- `grass_color` (string or array): Hex color (`"#83b749"`) or `[r, g, b]` (0-255 or 0-1) for grass tinting.
- `rainfall` (float, optional): How much moisture this biome feeds the clouds, from 0 to 2. Omitted biomes use `1`. Deserts sit near 0 and oceans above 1. The weather process reads this. See `docs/MULTIPLAYER.md` for where that process runs.
- `height_offset` (float, optional): Added terrain elevation offset.
- `height_scale` (float, optional): Multiplier on terrain elevation noise.
- `cliff` (bool, optional): Enable cliff edge terrace effects.
- `cliff_step` (float, optional): Height step per cliff terrace.
- `variant_of` (string, optional): Turns this biome into a variant of another base biome. Variants share their parent's climate band and are selected by `variant_noise` instead. `ceiling`, `scale`, `octaves`, and `seed_offset` must match the parent.
- `variant_noise` (object, optional, required for variants): Noise used to choose where the variant appears within its parent's band.
  - `threshold` (float): Noise value at which the variant takes over (default `0.5`).
  - `above` (bool): Select where noise is `>= threshold` (default `true`), or `<= threshold` when `false`.
  - `scale` (float): Noise scale (defaults to the parent's `coast.noise.scale`, typically `0.018`).
  - `octaves` (int): Noise octaves (default `3`).
  - `seed_offset` (int): Offset added to the world seed (default `7331`).
  - `offset` (array of two floats): X/Z noise offset (default `[7.3, -11.9]`).
- `coast` (object, optional): Coastal shaping for non-inland biomes. Only biomes that define (or inherit) `coast` are treated as coastline.
  - `noise` (object): Low-frequency coastline noise. Accepts `scale`, `octaves`, `seed_offset`, and `offset` (same defaults as `variant_noise`).
  - `cliff` (object, optional): Rocky cliff headlands where the coast noise is below `threshold`.
    - `threshold` (float): Coast noise value below which cliffs appear (default `0.42`).
    - `blend` (float): Softness of the cliff transition (default `0.10`).
    - `power` (float): Steepness of the coastal profile (default `4.0`).
    - `uplift` (float): How far cliffs rise above the normal shelf (default `7.0`).
  - Cliff headland materials (`surface` / `soil`) live on the cliff biome variant, e.g. `cliff_beach.json`.

Biome variants do not appear in the top-level biome list. They are resolved per coordinate alongside their parent, so a gravel beach can share the beach climate band while replacing its surface and soil.

### Example: JSON (`plains.json`)
```json
{
  "id": "plains",
  "surface": "grass",
  "soil": "dirt",
  "soil_depth": 3,
  "scale": 0.006,
  "octaves": 2,
  "seed_offset": 90,
  "ceiling": 0.54,
  "tree_chance": 0.0022,
  "height_offset": 0,
  "height_scale": 1.0,
  "cliff": false,
  "trees": ["oak", "shrub"],
  "decorations": ["tall_grass", "dandelion", "rose"],
  "grass_color": "#83b749"
}
```

### Example: Lua (`forest.lua`)
```lua
return {
  id = "forest",
  surface = "grass",
  soil = "dirt",
  soil_depth = 3,
  scale = 0.006,
  octaves = 2,
  seed_offset = 90,
  ceiling = 0.64,
  tree_chance = 0.014,
  height_offset = 2,
  height_scale = 1.0,
  cliff = false,
  trees = { "oak", "fancy_oak", "tall_oak" },
  decorations = { "tall_grass", "fern", "dandelion", "rose" },
  grass_color = "#5da73b",
}
```

### Example: Variant (`gravel_beach.json`)
```json
{
  "id": "gravel_beach",
  "surface": "gravel",
  "soil": "gravel",
  "soil_depth": 3,
  "scale": 0.006,
  "octaves": 2,
  "seed_offset": 90,
  "ceiling": 0.36,
  "inland": false,
  "valid_spawn": false,
  "variant_of": "beach",
  "variant_noise": {
    "threshold": 0.60,
    "above": true
  },
  "tree_chance": 0.0,
  "trees": [],
  "grass_color": "#a7cf5b"
}
```

### Example: Variant (`cliff_beach.json`)
```json
{
  "id": "cliff_beach",
  "surface": "stone",
  "soil": "stone",
  "soil_depth": 3,
  "scale": 0.006,
  "octaves": 2,
  "seed_offset": 90,
  "ceiling": 0.36,
  "inland": false,
  "valid_spawn": false,
  "variant_of": "beach",
  "variant_noise": {
    "coast_cliff": true
  },
  "tree_chance": 0.0,
  "trees": [],
  "grass_color": "#a7cf5b"
}
```

The matching base biome can also describe coastline shape, such as the cliffs in `beach.json`:

```json
"coast": {
  "noise": { "scale": 0.018, "octaves": 3, "seed_offset": 7331, "offset": [7.3, -11.9] },
  "cliff": {
    "threshold": 0.42,
    "blend": 0.10,
    "power": 4.0,
    "uplift": 7.0
  }
}
```

Cliff headland materials are defined on the cliff biome variant (`surface` / `soil` above), while the base biome only describes the terrain profile.

---

## 3. Blocks (`assets/blocks/`)

Defines 3D blocks, hitboxes, models, hardness, and visual characteristics.

### Fields
- `id` (string, required): Unique block identifier.
- `lang` (string): Localization key (e.g. `"block.grass"`).
- `tab` (string or array): Creative inventory tabs (`"building"`, `"natural"`, etc.).
- `model` (string): Model file name in `assets/models/` (`"cube"`, `"cross"`, `"orientable"`).
- `solid` (bool): Whether entities collide with the block (default `true`).
- `render` (string): `"opaque"` (default) or `"cutout"` (alpha cutout for plants/leaves).
- `opacity` (float): Light opacity factor (1.0 = solid shadow, 0.0 = fully transparent).
- `hardness` (float): Break time multiplier (0.0 = instant, e.g. tall grass).
- `tool` (string): Effective harvest tool (`"shovel"`, `"pickaxe"`, `"axe"`, `"none"`).
- `mining_level` (int): Required tool tier (0 = hand/wood, 1 = stone, 2 = iron).
- `station` (string, optional): Workstation this block opens. `"crafting_table"`, `"furnace"`, `"stonecutter"`, `"mortar"`, or a storage grid (`"chest"`, `"storage"`, or `"container"`).
- `slots` (int, optional): Inventory size for storage stations. Defaults to `27`. Wood chests use `15`.
- `recipe_types` (string or array, optional): Recipe types a furnace/table station accepts. Furnaces default to `"smelting"`; ovens set `["cooking"]`.
- `loot_table` (string): Loot table path (relative to `assets/loot/`).
- `tint` (string, optional): Set to `"grass"` to receive biome grass coloring.
- `light` / `emission` (int, list, or dict): Light emission levels:
  - Int `14` (emits white RGB blocklight 14).
  - Dict `{"r": 15, "g": 10, "b": 4, "uv": 2, "ir": 14}`.
- `properties` (dict): Additional runtime attributes:
  - `"rotation"`: `"axis"` (log rotation) or `"horizontal"` (furnace facing).
  - `"decayable"`: `true` (natural leaves decaying when unsupported).
  - `"plant"`: `true` (plant block requiring ground support).
  - `"fluid_breakable"`: `true` (washed away when hit by water).
- `textures` (dict): Texture mapping keys to files in `assets/textures/`:
  - Cube: `{"top": "...", "side": "...", "bottom": "..."}` or `{"all": "..."}`.
  - Cross: `{"cross": "..."}`.
  - Orientable: `{"top": "...", "bottom": "...", "front": "...", "side": "..."}`.
- `type` (string, optional): `"slab"` to register half-height slab variants (e.g. `sandstone_slab` generates `sandstone_slab_top` and waterlogged halves).
- `gravity` (bool): Whether the block falls as a falling entity (default `false`).

### Example (`sandstone.json`)
```json
{
  "id": "sandstone",
  "lang": "block.sandstone",
  "tab": "natural",
  "model": "cube",
  "hardness": 0.5,
  "tool": "shovel",
  "mining_level": 0,
  "loot_table": "blocks/sandstone",
  "gravity": false,
  "textures": {"top": "sandstone", "side": "sandstone", "bottom": "sandstone"}
}
```

### Example Storage Container (`oak_chest.json`)

Any block with `station` set to `"chest"`, `"storage"`, or `"container"` is a
custom storage box. Contents persist in `chests.json`. The built-in wood chests
are 15 slots and craft from that wood's planks; the iron-banded `chest` is 27
slots.

```json
{
  "id": "oak_chest",
  "lang": "block.oak_chest",
  "station": "chest",
  "slots": 15,
  "tab": "building",
  "model": "orientable",
  "hardness": 2.5,
  "tool": "axe",
  "mining_level": 0,
  "sound": "wood",
  "loot_table": "blocks/oak_chest",
  "properties": {"rotation": "horizontal"},
  "textures": {
    "top": "oak_chest_top",
    "bottom": "oak_chest_top",
    "side": "oak_chest_side",
    "front": "oak_chest_front"
  }
}
```

A 9-slot crate is the same shape with `"station": "container"` and `"slots": 9`.

### Example Slab (`sandstone_slab.json`)
```json
{
  "id": "sandstone_slab",
  "lang": "block.sandstone_slab",
  "type": "slab",
  "tab": ["building"],
  "model": "slab",
  "hardness": 1.0,
  "tool": "axe",
  "mining_level": 0,
  "loot_table": "blocks/sandstone_slab",
  "textures": {"top": "sandstone", "side": "sandstone", "bottom": "sandstone"}
}
```

### Example (`smooth_sandstone.json`)
```json
{
  "id": "smooth_sandstone",
  "lang": "block.smooth_sandstone",
  "tab": "building",
  "model": "cube",
  "hardness": 0.6,
  "tool": "pickaxe",
  "mining_level": 1,
  "loot_table": "blocks/smooth_sandstone",
  "gravity": false,
  "textures": {"top": "smooth_sandstone", "side": "smooth_sandstone", "bottom": "smooth_sandstone"}
}
```

### Example (`muddy_grass.json`)
```json
{
  "id": "muddy_grass",
  "lang": "block.muddy_grass",
  "tab": "natural",
  "model": "cube",
  "solid": true,
  "soil": true,
  "hardness": 0.6,
  "tool": "shovel",
  "mining_level": 0,
  "sound": "grass",
  "tint": "grass",
  "loot_table": "blocks/muddy_grass",
  "textures": {
    "top": "muddy_grass_top",
    "side": "muddy_grass_side",
    "bottom": "mud"
  }
}
```

---

## 4. Items (`assets/items/`)

Defines inventory items, hand models, and tool behaviors.

### Fields
- `id` (string, required): Unique item identifier.
- `lang` (string): Localization key (e.g. `"item.iron_pickaxe"`).
- `tab` (string or array): Creative tab category (`"tools"`, `"materials"`, etc.).
- `stack_size` (int): Max stack limit (default `64`, tools usually `1`).
- `tool_type` (string, optional): `"pickaxe"`, `"axe"`, `"shovel"`.
- `mining_level` (int, optional): Tool material tier.
- `mining_speed` (float, optional): Breaking speed multiplier.
- `attack_speed` (float, optional): Attacks per second while holding the item (default `1.0`). Both the client and the server drop clicks that come faster than this.
- `reach` (float, optional): Block targeting distance in blocks for the aim ray (default `6.0`).
- `attack_reach` (float, optional): Entity attack distance in blocks (default `3.5`). The server enforces this for melee attacks on mobs and players.
- `damage_type` (string, optional): Single combat type. Overrides the automatic type from the item's tool.
- `damage_types` (object or list, optional): Split the attack across types. Shares are fractions (0-1) or percents (0-100). The total is capped at 100% of `attack`. Leftover share is simply not dealt. Example: `{"slashing": 0.7, "piercing": 0.3}`.
- `durability` (int, optional): Uses before breaking.
- `food` (int, optional): Health points restored by the item when eaten (e.g. `4` for an apple). Defaults to `0` for inedible items. Items set their right-click action to `eat` to be edible.

### Example (`raw_iron.json`)
```json
{
  "id": "raw_iron",
  "lang": "item.raw_iron",
  "tab": "materials",
  "stack_size": 64
}
```

---

## 5. Item & Block Tags (`assets/tags/`)

Tags group multiple blocks or items together under a single `#tag_name` identifier for crafting, loot, and world generation.

- Block tags: `assets/tags/blocks/<tag>.json`
- Item tags: `assets/tags/items/<tag>.json`

### Fields
- `values` (list of strings): Block/Item IDs or parent tags prefixed with `#`.

### Example: Block Tag (`assets/tags/blocks/logs.json`)
```json
{
  "values": [
    "log",
    "log_x",
    "log_z"
  ]
}
```

---

## 6. Recipes (`assets/recipes/`)

Recipe JSON files can sit in `assets/recipes/` or in subfolders such as
`assets/recipes/stonecutter/` and `assets/recipes/crafting/`. The file name
must still match the recipe `id`.

Defines shaped crafting, shapeless crafting, furnace smelting, oven cooking,
stonecutter cuts, and block-hit reactions.

### A. Shaped Recipe
```json
{
  "type": "crafting_shaped",
  "pattern": [
    "XX",
    "XX"
  ],
  "key": {
    "X": "planks"
  },
  "result": {
    "id": "crafting_table",
    "count": 1
  }
}
```
*Ingredients can use tags like `"X": "#logs"`.*

Recipes that need extra items in a paired crafting table's catalyst slots
list them as `catalysts`. Each entry is its own slot. `"consume": true` uses
the items up; a bare name only has to be present (tools take damage unless
consumed). Stone pickaxes, axes, and hoes spend two leather strips this way.

```json
"catalysts": [
  {"item": "leather_strip", "count": 1, "consume": true},
  {"item": "leather_strip", "count": 1, "consume": true}
]
```

### B. Shapeless Recipe
```json
{
  "type": "crafting_shapeless",
  "ingredients": [
    "#logs"
  ],
  "result": {
    "id": "planks",
    "count": 4
  }
}
```

### C. Smelting Recipe
```json
{
  "type": "smelting",
  "ingredient": "copper_ore",
  "result": {
    "id": "copper_ingot",
    "count": 1
  },
  "cook_time": 10.0
}
```

Pit kiln conversions are separate from these recipes. They live in
`assets/pit_kiln/` and are described in [section 13](#13-pit-kilns).

### D. Cooking Recipe (Oven)

Cooking recipes only match stations whose `recipe_types` include `"cooking"`
(the oven). Wheat flour and rice flour each bake into a loaf.

```json
{
  "type": "cooking",
  "ingredient": "wheat_flour",
  "result": {
    "item": "bread",
    "count": 1
  },
  "cookingtime": 10.0,
  "experience": 0.1
}
```

### E. Stonecutter Recipe
```json
{
  "type": "stonecutter",
  "ingredient": "stone",
  "result": {
    "item": "stone_slab",
    "count": 2
  }
}
```
A stonecutter spends one input item and lists every matching cut in its selector. Slabs come out two at a time; stairs, walls, and full blocks come out one at a time.

### F. Block-Hit Recipe (In-World Right-Click / Strike)
```json
{
  "type": "block_hit",
  "block": "grass",
  "item": "water_bucket",
  "result_block": "muddy_grass",
  "result_item": "empty_bucket"
}
```

---

## 7. Trees (`assets/trees/`)

Defines procedural tree types, trunk heights, canopies, and branching.

### Fields
- `id` (string, required): Tree identifier.
- `trunk` (string): Trunk log block ID (default `"log"`).
- `leaves` (string): Foliage block ID (default `"leaves"`).
- `shape` (string): Foliage generator algorithm:
  - `"blob"`: Standard spherical canopy.
  - `"conifer"`: Tiered conical evergreen foliage.
  - `"tall"`: Compact elevated columnar canopy.
  - `"branching"`: Large canopy with extending diagonal branches.
  - `"shrub"`: Compact ground bush.
- `trunk_min` (int): Minimum trunk height.
- `trunk_max` (int): Maximum trunk height.
- `radius` (int): Foliage horizontal radius.
- `branch_chance` (float): Probability to generate branches (branching trees).
- `branch_count` (int): Maximum number of branches.
- `branch_length` (int): Length of angled branches.
- `valid_blocks` (list): Allowed soil blocks (supports tags like `"#soil"`).

### Example: Conifer / Pine (`pine.json`)
```json
{
  "id": "pine",
  "trunk": "log",
  "leaves": "leaves",
  "shape": "conifer",
  "trunk_min": 7,
  "trunk_max": 11,
  "radius": 2,
  "valid_blocks": ["#soil"]
}
```

### Saplings (`assets/saplings/`)
Saplings are placeable plant blocks that grow into a tree after a random delay. Each
sapling file lists the tree assets it may become:

- `id` (string, required): Unique sapling identifier.
- `block` (string): Block ID placed in the world (defaults to `id`).
- `trees` (list, required): Tree IDs from `assets/trees/` to choose from when growing.
- `min_time` / `max_time` (numbers): Growth delay in seconds (defaults to 900–1800,
  i.e. 15–30 minutes).

```json
{
  "id": "oak_sapling",
  "block": "oak_sapling",
  "trees": ["oak", "fancy_oak", "tall_oak"],
  "min_time": 900,
  "max_time": 1800
}
```

Saplings are placed like other plants: they require a soil block below and are washed
away by fluids. Leaf loot tables can drop their matching sapling with a `chance` entry.
Growth timers only advance while the sapling's chunk is loaded, so leaving the area
pauses growth instead of skipping it. Remaining timers are saved in the world folder
and restored when the world is loaded again.

---

## 8. Caves (`assets/caves/`) & Features (`assets/features/`)

Caves and environmental features generate during initial chunk creation.

### Example: Caverns in Lua (`assets/caves/caverns.lua`)
```lua
return {
  id = "caverns",
  scale_xz = 0.022,
  scale_y = 0.038,
  octaves = 2,
  threshold = 0.62,
  y_min = 4,
  y_max = 50,
  seed_offset = 2048,
}
```

### Example: Water Lake in Lua (`assets/features/water_lake.lua`)
```lua
return {
  id = "water_lake",
  chance = 0.002,
  radius_min = 4,
  radius_max = 8,
  depth_min = 2,
  depth_max = 4,
  fluid = "water",
  barrier = "clay",
  biomes = { "plains", "forest", "mountain_meadow" },
}
```

---

## 9. Loot Tables (`assets/loot/`)

Defines item drops when blocks are broken or entities are killed.

### Example: Leaves Decay Loot (`assets/loot/blocks/leaves.json`)
```json
{
  "type": "block",
  "pools": [
    {
      "rolls": 1,
      "entries": [
        {
          "type": "item",
          "name": "stick",
          "count": 1,
          "chance": 0.2
        }
      ]
    }
  ]
}
```

---

## 10. Fuels (`assets/fuels/`)

Defines burn durations for furnace smelting.

### Example (`coal.json`)
```json
{
  "item": "coal",
  "burn_time": 80.0
}
```

---

## 11. Ores (`assets/ores/`)

Defines subterranean ore vein placement.

### Example (`iron.json`)
```json
{
  "id": "iron",
  "block": "iron_ore",
  "host": "stone",
  "vein_size": 8,
  "veins_per_chunk": 12,
  "y_min": 4,
  "y_max": 64
}
```

---

## 12. Damage Types (`assets/damage/`)

Each `.json` or `.lua` file is one damage type. Environmental kinds (`fall`,
`suffocation`, `starvation`, `contact`) hook into player health. Combat kinds
(`combat`, `magic`, `poison`) are used by weapons, potions, and brewing.

Weapons pick a type automatically from `weapons` (tool names such as `sword` or
`pickaxe`). An item can set `damage_type` to override that, or `damage_types`
to split `attack` across several types (shares cap at 100%). Types can scale
other incoming types through `vs`, apply potion effects on hit with `on_hit`,
and stretch or shrink potion duration/amplifier through `effect_modifiers`.

### Fields
- `id` (string, required): Unique lowercase identifier (also the filename).
- `name` (string): Display name. Defaults to the id with words capitalized.
- `kind` (string, required): Engine hook. One of `fall`, `suffocation`,
  `starvation`, `contact`, `combat`, `magic`, `poison`.
- `damage` (float): Hit points dealt per trigger. Default `1.0`.
- `message` (string): Death message shown when this damage kills the player.
- `min_distance` (float, `fall` only): Safe fall distance in blocks. Default `3.0`.
- `per_block` (bool, `fall` only): When true, damage is `damage` multiplied by
  the number of blocks fallen beyond `min_distance`. Default `true`.
- `interval` (float, `suffocation` / `poison` tick): Seconds between damage ticks.
- `weapons` (list of strings): Tool names that use this type automatically.
- `vs` (object): Multipliers keyed by other damage type ids, or `*`.
- `on_hit` (list): `{ "effect", "duration", "amplifier", "chance" }` applied on a hit.
- `effect_modifiers` (object): Per-effect `{ "duration": 1.2, "amplifier": 0 }` when
  this type is the source of a potion effect.

Mobs (`assets/mobs/`) can be strong or weak to these types. `weak_to` and
`strong_to` are lists of type ids (defaults 1.5 and 0.5) or maps of custom
multipliers. `immune_to` zeros a type. `damage` is an explicit type-to-multiplier
table and overrides weak/strong for the same key. `*` is a fallback for types
not listed. Players have no table, so they take 1.0 of every type.

```lua
weak_to = { slashing = 1.4, magic = 1.5 },
strong_to = { piercing = 0.7 },
immune_to = { "poison" },
```

Landing in water never causes fall damage. At 0 HP the player dies and respawns
at their personal spawn point (`/spawnpoint`), then the world spawn.

### Example (`fall.json`)
```json
{
  "id": "fall",
  "name": "Fall",
  "kind": "fall",
  "damage": 1.0,
  "min_distance": 3.0,
  "per_block": true,
  "message": "fell from a high place"
}
```

### Example (`suffocation.json`)
```json
{
  "id": "suffocation",
  "name": "Suffocation",
  "kind": "suffocation",
  "damage": 1.0,
  "interval": 0.5,
  "message": "suffocated in a block"
}
```

---

## 13. Pit Kilns

A pit kiln is a dug hole, not a placed station. The hole is one air block with a
solid floor, soil blocks on all four sides, and air above. The soil tag is
`assets/tags/blocks/soil.json` (dirt, grass, mud, muddy grass, and podzol). Snow
layers are solid, and they do not count. Right-clicking it
packs in fiber, logs, and one item stack. Fiber is the only thing an empty hole
accepts; logs and the item stack go in after the first fiber. Lighting the open
top cooks that stack.
Shift-right-click still places a block into the hole instead.

While the pit is short of an ingredient, the straw bed and each log are drawn
inside the hole. Once the fiber, the logs, and the item stack are all in, the
pit fills the whole block, and it stays filled through the firing until the
result is taken. Breaking the pit drops whatever is still inside. The crosshair
lists the counts.

`assets/pit_kiln.json` is the shared setup:

- `block` (string): Block id that occupies the hole once anything has been added. Default `pit_kiln`.
- `fiber` (list of item ids): Items that count toward the fiber. Wheat and plant fiber both qualify. The `#fiber` item tag is also accepted.
- `fiber_count` (int): How many fiber items the pit takes. Default `8`.
- `log_count` (int): How many logs, all of the same wood. Default `3`. A different wood is refused until those slots are full; further logs can be the item stack.
- `walls` (string): Block tag for the four sides. Default `#soil`. The floor only has to be solid.
- `time` (float): Seconds a recipe takes when it does not set its own `time`.
- `igniters` (object): Item id to the fire it lights.
  - `fire` (string): A fire type from `assets/fire/`. `fire` is ordinary fire. `blue_fire` is the blue flame.
  - `consume` (bool): Use up one of the item. Fire sticks do this.
  - `damage` (int): Durability spent per lighting. Flint and steel and sulfuric steel do this.

Each file in `assets/pit_kiln/` is one conversion. The filename is the id unless
`id` is set. `count` is how many result items each item in the stack becomes.

- `input` (string): Item id or `#tag` for the stack being converted.
- `logs` (string): Log id or `#tag` for the fuel wood. An exact id outranks a tag.
- `fire` (string): Fire type, or `*` for any fire. An exact type outranks `*`.
- `result` (object): `item` and `count`.
- `time` (float, optional): Seconds this firing takes. Falls back to the shared `time`.

When more than one recipe matches, the closer one wins: a named input beats a
tag, a named log beats `#logs`, and a named fire beats `*`. Birch fuel with
ordinary fire makes more charcoal than any log, and blue fire makes more still.
Clay becomes bricks. Sand becomes glass. Each recipe sets its own time.

### Example (`assets/pit_kiln/charcoal.json`)
```json
{
  "input": "#logs",
  "logs": "#logs",
  "fire": "fire",
  "result": {"item": "charcoal", "count": 1},
  "time": 20
}
```

The starters are ordinary shaped recipes in `assets/recipes/crafting/`:

- `fire_stick`: `#fiber` over `#sticks`, four sticks. Early game. Lights `fire` and is used up.
- `flint_and_steel`: knapped flint and an iron ingot. Later game. Lights `fire` and spends durability.
- `sulfuric_steel`: sulfur and an iron ingot. Lights `blue_fire` and spends durability.

### Fire types (`assets/fire/` and `assets/fire.json`)

A pit recipe's `fire` field names a file in `assets/fire/`. Lava lights the same
types: a fluid's `lava` property is the fire id it starts. `assets/fire.json`
limits the simulation (`tick_interval`, `max_new_flames`, `flame_cap`,
`lava_per_tick`). Each fire file tunes that flame:

- `priority` (int): When two fires touch a body, the higher one wins.
- `life`, `spread_life`, `ignite_life`, `brief_life` (pair of seconds): How long a new flame, a spread flame, a lava-lit flame, and the short flame left in a burned block last.
- `spread_chance`, `extinguish_chance` (0 to 1): Chance per tick to spread, and to go out after the burn window.
- `burn_window` (seconds): How long a flame keeps burning the blocks it touches before it is likely to die.
- `cooldown` (seconds): A cell that just went out cannot be lit again until this passes.
- `hold_life` (seconds): Life restored each tick while the flame is still on fuel inside the burn window.
- `body_burn` (seconds): How long a player keeps burning after stepping out of this fire or the lava that lights it. Water puts the burn out.

Burn times for logs, planks, and leaves are the `times` object in
`assets/tags/blocks/burnable.json`. Plants are not solid, so a flame replaces
them immediately. A pit kiln's own flame stays in place for the firing and does
not spread.

---

## 15. Potion Effects (`assets/effects/`)

Each file is one status effect. Players and mobs store active instances and tick
them. Effects can change speed, jump, gravity, mining speed, and damage taken
or dealt, or they can heal/hurt on an interval.

```json
{
  "id": "poison",
  "name": "Poison",
  "color": [78, 147, 49],
  "harmful": true,
  "tick": { "interval": 1.25, "damage": 1, "damage_type": "poison", "min_health": 1 }
}
```

`modifiers.damage` is a map of damage type id to a taken multiplier (`lava`: 0
for fire resistance, `*` for resistance). Instant effects (`instant`: true)
apply once (heal, or `clears` to strip every effect). Sneak-use a milk or
potion bucket to drink it. Craft glass bottles from three glass (`G G` / ` G `)
and fill them from a cauldron (three bottles per bucket) or from a water
source. Right-click a potion bottle to drink it. Splash bottles are a
different item; throwing one applies the potion in a radius.

## 16. Brewing Cauldrons and Campfires

Place a cauldron (`wood_cauldron`, `clay_cauldron`, or `cauldron`) and fill it
from a bucket. A lit campfire (or fire/lava) under the cauldron heats the
fluid. Right-click with a glass bottle to take one of three doses. A source
block sitting on an empty cauldron pours in instead of spreading. Right-click
the heated cauldron with an ingredient from
`assets/recipes/brewing/` (loaded separately from crafting recipes). Cauldron
kind, fluid, fire type, and ingredient all have to match. The result is a
potion fluid in the cauldron.

Campfires also cook `cooking` recipes on four slots while lit. Light them with
a fire stick; they only emit light while burning. Water buckets put them out.

```json
{
  "id": "brew_poison",
  "type": "brewing",
  "ingredient": "spider_eye",
  "fluid": "awkward_potion",
  "result_fluid": "poison_potion",
  "cauldrons": ["#cauldrons"],
  "fire": ["*"],
  "heat_time": 8.0
}
```

Potion fluids live in `assets/fluids/` like water. `flow_distance`, `speed`, and
`push_strength` control how they spread. `effects` apply while a body stands in
the fluid. `fluid_meet` recipes let two potions mix in the world. A brewing
ingredient is drawn as crossed cutout planes using its item texture, packed
into the world atlas.

## 17. Potions (`assets/potions/`)

Each file is one drinkable potion, optionally with a splash form. Duration is
how long the effects last when drunk. Amplifier is intensity (0 is the base
level). Splash uses `splash_duration` (default 75% of drink time) and
`splash_radius`.

```json
{
  "id": "poison",
  "name": "Poison Potion",
  "fluid": "poison_potion",
  "color": [78, 147, 49],
  "duration": 12,
  "amplifier": 0,
  "splash": true,
  "splash_duration": 9,
  "splash_radius": 3,
  "effects": [{ "id": "poison" }],
  "hit": { "damage": 0, "type": "poison" },
  "taken": { "slashing": 1.0 },
  "dealt": { "blunt": 1.0 }
}
```

- `fluid` is the cauldron / bottle fluid id.
- `effects` lists status effects from `assets/effects/`. Omitted duration and
  amplifier fall back to the potion's.
- `hit` deals instant typed damage on drink or splash (harming uses `magic`).
- `taken` / `dealt` are extra damage-type multipliers while the potion lasts
  (weaker or stronger to a type, or more/less damage dealt of a type).
- Drink bottles are `{fluid}_bottle`. Splash bottles are `splash_{fluid}_bottle`.
  Craft an empty `splash_bottle` from a glass bottle and sulfur, or add sulfur
  to a filled drink bottle. Fill splash bottles from a cauldron, then
  right-click to throw.
- Creative tab `potions` lists every drink and splash bottle.

