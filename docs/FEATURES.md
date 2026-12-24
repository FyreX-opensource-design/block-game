# Block Game - Feature Documentation

This document provides a comprehensive technical and design overview of all gameplay, generation, rendering, and simulation features implemented in Block Game.

---

## 1. Procedural World Generation

The world is procedurally generated using deterministic seed-based noise algorithms implemented in NumPy.

- **Coordinate System**:
  - `X`: East (+) / West (-)
  - `Y`: Up (+) / Down (-) (World height: 128 blocks, chunks are 16×16×16 blocks)
  - `Z`: South (+) / North (-)
- **Terrain Height**:
  - Computed using multi-octave Fractional Brownian Motion (fBm) noise.
  - Inland terrain blending combines base height, continuous mountain elevation offsets, and optional cliff-step plateaus.
  - Base ocean water level is fixed at `y = 64` (`WATER_LEVEL`).
- **Biomes**:
  - Climate noise (`climate_grid`) assigns biomes by climate bands (`ceiling` thresholds).
  - Biomes include: `ocean`, `beach`, `plains`, `forest`, `mountains`, `wooded_mountains`, `mountain_meadow`, `mountain_peaks`, and `mountain_cliffs`.
  - Surface layer (`surface`), subsurface layer (`soil`), and soil depth (`soil_depth`) are defined per biome.
- **Coastal Variation**:
  - Low-frequency coast noise varies the material and profile of shorelines.
  - Sandy beaches transition into gravel shores on some stretches of coast.
  - Other coastal stretches rise into steep stone cliffs that overlook the ocean.
  - The variation is applied only to dry sand-beach columns; seabeds and inland terrain are unaffected.
- **Sandstone Strata**:
  - Sandy beaches keep a few layers of sand (`soil`) followed by a few layers of `sandstone` (`subsoil`) below the surface, before stone.
  - Gravel beaches keep gravel sub-layers via the `gravel_beach` variant.
  - Stone cliffs keep stone sub-layers via the `cliff_beach` variant.
- **New Blocks**:
  - `sandstone`, `smooth_sandstone`, `sandstone_slab`, and `smooth_sandstone_slab` (the slab variants support top/half/waterlogged halves and doubles).
- **Underground Cave Systems**:
  - **Tunnels**: 3D dual-frequency worm/spaghetti noise carving continuous subterranean pathways (`assets/caves/tunnels.json`).
  - **Caverns**: Wide open underground chambers defined in Lua (`assets/caves/caverns.lua`).
  - Cave carvers respect water boundaries to prevent unroofing ocean floors.
- **Surface Lakes**:
  - Procedural surface water bodies carve depressions and fill with water exposed to the sky (`assets/features/water_lake.lua`).
- **Ore Distribution**:
  - Veins of `coal_ore`, `copper_ore`, `iron_ore`, and `gravel` generate throughout stone layers according to configured Y-min, Y-max, cluster sizes, and per-chunk attempts (`assets/ores/`).

---

## 2. Biome Grass Coloring & Smooth Blending

Grass surfaces dynamically adapt their color according to the local biome:

- **Per-Biome Color Palette**:
  - **Plains**: Lush natural green (`#83b749`)
  - **Forest**: Deep forest green (`#5da73b`)
  - **Mountain Meadow**: Vibrant alpine emerald green (`#6cdb3e`)
  - **Mountains**: Cool muted alpine sage (`#8ab689`)
  - **Wooded Mountains**: Evergreen pine green (`#689b52`)
  - **Mountain Peaks**: High-altitude slate green (`#78a783`)
  - **Mountain Cliffs**: Rugged stony green (`#6fa076`)
  - **Beach**: Sunny coastal yellow-green (`#a7cf5b`)
  - **Ocean**: Aquatic kelp green (`#8eb971`)
- **Smooth 3×3 Gradient Blending**:
  - Meshing samples climate values in an 18×18 column window around each 16×16 chunk and computes a box blur kernel.
  - Eliminates hard borders between biomes, creating smooth natural gradients.
- **Selective Texture Shader Tinting**:
  - In `WORLD_FRAG`, the shader isolates grass/foliage pixels (where green dominates over red and blue).
  - The grass blades/top are tinted to the biome color, while dirt bottoms and dirt/mud side lower sections stay natural without discoloration.
- **Blocks Supported**:
  - Normal `grass`, `muddy_grass`, `tall_grass`, and `fern`, plus any custom block declaring `"tint": "grass"`.

---

## 2.5. Block Animation & Framerate

Certain blocks (e.g. `fire`, `blue_fire`) display multi-frame animations driven by the global `anim_time` variable, which advances with the game's day/night cycle.

- **Atlas Stacking**:
  - Animated textures are stored as vertical tiles below the regular texture tiles in the shader's atlas (Y-axis stacking).
  - Each animated block has a fixed number of frames (currently 4), loaded from `fire.png`–`fire_4.png` and `blue_fire.png`–`blue_fire_4.png`.
  - Block entries in `assets/blocks/*.json` declare an `"animation"` array listing the frame texture names in order.
- **Frame Selection**:
  - The shader selects a frame index via `mod(floor(anim_time × anim_frame_rate), 4.0)`.
  - The `anim_frame_rate` uniform controls how many frames advance per unit of `anim_time`.
- **Framerate Configuration**:
  - `anim_frame_rate` is set in `client/settings.py` under `"anim_frame_rate"` (default: `0.4`).
  - A per-type override exists: `"blue_fire_frame_rate"` in settings.
  - At 60 FPS, `0.4` yields 10 ms per frame (4 frames cycle in 40 ms).
  - Set to `0` to freeze animation; increase for faster cycles; decrease for slower ones.
  - **Per-Block Override**: Block entries in `assets/blocks/*.json` support an optional `"frame_rate"` field that overrides the settings default for that animation type.
  - The shader uses per-type uniforms (`fire_frame_rate` and `blue_fire_frame_rate`), selected at runtime by `in_color.g` to distinguish fire (kind 1) from blue_fire (kind 2).

---

## 3. Dynamic Multi-Spectral Lighting & Day/Night Cycle

The lighting engine simulates realistic sunlight and multi-spectral block illumination:

- **6 Lighting Channels**:
  - `Skylight` (0–15): Ambient sunlight penetrating downward from the sky. Shadowed under solid overhangs.
  - `Blocklight RGB` (Channels 1–3, 0–15 each): Visible red, green, and blue light emitted by torches, furnaces, and glowing blocks.
  - `UV Light` (Channel 4, 0–15): Ultraviolet fluorescence light.
  - `IR Light` (Channel 5, 0–15): Infrared heat radiation emitted by heat sources (lava, burning furnaces, hot metals).
- **Light Propagation**:
  - Breadth-First Search (BFS) flood fill propagates skylight and blocklight with attenuation through air, transparent blocks, water, and leaves.
- **Day/Night & Celestial Movement**:
  - 24,000 tick cycle (1 second = 20 ticks by default).
  - Sun and moon rotate through the sky with synchronized celestial directional lighting.
  - Stars fade in during night and dusk.
  - Ambient sky color transitions seamlessly between dawn, daylight, dusk, and midnight.

---

## 4. Vision Modes

The player can toggle between 4 visual rendering spectrums (keys `V` or `L`, or via `/vision <mode>`):

1. **Normal Vision (`normal`)**: Standard realistic rendering with sunlight, shadows, ambient illumination, and warm blocklight.
2. **UV Vision (`uv`)**: Darkened scene where ultraviolet light causes materials to fluoresce in vivid purple and cyan.
3. **Infrared / Thermal Vision (`thermal`)**: FLIR false-color thermal imaging where temperatures and IR levels show as black/blue (cold) to magenta, orange, and bright white (hot).
4. **Full Spectrum / Debug (`spectrum`)**: Direct visualization of light buffer intensities (Skylight, RGB, UV, IR) for development and testing.

---

## 5. Fluid Simulation

Real-time cellular automaton fluid dynamics for `water`:

- **Water Levels & Spreading**:
  - Source blocks (`level = 8`) spread horizontally up to 7 steps with decaying height.
  - Fluid heights are meshed dynamically with sloped top quads.
- **Vertical Falling Columns**:
  - Water flowing over an edge forms vertical falling columns that hit the floor and spread outward.
- **Ocean Basins**:
  - Ocean surface water blocks are maintained at `WATER_LEVEL` (y=64) without draining.
  - Flowing water falling into ocean water correctly dissipates into the body of water.
- **Bucket Mechanics**:
  - Buckets (`wood_bucket`, `clay_bucket`, `iron_bucket`) can scoop water sources into water buckets and place fluids into the world.
  - Placing water against plants washes away the plant and drops its loot table.

---

## 6. Trees, Shapes & Leaf Decay

Procedural tree generation with realistic lifecycle dynamics:

- **Tree Shapes**:
  - `blob`: Classic rounded canopy (e.g. Standard `oak.json`).
  - `conifer`: Tiered conical evergreen foliage with exposed spire (e.g. `pine.json`).
  - `tall`: Tall columnar trunk with elevated canopy (e.g. `tall_oak.json`).
  - `branching`: Large spread tree with angled branches and foliage clusters (e.g. `fancy_oak.json`).
  - `shrub`: Low compact bush/shrub (e.g. `shrub.json`).
- **Leaf Decay Engine**:
  - Natural leaves (`leaves`) require connection to log blocks within a Manhattan/BFS distance of 4.
  - When trunk logs are chopped down, disconnected leaves randomly schedule decay timers (0.3s to 2.5s).
  - Decaying leaves drop sticks and saplings according to [`assets/loot/blocks/leaves.json`](file:///home/nathan/block-game/assets/loot/blocks/leaves.json) and cascade decay checks to neighbors.
- **Saplings**:
  - Oak and pine leaves occasionally drop their matching sapling (`oak_sapling`, `pine_sapling`).
  - Saplings can only be placed on soil blocks and are washed away by fluids like other plants.
  - After 15–30 minutes of staying placed, a sapling grows into a randomly chosen tree from the list in its [`assets/saplings/`](file:///home/nathan/block-game/assets/saplings) file.
  - Growth timers pause while the chunk is unloaded and are saved with the world, so reloading does not reset them.
- **Player Leaf Persistence**:
  - Leaves placed by players convert to `leaves_persistent`, making them completely immune to decay.

---

## 7. Directional Block Placement

Blocks rotate contextually based on placement angle and player orientation:

- **3-Axis Log Rotation**:
  - Placing logs against vertical or horizontal block faces aligns their axis (`x`, `y`, or `z`).
- **Cardinal Furnace Facing**:
  - Furnaces orient their front face (`north`, `south`, `east`, `west`) towards the player who placed them.
  - When actively smelting, the furnace front texture swaps to lit front with animated particle/glow emission.

---

## 8. Crafting, Smelting & Knapping

Multiple crafting tiers and interaction methods:

- **2×2 Inventory Crafting**: Basic grid accessible directly in player inventory (`E`).
- **3×3 Crafting Table**: Full crafting grid for tools, armor, and complex constructions.
- **Tag Ingredient Matching**: Recipes can specify tag ingredients (e.g. `"#logs"`, `"#leaves"`, `"#soil"`).
- **Furnace Smelting**:
  - Real-time fuel burn timers and smelting cook progression.
  - Fuel support for coal, charcoal, logs, planks, crafting tables, sticks, and wooden pickaxes.
- **Flint Knapping**:
  - Right-clicking flint against hard stone surfaces knaps it into `knapped_flint`.
- **Pit Kiln**:
  - Dig a one-block hole with a solid floor and soil on all four sides (dirt, grass, mud, muddy grass, or podzol). Snow and stone do not count as walls. The hole only takes wheat or plant fiber until some fiber is in. Then add the rest of the fiber (8), logs of one wood (3), and one stack of the item to convert.
  - The straw and logs build up in the hole as they are added. A packed pit fills the block. The crosshair lists the counts.
  - Light the top with a fire stick (fiber and a stick; used up), flint and steel (knapped flint and iron), or sulfuric steel (sulfur and iron, blue fire). The same tools light the open face of any solid block: flint and steel and a fire stick set ordinary fire, and sulfuric steel sets blue fire.
  - The wood and the fire pick the result. Birch fuel and blue fire yield more charcoal. Clay becomes bricks and sand becomes glass.
  - Breaking the flame pauses the firing. Right-click a finished pit to take the result. Breaking the pit returns what is still inside.
- **In-World Block-Hit Recipes**:
  - Hitting specific blocks with specific items transforms or harvests materials without breaking the block in creative mode.

---

## 9. Game Modes

Creative and survival gameplay modes, switchable per player:

- **Creative Mode**:
  - Infinite block breaking and placing, creative inventory grid with tabs.
  - Creative players can hold any item indefinitely.
- **Survival Mode**:
  - Blocks must be harvested (with appropriate tools) before being placed.
  - Standard inventory with limited storage and crafting.
- **Switching Modes**:
  - `/gamemode <creative | survival>` sets your own mode.
  - `/gamemode <creative | survival> <player>` sets another player's mode.
  - The mode applies to block breaking/placing, inventory UI, and held item behavior.
  - Defaults come from the server (`--gamemode`, default `survival`).

---

## 10. Falling Blocks & Player Occlusion

Blocks with the `gravity` trait fall as falling block entities:

- **Falling Columns**: Unsupported gravity blocks (e.g. sand, gravel) convert to falling entities and fall until they land.
- **Landed Falls**: On landing, the block is written back into the world (or dropped if the landing spot is blocked).

When a block that has fallen ends up at a player's head height (a falling entity overlapping the player, or a solid block at head height), its texture takes over the first-person view as a screen-space "inside block" overlay, so the player cannot see through the world (buried terrain is not drawn by the chunk mesher, which culls faces inside solid blocks). The overlay is drawn at the end of the world pass with depth testing disabled; the HUD and inventory GUI render after it and are unaffected.

---

## 11. Survival Mechanics, Entities & AI

Full survival game loop with living creatures:

- **Health & Damage**:
  - Survival players have a 20 HP health pool shown as 10 hearts above the hotbar.
  - Damage types are data-driven assets in `assets/damage/` (see `docs/ASSET_CREATION.md`).
  - Fall damage: 1 HP per block fallen beyond 3 blocks; landing in water is safe.
  - Suffocation: 1 HP every 0.5 seconds while the player's head is inside a solid block.
  - Taking damage briefly tints the screen red.
  - At 0 HP the player dies and respawns at their personal spawn point (or the world spawn if none is set), with full health.
  - Creative-mode players are immune to environmental damage.
- **Food & Eating**:
  - Food items (apple, porkchops, mutton) carry a `food` value that restores player health when eaten (up to the 20 HP maximum).
  - Eating is performed by right-clicking while holding an item whose right-click action is `eat`.
  - Eating is server-authoritative in multiplayer: clients send an `eat_item` packet, the server heals the player, and broadcasts the health update.
  - Eating at full health is a no-op and consumes nothing.

- **Entities & Mob AI**:
  - Wandering animals (e.g. `pig`) with multi-bone 3D models and animated walking legs.
  - Idle wandering, obstacle avoidance, panic sprint when attacked, and sound effects.
  - Loot table drops upon defeat.

---

## 12. Weather

Clouds sit on a deck at y=200. Wind carries moisture across that deck and turns through the day. Hills lift the air and the downwind side dries out. A column that reaches the deck, terrain or a building, blocks the cloud and the rain under it. Most of the sky stays fair. Rain falls out of the grey masses, and dry biomes carry less of it.

The simulation runs in a separate weather process. The world is the master clock, and the weather process steps on that time, so a weather server on another machine stays in step with the day. How to start it is in `docs/MULTIPLAYER.md`. A biome's `rainfall` value, from 0 to 2, is what feeds the clouds there. Plains are 1. Deserts are near 0. Oceans are wetter than 1.

---

## 13. Skylands

The skylands are a second dimension of floating islands. Holy grass grows on holy soil, and holy stone fills the island cores. Island tops rise and fall across each island, and neighboring islands sit at different heights. Six biomes grow skyroot, golden oak, silver birch, bronze pine, platinum spruce, and palladium acacia. Those metal woods need axes of matching mining level, and each wood has its own building set.

Gold, silver, platinum, and palladium generate as ores in the main world. Bronze is an alloy of copper and tin. Falling out of the bottom of the skylands puts the player at the top of the main world. Rising through the top of the main world enters the skylands.

Holy stone in the islands holds amberite, zekalium, and arcanium. Amberite is the skylands coal: it crafts amberite torches that glow yellow and give off infrared, and it burns in the amberite fuel set. A regular furnace, kiln, and oven take the furnace fuel set. A blast furnace takes both. Zekalium works like iron, except its tools hit zombies and skeletons harder and living creatures softer. Arcanium smelts only in a blast furnace.

Walk into a lit skylands portal to travel to the other world. The portal block is also in the Machines creative tab.

In survival, craft skylands portal frames from lichen stone or lichen sandstone and the skylands metals: bronze, gold, silver, platinum, or palladium. A finished frame is a 4 by 5 ring. Light the opening with a skylands igniter, made from a lichenete eye, fluorescent lichen, a lichen stem, and one of those metal ingots. Breaking a frame block puts the portal out.

Ruined skylands portals generate on the surface, more often on lichen atolls. Building ruins also generate across the main world's land biomes: cottages, halls, and towers with loot chests that can hold a guide book. The structure system that places them reads `assets/structures`.

Main-world hostiles and livestock stay out of the skylands. Cloud spirits fly the islands and fire holy orbs that knock a player back. Arcane arachnids hunt players with 12 or more hunger, wrap them in magenta silk, carry them into a tree, drain hunger until sprinting is gone, then drop them at ground level with the silk. They skip catches near island edges. Hitting one applies a venom bind that freezes movement and actions until it wears off. Winged cows and winged pigs graze the holy grass, and holy tall grass grows on the islands.

The skylands can run as their own server. The main world is the master clock, and the skylands process follows it with Precision Time Protocol, the same way the weather server does.

```bash
python3 -m server.skylands_server --world 127.0.0.1:25565 --port 25567
```

More launch options are in `docs/MULTIPLAYER.md`.

---

## 14. HUD Readouts & In-Game Commands

- **On-Screen HUD**:
  - Current coordinates: `X`, `Y`, `Z`.
  - Current biome name (e.g. `Plains`, `Mountain Meadow`, `Wooded Mountains`).
  - Targeted block name and currently held item name/count.
  - Hotbar and container UI.
- **Chat & In-Game Commands**:
  - Press `T` for chat, `/` for command entry.
  - Commands include: `/help`, `/pos`, `/biome`, `/tp`, `/say`, `/seed`, `/light`, `/vision`, `/time`, `/spawn`, `/spawnpoint`, `/home`, `/delhome`, `/setworldspawn`, `/worldspawn`, `/gamemode`, `/structure`, `/jigsaw`, `/datablock`.
- **Per-Player Spawn Points**:
  - `/spawnpoint [x [y] z]` (alias `/sethome`) sets your personal spawn point; with no coordinates it uses your current position.
  - `/home` teleports you back to your personal spawn point; `/delhome` (or `/spawnpoint clear`) clears it.
  - Each player's spawn point is stored per player (per-player JSON files in multiplayer, the world's player record in singleplayer) and is used when that player joins the world.

---

## 15. Structure Blocks, Jigsaws, and World Types

Creative inventory **Machines** has four builder blocks. They are meant for copying rooms and stitching them together, the way Minecraft structure and jigsaw blocks work. New worlds can also pick a **World Type** on the create screen.

### Structure Block

Place one, look at it, then set the region from chat. The default box is 5×5×5 starting one block above the structure block. Looking at it draws that box in the world: **cyan for save**, **magenta for load**. Holding a structure block also outlines nearby ones.

| Command | What it does |
| :--- | :--- |
| `/structure info` | Print mode, name, size, offset, and origin |
| `/structure name <id>` | Name the template (`hut`, `room_wing`, …) |
| `/structure size <x> <y> <z>` | Region size, 1 to 64 on each axis |
| `/structure offset <x> <y> <z>` | Corner relative to the block. Default `0 1 0` |
| `/structure mode save` or `load` | Choose capture or paste |
| `/structure save [id]` | Write the region to the world save |
| `/structure load [id]` | Paste at the offset origin |

Right-click saves or loads. Sneak-right-click switches save/load. Saved files live in the world folder as `structures/<id>.json`. Load also looks in `assets/structures`. Air in the template overwrites the world. **Structure void** leaves whatever was already there. Loading expands jigsaws and runs data blocks.

### Jigsaw

Jigsaws are the connectors between pieces. They place facing you, with an arrow on the front. A yellow pointer and a box on the next cell show the output direction. Sneak-right-click rotates south → west → north → east.

| Command | What it does |
| :--- | :--- |
| `/jigsaw info` | Print name, target, pool, facing, replacement |
| `/jigsaw name <id>` | This piece's connector name |
| `/jigsaw target <id>` | Name to look for on the next piece |
| `/jigsaw pool <id>` | Template pool to pick from |
| `/jigsaw facing <dir>` | `north`, `south`, `east`, `west`, `up`, or `down` |
| `/jigsaw replacement <block>` | Block that replaces both jigsaws after they connect |

A pool is JSON in the world `template_pools/` folder or `assets/template_pools/`:

```json
{
  "id": "test_rooms",
  "elements": [
    { "structure": "room_wing", "weight": 1 }
  ]
}
```

The start piece's jigsaw `target` must match the next piece's jigsaw `name`. Facing must be opposite after rotation. Loading the start structure walks those links (up to 24 pieces).

### Data Block

Sit it on a chest, or stand it where a mob should appear. It runs when the structure is generated, then removes itself.

| Command | What it does |
| :--- | :--- |
| `/datablock info` | Print mode, loot table, and mob |
| `/datablock chest <loot_table>` | Fill the container below, e.g. `chests/ruined_cottage` |
| `/datablock spawn <mob>` | Spawn that mob at the block, e.g. `pig` |

### Structure Void

Use it in a template wherever you do **not** want to overwrite the world. Air still clears the cell.

### World Types

The create-world screen cycles **Default** (noise terrain, caves, trees, ruins) and **Superflat** (bedrock, two dirt, grass; no caves or villages). Types are JSON in `assets/world_types/`. Superflat spawn stands on the grass. `y = 0` bedrock does not break. Add another JSON there to define a new generator (`noise` or `flat`) with its own layers and flags. The type is stored on the world save.

