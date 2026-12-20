# Modding API

JSON and Lua under `assets/` still define blocks, items, recipes, biomes, and
mobs. A **mod** is Python that runs with the game and can do things those files
cannot: commands, tick logic, cancelling a use, rewriting a craft, talking to
the world.

## Layout

```
mods/
  my_mod/
    mod.json
    main.py
```

`mod.json`:

```json
{
  "id": "my_mod",
  "name": "My Mod",
  "entry": "main.py",
  "enabled": true
}
```

`id` is a lowercase name. Set `"enabled": false` to skip the folder. The game
loads every enabled mod in `mods/` next to `play.py` at startup (client and
dedicated server).

## Entry file

```python
def load(mod):
    @mod.command("hello", description="Wave at the world.", usage="/hello")
    def hello(ctx, args):
        ctx.reply("Hello from " + mod.name)

    @mod.on("block_set")
    def on_set(event):
        if event.block_id == "tnt":
            event.cancel()
```

`load(mod)` runs once. `mod.id`, `mod.name`, and `mod.folder` describe the mod.
`mod.game`, `mod.server`, and `mod.world` are set when that host exists (world
is missing on the title screen).

## Hooks

`@mod.on("name")` registers a function that takes one `event`. Set
`event.cancelled = True` or call `event.cancel()` to stop the rest of the
handlers and, where the game checks it, the built-in action.

| Hook | When | Extra fields |
| :--- | :--- | :--- |
| `startup` | After mods bind to a game or server | |
| `tick` | Each client or server tick | `dt` |
| `block_set` | A simulated block is about to change; cancel to keep the old block | `x`, `y`, `z`, `block_id`, `previous` |
| `item_use` | Right-click with a held item; cancel to skip the use | `item_id`, `player` |
| `chat` | A chat line before it posts; cancel to drop it | `text`, `player` |
| `command` | A `/command` before it runs; cancel to skip it | `command`, `args`, `context`, `player` |
| `player_join` | A client finishes joining a server | `player`, `client` |
| `player_leave` | A client disconnects | `player`, `client` |

Every event also has `event.game`, `event.server`, and `event.world` when those
exist.

## Commands and recipes

`@mod.command("name")` adds `/name`. The handler is `(ctx, args)` like the
built-in commands: `ctx.reply`, `ctx.error`, `ctx.broadcast`, `ctx.player`,
`ctx.world`.

`mod.add_recipe({...})` registers a recipe the same shape as
`assets/recipes/`. A second call with the same `id` replaces the first.

```python
mod.add_recipe({
    "id": "my_mod_snack",
    "type": "crafting_shapeless",
    "ingredients": ["apple", "wheat"],
    "result": {"item": "bread", "count": 1},
})
```

New blocks, textures, and atlas pages still belong in `assets/`. Use a mod when
you need code around those assets.
