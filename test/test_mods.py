import json
import tempfile
import unittest
from pathlib import Path

from server.commands import CommandContext, CommandHandler
from server.mods import fire, load_mods, reset_mods
from server.blocks import AIR
from server.recipes import craft_match
from server.world import World


class ModApiTests(unittest.TestCase):
    def setUp(self):
        import server.recipes as recipes_mod

        self._recipes = recipes_mod.RECIPES
        reset_mods()
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        import server.recipes as recipes_mod

        recipes_mod.RECIPES = self._recipes
        reset_mods()
        self._tmp.cleanup()

    def _write_mod(self, folder, source, mod_id=None):
        name = mod_id or folder
        path = self.root / folder
        path.mkdir()
        (path / "mod.json").write_text(
            json.dumps({"id": name, "name": name, "entry": "main.py"}),
            encoding="utf-8",
        )
        (path / "main.py").write_text(source, encoding="utf-8")
        return path

    def test_load_registers_commands_recipes_and_hooks(self):
        self._write_mod(
            "sample",
            """
def load(mod):
    @mod.command("ping", description="Reply pong.", usage="/ping")
    def ping(ctx, args):
        ctx.reply("pong from " + mod.id)

    @mod.on("tick")
    def on_tick(event):
        event.seen = True

    mod.add_recipe({
        "id": "mod_test_snack",
        "type": "crafting_shapeless",
        "ingredients": ["leather_strip", "knapped_flint"],
        "result": {"item": "stick", "count": 2},
    })
""",
        )
        handler = CommandHandler()
        loader = load_mods(root=self.root, commands=handler)
        self.assertEqual([m.id for m in loader.mods], ["sample"])

        ctx = CommandContext()
        self.assertTrue(handler.execute(ctx, "/ping"))
        self.assertTrue(any("pong from sample" in text for text, _color in ctx.responses))

        event = fire("tick", seen=False)
        self.assertTrue(event.seen)
        import server.recipes as recipes_mod

        self.assertTrue(any(recipe.id == "mod_test_snack" for recipe in recipes_mod.RECIPES))
        self.assertEqual(craft_match(("leather_strip", "knapped_flint"))[:2], ("stick", 2))

    def test_cancelled_hook_stops_later_handlers_and_block_set(self):
        self._write_mod(
            "guard",
            """
def load(mod):
    @mod.on("tick")
    def first(event):
        event.order.append("a")
        event.cancel()

    @mod.on("tick")
    def second(event):
        event.order.append("b")

    @mod.on("block_set")
    def block_stone(event):
        if event.block_id == "stone":
            event.cancel()
""",
        )
        load_mods(root=self.root)
        event = fire("tick", order=[])
        self.assertEqual(event.order, ["a"])
        self.assertTrue(event.cancelled)

        world = World(seed=1, caves=[])
        world.load_chunk(0, 5, 0)
        world.chunks[(0, 5, 0)].data.fill(0)
        self.assertFalse(world.set_block(2, 80, 5, "stone"))
        self.assertEqual(world.get_block(2, 80, 5), AIR)
        self.assertTrue(world.set_block(2, 80, 5, "dirt"))
        self.assertEqual(world.get_block(2, 80, 5), "dirt")

    def test_command_hook_can_cancel_a_builtin(self):
        self._write_mod(
            "quiet",
            """
def load(mod):
    @mod.on("command")
    def mute_help(event):
        if event.command == "help":
            event.cancel()
""",
        )
        handler = CommandHandler()
        load_mods(root=self.root, commands=handler)
        ctx = CommandContext()
        self.assertTrue(handler.execute(ctx, "/help"))
        self.assertEqual(ctx.responses, [])
