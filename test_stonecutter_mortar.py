"""Test stonecutter and mortar & pestle station definitions, UI, and crafting."""
import unittest

from client.inventory import CreativeInventory
from server.blocks import BLOCKS
from server.items import ITEMS
from server.loot import get_block_drops
from server.mesh import build_chunk_mesh
from server.mortar import (
    DEFAULT_GRINDS,
    can_add_to_mortar,
    find_mortar_recipe,
    is_mortar_block,
    mortar_contents_text,
    mortar_elements,
    mortar_status,
)
from server.recipes import craft_match, recipe_from_mapping, smelt_match, stonecutter_recipes
from server.stacks import empty_slots, make_stack, stack_count, stack_id
from server.world import World


class StonecutterAndMortarTests(unittest.TestCase):
    def test_station_definitions_and_items(self):
        self.assertIn("stonecutter", BLOCKS)
        self.assertIn("stonecutter", ITEMS)
        sc = BLOCKS["stonecutter"]
        self.assertEqual(sc.station, "stonecutter")
        self.assertEqual(sc.recipe_types, ("stonecutter",))
        self.assertEqual(sc.name, "Stonecutter")
        self.assertEqual(get_block_drops("stonecutter"), [("stonecutter", 1)])

        # Directional variants preserve stonecutter station and recipe_types
        for facing in ("north", "east", "west"):
            var = BLOCKS[f"stonecutter_{facing}"]
            self.assertEqual(var.station, "stonecutter")
            self.assertEqual(var.recipe_types, ("stonecutter",))

        self.assertIn("mortar_and_pestle", BLOCKS)
        self.assertIn("mortar_and_pestle", ITEMS)
        mp = BLOCKS["mortar_and_pestle"]
        self.assertEqual(mp.station, "mortar")
        self.assertEqual(mp.recipe_types, ("grinding",))
        self.assertEqual(mp.name, "Mortar and Pestle")
        self.assertFalse(mp.full_cube)
        self.assertTrue(is_mortar_block("mortar_and_pestle"))
        self.assertEqual(get_block_drops("mortar_and_pestle"), [("mortar_and_pestle", 1)])

        # Both stations have crafting recipes
        sc_craft = craft_match(
            (
                "", "iron_ingot", "",
                "stone", "stone", "stone",
                "", "", "",
            )
        )
        self.assertIsNotNone(sc_craft)
        self.assertEqual(sc_craft[:2], ("stonecutter", 1))

        mp_craft = craft_match(
            (
                "", "stick", "",
                "stone", "", "stone",
                "stone", "stone", "stone",
            )
        )
        self.assertIsNotNone(mp_craft)
        self.assertEqual(mp_craft[:2], ("mortar_and_pestle", 1))

    def test_stonecutter_recipes_and_ui_workflow(self):
        test_inputs = (
            "stone",
            "stone_bricks",
            "andesite",
            "diorite",
            "granite",
            "limestone",
            "marble",
            "sandstone",
            "smooth_stone",
            "cobble",
            "cut_emerald",
            "large_stone_bricks",
        )
        for item_id in test_inputs:
            matches = stonecutter_recipes(item_id)
            self.assertGreater(len(matches), 0, f"Expected stonecutter recipes for {item_id}")

        stone_slabs = [r for r in stonecutter_recipes("stone") if r.result == "stone_slab"]
        self.assertEqual(len(stone_slabs), 1)
        self.assertEqual(stone_slabs[0].count, 2)
        cobble_walls = [r for r in stonecutter_recipes("cobble") if r.result == "cobble_wall"]
        self.assertEqual(len(cobble_walls), 1)
        self.assertEqual(cobble_walls[0].count, 1)

        inv = CreativeInventory()
        inv.container_type = "stonecutter"
        inv.container_block = "stonecutter"
        hotbar = empty_slots(9)
        storage = empty_slots(27)

        # Shift-clicking stone from hotbar moves it into the stonecutter input slot
        hotbar[0] = make_stack("stone", 5)
        inv.apply("hotbar:0", "left", hotbar, 0, storage, shift=True)
        self.assertEqual(stack_count(hotbar[0]), 0)
        self.assertEqual(stack_id(inv.container_craft[0]), "stone")
        self.assertEqual(stack_count(inv.container_craft[0]), 5)

        frame = inv.layout(1280, 720, hotbar, 0, (0, 0), storage, container_type="stonecutter")
        actions = {h.action for h in frame.hits}
        self.assertIn("stonecutter:input", actions)
        self.assertIn("stonecutter:output", actions)
        self.assertIn("stonecutter_select:0", actions)

        # Before selecting a recipe, output preview is empty
        self.assertEqual(stack_id(inv.table_preview), "")

        # Select recipe 0
        matches = stonecutter_recipes("stone")
        inv.apply("stonecutter_select:0", "left", hotbar, 0, storage)
        self.assertEqual(inv.stonecutter_selected, 0)
        self.assertEqual(stack_id(inv.table_preview), matches[0].result)
        self.assertEqual(stack_count(inv.table_preview), matches[0].count)

        # Click output slot to craft 1 batch into cursor
        inv.apply("stonecutter:output", "left", hotbar, 0, storage)
        self.assertEqual(inv.held, matches[0].result)
        self.assertEqual(inv.held_count, matches[0].count)
        self.assertEqual(stack_count(inv.container_craft[0]), 4)

        # Clear cursor and shift-click output slot to bulk craft remaining 4 stone
        inv.clear_held()
        inv.apply("stonecutter:output", "left", hotbar, 0, storage, shift=True)
        self.assertEqual(stack_count(inv.container_craft[0]), 0)
        self.assertEqual(stack_id(hotbar[0]), matches[0].result)
        self.assertEqual(stack_count(hotbar[0]), matches[0].count * 4)

        # Closing stonecutter returns any leftover input item to inventory
        inv.container_craft[0] = make_stack("andesite", 3)
        inv.dismiss_container(hotbar, storage)
        self.assertEqual(stack_count(inv.container_craft[0]), 0)
        self.assertEqual(stack_id(storage[0]), "andesite")
        self.assertEqual(stack_count(storage[0]), 3)

    def test_mortar_in_world_bowl_and_grinding(self):
        world = World(seed=1, caves=[], ores=[], features=[], underground_biomes=[])
        world.load_chunk(0, 2, 0)
        x, y, z = 4, 35, 4
        world.set_block(x, y, z, "mortar_and_pestle")

        mortars = world.mortars
        self.assertTrue(mortars.is_mortar(x, y, z))
        self.assertIn("Empty bowl", mortar_status(world, x, y, z))

        # Unrelated items that aren't part of any grinding recipe are rejected
        self.assertFalse(mortars.add_item(x, y, z, "cobble"))

        # Add wheat to the bowl
        self.assertTrue(mortars.add_item(x, y, z, "wheat"))
        mortar = mortars.mortar_at(x, y, z)
        self.assertIsNotNone(mortar)
        self.assertEqual(mortar.item_ids, ["wheat"])
        self.assertIn("Wheat ×1", mortar_contents_text(mortar))
        self.assertIn(f"Grinding 0/{DEFAULT_GRINDS}", mortar_contents_text(mortar))

        # Cannot add a second wheat to a single-wheat recipe
        self.assertFalse(mortars.add_item(x, y, z, "wheat"))

        # Right-click DEFAULT_GRINDS times to grind into wheat_flour
        for step in range(1, DEFAULT_GRINDS):
            self.assertEqual(mortars.grind(x, y, z), "progress")
            self.assertEqual(mortar.grinds, step)

        self.assertEqual(mortars.grind(x, y, z), "crafted")
        self.assertTrue(mortars.has_output(x, y, z))
        self.assertIn("Wheat Flour ×1", mortar_status(world, x, y, z))

        # Mesh builds cleanly with items/output in the mortar bowl
        els = mortar_elements(world, x, y, z, BLOCKS["mortar_and_pestle"])
        self.assertGreater(len(els), len(BLOCKS["mortar_and_pestle"].elements))
        self.assertIsNotNone(build_chunk_mesh(world, 0, 2, 0))

        # Collect finished output
        outputs = mortars.take_output(x, y, z)
        self.assertEqual(len(outputs), 1)
        self.assertEqual(stack_id(outputs[0]), "wheat_flour")
        self.assertEqual(stack_count(outputs[0]), 1)
        self.assertIsNone(mortars.mortar_at(x, y, z))

    def test_mortar_multi_item_recipe_and_break_drops(self):
        from server import recipes as recipes_mod

        multi_recipe = recipe_from_mapping(
            {
                "id": "grinding_spiced_apple",
                "type": "grinding",
                "ingredients": ["apple", "pepper"],
                "result": {"item": "apple_sauce", "count": 2},
            },
            "memory",
        )
        orig_recipes = recipes_mod.RECIPES
        recipes_mod.RECIPES = orig_recipes + (multi_recipe,)
        try:
            import server.mortar as mortar_mod
            mortar_mod.RECIPES = recipes_mod.RECIPES

            self.assertTrue(can_add_to_mortar([], "apple"))
            self.assertTrue(can_add_to_mortar(["apple"], "pepper"))
            matched = find_mortar_recipe(["apple", "pepper"])
            self.assertIsNotNone(matched)
            self.assertEqual(matched.result, "apple_sauce")
            self.assertEqual(matched.count, 2)

            world = World(seed=1, caves=[], ores=[], features=[], underground_biomes=[])
            world.load_chunk(0, 2, 0)
            x, y, z = 6, 35, 6
            world.set_block(x, y, z, "mortar_and_pestle")
            self.assertTrue(world.mortars.add_item(x, y, z, "apple"))
            self.assertTrue(world.mortars.add_item(x, y, z, "pepper"))

            # Breaking the mortar drops all items currently in the bowl
            world.set_block(x, y, z, "air")
            dropped = {e.item: e.count for e in world.entities if getattr(e, "item", "")}
            self.assertEqual(dropped.get("apple"), 1)
            self.assertEqual(dropped.get("pepper"), 1)
        finally:
            recipes_mod.RECIPES = orig_recipes
            import server.mortar as mortar_mod
            mortar_mod.RECIPES = orig_recipes


if __name__ == "__main__":
    unittest.main()
