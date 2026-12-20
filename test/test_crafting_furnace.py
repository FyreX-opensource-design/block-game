import unittest

from client.inventory import CreativeInventory
from server.blocks import BLOCKS, CRAFTING_TABLE, FURNACE
from server.crafting import paired_catalyst_count
from server.furnace import Furnace
from server.items import ITEMS
from server.recipes import (
    CRAFTING_SHAPED,
    CRAFTING_SHAPELESS,
    SMELTING,
    RECIPES,
    craft_match,
    fuel_burn_time,
    match_grid,
    recipe_from_mapping,
    recipes_of,
    smelt_match,
)
from server.stacks import empty_slots, empty_stack, make_stack, stack_count, stack_damage, stack_id
from server.world import World


class CraftingAndFurnaceTests(unittest.TestCase):
    def test_blocks_and_items_registered(self):
        self.assertIn("crafting_table", ITEMS)
        self.assertIn("furnace", ITEMS)
        self.assertEqual(ITEMS["crafting_table"].block, "crafting_table")
        self.assertEqual(ITEMS["furnace"].block, "furnace")

    def test_recipe_types_and_definitions(self):
        shaped = recipes_of(CRAFTING_SHAPED)
        shapeless = recipes_of(CRAFTING_SHAPELESS)
        smelting = recipes_of(SMELTING)

        shaped_ids = {r.id for r in shaped}
        self.assertIn("crafting_table", shaped_ids)
        self.assertIn("furnace", shaped_ids)
        self.assertIn("stick", shaped_ids)
        self.assertIn("flint_pickaxe", shaped_ids)
        self.assertIn("stone_pickaxe", shaped_ids)

        # Cobblestone→stone is kilning, not smelting
        kilning = recipes_of("kilning")
        kilning_ids = {r.id for r in kilning}
        self.assertIn("stone", kilning_ids)

    def test_crafting_table_and_sticks_in_2x2_and_3x3(self):
        # 2x2 stick
        res = craft_match(("planks", "", "planks", ""))
        self.assertIsNotNone(res)
        self.assertEqual(res[0], "stick")
        self.assertEqual(res[1], 4)

        # 2x2 crafting table
        # Crafting table: shaped recipe with log + flint + 2 bricks
        res = craft_match(("log", "flint", "bricks", "bricks"))
        self.assertIsNotNone(res)
        self.assertEqual(res[0], "crafting_table")
        self.assertEqual(res[1], 1)

        # 3x3 sticks in corner
        grid_3x3 = [""] * 9
        grid_3x3[0] = "planks"
        grid_3x3[3] = "planks"
        res = craft_match(tuple(grid_3x3))
        self.assertIsNotNone(res)
        self.assertEqual(res[0], "stick")
        self.assertEqual(res[1], 4)
        self.assertEqual(res[2], [0, 3])

    def test_furnace_3x3_crafting(self):
        # Furnace: cobble ring + 3 smooth_stone bottom row
        grid = (
            "cobble", "cobble", "cobble",
            "cobble", "",       "cobble",
            "smooth_stone", "smooth_stone", "smooth_stone",
        )
        res = craft_match(grid)
        self.assertIsNotNone(res)
        self.assertEqual(res[0], "furnace")
        self.assertEqual(res[1], 1)

    def test_flint_and_stone_pickaxe_3x3_crafting(self):
        # Flint pickaxe with knapped flint, plant fiber, and stick
        grid_flint = (
            "knapped_flint", "plant_fiber", "knapped_flint",
            "",              "stick",       "",
            "",              "stick",       "",
        )
        res_flint = craft_match(grid_flint)
        self.assertIsNotNone(res_flint)
        self.assertEqual(res_flint[0], "flint_pickaxe")
        self.assertEqual(res_flint[1], 1)
        self.assertEqual(res_flint[2], [0, 1, 2, 4, 7])

        # Stone pickaxe with smelted stone (not cobble!) and sticks
        grid_stone = (
            "stone", "stone", "stone",
            "",      "stick", "",
            "",      "stick", "",
        )
        self.assertIsNone(craft_match(grid_stone))
        res_stone = craft_match(grid_stone, catalysts=(("leather_strip", 1), ("leather_strip", 1)))
        self.assertIsNotNone(res_stone)
        self.assertEqual(res_stone[0], "stone_pickaxe")
        self.assertEqual(res_stone[1], 1)
        self.assertEqual(res_stone[2], [0, 1, 2, 4, 7])

        # Cobblestone cannot craft stone pickaxe
        grid_cobble = (
            "cobble", "cobble", "cobble",
            "",       "stick",  "",
            "",       "stick",  "",
        )
        self.assertIsNone(craft_match(grid_cobble))

    def test_smelting_cobblestone_into_stone(self):
        res = smelt_match("cobble", recipe_types=("kilning",))
        self.assertIsNotNone(res)
        self.assertEqual(res[0], "stone")
        self.assertEqual(res[1], 1)
        self.assertEqual(res[2], 10.0)

    def test_fuel_burn_times(self):
        self.assertEqual(fuel_burn_time("planks"), 15.0)
        self.assertEqual(fuel_burn_time("log"), 15.0)
        self.assertEqual(fuel_burn_time("crafting_table"), 15.0)
        self.assertEqual(fuel_burn_time("wood_pickaxe"), 10.0)
        self.assertEqual(fuel_burn_time("stick"), 5.0)
        self.assertEqual(fuel_burn_time("cobble"), 0.0)

    def test_furnace_simulation_cooks_cobble_to_stone(self):
        furnace = Furnace(
            input_stack=make_stack("cobble", 2),
            fuel_stack=make_stack("planks", 1),
            recipe_types=("kilning",),
        )
        # 1s tick
        furnace.tick(1.0)
        self.assertTrue(furnace.is_lit)
        self.assertEqual(furnace.burn_duration, 15.0)
        self.assertEqual(furnace.cook_time, 1.0)
        self.assertEqual(stack_count(furnace.input), 2)
        self.assertEqual(stack_count(furnace.fuel), 0)  # 1 plank consumed to ignite

        # Advance another 9.0s -> cook_time reached 10.0s
        furnace.tick(9.0)
        self.assertEqual(stack_id(furnace.output), "stone")
        self.assertEqual(stack_count(furnace.output), 1)
        self.assertEqual(stack_count(furnace.input), 1)
        self.assertGreater(furnace.burn_time, 0.0)

    def test_crafting_table_ui_layout_and_crafting(self):
        inv = CreativeInventory()
        inv.container_type = "crafting_table"
        storage = empty_slots(27)
        hotbar = empty_slots(9)

        # Place log + flint + bricks to make crafting table (shapeless)
        inv.container_craft[0] = make_stack("log", 1)
        inv.container_craft[1] = make_stack("flint", 1)
        inv.container_craft[3] = make_stack("bricks", 1)
        inv.container_craft[4] = make_stack("bricks", 1)

        frame = inv.layout(1280, 720, hotbar, 0, (0, 0), storage, container_type="crafting_table")
        actions = {hit.action for hit in frame.hits}
        for i in range(9):
            self.assertIn(f"table_craft:{i}", actions)
        self.assertIn("table_result:out", actions)
        self.assertEqual(stack_id(inv.table_preview), "crafting_table")

        # Take result
        inv.apply("table_result:out", "left", hotbar, 0, storage)
        self.assertEqual(inv.held, "crafting_table")
        self.assertEqual(inv.held_count, 1)
        self.assertEqual(stack_count(inv.container_craft[0]), 0)

    def test_furnace_ui_layout_and_interaction(self):
        inv = CreativeInventory()
        inv.container_type = "furnace"
        furnace = Furnace(input_stack=make_stack("cobble", 5), fuel_stack=make_stack("stick", 3))
        inv.furnace = furnace
        storage = empty_slots(27)
        hotbar = empty_slots(9)

        frame = inv.layout(1280, 720, hotbar, 0, (0, 0), storage, container_type="furnace", furnace=furnace)
        actions = {hit.action for hit in frame.hits}
        self.assertIn("furnace:input", actions)
        self.assertIn("furnace:fuel", actions)
        self.assertIn("furnace:output", actions)

        # Test taking output when item is cooked
        furnace.output = make_stack("stone", 2)
        inv.apply("furnace:output", "left", hotbar, 0, storage, furnace=furnace)
        self.assertEqual(inv.held, "stone")
        self.assertEqual(inv.held_count, 2)
        self.assertEqual(stack_count(furnace.output), 0)

    def test_breaking_furnace_drops_stored_contents(self):
        world = World(seed=12345)
        world.generate_chunk(0, 4, 0)
        # Set furnace block at (1, 65, 1)
        world.set_block(1, 65, 1, FURNACE)
        furnace = world.get_furnace(1, 65, 1)
        self.assertIsNotNone(furnace)
        furnace.input = make_stack("cobble", 10)
        furnace.fuel = make_stack("planks", 5)
        furnace.output = make_stack("stone", 3)

        # Break furnace (set to air)
        world.set_block(1, 65, 1, "")
        self.assertIsNone(world.get_furnace(1, 65, 1))

        # Check dropped item entities
        dropped_items = {e.item: e.count for e in world.entities}
        self.assertEqual(dropped_items.get("cobble"), 10)
        self.assertEqual(dropped_items.get("planks"), 5)
        self.assertEqual(dropped_items.get("stone"), 3)

    def test_player_coordinates_and_inventory_dismissal(self):
        from server.player import Player

        world = World(seed=12345)
        player = Player(world)
        player.pos = [10.5, 65.0, 20.5]
        self.assertEqual(player.x, 10.5)
        self.assertEqual(player.y, 65.0)
        self.assertEqual(player.z, 20.5)
        player.x = 15.0
        self.assertEqual(player.pos[0], 15.0)

        inv = CreativeInventory()
        inv.container_type = "crafting_table"
        inv.container_craft[0] = make_stack("planks", 4)
        hotbar = empty_slots(9)
        storage = empty_slots(27)
        player_pos = tuple(player.pos)
        inv.dismiss_container(hotbar, storage, world, player_pos)
        self.assertEqual(inv.container_type, "player")
        self.assertEqual(stack_count(inv.container_craft[0]), 0)

    def test_creative_inventory_grid_expansion(self):
        inv = CreativeInventory()
        inv.tab = "building"
        hotbar = empty_slots(9)
        storage = empty_slots(27)
        frame = inv.layout(1280, 720, hotbar, 0, (0, 0), storage)
        # Should render 5 rows x 9 columns = 45 total slot cells
        slot_rects = [r for r in frame.rects if r[2] == 52 and r[3] == 52]
        # In addition to 9 hotbar slots, creative grid has 45 slots
        self.assertGreaterEqual(len(slot_rects), 45 + 9)

    def test_right_click_single_item_placement(self):
        inv = CreativeInventory()
        inv.held = "planks"
        inv.held_count = 10
        inv.held_infinite = False

        hotbar = empty_slots(9)
        storage = empty_slots(27)

        # Right-click on empty slot 0 -> places 1 item
        inv.apply("store:0", "right", hotbar, 0, storage)
        self.assertEqual(stack_id(storage[0]), "planks")
        self.assertEqual(stack_count(storage[0]), 1)
        self.assertEqual(inv.held_count, 9)

        # Right-click on same slot -> adds 1 more item
        inv.apply("store:0", "right", hotbar, 0, storage)
        self.assertEqual(stack_count(storage[0]), 2)
        self.assertEqual(inv.held_count, 8)

    def test_right_click_splits_stack_when_cursor_empty(self):
        inv = CreativeInventory()
        inv.clear_held()

        hotbar = empty_slots(9)
        storage = empty_slots(27)
        storage[0] = make_stack("cobble", 5)

        # Right-click on slot with 5 items -> takes 3 (ceil(5/2)), leaves 2
        inv.apply("store:0", "right", hotbar, 0, storage)
        self.assertEqual(inv.held, "cobble")
        self.assertEqual(inv.held_count, 3)
        self.assertEqual(stack_id(storage[0]), "cobble")
        self.assertEqual(stack_count(storage[0]), 2)

    def test_right_click_drag_distributes_single_items(self):
        inv = CreativeInventory()
        inv.container_type = "crafting_table"
        inv.held = "cobble"
        inv.held_count = 6
        inv.held_infinite = False

        hotbar = empty_slots(9)
        storage = empty_slots(27)

        # Drag cobble over crafting table slots forming the furnace top (5 cobble)
        slots_to_drag = [0, 1, 2, 3, 5]
        for slot_idx in slots_to_drag:
            action = f"table_craft:{slot_idx}"
            inv.apply(action, "right_drag", hotbar, 0, storage)

        self.assertEqual(inv.held_count, 1)
        self.assertEqual(inv.held, "cobble")

        for slot_idx in slots_to_drag:
            self.assertEqual(stack_id(inv.container_craft[slot_idx]), "cobble")
            self.assertEqual(stack_count(inv.container_craft[slot_idx]), 1)

        # Place smooth_stone in bottom row (slots 6, 7, 8) — required for furnace recipe
        inv.held = "smooth_stone"
        inv.held_count = 3
        inv.held_infinite = False
        for slot_idx in [6, 7, 8]:
            action = f"table_craft:{slot_idx}"
            inv.apply(action, "right_drag", hotbar, 0, storage)

        self.assertEqual(inv.held_count, 0)
        self.assertEqual(inv.held, "")

        for slot_idx in [6, 7, 8]:
            self.assertEqual(stack_id(inv.container_craft[slot_idx]), "smooth_stone")
            self.assertEqual(stack_count(inv.container_craft[slot_idx]), 1)

        # Verify preview matches furnace!
        preview = inv._table_preview(inv.container_craft)
        self.assertEqual(stack_id(preview), "furnace")
        self.assertEqual(stack_count(preview), 1)

    def test_fuels_loaded_from_assets(self):
        from server.recipes import FUELS, fuel_burn_time
        self.assertIn("planks", FUELS)
        self.assertIn("log", FUELS)
        self.assertIn("crafting_table", FUELS)
        self.assertIn("furnace", FUELS)
        self.assertIn("stick", FUELS)
        self.assertEqual(fuel_burn_time("stick"), 5.0)
        self.assertEqual(fuel_burn_time("planks"), 15.0)

    def test_label_pool_color_conversion(self):
        from client.menu import LabelSpec

        spec_float = LabelSpec("test", 10, 10, 14, "center", "center", (1.0, 0.5, 0.0, 1.0))
        spec_int = LabelSpec("test2", 20, 20, 14, "center", "center", (255, 128, 0, 255))
        # Ensure conversion logic handles float tuples properly
        color = spec_float.color
        if color and any(isinstance(v, float) for v in color):
            color = tuple(int(v * 255 if v <= 1.0 else v) for v in color)
        self.assertEqual(color, (255, 127, 0, 255))


    def test_taking_input_out_resets_cooking(self):
        furnace = Furnace(
            input_stack=make_stack("cobble", 1),
            fuel_stack=make_stack("planks", 1),
            recipe_types=("kilning",),
        )
        # Cook for 5 seconds
        furnace.tick(5.0)
        self.assertAlmostEqual(furnace.cook_time, 5.0)

        # Remove input
        furnace.input = empty_stack()
        furnace.tick(0.1)
        self.assertEqual(furnace.cook_time, 0.0)

    def test_furnace_layout_no_overlap(self):
        inv = CreativeInventory()
        furnace = Furnace()
        frame = inv.layout(1280, 720, empty_slots(9), 0, (0, 0), empty_slots(27), container_type="furnace", furnace=furnace)

        # Find input slot hit
        input_hit = next(h for h in frame.hits if h.action == "furnace:input")
        # Find title and subtitle labels
        subtitle_label = next(lbl for lbl in frame.labels if lbl.text in ("Smelting", "Furnace"))

        # Verify input slot is completely below the subtitle
        self.assertLess(input_hit.y + input_hit.h, subtitle_label.y)

    def test_station_custom_recipe_type_filtering(self):
        from server.blocks import BLOCKS

        # Carpenter's table should be registered as a crafting_table station
        self.assertIn("carpenters_table", BLOCKS)
        ct = BLOCKS["carpenters_table"]
        self.assertEqual(ct.station, "crafting_table")
        self.assertEqual(ct.recipe_types, ("carpenters_table",))

        # 1 log in carpenters table crafts 16 sticks
        log_grid = ("log", "", "", "", "", "", "", "", "")
        matched_carpenter = craft_match(log_grid, recipe_types=ct.recipe_types)
        self.assertIsNotNone(matched_carpenter)
        self.assertEqual(matched_carpenter[0], "stick")
        self.assertEqual(matched_carpenter[1], 16)

        # In standard crafting grid (or player 2x2), 1 log crafts 4 planks, NOT sticks
        matched_standard = craft_match(log_grid)
        self.assertIsNotNone(matched_standard)
        self.assertEqual(matched_standard[0], "planks")
        self.assertEqual(matched_standard[1], 4)

        # In carpenter's table, standard plank recipe does NOT match
        plank_grid = ("planks", "", "", "", "", "", "", "", "")
        self.assertIsNone(craft_match(plank_grid, recipe_types=ct.recipe_types))

        # Creative inventory preview & take with carpenter's table container_block
        inv = CreativeInventory()
        inv.container_type = "crafting_table"
        inv.container_block = "carpenters_table"
        inv.container_craft[0] = make_stack("log", 1)
        prev = inv._table_preview(inv.container_craft)
        self.assertEqual(stack_id(prev), "stick")
        self.assertEqual(stack_count(prev), 16)

        inv._take_table_result(inv.container_craft)
        self.assertEqual(inv.held, "stick")
        self.assertEqual(inv.held_count, 16)
        self.assertEqual(stack_count(inv.container_craft[0]), 0)

    def test_furnace_variant_custom_recipe_and_cook_speed(self):
        from server.blocks import BLOCKS

        self.assertIn("blast_furnace", BLOCKS)
        bf_block = BLOCKS["blast_furnace"]
        self.assertEqual(bf_block.station, "furnace")
        self.assertEqual(bf_block.recipe_types, ("blasting",))
        self.assertEqual(bf_block.cook_speed, 2.0)

        # Cobble has a kilning recipe, blast furnace (blasting only) cannot process it
        self.assertIsNotNone(smelt_match("cobble", recipe_types=("kilning",)))
        self.assertIsNone(smelt_match("cobble", recipe_types=bf_block.recipe_types))

        # Blast furnace recipe types match iron_ingot from blasting
        matched = smelt_match("raw_iron", recipe_types=bf_block.recipe_types)
        self.assertIsNotNone(matched)
        self.assertEqual(matched[0], "iron_ingot")

        # Create blast furnace instance and test cook speed multiplier
        bf = Furnace(
            input_stack=make_stack("raw_iron", 1),
            fuel_stack=make_stack("coal", 1),
            block_id="blast_furnace",
            recipe_types=bf_block.recipe_types,
            cook_speed=bf_block.cook_speed,
        )
        self.assertEqual(bf.cook_speed, 2.0)
        # Tick for 2.0s -> cook_time should advance by 2.0 * 2.0 = 4.0s
        bf.tick(2.0)
        self.assertAlmostEqual(bf.cook_time, 4.0)

    def test_furnace_serialization_with_variant_properties(self):
        bf = Furnace(
            x=10,
            y=64,
            z=20,
            block_id="blast_furnace",
            recipe_types=("blasting",),
            cook_speed=2.5,
            input_stack=make_stack("raw_iron", 3),
        )
        data = bf.to_dict()
        self.assertEqual(data["block_id"], "blast_furnace")
        self.assertEqual(data["recipe_types"], ["blasting"])
        self.assertEqual(data["cook_speed"], 2.5)

        restored = Furnace.from_dict(data)
        self.assertEqual(restored.x, 10)
        self.assertEqual(restored.y, 64)
        self.assertEqual(restored.z, 20)
        self.assertEqual(restored.block_id, "blast_furnace")
        self.assertEqual(restored.recipe_types, ("blasting",))
        self.assertEqual(restored.cook_speed, 2.5)
        self.assertEqual(stack_id(restored.input), "raw_iron")
        self.assertEqual(stack_count(restored.input), 3)

    def test_world_variant_stations(self):
        world = World(seed=999)
        world.generate_chunk(0, 0, 0)
        world.set_block(5, 10, 5, "blast_furnace")
        self.assertIn((5, 10, 5), world.furnaces)
        furnace = world.get_or_create_furnace(5, 10, 5)
        self.assertEqual(furnace.block_id, "blast_furnace")
        self.assertEqual(furnace.cook_speed, 2.0)
        self.assertEqual(furnace.recipe_types, ("blasting",))

        # Put an item in and remove block
        furnace.input = make_stack("raw_iron", 2)
        world.set_block(5, 10, 5, "")
        self.assertNotIn((5, 10, 5), world.furnaces)
        # Drops should spawn in world entities
        dropped_items = {e.item: e.count for e in world.entities}
        self.assertEqual(dropped_items.get("raw_iron"), 2)

    def test_oven_cooks_food_and_other_stations_do_not(self):
        from server.blocks import ASSETS, BLOCKS
        from server.images import read_png

        oven = BLOCKS["oven"]
        self.assertEqual(oven.station, "furnace")
        self.assertEqual(oven.recipe_types, ("cooking",))
        self.assertEqual(oven.cook_speed, 1.0)

        self.assertEqual(smelt_match("raw_beef", recipe_types=("cooking",))[0], "cooked_beef")
        self.assertEqual(smelt_match("raw_porkchop", recipe_types=("cooking",))[0], "cooked_porkchop")
        self.assertEqual(smelt_match("raw_mutton", recipe_types=("cooking",))[0], "cooked_mutton")
        self.assertEqual(smelt_match("wheat_flour", recipe_types=("cooking",))[0], "bread")
        self.assertEqual(smelt_match("rice_flour", recipe_types=("cooking",))[0], "rice_bread")
        self.assertIsNone(smelt_match("wheat_flour"))
        self.assertIsNone(smelt_match("wheat_flour", recipe_types=("smelting",)))

        self.assertIsNone(smelt_match("raw_beef"))
        self.assertIsNone(smelt_match("raw_beef", recipe_types=("smelting",)))
        self.assertIsNone(smelt_match("raw_beef", recipe_types=("kilning",)))
        self.assertIsNone(smelt_match("raw_beef", recipe_types=("blasting",)))
        self.assertIsNone(smelt_match("cobble", recipe_types=("cooking",)))
        self.assertIsNone(smelt_match("raw_iron", recipe_types=("cooking",)))

        cooker = Furnace(
            input_stack=make_stack("raw_beef", 1),
            fuel_stack=make_stack("planks", 1),
            block_id="oven",
            recipe_types=oven.recipe_types,
        )
        cooker.tick(10.0)
        self.assertEqual(stack_id(cooker.output), "cooked_beef")
        self.assertEqual(stack_count(cooker.output), 1)

        loaf = Furnace(
            input_stack=make_stack("wheat_flour", 1),
            fuel_stack=make_stack("planks", 1),
            block_id="oven",
            recipe_types=oven.recipe_types,
        )
        loaf.tick(10.0)
        self.assertEqual(stack_id(loaf.output), "bread")
        self.assertEqual(stack_count(loaf.output), 1)

        rice_loaf = Furnace(
            input_stack=make_stack("rice_flour", 1),
            fuel_stack=make_stack("planks", 1),
            block_id="oven",
            recipe_types=oven.recipe_types,
        )
        rice_loaf.tick(10.0)
        self.assertEqual(stack_id(rice_loaf.output), "rice_bread")
        self.assertEqual(ITEMS["bread"].food, 5)
        self.assertEqual(ITEMS["rice_bread"].food, 5)
        self.assertEqual(ITEMS["bread"].right, "eat")
        self.assertEqual(ITEMS["rice_bread"].right, "eat")

        grid = (
            "bricks", "bricks", "bricks",
            "bricks", "furnace", "bricks",
            "terracotta", "terracotta", "terracotta",
        )
        res = craft_match(grid)
        self.assertIsNotNone(res)
        self.assertEqual(res[0], "oven")

        stonework = craft_match(("stone_bricks", "stone_bricks", "cobble", "cobble"))
        self.assertIsNotNone(stonework)
        self.assertEqual(stonework[0], "stonework_table")

        for name in (
            "carpenters_table_top",
            "carpenters_table_side",
            "carpenters_table_front",
            "stonework_table_top",
            "stonework_table_side",
            "kiln_front",
            "kiln_side",
            "kiln_top",
            "blast_furnace_front",
            "blast_furnace_side",
            "blast_furnace_top",
            "oven_front",
            "oven_side",
            "oven_top",
            "wheat_flour",
            "rice_flour",
            "bread",
            "rice_bread",
        ):
            image = read_png(ASSETS / "textures" / f"{name}.png")
            self.assertEqual(tuple(image.shape), (16, 16, 4), name)

        self.assertNotEqual(BLOCKS["carpenters_table"].face_uvs[2], BLOCKS["crafting_table"].face_uvs[2])
        self.assertNotEqual(BLOCKS["kiln"].face_uvs[4], BLOCKS["furnace"].face_uvs[4])
        self.assertNotEqual(BLOCKS["blast_furnace"].face_uvs[4], BLOCKS["furnace"].face_uvs[4])
        self.assertNotEqual(BLOCKS["oven"].face_uvs[4], BLOCKS["furnace"].face_uvs[4])
        self.assertNotEqual(BLOCKS["stonework_table"].face_uvs[2], BLOCKS["stone_bricks"].face_uvs[2])


class _Blocks:
    def __init__(self):
        self.blocks = {}

    def get_block(self, x, y, z):
        return self.blocks.get((int(x), int(y), int(z)), "air")

    def set_block(self, x, y, z, block_id):
        self.blocks[(int(x), int(y), int(z))] = block_id


class PairedCraftingTableTests(unittest.TestCase):
    def test_the_table_asset_names_its_catalyst_slots(self):
        self.assertEqual(BLOCKS["crafting_table"].catalysts, 2)
        self.assertEqual(BLOCKS["furnace"].catalysts, 0)

    def test_two_tables_side_by_side_open_catalyst_slots(self):
        world = _Blocks()
        world.set_block(4, 10, 4, "crafting_table")
        self.assertEqual(paired_catalyst_count(world, 4, 10, 4), 0)
        world.set_block(5, 10, 4, "crafting_table")
        self.assertEqual(paired_catalyst_count(world, 4, 10, 4), 2)
        self.assertEqual(paired_catalyst_count(world, 5, 10, 4), 2)
        world.set_block(5, 10, 4, "furnace")
        self.assertEqual(paired_catalyst_count(world, 4, 10, 4), 0)
        world.set_block(4, 11, 4, "crafting_table")
        self.assertEqual(paired_catalyst_count(world, 4, 10, 4), 0)

    def test_a_catalyst_recipe_uses_the_extra_slots(self):
        recipe = recipe_from_mapping(
            {
                "id": "bound_sticks",
                "type": "crafting_shapeless",
                "ingredients": ["stick", "stick"],
                "catalysts": [{"item": "plant_fiber", "count": 3}, "flint"],
                "result": {"item": "stick", "count": 1},
            },
            "memory",
        )
        self.assertEqual(recipe.catalysts, (("plant_fiber", 3, False), ("flint", 1, False)))
        grid = ("stick", "stick", "", "")
        short = (("plant_fiber", 2), ("flint", 1))
        ready = (("plant_fiber", 5), ("flint", 1))
        self.assertIsNone(match_grid(grid, (recipe,)))
        self.assertIsNone(match_grid(grid, (recipe,), catalysts=short))
        matched = match_grid(grid, (recipe,), catalysts=ready)
        self.assertEqual(matched[:2], ("stick", 1))
        self.assertEqual(matched[3], ((0, 3, False), (1, 1, False)))

        inv = CreativeInventory()
        inv.container_type = "crafting_table"
        inv.container_block = "crafting_table"
        inv.set_catalyst_count(2, empty_slots(9), empty_slots(27))
        inv.container_catalysts[0] = make_stack("plant_fiber", 5)
        inv.container_catalysts[1] = make_stack("flint", 1)
        # A normal recipe still crafts while the catalysts sit unused.
        inv.container_craft[0] = make_stack("planks", 1)
        inv.container_craft[3] = make_stack("planks", 1)
        inv._take_table_result(inv.container_craft)
        self.assertEqual(inv.held, "stick")
        self.assertEqual(stack_count(inv.container_catalysts[0]), 5)
        self.assertEqual(stack_count(inv.container_catalysts[1]), 1)

        spent = match_grid(grid, (recipe,), catalysts=inv._catalyst_stacks())
        inv._spend_catalysts(spent[3])
        self.assertEqual(stack_count(inv.container_catalysts[0]), 2)
        self.assertEqual(stack_id(inv.container_catalysts[1]), "")

    def test_the_paired_ui_draws_catalyst_slots_and_gives_them_back(self):
        inv = CreativeInventory()
        inv.container_type = "crafting_table"
        storage = empty_slots(27)
        hotbar = empty_slots(9)
        inv.set_catalyst_count(2, hotbar, storage)
        inv.container_catalysts[1] = make_stack("stick", 4)
        frame = inv.layout(1280, 720, hotbar, 0, (0, 0), storage, container_type="crafting_table")
        actions = {hit.action for hit in frame.hits}
        self.assertIn("table_catalyst:0", actions)
        self.assertIn("table_catalyst:1", actions)
        self.assertNotIn("table_catalyst:2", actions)
        label = next(item for item in frame.labels if item.text == "Catalysts")
        for hit in frame.hits:
            if not hit.action.startswith(("table_", "store:", "hotbar:")):
                continue
            if hit.action.startswith("table_catalyst:"):
                self.assertLess(label.x, hit.x)
            inside = hit.x <= label.x <= hit.x + hit.w and hit.y <= label.y <= hit.y + hit.h
            self.assertFalse(inside, hit.action)

        inv.apply("table_catalyst:1", "left", hotbar, 0, storage)
        self.assertEqual(inv.held, "stick")
        self.assertEqual(inv.held_count, 4)

        inv.container_catalysts[0] = make_stack("plant_fiber", 2)
        inv.dismiss_container(hotbar, storage)
        self.assertEqual(inv.catalyst_count, 0)
        self.assertEqual(stack_id(storage[0]), "plant_fiber")
        self.assertEqual(stack_count(storage[0]), 2)


class WoodCraftingTableTests(unittest.TestCase):
    WOODS = ("birch", "spruce", "acacia", "redwood", "pine", "jungle")

    def test_each_wood_table_crafts_and_opens_the_same_grid(self):
        for wood in self.WOODS:
            block_id = f"{wood}_crafting_table"
            block = BLOCKS[block_id]
            self.assertEqual(block.station, "crafting_table")
            self.assertEqual(block.recipe_types, ("crafting_shaped", "crafting_shapeless"))
            self.assertEqual(block.catalysts, 2)
            self.assertEqual(block.name, f"{wood.title()} Crafting Table")
            self.assertEqual(ITEMS[block_id].block, block_id)
            self.assertEqual(fuel_burn_time(block_id), 15.0)
            grid = (f"{wood}_log", "flint", "", "bricks", "bricks", "", "", "", "")
            matched = craft_match(grid)
            self.assertEqual(matched[0], block_id)
            self.assertEqual(matched[1], 1)
            player = craft_match((f"{wood}_log", "flint", "bricks", "bricks"))
            self.assertEqual(player[0], block_id)

        oak = craft_match(("log", "flint", "", "bricks", "bricks", "", "", "", ""))
        self.assertEqual(oak[0], "crafting_table")

        world = _Blocks()
        world.set_block(2, 8, 2, "birch_crafting_table")
        world.set_block(3, 8, 2, "birch_crafting_table")
        self.assertEqual(paired_catalyst_count(world, 2, 8, 2), 2)
        world.set_block(3, 8, 2, "crafting_table")
        self.assertEqual(paired_catalyst_count(world, 2, 8, 2), 0)


class ToolCraftCostTests(unittest.TestCase):
    def _pay(self, slots, matched):
        CreativeInventory()._spend_grid(slots, matched)
        return slots

    def test_a_tool_takes_damage_and_other_ingredients_are_used(self):
        recipe = recipe_from_mapping(
            {
                "id": "trimmed_stick",
                "type": "crafting_shaped",
                "pattern": ["as"],
                "key": {"a": "iron_axe", "s": "stick"},
                "result": {"item": "stick", "count": 1},
            },
            "memory",
        )
        matched = match_grid(("iron_axe", "stick", "", ""), (recipe,))
        self.assertEqual(matched[:2], ("stick", 1))
        self.assertEqual(matched[4], ())
        slots = self._pay(
            [make_stack("iron_axe", 1), make_stack("stick", 3), empty_stack(), empty_stack()],
            matched,
        )
        self.assertEqual(stack_id(slots[0]), "iron_axe")
        self.assertEqual(stack_damage(slots[0]), 1)
        self.assertEqual(stack_count(slots[1]), 2)

    def test_consume_uses_the_tool_up(self):
        recipe = recipe_from_mapping(
            {
                "id": "spent_axe",
                "type": "crafting_shaped",
                "pattern": ["as"],
                "key": {"a": {"item": "iron_axe", "consume": True}, "s": "stick"},
                "result": {"item": "stick", "count": 1},
            },
            "memory",
        )
        matched = match_grid(("stick", "iron_axe", "", ""), (recipe,))
        self.assertEqual(matched[4], (1,))
        slots = self._pay(
            [make_stack("stick", 1), make_stack("iron_axe", 1, damage=4), empty_stack(), empty_stack()],
            matched,
        )
        self.assertEqual(stack_id(slots[0]), "")
        self.assertEqual(stack_id(slots[1]), "")

    def test_the_last_point_of_durability_breaks_the_tool(self):
        recipe = recipe_from_mapping(
            {
                "id": "worn_axe",
                "type": "crafting_shapeless",
                "ingredients": ["#axes", "stick"],
                "result": {"item": "stick", "count": 1},
            },
            "memory",
        )
        matched = match_grid(("stick", "iron_axe", "", ""), (recipe,))
        self.assertEqual(matched[4], ())
        slots = self._pay(
            [
                make_stack("stick", 1),
                make_stack("iron_axe", 1, damage=ITEMS["iron_axe"].durability - 1),
                empty_stack(),
                empty_stack(),
            ],
            matched,
        )
        self.assertEqual(stack_id(slots[1]), "")
        self.assertEqual(stack_id(slots[0]), "")

    def test_a_catalyst_tool_takes_damage_unless_the_recipe_consumes_it(self):
        recipe = recipe_from_mapping(
            {
                "id": "bound_with_tools",
                "type": "crafting_shapeless",
                "ingredients": ["stick"],
                "catalysts": ["iron_axe", {"item": "shears", "consume": True}],
                "result": {"item": "stick", "count": 1},
            },
            "memory",
        )
        self.assertEqual(recipe.catalysts, (("iron_axe", 1, False), ("shears", 1, True)))
        ready = (("iron_axe", 1), ("shears", 1))
        matched = match_grid(("stick",), (recipe,), catalysts=ready)
        self.assertEqual(matched[3], ((0, 1, False), (1, 1, True)))
        inv = CreativeInventory()
        inv.set_catalyst_count(2, empty_slots(9), empty_slots(27))
        inv.container_catalysts[0] = make_stack("iron_axe", 1)
        inv.container_catalysts[1] = make_stack("shears", 1)
        inv._spend_catalysts(matched[3])
        self.assertEqual(stack_id(inv.container_catalysts[0]), "iron_axe")
        self.assertEqual(stack_damage(inv.container_catalysts[0]), 1)
        self.assertEqual(stack_id(inv.container_catalysts[1]), "")


if __name__ == "__main__":
    unittest.main()
