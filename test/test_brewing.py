import unittest

from server.blocks import BLOCKS, CREATIVE
from server.brewing import (
    BrewingSystem,
    campfire_elements,
    cauldron_allows_fluid,
    cauldron_elements,
    find_brew_recipe,
    is_campfire_block,
    is_cauldron_block,
)
from server.fluid import (
    FLUIDS,
    get_bottle_fluid,
    get_filled_bottle,
    is_empty_bottle,
    is_filled_bottle,
)
from server.items import ITEMS
from server.recipes import craft_match, find_fluid_meet, smelt_match
from server.stacks import stack_id


class _BrewWorld:
    def __init__(self):
        self.blocks = {}
        self.store = None
        self.spawned = []

    def get_block(self, x, y, z):
        return self.blocks.get((int(x), int(y), int(z)), "air")

    def set_block(self, x, y, z, block_id, simulate=True):
        self.blocks[(int(x), int(y), int(z))] = block_id
        return True

    def spawn_item(self, item, count=1, pos=None, damage=0):
        self.spawned.append((item, count, damage))


class BrewingTests(unittest.TestCase):
    def test_cauldrons_and_campfire_are_registered(self):
        for bid in ("cauldron", "wood_cauldron", "clay_cauldron"):
            self.assertTrue(is_cauldron_block(bid), bid)
            self.assertIn(bid, ITEMS)
        self.assertTrue(is_campfire_block("campfire"))
        self.assertIn("campfire", ITEMS)
        for potion in ("awkward_potion", "poison_potion", "swiftness_potion"):
            self.assertNotIn(potion, CREATIVE)
        self.assertFalse(BLOCKS["cauldron"].full_cube)
        self.assertGreater(len(BLOCKS["cauldron"].elements), 4)
        self.assertFalse(BLOCKS["campfire"].full_cube)
        self.assertGreater(len(BLOCKS["campfire"].elements), 2)

    def test_cauldron_and_campfire_craft(self):
        iron = craft_match(("iron_ingot", "", "iron_ingot", "iron_ingot", "", "iron_ingot", "iron_ingot", "iron_ingot", "iron_ingot"))
        self.assertIsNotNone(iron)
        self.assertEqual(iron[0], "cauldron")
        wood = craft_match(("planks", "", "planks", "planks", "", "planks", "planks", "planks", "planks"))
        self.assertEqual(wood[0], "wood_cauldron")
        clay = craft_match(("brick", "", "brick", "brick", "", "brick", "brick", "brick", "brick"))
        self.assertEqual(clay[0], "clay_cauldron")
        camp = craft_match(("", "stick", "", "stick", "charcoal", "stick", "log", "log", "log"))
        self.assertEqual(camp[0], "campfire")

    def test_wood_cauldron_refuses_lava(self):
        self.assertTrue(cauldron_allows_fluid("cauldron", "lava"))
        self.assertFalse(cauldron_allows_fluid("wood_cauldron", "lava"))
        self.assertTrue(cauldron_allows_fluid("wood_cauldron", "water"))
        self.assertTrue(cauldron_allows_fluid("wood_cauldron", "poison_potion"))

    def test_brew_recipes_match_fluid_fire_and_cauldron(self):
        awkward = find_brew_recipe("knapped_flint", "water", "cauldron", "fire")
        self.assertIsNotNone(awkward)
        self.assertEqual(awkward.result_fluid, "awkward_potion")
        poison = find_brew_recipe("spider_eye", "awkward_potion", "wood_cauldron", "fire")
        self.assertEqual(poison.result_fluid, "poison_potion")
        fire_res = find_brew_recipe("sulfur", "awkward_potion", "cauldron", "fire")
        self.assertEqual(fire_res.result_fluid, "fire_resistance_potion")
        self.assertIsNone(find_brew_recipe("sulfur", "awkward_potion", "wood_cauldron", "fire"))
        weakness = find_brew_recipe("rotten_flesh", "awkward_potion", "cauldron", "fire")
        self.assertEqual(weakness.result_fluid, "weakness_potion")
        harming = find_brew_recipe("cactus", "awkward_potion", "wood_cauldron", "fire")
        self.assertEqual(harming.result_fluid, "harming_potion")

    def test_heated_cauldron_converts_the_fluid(self):
        world = _BrewWorld()
        world.blocks[(2, 10, 2)] = "cauldron"
        world.blocks[(2, 9, 2)] = "campfire"
        brewing = BrewingSystem(world)
        brewing.light_campfire(2, 9, 2)
        self.assertTrue(brewing.fill_cauldron(2, 10, 2, "water"))
        self.assertTrue(brewing.add_ingredient(2, 10, 2, "knapped_flint"))
        brewing.update(8.0)
        self.assertEqual(brewing.cauldron_at(2, 10, 2).fluid, "awkward_potion")
        self.assertEqual(brewing.cauldron_at(2, 10, 2).ingredient, "")
        world.brewing = brewing
        filled = cauldron_elements(world, 2, 10, 2, BLOCKS["cauldron"])
        self.assertGreater(len(filled), len(BLOCKS["cauldron"].elements))

    def test_lava_under_cauldron_also_heats(self):
        world = _BrewWorld()
        world.blocks[(3, 12, 3)] = "cauldron"
        world.blocks[(3, 11, 3)] = "lava"
        brewing = BrewingSystem(world)
        self.assertTrue(brewing.fill_cauldron(3, 12, 3, "water"))
        self.assertTrue(brewing.add_ingredient(3, 12, 3, "knapped_flint"))
        brewing.update(10.0)
        self.assertEqual(brewing.cauldron_at(3, 12, 3).fluid, "awkward_potion")

    def test_campfire_cooks_food_while_lit(self):
        world = _BrewWorld()
        world.blocks[(4, 8, 4)] = "campfire"
        brewing = BrewingSystem(world)
        brewing.light_campfire(4, 8, 4)
        self.assertEqual(brewing.add_cook_item(4, 8, 4, "raw_beef"), 1)
        cooked = smelt_match("raw_beef", recipe_types=("cooking",))
        brewing.update(float(cooked[2]))
        taken = brewing.take_cook_item(4, 8, 4)
        self.assertEqual(stack_id(taken), "cooked_beef")
        world.brewing = brewing
        brewing.light_campfire(4, 8, 4)
        brewing.add_cook_item(4, 8, 4, "raw_beef")
        lit = campfire_elements(world, 4, 8, 4, BLOCKS["campfire"])
        self.assertGreater(len(lit), len(BLOCKS["campfire"].elements))

    def test_potion_fluids_flow_and_carry_effects(self):
        poison = FLUIDS["poison_potion"]
        swift = FLUIDS["swiftness_potion"]
        thick = FLUIDS["strength_potion"]
        self.assertEqual(poison.flow_distance, 5)
        self.assertEqual(swift.flow_distance, 7)
        self.assertEqual(thick.flow_distance, 3)
        self.assertEqual(poison.effects[0]["id"], "poison")
        self.assertEqual(swift.effects[0]["id"], "speed")
        self.assertEqual(find_fluid_meet("poison_potion", "water"), "awkward_potion")
        self.assertEqual(find_fluid_meet("healing_potion", "poison_potion"), "awkward_potion")

    def test_glass_bottles_craft_and_fill_from_a_cauldron(self):
        bottles = craft_match(("glass", "", "glass", "", "glass", "", "", "", ""))
        self.assertIsNotNone(bottles)
        self.assertEqual(bottles[0], "glass_bottle")
        self.assertEqual(bottles[1], 3)
        self.assertTrue(is_empty_bottle("glass_bottle"))
        self.assertTrue(is_filled_bottle("healing_potion_bottle"))
        self.assertEqual(get_filled_bottle("glass_bottle", "healing_potion"), "healing_potion_bottle")
        self.assertEqual(get_bottle_fluid("poison_potion_bottle"), "poison_potion")
        self.assertIn("glass_bottle", ITEMS)
        self.assertIn("water_bottle", ITEMS)
        world = _BrewWorld()
        world.blocks[(1, 8, 1)] = "cauldron"
        brewing = BrewingSystem(world)
        self.assertTrue(brewing.fill_cauldron(1, 8, 1, "healing_potion"))
        pot = brewing.cauldron_at(1, 8, 1)
        self.assertEqual(pot.level, 3)
        self.assertEqual(brewing.scoop_cauldron(1, 8, 1, doses=1), "healing_potion")
        self.assertEqual(brewing.cauldron_at(1, 8, 1).level, 2)
        self.assertEqual(brewing.scoop_cauldron(1, 8, 1, doses=1), "healing_potion")
        self.assertEqual(brewing.scoop_cauldron(1, 8, 1, doses=1), "healing_potion")
        self.assertEqual(brewing.cauldron_at(1, 8, 1).fluid, "")
        self.assertTrue(brewing.fill_cauldron(1, 8, 1, "water", doses=1))
        self.assertEqual(brewing.cauldron_at(1, 8, 1).level, 1)
        self.assertTrue(brewing.fill_cauldron(1, 8, 1, "water", doses=1))
        self.assertEqual(brewing.cauldron_at(1, 8, 1).level, 2)

    def test_water_source_on_an_empty_cauldron_pours_in(self):
        world = _BrewWorld()
        world.blocks[(5, 10, 5)] = "cauldron"
        world.blocks[(5, 11, 5)] = "water"
        brewing = BrewingSystem(world)
        brewing.get_or_create_cauldron(5, 10, 5, block_id="cauldron")
        brewing.update(0.05)
        self.assertEqual(world.get_block(5, 11, 5), "air")
        pot = brewing.cauldron_at(5, 10, 5)
        self.assertEqual(pot.fluid, "water")
        self.assertEqual(pot.level, 3)
        world.blocks[(5, 11, 5)] = "water"
        brewing.update(0.05)
        self.assertEqual(world.get_block(5, 11, 5), "water")

    def test_cauldron_blocks_some_skylight(self):
        from server.lighting import get_block_opacity

        self.assertEqual(get_block_opacity(BLOCKS["cauldron"]), 2)
        self.assertEqual(get_block_opacity(BLOCKS["wood_cauldron"]), 2)

    def test_cauldron_shows_the_ingredient_item_texture(self):
        from server.blocks import ATLAS_UVS, item_world_uv

        self.assertIn("knapped_flint", ATLAS_UVS)
        flint_uv = item_world_uv("knapped_flint")
        water_uv = item_world_uv("water")
        self.assertIsNotNone(flint_uv)
        self.assertNotEqual(flint_uv, water_uv)
        world = _BrewWorld()
        world.blocks[(2, 10, 2)] = "cauldron"
        brewing = BrewingSystem(world)
        self.assertTrue(brewing.fill_cauldron(2, 10, 2, "water"))
        self.assertTrue(brewing.add_ingredient(2, 10, 2, "knapped_flint"))
        world.brewing = brewing
        filled = cauldron_elements(world, 2, 10, 2, BLOCKS["cauldron"])
        uvs = []
        for element in filled:
            uvs.extend((element.get("faces") or {}).values())
        self.assertIn(flint_uv, uvs)

    def test_splash_bottles_craft_and_fill(self):
        from server.fluid import get_filled_bottle, is_empty_bottle, is_splash_bottle

        made = craft_match(("glass_bottle", "sulfur"))
        self.assertIsNotNone(made)
        self.assertEqual(made[0], "splash_bottle")
        self.assertTrue(is_empty_bottle("splash_bottle"))
        self.assertTrue(is_splash_bottle("splash_bottle"))
        converted = craft_match(("poison_potion_bottle", "sulfur"))
        self.assertEqual(converted[0], "splash_poison_potion_bottle")
        self.assertTrue(is_splash_bottle("splash_poison_potion_bottle"))
        self.assertEqual(get_filled_bottle("splash_bottle", "poison_potion"), "splash_poison_potion_bottle")
        self.assertIn("splash_healing_potion_bottle", ITEMS)
        self.assertEqual(ITEMS["healing_potion_bottle"].tabs, ("potions",))
        self.assertIn("potions", ITEMS["splash_bottle"].tabs)
