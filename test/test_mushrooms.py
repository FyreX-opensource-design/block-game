import unittest

from server.biomes import BIOMES, all_biomes, biome_at
from server.blocks import BLOCKS, WATER_LEVEL
from server.brewing import find_brew_recipe
from server.entity import EQUIPMENT_DROP_CHANCE
from server.items import ITEMS
from server.noise import terrain_height
from server.potions import POTIONS, POTION_BY_FLUID
from server.recipes import craft_match
from server.skylands import SKYLANDS_BIOMES, island_top
from server.trees import DECORATORS
from server.world import World, tree_blocks


class MushroomContentTests(unittest.TestCase):
    def test_held_tools_drop_rarely(self):
        self.assertLessEqual(EQUIPMENT_DROP_CHANCE, 0.08)
        self.assertGreater(EQUIPMENT_DROP_CHANCE, 0.0)

    def test_mushroom_woods_craft_planks_and_grow_caps(self):
        for wood, plant in (
            ("brown_bolete", "brown_shroom"),
            ("red_toadstool", "red_shroom"),
            ("ink_cap", "ink_shroom"),
            ("glowcap", "glow_shroom"),
        ):
            self.assertIn(f"{wood}_stem", BLOCKS)
            self.assertIn(f"{wood}_cap", BLOCKS)
            self.assertIn(f"{wood}_planks", ITEMS)
            made = craft_match((f"{wood}_stem", "", "", "", "", "", "", "", ""))
            self.assertIsNotNone(made)
            self.assertEqual(made[0], f"{wood}_planks")
            self.assertEqual(made[1], 4)
            tree = next(item for item in DECORATORS if item.id == wood)
            self.assertEqual(tree.shape, "mushroom")
            placed = tree_blocks(tree, 4, 70, 4, 3)
            kinds = {block_id for _x, _y, _z, block_id, _replace in placed}
            self.assertIn(f"{wood}_stem", kinds)
            self.assertIn(f"{wood}_cap", kinds)
            self.assertIn(plant, ITEMS)

    def test_small_shrooms_brew_potion_bases(self):
        awkward = find_brew_recipe("brown_shroom", "water", "cauldron", "fire")
        self.assertIsNotNone(awkward)
        self.assertEqual(awkward.result_fluid, "awkward_potion")
        thick = find_brew_recipe("red_shroom", "water", "cauldron", "fire")
        self.assertEqual(thick.result_fluid, "thick_potion")
        strange = find_brew_recipe("ink_shroom", "water", "wood_cauldron", "fire")
        self.assertEqual(strange.result_fluid, "strange_potion")
        glow = find_brew_recipe("glow_shroom", "water", "cauldron", "fire")
        self.assertEqual(glow.result_fluid, "glowceilal_potion")
        self.assertIn("thick", POTIONS)
        self.assertIn("strange", POTIONS)
        self.assertIn("glowceilal", POTIONS)
        self.assertEqual(POTION_BY_FLUID["glowceilal_potion"].id, "glowceilal")
        self.assertIn("thick_potion_bottle", ITEMS)
        self.assertIn("glowceilal_potion_bottle", ITEMS)
        glow_plant = BLOCKS["glow_shroom"]
        self.assertGreater(glow_plant.emission[3], 0)

    def test_redwood_forests_grow_small_mushrooms(self):
        catalog = {biome.id: biome for biome in all_biomes(BIOMES)}
        redwood = catalog["redwood_forest"]
        names = [dec.id for dec in redwood.decorations]
        self.assertIn("brown_shroom", names)
        self.assertIn("red_shroom", names)
        self.assertIn("ink_shroom", names)

    def test_mushroom_isles_are_ocean_islands_of_mycelium(self):
        catalog = {biome.id: biome for biome in all_biomes(BIOMES)}
        isles = catalog["mushroom_isles"]
        self.assertEqual(isles.variant_of, "ocean")
        self.assertEqual(isles.surface, "mycelium")
        self.assertEqual([tree.id for tree in isles.trees], ["brown_bolete", "red_toadstool", "ink_cap"])
        found = None
        for z in range(-960, 961, 8):
            for x in range(-960, 961, 8):
                if biome_at(x, z, 1, BIOMES).id != "mushroom_isles":
                    continue
                height = terrain_height(x, z, 1, BIOMES)
                if height >= WATER_LEVEL + 3:
                    found = (x, z, height)
                    break
            if found:
                break
        self.assertIsNotNone(found, "mushroom isles should keep a grassy interior")
        x, z, height = found
        world = World(seed=1, caves=[], load_entities=False)
        world.load_chunk(x // 16, height // 16, z // 16)
        self.assertEqual(world.get_block(x, height, z), "mycelium")

    def test_skylands_glowshroom_isle_follows_the_overworld_clock_biome_style(self):
        catalog = {biome.id: biome for biome in all_biomes(SKYLANDS_BIOMES)}
        grove = catalog["glowshroom_isle"]
        self.assertEqual(grove.variant_of, "sky_meadow")
        self.assertEqual(grove.surface, "glow_mycelium")
        self.assertEqual([tree.id for tree in grove.trees], ["glowcap"])
        self.assertIn("glow_shroom", [dec.id for dec in grove.decorations])
        found = None
        for z in range(-480, 481, 12):
            for x in range(-480, 481, 12):
                if biome_at(x, z, 7, SKYLANDS_BIOMES).id != "glowshroom_isle":
                    continue
                top = island_top(x, z, 7)
                if top >= 8:
                    found = (x, z, top)
                    break
            if found:
                break
        self.assertIsNotNone(found, "glowshroom isles should appear among the sky meadows")
        x, z, top = found
        world = World(seed=7, dimension="skylands", caves=[], load_entities=False)
        world.load_chunk(x // 16, top // 16, z // 16)
        self.assertEqual(world.get_block(x, top, z), "glow_mycelium")
