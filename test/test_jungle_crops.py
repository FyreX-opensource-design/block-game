import unittest

from server.biomes import BIOMES, all_biomes, biome_at
from server.blocks import AIR, BLOCKS, can_place_block, can_sustain_plant
from server.crops import CROPS
from server.items import ITEMS
from server.loot import get_block_drops
from server.recipes import craft_match
from server.tags import has_item_tag
from server.trees import DECORATORS
from server.world import World, tree_at


def _flat_world():
    world = World(seed=1, caves=[])
    world.load_chunk(0, 5, 0)
    world.chunks[(0, 5, 0)].data.fill(0)
    return world


def _biome(biome_id):
    for biome in all_biomes(BIOMES):
        if biome.id == biome_id:
            return biome
    raise KeyError(biome_id)


class _FixedRng:
    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value

    def randint(self, low, high):
        return low


class NewCropTests(unittest.TestCase):
    def test_rice_reaches_farther_water_than_wheat(self):
        rice = next(crop for crop in CROPS if crop.id == "rice")
        wheat = next(crop for crop in CROPS if crop.id == "wheat")
        self.assertGreater(rice.water_radius, wheat.water_radius)
        self.assertEqual(ITEMS["rice_seeds"].block, "rice_0")
        self.assertEqual(ITEMS["rice"].right, "eat")
        self.assertIn("wild_rice", [dec.id for dec in _biome("plains").decorations])

        world = _flat_world()
        world.set_block(2, 80, 5, "farmland")
        world.set_block(2, 81, 5, "rice_0")
        world.set_block(10, 80, 5, "water")
        world.crops.timers[(2, 81, 5)][1] = 0.01
        world.update_crops(1.0)
        self.assertEqual(world.get_block(2, 81, 5), "rice_1")
        world.update_transformations(90)
        self.assertEqual(world.get_block(2, 80, 5), "farmland")

        dry = _flat_world()
        dry.set_block(2, 80, 5, "farmland")
        dry.set_block(2, 81, 5, "wheat_0")
        dry.set_block(10, 80, 5, "water")
        dry.update_transformations(90)
        self.assertEqual(dry.get_block(2, 80, 5), "dirt")

    def test_pepper_is_a_farm_crop_and_corn_grows_upward(self):
        pepper = next(crop for crop in CROPS if crop.id == "pepper")
        corn = next(crop for crop in CROPS if crop.id == "corn")
        self.assertEqual(pepper.water_radius, 4)
        self.assertEqual(corn.height, 3)
        self.assertEqual(corn.stalk, "corn_stalk")
        self.assertEqual(BLOCKS["corn_0"].valid_ground, ("farmland",))
        self.assertTrue(can_sustain_plant("corn_2", "corn_stalk"))
        self.assertIn("wild_pepper", [dec.id for dec in _biome("savanna").decorations])

        world = _flat_world()
        world.set_block(2, 80, 5, "farmland")
        world.set_block(4, 81, 5, "water")
        hit = {"x": 2, "y": 80, "z": 5, "ny": 1}
        self.assertTrue(can_place_block(world, 2, 81, 5, "corn_0", hit=hit))
        world.set_block(2, 81, 5, "corn_0")
        self.assertEqual(world.get_block(2, 82, 5), AIR)
        for _stage in range(2):
            world.crops.timers[(2, 81, 5)][1] = 0.01
            world.update_crops(1.0)
        self.assertEqual(world.get_block(2, 81, 5), "corn_2")
        self.assertEqual(world.get_block(2, 82, 5), "corn_stalk")
        self.assertEqual(world.get_block(2, 83, 5), "corn_stalk")
        ripe = {item for item, _count in get_block_drops("corn_7", rng=_FixedRng(0))}
        self.assertEqual(ripe, {"corn", "corn_seeds"})
        self.assertEqual(get_block_drops("corn_stalk"), [])

    def test_bushes_can_be_picked_and_berries_grind(self):
        coffee = next(crop for crop in CROPS if crop.id == "coffee")
        self.assertTrue(coffee.bush)
        self.assertEqual(ITEMS["coffee_beans"].block, "coffee_0")
        self.assertEqual(ITEMS["blueberry"].block, "blueberry_0")
        self.assertTrue(has_item_tag("blueberry", "berries"))
        self.assertTrue(has_item_tag("raspberry", "berries"))
        self.assertTrue(has_item_tag("blackberry", "berries"))
        self.assertTrue(has_item_tag("berries", "berries"))
        from server.mortar import find_mortar_recipe

        recipe = find_mortar_recipe(["blueberry"])
        self.assertEqual(recipe.result, "berry_jam")
        self.assertEqual(find_mortar_recipe(["raspberry"]).result, "berry_jam")
        self.assertEqual(find_mortar_recipe(["rice"]).result, "rice_flour")

        world = _flat_world()
        world.set_block(2, 80, 5, "grass")
        hit = {"x": 2, "y": 80, "z": 5, "ny": 1}
        self.assertTrue(can_place_block(world, 2, 81, 5, "coffee_0", hit=hit))
        world.set_block(2, 81, 5, "coffee_2")
        drops = world.harvest_bush(2, 81, 5)
        self.assertEqual(drops, (("coffee_beans", 1),))
        self.assertEqual(world.get_block(2, 81, 5), "coffee_1")
        self.assertEqual(world.entities[-1].item, "coffee_beans")
        self.assertIn("wild_coffee", [dec.id for dec in _biome("jungle").decorations])
        self.assertIn("wild_blueberry", [dec.id for dec in _biome("forest").decorations])

    def test_cocoa_drops_leaves_that_make_green_dye(self):
        cocoa = next(crop for crop in CROPS if crop.id == "cocoa")
        self.assertFalse(cocoa.needs_water)
        self.assertEqual(cocoa.extra, "cocoa_leaves")
        self.assertEqual(ITEMS["cocoa_beans"].block, "cocoa_0")
        ripe = {item for item, _count in get_block_drops("cocoa_5", rng=_FixedRng(0))}
        self.assertEqual(ripe, {"cocoa_beans", "cocoa_leaves"})
        young = {item for item, _count in get_block_drops("cocoa_1")}
        self.assertEqual(young, {"cocoa_beans"})
        made = craft_match(("cocoa_leaves",))
        self.assertEqual(made[:2], ("green_dye", 1))
        self.assertNotEqual(ITEMS["apple_sauce"].texture, "apple")
        self.assertNotEqual(ITEMS["berry_jam"].texture, "apple")

    def test_jungle_wood_trees_and_biome(self):
        trees = {tree.id: tree for tree in DECORATORS}
        self.assertEqual(trees["jungle"].trunk, "jungle_log")
        self.assertEqual(trees["jungle"].leaves, "jungle_leaves")
        self.assertEqual(trees["jungle_canopy"].shape, "branching")
        jungle = _biome("jungle")
        self.assertEqual(jungle.variant_of, "forest")
        self.assertEqual([tree.id for tree in jungle.trees], ["jungle", "jungle_canopy"])
        self.assertIn("wild_cocoa", [dec.id for dec in jungle.decorations])

        found = None
        for z in range(-800, 801, 8):
            for x in range(-800, 801, 8):
                if biome_at(x, z, 3, BIOMES).id == "jungle":
                    found = (x, z)
                    break
            if found is not None:
                break
        self.assertIsNotNone(found, "warm forests should include jungle")
        ax, az = found
        spot = None
        for z in range(az - 64, az + 65):
            for x in range(ax - 64, ax + 65):
                if biome_at(x, z, 3, BIOMES).id != "jungle":
                    continue
                if tree_at(x, z, 3):
                    spot = (x, z)
                    break
            if spot is not None:
                break
        self.assertIsNotNone(spot, "jungle should grow trees")
        x, z = spot
        world = World(seed=3, caves=[])
        world.generate_column(x // 16, z // 16)
        column = [world.get_block(x, y, z) for y in range(40, 140)]
        self.assertIn("jungle_log", column)
        self.assertIn("jungle_leaves", column)
