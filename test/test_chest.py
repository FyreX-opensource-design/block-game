import tempfile
import unittest

from types import SimpleNamespace

from client.inventory import CreativeInventory
from server.blocks import ASSETS, BLOCKS
from server.chest import (
    Chest,
    ChestSystem,
    chest_grid_shape,
    chest_slot_count,
    is_chest_block,
)
from server.images import read_png
from server.items import ITEMS
from server.recipes import craft_match, fuel_burn_time
from server.stacks import empty_slots, make_stack, stack_count, stack_id
from server.storage import WorldCatalog
from server.world import World


WOODS = (
    ("oak", "planks", "oak_chest"),
    ("birch", "birch_planks", "birch_chest"),
    ("spruce", "spruce_planks", "spruce_chest"),
    ("pine", "pine_planks", "pine_chest"),
    ("acacia", "acacia_planks", "acacia_chest"),
    ("redwood", "redwood_planks", "redwood_chest"),
    ("jungle", "jungle_planks", "jungle_chest"),
)


def _world(store=None, seed=1):
    return World(
        seed=seed,
        store=store,
        caves=[],
        ores=[],
        features=[],
        underground_biomes=[],
    )


class ChestAssetTests(unittest.TestCase):
    def test_wood_chests_are_fifteen_slots_and_craft_from_that_plank(self):
        for wood, plank, chest_id in WOODS:
            block = BLOCKS[chest_id]
            self.assertTrue(is_chest_block(block), chest_id)
            self.assertEqual(block.station, "chest")
            self.assertEqual(block.slots, 15)
            self.assertEqual(chest_slot_count(chest_id), 15)
            self.assertEqual(chest_grid_shape(15), (5, 3))
            self.assertEqual(ITEMS[chest_id].block, chest_id)
            self.assertEqual(block.name, f"{wood.title()} Chest")
            self.assertEqual(fuel_burn_time(chest_id), 15.0)
            for facing in ("north", "east", "west"):
                variant = BLOCKS[f"{chest_id}_{facing}"]
                self.assertEqual(variant.station, "chest")
                self.assertEqual(variant.slots, 15)

            ring = (
                plank, plank, plank,
                plank, "", plank,
                plank, plank, plank,
            )
            matched = craft_match(ring)
            self.assertIsNotNone(matched, chest_id)
            self.assertEqual(matched[0], chest_id)
            self.assertEqual(matched[1], 1)

            for name in (f"{wood}_chest_front", f"{wood}_chest_side", f"{wood}_chest_top"):
                image = read_png(ASSETS / "textures" / f"{name}.png")
                self.assertEqual(tuple(image.shape), (16, 16, 4), name)

    def test_standard_chest_is_twenty_seven_slots_and_takes_iron(self):
        block = BLOCKS["chest"]
        self.assertTrue(is_chest_block(block))
        self.assertEqual(block.station, "chest")
        self.assertEqual(block.slots, 27)
        self.assertEqual(chest_slot_count("chest"), 27)
        self.assertEqual(chest_grid_shape(27), (9, 3))
        self.assertEqual(ITEMS["chest"].block, "chest")
        self.assertEqual(block.name, "Chest")
        for facing in ("north", "east", "west"):
            variant = BLOCKS[f"chest_{facing}"]
            self.assertEqual(variant.slots, 27)

        oak_ring = (
            "planks", "planks", "planks",
            "planks", "iron_ingot", "planks",
            "planks", "planks", "planks",
        )
        matched = craft_match(oak_ring)
        self.assertIsNotNone(matched)
        self.assertEqual(matched[0], "chest")

        birch_ring = (
            "birch_planks", "birch_planks", "birch_planks",
            "birch_planks", "iron_ingot", "birch_planks",
            "birch_planks", "birch_planks", "birch_planks",
        )
        self.assertEqual(craft_match(birch_ring)[0], "chest")

        empty_center = (
            "planks", "planks", "planks",
            "planks", "", "planks",
            "planks", "planks", "planks",
        )
        self.assertEqual(craft_match(empty_center)[0], "oak_chest")

        for name in ("chest_front", "chest_side", "chest_top"):
            image = read_png(ASSETS / "textures" / f"{name}.png")
            self.assertEqual(tuple(image.shape), (16, 16, 4), name)

    def test_custom_storage_uses_station_and_slots(self):
        crate = SimpleNamespace(station="container", slots=9, properties={"station": "container", "slots": 9})
        self.assertTrue(is_chest_block(crate))
        self.assertEqual(chest_slot_count(crate), 9)
        self.assertEqual(chest_grid_shape(9), (9, 1))

        barrel = SimpleNamespace(station="storage", slots=None, properties={"station": "storage"})
        self.assertTrue(is_chest_block(barrel))
        self.assertEqual(chest_slot_count(barrel), 27)

        self.assertFalse(is_chest_block(BLOCKS["furnace"]))
        self.assertEqual(chest_slot_count("furnace"), 0)
        self.assertFalse(is_chest_block("planks"))


class ChestWorldTests(unittest.TestCase):
    def test_placed_chest_keeps_items_and_drops_them_on_break(self):
        world = _world()
        world.load_chunk(0, 2, 0)
        x, y, z = 4, 35, 4
        world.set_block(x, y, z, "oak_chest")
        chest = world.chests.get_or_create(x, y, z)
        self.assertIsNotNone(chest)
        self.assertEqual(len(chest.slots), 15)
        chest.slots[0] = make_stack("planks", 8)
        chest.slots[14] = make_stack("stick", 3)

        world.set_block(x, y, z, "air")
        self.assertIsNone(world.chests.chest_at(x, y, z))
        dropped = {e.item: e.count for e in world.entities if getattr(e, "item", "")}
        self.assertEqual(dropped.get("planks"), 8)
        self.assertEqual(dropped.get("stick"), 3)

    def test_chest_contents_persist_in_chests_json(self):
        with tempfile.TemporaryDirectory() as folder:
            catalog = WorldCatalog(folder)
            info = catalog.create("Chests", 7)
            store = catalog.store_for(info.id)
            world = _world(store=store, seed=info.seed)
            world.load_chunk(0, 2, 0)
            x, y, z = 5, 35, 6
            world.set_block(x, y, z, "chest")
            chest = world.chests.get_or_create(x, y, z)
            self.assertEqual(len(chest.slots), 27)
            chest.slots[3] = make_stack("iron_ingot", 2)
            world.flush()

            restored = _world(store=store, seed=info.seed)
            loaded = restored.chests.chest_at(x, y, z)
            self.assertIsNotNone(loaded)
            self.assertEqual(len(loaded.slots), 27)
            self.assertEqual(stack_id(loaded.slots[3]), "iron_ingot")
            self.assertEqual(stack_count(loaded.slots[3]), 2)

    def test_round_trip_dict_keeps_custom_slot_count(self):
        chest = Chest(1, 2, 3, block_id="oak_chest")
        self.assertEqual(len(chest.slots), 15)
        chest.slots[1] = make_stack("apple", 4)
        again = Chest.from_dict(chest.to_dict())
        self.assertEqual(again.block_id, "oak_chest")
        self.assertEqual(len(again.slots), 15)
        self.assertEqual(stack_id(again.slots[1]), "apple")
        self.assertEqual(stack_count(again.slots[1]), 4)

    def test_chest_system_import_without_world_store(self):
        world = _world()
        system = ChestSystem(world)
        system.import_data({
            "version": 1,
            "chests": [{
                "x": 1,
                "y": 4,
                "z": 7,
                "block_id": "birch_chest",
                "slots": [make_stack("birch_planks", 2)],
            }],
        })
        found = system.chest_at(1, 4, 7)
        self.assertEqual(found.block_id, "birch_chest")
        self.assertEqual(len(found.slots), 15)
        self.assertEqual(stack_id(found.slots[0]), "birch_planks")


class ChestInventoryTests(unittest.TestCase):
    def test_shift_click_moves_items_between_hotbar_and_chest(self):
        inv = CreativeInventory()
        inv.container_type = "chest"
        inv.chest = Chest(0, 1, 2, block_id="oak_chest")
        hotbar = empty_slots(9)
        storage = empty_slots(27)
        hotbar[0] = make_stack("planks", 8)
        inv.apply("hotbar:0", "left", hotbar, 0, storage, gamemode="survival", shift=True)
        self.assertEqual(stack_id(hotbar[0]), "")
        self.assertEqual(stack_id(inv.chest.slots[0]), "planks")
        self.assertEqual(stack_count(inv.chest.slots[0]), 8)

        inv.apply("chest:0", "left", hotbar, 0, storage, gamemode="survival", shift=True)
        self.assertEqual(stack_id(inv.chest.slots[0]), "")
        self.assertEqual(stack_id(hotbar[0]), "planks")
        self.assertEqual(stack_count(hotbar[0]), 8)
