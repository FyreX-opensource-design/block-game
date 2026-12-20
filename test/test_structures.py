import tempfile
import unittest

from server.blocks import BLOCKS
from server.ores import load_ores
from server.stacks import empty_stack, stack_id
from server.storage import WorldCatalog
from server.structures import STRUCTURES, iter_structure_placements
from server.world import World


GUIDE_BOOKS = {
    "settlers_notes",
    "miners_manual",
    "furnace_handbook",
    "workshop_tables",
    "farmers_journal",
    "field_bestiary",
    "catalyst_notes",
}


def _find_ruin(world, structure_id, span=48):
    structure = next(s for s in STRUCTURES if s.id == structure_id)
    for cz in range(-span, span):
        for cx in range(-span, span):
            for found, ox, ground, oz, _biome in iter_structure_placements(world, cx, cz):
                if found.id == structure.id:
                    return found, ox, ground, oz
    return None


class StructureRuinTests(unittest.TestCase):
    def test_bronze_is_an_alloy_rather_than_an_ore(self):
        ore_ids = {ore.id for ore in load_ores()}
        self.assertNotIn("bronze", ore_ids)
        self.assertIn("gold", ore_ids)
        self.assertFalse(BLOCKS["bronze_ore"].tabs)

    def test_ruin_structures_are_registered(self):
        ids = {structure.id for structure in STRUCTURES}
        self.assertTrue({"ruined_cottage", "ruined_hall", "ruined_tower", "ruined_skylands_portal"} <= ids)
        cottage = next(s for s in STRUCTURES if s.id == "ruined_cottage")
        hall = next(s for s in STRUCTURES if s.id == "ruined_hall")
        self.assertEqual(len(cottage.chests), 1)
        self.assertEqual(len(hall.chests), 2)

    def test_ruin_chests_fill_with_loot_and_stay_empty_after_looting(self):
        world = World(seed=11, caves=[], load_entities=False)
        found = None
        for structure_id in ("ruined_cottage", "ruined_hall", "ruined_tower"):
            found = _find_ruin(world, structure_id)
            if found is not None:
                break
        self.assertIsNotNone(found)
        structure, ox, ground, oz = found
        chest_dx, chest_dy, chest_dz, chest_block, _loot = structure.chests[0]
        x, y, z = ox + chest_dx, ground + chest_dy, oz + chest_dz
        for cx in range((ox + structure.min_x) // 16, (ox + structure.max_x) // 16 + 1):
            for cz in range((oz + structure.min_z) // 16, (oz + structure.max_z) // 16 + 1):
                for cy in range(max(0, (ground + structure.min_y) // 16), (ground + structure.max_y) // 16 + 1):
                    world.load_chunk(cx, cy, cz)
        self.assertEqual(world.get_block(x, y, z), chest_block)
        chest = world.chests.chest_at(x, y, z)
        self.assertIsNotNone(chest)
        loot_ids = {stack_id(slot) for slot in chest.slots if stack_id(slot)}
        self.assertTrue(loot_ids)
        self.assertTrue(loot_ids & GUIDE_BOOKS)

        with tempfile.TemporaryDirectory() as folder:
            catalog = WorldCatalog(folder)
            info = catalog.create("Ruins", 11)
            store = catalog.store_for(info.id)
            saved = World(seed=11, store=store, caves=[], load_entities=False)
            for cx in range((ox + structure.min_x) // 16, (ox + structure.max_x) // 16 + 1):
                for cz in range((oz + structure.min_z) // 16, (oz + structure.max_z) // 16 + 1):
                    for cy in range(max(0, (ground + structure.min_y) // 16), (ground + structure.max_y) // 16 + 1):
                        saved.generate_chunk(cx, cy, cz)
            filled = saved.chests.chest_at(x, y, z)
            self.assertIsNotNone(filled)
            for i in range(len(filled.slots)):
                filled.slots[i] = empty_stack()
            saved.flush()

            restored = World(seed=11, store=store, caves=[], load_entities=False)
            restored.load_chunk(x // 16, y // 16, z // 16)
            again = restored.chests.chest_at(x, y, z)
            self.assertIsNotNone(again)
            self.assertTrue(again.is_empty())
