import json
import tempfile
import unittest
from pathlib import Path

from server.blocks import BLOCKS
from server.storage import ChunkStore, WorldCatalog
from server.structure_markers import DATA_BLOCK, JIGSAW, STRUCTURE_BLOCK, STRUCTURE_VOID
from server.structure_templates import capture_structure, load_template, place_template, save_template
from server.world import World
from server.world_types import WORLD_TYPES, resolve_world_type, world_type_label


class WorldTypeTests(unittest.TestCase):
    def test_world_types_are_data_driven(self):
        self.assertIn("default", WORLD_TYPES)
        self.assertIn("superflat", WORLD_TYPES)
        self.assertEqual(resolve_world_type("superflat").generator, "flat")
        self.assertEqual(world_type_label("superflat"), "Superflat")

    def test_superflat_is_a_short_grass_column(self):
        world = World(seed=1, caves=[], load_entities=False, world_type="superflat")
        world.load_chunk(0, 0, 0)
        self.assertEqual(world.get_block(4, 0, 4), "bedrock")
        self.assertEqual(world.get_block(4, 1, 4), "dirt")
        self.assertEqual(world.get_block(4, 2, 4), "dirt")
        self.assertEqual(world.get_block(4, 3, 4), "grass")
        self.assertEqual(world.get_block(4, 8, 4), "air")
        sx, sz, sy = world.find_spawn()
        self.assertEqual(sy, 4)
        self.assertEqual(world.column_top(4, 4), 3)

    def test_world_type_is_saved_on_the_world_info(self):
        with tempfile.TemporaryDirectory() as folder:
            catalog = WorldCatalog(folder)
            info = catalog.create("Flatland", 3, world_type="superflat")
            again = catalog.read(info.id)
            self.assertEqual(again.world_type, "superflat")


class StructureToolTests(unittest.TestCase):
    def _world(self, folder=None):
        store = ChunkStore(Path(folder) / "chunks") if folder else None
        world = World(seed=7, store=store, caves=[], load_entities=False, world_type="superflat")
        for cy in range(0, 2):
            world.load_chunk(0, cy, 0)
        return world

    def test_structure_block_saves_and_loads_a_region(self):
        with tempfile.TemporaryDirectory() as folder:
            world = self._world(folder)
            world.set_block(2, 4, 2, "cobble")
            world.set_block(3, 4, 2, "planks")
            template = capture_structure(world, (2, 4, 2), (2, 1, 1))
            save_template(world, "hut", template)
            loaded = load_template("hut", world)
            self.assertIsNotNone(loaded)
            world.set_block(2, 4, 2, "air")
            world.set_block(3, 4, 2, "air")
            place_template(world, (6, 4, 6), loaded, expand_jigsaws=False)
            self.assertEqual(world.get_block(6, 4, 6), "cobble")
            self.assertEqual(world.get_block(7, 4, 6), "planks")

    def test_structure_void_leaves_the_existing_block(self):
        world = self._world()
        world.set_block(5, 4, 5, "gold_block" if "gold_block" in BLOCKS else "cobble")
        kept = world.get_block(5, 4, 5)
        template = {
            "size": [1, 1, 1],
            "blocks": [{"pos": [0, 0, 0], "block": STRUCTURE_VOID}],
        }
        place_template(world, (5, 4, 5), template, expand_jigsaws=False)
        self.assertEqual(world.get_block(5, 4, 5), kept)

    def test_data_block_fills_the_chest_below(self):
        world = self._world()
        world.set_block(4, 4, 4, "oak_chest" if "oak_chest" in BLOCKS else "chest")
        world.set_block(4, 5, 4, DATA_BLOCK)
        world.structure_markers.set(4, 5, 4, {"kind": DATA_BLOCK, "mode": "chest", "loot": "chests/ruined_cottage"})
        from server.structure_templates import apply_data_block

        apply_data_block(world, 4, 5, 4)
        self.assertEqual(world.get_block(4, 5, 4), "air")
        chest = world.chests.chest_at(4, 4, 4)
        self.assertIsNotNone(chest)
        self.assertFalse(chest.is_empty())

    def test_data_block_spawns_a_mob(self):
        world = self._world()
        world.set_block(6, 4, 6, DATA_BLOCK)
        world.structure_markers.set(6, 4, 6, {"kind": DATA_BLOCK, "mode": "spawn", "mob": "pig"})
        from server.structure_templates import apply_data_block

        before = len(world.entities)
        apply_data_block(world, 6, 4, 6)
        self.assertGreater(len(world.entities), before)
        self.assertEqual(world.get_block(6, 4, 6), "air")

    def test_jigsaw_connects_two_rooms(self):
        with tempfile.TemporaryDirectory() as folder:
            world = self._world(folder)
            start = {
                "id": "room_start",
                "size": [3, 3, 3],
                "blocks": [
                    {"pos": [0, 0, 0], "block": "cobble"},
                    {"pos": [1, 0, 1], "block": "cobble"},
                    {"pos": [2, 1, 1], "block": JIGSAW},
                ],
                "markers": [
                    {
                        "pos": [2, 1, 1],
                        "kind": JIGSAW,
                        "block": JIGSAW,
                        "name": "out",
                        "target": "in",
                        "pool": "test_rooms",
                        "facing": "east",
                        "replacement": "air",
                    }
                ],
            }
            wing = {
                "id": "room_wing",
                "size": [3, 3, 3],
                "blocks": [
                    {"pos": [0, 1, 1], "block": JIGSAW},
                    {"pos": [2, 0, 1], "block": "stone"},
                ],
                "markers": [
                    {
                        "pos": [0, 1, 1],
                        "kind": JIGSAW,
                        "block": JIGSAW,
                        "name": "in",
                        "target": "",
                        "pool": "",
                        "facing": "west",
                        "replacement": "air",
                    }
                ],
            }
            save_template(world, "room_start", start)
            save_template(world, "room_wing", wing)
            pool_dir = Path(folder) / "template_pools"
            pool_dir.mkdir(parents=True, exist_ok=True)
            (pool_dir / "test_rooms.json").write_text(
                json.dumps({"id": "test_rooms", "elements": [{"structure": "room_wing", "weight": 1}]}),
                encoding="utf-8",
            )
            place_template(world, (1, 4, 1), start, expand_jigsaws=True)
            self.assertEqual(world.get_block(1, 4, 1), "cobble")
            self.assertEqual(world.get_block(2, 4, 2), "cobble")
            self.assertEqual(world.get_block(3, 5, 2), "air")
            self.assertEqual(world.get_block(6, 4, 2), "stone")

    def test_jigsaw_piece_runs_data_blocks(self):
        with tempfile.TemporaryDirectory() as folder:
            world = self._world(folder)
            start = {
                "id": "hall_start",
                "size": [2, 2, 1],
                "blocks": [{"pos": [1, 1, 0], "block": JIGSAW}],
                "markers": [
                    {
                        "pos": [1, 1, 0],
                        "kind": JIGSAW,
                        "block": JIGSAW,
                        "name": "out",
                        "target": "in",
                        "pool": "halls",
                        "facing": "east",
                        "replacement": "air",
                    }
                ],
            }
            wing = {
                "id": "hall_wing",
                "size": [2, 2, 1],
                "blocks": [
                    {"pos": [0, 1, 0], "block": JIGSAW},
                    {"pos": [1, 1, 0], "block": DATA_BLOCK},
                ],
                "markers": [
                    {
                        "pos": [0, 1, 0],
                        "kind": JIGSAW,
                        "block": JIGSAW,
                        "name": "in",
                        "target": "",
                        "pool": "",
                        "facing": "west",
                        "replacement": "air",
                    },
                    {
                        "pos": [1, 1, 0],
                        "kind": DATA_BLOCK,
                        "block": DATA_BLOCK,
                        "mode": "spawn",
                        "mob": "pig",
                    },
                ],
            }
            save_template(world, "hall_start", start)
            save_template(world, "hall_wing", wing)
            pool_dir = Path(folder) / "template_pools"
            pool_dir.mkdir(parents=True, exist_ok=True)
            (pool_dir / "halls.json").write_text(
                json.dumps({"id": "halls", "elements": [{"structure": "hall_wing", "weight": 1}]}),
                encoding="utf-8",
            )
            before = len(world.entities)
            place_template(world, (1, 4, 1), start, expand_jigsaws=True)
            self.assertGreater(len(world.entities), before)
            self.assertEqual(world.get_block(3, 5, 1), "air")

    def test_jigsaw_faces_the_player_and_keeps_its_data(self):
        import math

        from server.blocks import FACE_INDEX, placement_block
        from server.structure_markers import (
            apply_jigsaw_facing,
            cycle_jigsaw_facing,
            iter_structure_guides,
            marker_kind,
            structure_aabb,
        )

        self.assertEqual(BLOCKS["jigsaw"].properties.get("rotation"), "horizontal")
        self.assertEqual(BLOCKS["jigsaw"].properties.get("facing"), "south")
        self.assertIn("jigsaw_north", BLOCKS)
        self.assertEqual(marker_kind("jigsaw_east"), JIGSAW)
        self.assertEqual(placement_block("jigsaw", (0, 1, 0), yaw=0.0), "jigsaw")
        self.assertEqual(placement_block("jigsaw", (0, 1, 0), yaw=math.pi), "jigsaw_north")
        front = BLOCKS["jigsaw"].face_uvs[FACE_INDEX["south"]]
        self.assertEqual(BLOCKS["jigsaw_north"].face_uvs[FACE_INDEX["north"]], front)

        world = self._world()
        world.set_block(4, 4, 4, "jigsaw_east")
        marker = world.structure_markers.at(4, 4, 4)
        self.assertEqual(marker["facing"], "east")
        marker["name"] = "doorway"
        world.structure_markers.set(4, 4, 4, marker)
        self.assertEqual(cycle_jigsaw_facing(world, 4, 4, 4), "south")
        self.assertEqual(world.get_block(4, 4, 4), "jigsaw")
        self.assertEqual(world.structure_markers.at(4, 4, 4)["name"], "doorway")
        apply_jigsaw_facing(world, 4, 4, 4, "west")
        self.assertEqual(world.get_block(4, 4, 4), "jigsaw_west")
        self.assertEqual(world.structure_markers.at(4, 4, 4)["facing"], "west")

        world.set_block(2, 4, 2, STRUCTURE_BLOCK)
        marker = world.structure_markers.get_or_create(2, 4, 2)
        marker["size"] = [3, 2, 4]
        marker["offset"] = [0, 1, 0]
        world.structure_markers.set(2, 4, 2, marker)
        self.assertEqual(structure_aabb(marker, 2, 4, 2), (2, 5, 2, 5, 7, 6))
        guides = list(iter_structure_guides(world, (2, 5, 2), target=(2, 4, 2)))
        boxes = [g for g in guides if g[0] == "box"]
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0][1], (2, 5, 2, 5, 7, 6))
        arrows = list(iter_structure_guides(world, (4, 5, 4), target=(4, 4, 4)))
        self.assertTrue(any(g[0] == "arrow" and g[4] == "west" for g in arrows))

    def test_creative_tabs_include_the_structure_tools(self):
        from server.items import creative_items

        for block_id in (STRUCTURE_BLOCK, JIGSAW, DATA_BLOCK, STRUCTURE_VOID, "bedrock"):
            self.assertIn(block_id, BLOCKS)
        for block_id in (STRUCTURE_BLOCK, JIGSAW, DATA_BLOCK, STRUCTURE_VOID):
            self.assertIn(block_id, creative_items("machines"))
        self.assertIn("bedrock", creative_items("building"))
