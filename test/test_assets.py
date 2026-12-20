import unittest

from client.inventory import CreativeInventory
from server.blocks import (
    ASSETS,
    ATLAS,
    BLOCKS,
    BY_NAME,
    CREATIVE,
    DEFAULT_HOTBAR,
    TAB_ITEMS,
    TABS,
    DIRT,
    GRASS,
    HOTBAR_SLOTS,
    Block,
    _load_model,
    install,
    normalize_hotbar,
    uninstall,
)
from server.images import read_png
from server.items import ITEMS, creative_items
from server.stacks import stack_count, stack_id
from server.mesh import build_chunk_mesh
from server.world import Chunk, World


class AssetTests(unittest.TestCase):
    def test_blocks_come_from_the_model_files(self):
        grass = BY_NAME["grass"]
        self.assertEqual(grass.id, GRASS)
        self.assertEqual(grass.name, "Grass")
        self.assertTrue((ASSETS / "blocks" / "grass.json").is_file())
        self.assertTrue(grass.full_cube)
        self.assertFalse(grass.cutout)
        self.assertTrue(BY_NAME["leaves"].cutout)
        self.assertTrue(BY_NAME["leaves"].solid)
        self.assertEqual(BY_NAME["leaves"].opacity, 1.0)
        leaves = read_png(ASSETS / "textures" / "leaves.png")
        alpha = leaves[:, :, 3].reshape(-1)
        self.assertIn(0, alpha)
        self.assertIn(255, alpha)
        self.assertEqual(
            len(CREATIVE),
            len([b for b in BLOCKS.values() if not b.is_variant and b.tabs]),
        )
        self.assertEqual(
            [tab.id for tab in TABS],
            ["building", "natural", "colorful", "machines", "tools", "food", "materials", "books", "potions", "inventory"],
        )
        self.assertEqual(TABS[-1].screen, "player")
        self.assertEqual(BY_NAME["grass"].tabs, ("natural",))
        self.assertEqual(BY_NAME["stone"].tabs, ("building", "natural"))
        self.assertIn(BY_NAME["planks"].id, TAB_ITEMS["building"])
        self.assertNotIn(BY_NAME["leaves"].id, TAB_ITEMS["building"])
        self.assertIn("red_wool", TAB_ITEMS["colorful"])
        self.assertIn("crafting_table", TAB_ITEMS["machines"])
        self.assertIn("chest", TAB_ITEMS["machines"])
        self.assertIn("furnace", TAB_ITEMS["machines"])
        self.assertEqual(DEFAULT_HOTBAR, ("",) * HOTBAR_SLOTS)
        self.assertIsInstance(grass.id, str)
        self.assertNotEqual(grass.face_uvs[2], grass.face_uvs[0])

    def test_creative_tabs_group_color_machines_food_and_books(self):
        self.assertEqual(
            [tab.id for tab in TABS],
            ["building", "natural", "colorful", "machines", "tools", "food", "materials", "books", "potions", "inventory"],
        )
        self.assertIn("red_wool", creative_items("colorful"))
        self.assertIn("blue_terracotta", creative_items("colorful"))
        self.assertIn("red_stained_glass", creative_items("colorful"))
        self.assertNotIn("red_wool", creative_items("building"))

        for block_id in (
            "crafting_table",
            "furnace",
            "kiln",
            "oven",
            "blast_furnace",
            "stonecutter",
            "carpenters_table",
            "stonework_table",
            "mortar_and_pestle",
            "chest",
            "oak_chest",
        ):
            self.assertIn(block_id, creative_items("machines"), block_id)
            self.assertEqual(ITEMS[block_id].tabs, ("machines",))

        self.assertIn("apple", creative_items("food"))
        self.assertIn("bread", creative_items("food"))
        self.assertIn("cooked_beef", creative_items("food"))
        self.assertEqual(ITEMS["apple"].tabs, ("food",))
        self.assertIn("food", ITEMS["blackberry"].tabs)
        self.assertIn("natural", ITEMS["blackberry"].tabs)

        for book_id in (
            "farmers_journal",
            "settlers_notes",
            "furnace_handbook",
            "workshop_tables",
            "catalyst_notes",
            "miners_manual",
            "field_bestiary",
        ):
            self.assertIn(book_id, creative_items("books"), book_id)
            self.assertEqual(ITEMS[book_id].tabs, ("books",))
            self.assertEqual(ITEMS[book_id].book, book_id)

        self.assertIn("healing_potion_bottle", creative_items("potions"))
        self.assertIn("splash_poison_potion_bottle", creative_items("potions"))
        self.assertIn("splash_bottle", creative_items("potions"))
        self.assertNotIn("healing_potion_bottle", creative_items("food"))

    def test_inline_model_is_accepted(self):
        elements = _load_model({"elements": [{"from": [0, 0, 0], "to": [16, 16, 16], "faces": {}}]})
        self.assertEqual(len(elements), 1)
        self.assertEqual(_load_model("cube")[0]["to"], [16, 16, 16])

    def test_sandstone_blocks_register_with_items_and_loot(self):
        from server.items import ITEMS
        from server.loot import load_loot_table

        for block_id in ("sandstone", "smooth_sandstone", "sandstone_slab", "smooth_sandstone_slab"):
            self.assertIn(block_id, BLOCKS, f"{block_id} should be registered")
            self.assertIn(block_id, ITEMS, f"{block_id} should have an item")
            self.assertTrue((ASSETS / "blocks" / f"{block_id}.json").is_file())
            self.assertTrue((ASSETS / "items" / f"{block_id}.json").is_file())
            self.assertTrue((ASSETS / "loot" / f"blocks/{block_id}.json").is_file())
            base_id = block_id[: -len("_slab")] if block_id.endswith("_slab") else block_id
            self.assertTrue((ASSETS / "textures" / f"{base_id}.png").is_file(), f"{block_id} should use {base_id} textures")

        sandstone = BY_NAME["sandstone"]
        smooth = BY_NAME["smooth_sandstone"]
        self.assertTrue(sandstone.full_cube)
        self.assertTrue(smooth.full_cube)
        self.assertNotEqual(sandstone.id, smooth.id)
        from server.blocks import is_slab

        self.assertFalse(is_slab(sandstone.id))
        self.assertFalse(is_slab(smooth.id))

        for table_id in (
            "blocks/sandstone",
            "blocks/smooth_sandstone",
            "blocks/sandstone_slab",
            "blocks/smooth_sandstone_slab",
        ):
            self.assertIsNotNone(load_loot_table(table_id))

        for texture in ("sandstone", "smooth_sandstone"):
            self.assertTrue((ASSETS / "textures" / f"{texture}.png").is_file())
            self.assertEqual(tuple(read_png(ASSETS / "textures" / f"{texture}.png").shape), (16, 16, 4))

    def test_stone_brick_family_registers_with_items_loot_and_recipes(self):
        from server.items import ITEMS
        from server.loot import load_loot_table
        from server.recipes import craft_match, smelt_match

        blocks = {
            "smooth_stone": "smooth_stone",
            "smooth_stone_slab": "smooth_stone",
            "stone_bricks": "stone_bricks",
            "stone_brick_slab": "stone_bricks",
            "cracked_stone_bricks": "cracked_stone_bricks",
            "mossy_stone_bricks": "mossy_stone_bricks",
            "chiseled_stone_bricks": "chiseled_stone_bricks",
        }
        for block_id, texture in blocks.items():
            self.assertIn(block_id, BLOCKS, f"{block_id} should be registered")
            self.assertIn(block_id, ITEMS, f"{block_id} should have an item")
            self.assertEqual(ITEMS[block_id].name, BLOCKS[block_id].name)
            self.assertTrue((ASSETS / "blocks" / f"{block_id}.json").is_file())
            self.assertTrue((ASSETS / "items" / f"{block_id}.json").is_file())
            self.assertTrue((ASSETS / "loot" / f"blocks/{block_id}.json").is_file())
            self.assertIsNotNone(load_loot_table(f"blocks/{block_id}"))
            self.assertIn(block_id, TAB_ITEMS["building"])
            path = ASSETS / "textures" / f"{texture}.png"
            self.assertTrue(path.is_file(), f"{block_id} should use {texture} textures")
            self.assertEqual(tuple(read_png(path).shape), (16, 16, 4))

        from server.blocks import is_slab

        self.assertFalse(is_slab("smooth_stone"))
        self.assertFalse(is_slab("stone_bricks"))
        self.assertFalse(is_slab("cracked_stone_bricks"))
        self.assertTrue(is_slab("smooth_stone_slab"))
        self.assertTrue(is_slab("stone_brick_slab"))
        self.assertTrue(BLOCKS["smooth_stone"].full_cube)
        self.assertTrue(BLOCKS["stone_bricks"].full_cube)

        self.assertEqual(smelt_match("stone")[0], "smooth_stone")
        self.assertEqual(smelt_match("stone_bricks")[0], "cracked_stone_bricks")

        def grid(*rows):
            cells = []
            for row in range(3):
                for column in range(3):
                    cells.append(rows[row][column] if row < len(rows) and column < len(rows[row]) else "")
            return cells

        self.assertEqual(craft_match(grid(["stone", "stone"], ["stone", "stone"]))[0], "stone_bricks")
        self.assertEqual(craft_match(grid(["stone_bricks"] * 3))[0], "stone_brick_slab")
        self.assertEqual(craft_match(grid(["smooth_stone"] * 3))[0], "smooth_stone_slab")
        self.assertEqual(craft_match(grid(["stone_brick_slab"], ["stone_brick_slab"]))[0], "chiseled_stone_bricks")
        self.assertEqual(craft_match(grid(["stone_bricks", "green_dye"]))[0], "mossy_stone_bricks")

    def test_food_items_are_registered_and_edible(self):
        from server.items import ITEMS
        from server.loot import load_loot_table
        from server.recipes import smelt_match

        food_items = (
            ("apple", 4, "apple", "item.apple"),
            ("cooked_porkchop", 8, "cooked_porkchop", "item.cooked_porkchop"),
            ("raw_mutton", 2, "raw_mutton", "item.raw_mutton"),
            ("cooked_mutton", 6, "cooked_mutton", "item.cooked_mutton"),
        )
        for item_id, nutrition, texture, lang_key in food_items:
            item = ITEMS[item_id]
            self.assertEqual(item.food, nutrition)
            self.assertEqual(item.right, "eat")
            self.assertEqual(item.texture, texture)
            self.assertEqual(item.model, "flat")
            self.assertEqual(str(item.max_stack), "64")
            self.assertTrue((ASSETS / "textures" / f"{texture}.png").is_file())
            self.assertEqual(tuple(read_png(ASSETS / "textures" / f"{texture}.png").shape), (16, 16, 4))
            self.assertEqual(str(ITEMS["raw_porkchop"].food), "3")
            self.assertEqual(ITEMS["raw_porkchop"].right, "eat")

        self.assertEqual(smelt_match("raw_porkchop", recipe_types=("cooking",))[0], "cooked_porkchop")
        self.assertEqual(smelt_match("raw_mutton", recipe_types=("cooking",))[0], "cooked_mutton")

        leaves = load_loot_table("blocks/leaves")
        apple_entries = [e for e in leaves["pools"][0]["entries"] if e.get("name") == "apple"]
        self.assertEqual(len(apple_entries), 1)
        self.assertEqual(apple_entries[0]["chance"], 0.05)

        sheep = load_loot_table("entities/sheep")
        mutton_entries = [e for e in sheep["pools"][0]["entries"] if e.get("name") == "raw_mutton"]
        self.assertEqual(len(mutton_entries), 1)
        self.assertEqual(mutton_entries[0]["count"], [1, 2])

    def test_side_texture_keeps_grass_above_dirt(self):
        image = read_png(ASSETS / "textures" / "grass_side.png")
        self.assertGreater(int(image[0, 0, 1]), int(image[0, 0, 0]))
        self.assertGreater(int(image[-1, 0, 0]), int(image[-1, 0, 1]))
        height, width = ATLAS.shape[:2]
        top_u, top_v = BY_NAME["grass"].face_uvs[0][3]
        bottom_u, bottom_v = BY_NAME["grass"].face_uvs[0][0]
        top = ATLAS[min(height - 1, int(top_v * height)), min(width - 1, int(top_u * width))]
        bottom = ATLAS[min(height - 1, int(bottom_v * height)), min(width - 1, int(bottom_u * width))]
        self.assertGreater(int(top[1]), int(top[0]))
        self.assertGreater(int(bottom[0]), int(bottom[1]))

    def test_hotbar_drops_unknown_blocks(self):
        slots = normalize_hotbar([GRASS, "missing", DIRT])
        self.assertEqual(stack_id(slots[0]), GRASS)
        self.assertEqual(stack_count(slots[0]), 1)
        self.assertEqual(stack_id(slots[1]), "")
        self.assertEqual(stack_id(slots[2]), DIRT)
        legacy = normalize_hotbar([1, 99])
        self.assertEqual(stack_id(legacy[0]), GRASS)
        self.assertEqual(stack_id(legacy[1]), "")
        counted = normalize_hotbar([{"id": DIRT, "count": 4}])
        self.assertEqual(stack_id(counted[0]), DIRT)
        self.assertEqual(stack_count(counted[0]), 4)
        self.assertEqual(len(slots), HOTBAR_SLOTS)
        self.assertTrue(all(stack_id(slot) == "" for slot in normalize_hotbar(None)))

    def test_creative_click_fills_a_hotbar_slot(self):
        inventory = CreativeInventory()
        hotbar = [""] * HOTBAR_SLOTS
        inventory.apply(f"item:{GRASS}", "left", hotbar, 0)
        self.assertEqual(inventory.held, GRASS)
        selected = inventory.apply("hotbar:4", "left", hotbar, 0)
        self.assertEqual(selected, 4)
        self.assertEqual(stack_id(hotbar[4]), GRASS)
        self.assertEqual(stack_count(hotbar[4]), 1)
        inventory.apply("hotbar:4", "right", hotbar, 4)
        self.assertEqual(stack_id(hotbar[4]), "")
        frame = inventory.layout(1280, 720, hotbar, 0, (0, 0))
        actions = {hit.action for hit in frame.hits}
        self.assertEqual(inventory.tab, "building")
        for block_id in TAB_ITEMS["building"][:36]:
            self.assertIn(f"item:{block_id}", actions)
        self.assertNotIn(f"item:{GRASS}", actions)
        inventory.scroll = 3
        inventory.apply("tab:natural", "left", hotbar, 0)
        self.assertEqual(inventory.scroll, 0)
        frame = inventory.layout(1280, 720, hotbar, 0, (0, 0))
        actions = {hit.action for hit in frame.hits}
        self.assertIn(f"item:{GRASS}", actions)
        self.assertIn("tab:building", actions)
        self.assertEqual(frame.labels[0].text, "Natural Blocks")

    def test_shorter_model_lowers_the_top_face(self):
        from server.blocks import BY_INDEX

        uvs = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
        element = {
            "from": [0.0, 0.0, 0.0],
            "to": [16.0, 8.0, 16.0],
            "faces": {index: uvs for index in range(6)},
        }
        slot = len(BY_INDEX)
        block = Block("slab", "Slab", True, False, [uvs] * 6, [element])
        install(block, slot)
        try:
            world = World()
            chunk = Chunk(0, 0, 0)
            chunk.data[3, 2, 4] = slot
            world.chunks[(0, 0, 0)] = chunk
            mesh = build_chunk_mesh(world, 0, 0, 0)
            self.assertEqual(len(mesh.vertices), 24)
            self.assertAlmostEqual(float(mesh.vertices[:, 1].max()), 3.5)
            self.assertAlmostEqual(float(mesh.vertices[:, 1].min()), 3.0)
        finally:
            uninstall("slab")
            while BY_INDEX and BY_INDEX[-1] is None:
                BY_INDEX.pop()
