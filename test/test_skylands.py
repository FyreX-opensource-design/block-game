import tempfile
import time
import unittest

from server.blocks import BLOCKS, WORLD_HEIGHT
from server.items import ITEMS
from server.loot import can_harvest, get_block_drops
from server.network import MultiplayerServer
from server.player import Player
from server.recipes import craft_match, smelt_match
from server.portal import FRAME_BLOCK, extinguish_around, light_portal
from server.skylands import (
    PORTAL_BLOCK,
    arrival_in_overworld,
    arrival_in_skylands,
    clear_testing_spawn_portal,
    crossed_overworld_ceiling,
    crossed_skylands_floor,
    island_top,
    player_touches_portal,
    portal_arrival_in_overworld,
    portal_arrival_in_skylands,
)
from server.structures import STRUCTURES
from server.skylands_server import ClockClient
from server.tags import has_block_tag
from server.world import World


WOODS = (
    ("skyroot", 0),
    ("golden_oak", 4),
    ("silver_birch", 5),
    ("bronze_pine", 3),
    ("platinum_spruce", 6),
    ("palladium_acacia", 8),
)


class SkylandsAssetTests(unittest.TestCase):
    def test_holy_blocks_replace_dirt_and_stone(self):
        self.assertTrue(BLOCKS["holysoil"].soil)
        self.assertTrue(BLOCKS["holygrass"].soil)
        self.assertEqual(BLOCKS["holystone"].tool, "pickaxe")
        self.assertIn("holysoil", ITEMS)
        self.assertIn("holygrass", ITEMS)
        self.assertIn("holystone", ITEMS)

    def test_sky_woods_have_sets_and_mining_levels(self):
        for wood, level in WOODS:
            log = BLOCKS[f"{wood}_log"]
            self.assertEqual(log.mining_level, level)
            self.assertEqual(log.tool, "axe")
            self.assertTrue(has_block_tag(f"{wood}_log", "logs"))
            self.assertTrue(has_block_tag(f"{wood}_leaves", "leaves"))
            self.assertTrue(has_block_tag(f"{wood}_planks", "planks"))
            for suffix in (
                "wood",
                "planks",
                "planks_slab",
                "planks_stairs",
                "fence",
                "door",
                "chest",
                "crafting_table",
                "leaves",
                "sapling",
            ):
                block_id = f"{wood}_{suffix}" if suffix != "planks" else f"{wood}_planks"
                if suffix == "wood":
                    block_id = f"{wood}_wood"
                self.assertIn(block_id, BLOCKS, block_id)
            planks = craft_match([f"{wood}_log", "", "", ""])
            self.assertEqual(planks[:2], (f"{wood}_planks", 4))

    def test_metal_ores_ingots_and_axes(self):
        expected = {
            "bronze": 3,
            "gold": 4,
            "silver": 5,
            "platinum": 6,
            "palladium": 7,
        }
        for metal, ore_level in expected.items():
            if metal == "bronze":
                self.assertEqual(smelt_match("raw_bronze_mix")[0], "bronze_ingot")
                continue
            ore = BLOCKS[f"{metal}_ore"]
            self.assertEqual(ore.mining_level, ore_level)
            self.assertEqual(smelt_match(f"raw_{metal}")[0], f"{metal}_ingot")
            self.assertEqual(smelt_match(f"{metal}_ore")[0], f"{metal}_ingot")
        self.assertEqual(ITEMS["bronze_axe"].mining_level, 3)
        self.assertEqual(ITEMS["gold_axe"].mining_level, 4)
        self.assertEqual(ITEMS["silver_axe"].mining_level, 5)
        self.assertEqual(ITEMS["platinum_axe"].mining_level, 6)
        self.assertEqual(ITEMS["palladium_axe"].mining_level, 8)
        self.assertIn(PORTAL_BLOCK, BLOCKS)
        self.assertIn(PORTAL_BLOCK, ITEMS)
        self.assertFalse(BLOCKS[PORTAL_BLOCK].solid)
        self.assertIn(FRAME_BLOCK, BLOCKS)
        self.assertIn(FRAME_BLOCK, ITEMS)
        self.assertTrue(BLOCKS[FRAME_BLOCK].solid)
        self.assertIn("skylands_igniter", ITEMS)
        self.assertEqual(
            craft_match(
                [
                    "lichen_stone",
                    "gold_ingot",
                    "lichen_sandstone",
                    "silver_ingot",
                    "",
                    "bronze_ingot",
                    "lichen_stone",
                    "platinum_ingot",
                    "lichen_sandstone",
                ]
            )[:2],
            (FRAME_BLOCK, 4),
        )
        self.assertEqual(
            craft_match(
                [
                    "",
                    "lichenete_eye",
                    "",
                    "fluor_lichen",
                    "palladium_ingot",
                    "fluor_lichen",
                    "",
                    "lichen_stem",
                    "",
                ]
            )[:2],
            ("skylands_igniter", 1),
        )
        self.assertIn(FRAME_BLOCK, BLOCKS)
        self.assertIn(FRAME_BLOCK, ITEMS)
        self.assertTrue(BLOCKS[FRAME_BLOCK].solid)
        self.assertIn("skylands_igniter", ITEMS)
        self.assertEqual(
            craft_match(
                [
                    "lichen_stone",
                    "gold_ingot",
                    "lichen_sandstone",
                    "silver_ingot",
                    "",
                    "bronze_ingot",
                    "lichen_stone",
                    "platinum_ingot",
                    "lichen_sandstone",
                ]
            )[:2],
            (FRAME_BLOCK, 4),
        )
        self.assertEqual(
            craft_match(
                [
                    "",
                    "lichenete_eye",
                    "",
                    "fluor_lichen",
                    "palladium_ingot",
                    "fluor_lichen",
                    "",
                    "lichen_stem",
                    "",
                ]
            )[:2],
            ("skylands_igniter", 1),
        )
        self.assertEqual(
            craft_match(("gold_ingot", "gold_ingot", "", "gold_ingot", "stick", "", "", "stick", ""))[:2],
            ("gold_axe", 1),
        )

    def test_metal_logs_need_matching_axes(self):
        golden = BLOCKS["golden_oak_log"]
        palladium = BLOCKS["palladium_acacia_log"]
        bronze = BLOCKS["bronze_pine_log"]
        self.assertFalse(can_harvest(bronze, ITEMS["stone_axe"]))
        self.assertTrue(can_harvest(bronze, ITEMS["bronze_axe"]))
        self.assertFalse(can_harvest(golden, ITEMS["bronze_axe"]))
        self.assertTrue(can_harvest(golden, ITEMS["gold_axe"]))
        self.assertFalse(can_harvest(palladium, ITEMS["diamond_axe"]))
        self.assertTrue(can_harvest(palladium, ITEMS["palladium_axe"]))
        self.assertEqual(get_block_drops("golden_oak_log", held_item=ITEMS["bronze_axe"]), [])
        self.assertEqual(dict(get_block_drops("golden_oak_log", held_item=ITEMS["gold_axe"]))["golden_oak_log"], 1)


class SkylandsWorldTests(unittest.TestCase):
    def test_skylands_generate_holy_islands_and_open_floor(self):
        world = World(seed=7, dimension="skylands", load_entities=False)
        self.assertEqual(world.dimension, "skylands")
        sx, sz, sy = world.find_spawn()
        self.assertGreaterEqual(sy, 72)
        self.assertEqual(island_top(sx, sz, 7) + 1, sy)
        chunk = world.generate_chunk(sx // 16, sy // 16, sz // 16)
        ids = set()
        from server.blocks import block_from_index

        for value in set(chunk.data.flatten().tolist()):
            block = block_from_index(value)
            if block is not None:
                ids.add(block.id)
        self.assertTrue(ids & {"holygrass", "holysoil", "holystone"})
        self.assertFalse(world.blocks_movement(sx, -1, sz))
        self.assertEqual(world.get_collision_boxes(sx, -1, sz), [])
        tops = []
        for dx in range(-48, 49, 2):
            for dz in range(-48, 49, 2):
                top = island_top(sx + dx, sz + dz, 7)
                if top:
                    tops.append(top)
        self.assertGreaterEqual(len(tops), 20)
        self.assertGreaterEqual(max(tops) - min(tops), 4)

    def test_overworld_keeps_a_solid_floor(self):
        world = World(seed=3, caves=[], load_entities=False)
        self.assertTrue(world.blocks_movement(0, -1, 0))

    def test_falling_out_of_skylands_arrives_at_the_top_of_the_main_world(self):
        self.assertTrue(crossed_skylands_floor(-0.2))
        self.assertFalse(crossed_skylands_floor(1.0))
        pos = arrival_in_overworld(12.5, -4.0)
        self.assertEqual(pos[0], 12.5)
        self.assertEqual(pos[2], -4.0)
        self.assertEqual(pos[1], WORLD_HEIGHT - 2)
        self.assertTrue(crossed_overworld_ceiling(WORLD_HEIGHT))

    def test_spawn_does_not_place_a_testing_portal(self):
        overworld = World(seed=7, caves=[], load_entities=False)
        sky = World(seed=7, dimension="skylands", load_entities=False)
        sx, sy, sz = overworld.get_spawn_point()
        ox, oz = int(sx), int(sz)
        overworld.load_chunk(ox // 16, int(sy) // 16, oz // 16)
        self.assertNotEqual(overworld.get_block(ox + 2, int(sy), oz), PORTAL_BLOCK)
        stand = portal_arrival_in_overworld(overworld)
        self.assertEqual(stand, [float(sx), float(sy), float(sz)])
        sky_stand = portal_arrival_in_skylands(sky)
        self.assertFalse(player_touches_portal(sky, sky_stand))

        overworld.set_block(ox + 2, int(sy), oz, PORTAL_BLOCK)
        overworld.set_block(ox + 2, int(sy) + 1, oz, PORTAL_BLOCK)
        self.assertTrue(clear_testing_spawn_portal(overworld))
        self.assertNotEqual(overworld.get_block(ox + 2, int(sy), oz), PORTAL_BLOCK)

        for u in range(4):
            for v in range(5):
                edge = u in (0, 3) or v in (0, 4)
                overworld.set_block(ox + u, int(sy) + v, oz + 3, FRAME_BLOCK if edge else "air")
        light_portal(overworld, ox, int(sy) + 2, oz + 3)
        self.assertFalse(clear_testing_spawn_portal(overworld))
        self.assertEqual(overworld.get_block(ox + 1, int(sy) + 1, oz + 3), PORTAL_BLOCK)
        inside = [ox + 1.5, float(int(sy) + 1), oz + 3.5]
        self.assertTrue(player_touches_portal(overworld, inside))
        arrived = portal_arrival_in_overworld(overworld, ox + 1.5, oz + 3.5)
        self.assertFalse(player_touches_portal(overworld, arrived))
        # The far interior column used to place the return on the other portal block.
        far = portal_arrival_in_overworld(overworld, ox + 2.5, oz + 3.5)
        self.assertFalse(player_touches_portal(overworld, far))
        import math

        self.assertNotEqual(
            overworld.get_block(math.floor(far[0]), math.floor(far[1]), math.floor(far[2])),
            PORTAL_BLOCK,
        )

    def test_portal_travel_builds_a_return_portal_when_missing(self):
        from server.skylands import find_portal_near

        overworld = World(seed=7, caves=[], load_entities=False)
        sky = World(seed=7, dimension="skylands", load_entities=False)
        arrived = portal_arrival_in_overworld(overworld, 24.5, -8.5)
        portal = find_portal_near(overworld, arrived[0], arrived[2], around_y=arrived[1], radius=12)
        self.assertIsNotNone(portal)
        self.assertEqual(overworld.get_block(*portal), PORTAL_BLOCK)
        self.assertTrue(
            any(
                overworld.get_block(portal[0] + dx, portal[1] + dy, portal[2] + dz) == FRAME_BLOCK
                for dx in range(-2, 3)
                for dy in range(-2, 4)
                for dz in range(-2, 3)
                if dx or dy or dz
            )
        )
        self.assertFalse(player_touches_portal(overworld, arrived))
        again = portal_arrival_in_overworld(overworld, 24.5, -8.5)
        self.assertEqual(
            find_portal_near(overworld, again[0], again[2], around_y=again[1], radius=12),
            portal,
        )
        fall = arrival_in_overworld(24.5, -8.5)
        self.assertEqual(fall[1], WORLD_HEIGHT - 2)
        sky_fall = arrival_in_skylands(sky, 12.0, 12.0)
        self.assertFalse(player_touches_portal(sky, sky_fall))
        sky_arrived = portal_arrival_in_skylands(sky, 12.0, 12.0)
        sky_portal = find_portal_near(sky, sky_arrived[0], sky_arrived[2], around_y=sky_arrived[1], radius=12)
        self.assertIsNotNone(sky_portal)
        self.assertEqual(sky.get_block(*sky_portal), PORTAL_BLOCK)

    def test_ruined_portal_structure_and_ignition(self):
        self.assertTrue(any(structure.id == "ruined_skylands_portal" for structure in STRUCTURES))
        world = World(seed=3, caves=[], load_entities=False)
        ox, oy, oz = 4, 80, 4
        for cx in range(0, 2):
            for cy in range(4, 7):
                for cz in range(0, 2):
                    world.load_chunk(cx, cy, cz)
        for u in range(4):
            for v in range(5):
                edge = u in (0, 3) or v in (0, 4)
                world.set_block(ox + u, oy + v, oz, FRAME_BLOCK if edge else "air")
        self.assertEqual(light_portal(world, ox, oy + 2, oz), [
            (ox + 1, oy + 1, oz, PORTAL_BLOCK),
            (ox + 1, oy + 2, oz, PORTAL_BLOCK),
            (ox + 1, oy + 3, oz, PORTAL_BLOCK),
            (ox + 2, oy + 1, oz, PORTAL_BLOCK),
            (ox + 2, oy + 2, oz, PORTAL_BLOCK),
            (ox + 2, oy + 3, oz, PORTAL_BLOCK),
        ])
        self.assertEqual(world.get_block(ox + 1, oy + 1, oz), PORTAL_BLOCK)
        # The middle side frame only touches one interior cell. That cell used
        # to be skipped because it no longer had a frame neighbor.
        world.set_block(ox, oy + 2, oz, "air")
        for u, v in ((1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)):
            self.assertEqual(world.get_block(ox + u, oy + v, oz), "air", (u, v))
        self.assertEqual(extinguish_around(world, ox, oy + 2, oz), [])

    def test_background_generation_keeps_skylands_islands(self):
        from server.world import _init_world_gen_worker, _worker_generate_chunk

        world = World(seed=7, dimension="skylands", load_entities=False)
        sx, sz, sy = world.find_spawn()
        _init_world_gen_worker(
            world.seed,
            caves=world.caves,
            biomes=world.biomes,
            ores=world.ores,
            features=world.features,
            underground_biomes=world.underground_biomes,
            dimension=world.dimension,
        )
        _key, chunk = _worker_generate_chunk(sx // 16, sy // 16, sz // 16)
        from server.blocks import block_from_index

        ids = set()
        for value in set(chunk.data.flatten().tolist()):
            block = block_from_index(value)
            if block is not None:
                ids.add(block.id)
        self.assertTrue(ids & {"holygrass", "holysoil", "holystone"})
        self.assertFalse(ids & {"grass", "dirt", "stone", "sand", "water", "andesite", "marble"})

    def test_main_world_grows_the_sky_metals(self):
        world = World(seed=11, caves=[], load_entities=False)
        found = set()
        from server.blocks import block_from_index

        for cx in range(-1, 2):
            for cz in range(-1, 2):
                for cy in range(0, 4):
                    chunk = world.generate_chunk(cx, cy, cz)
                    for value in set(chunk.data.flatten().tolist()):
                        block = block_from_index(value)
                        if block is not None and block.id.endswith("_ore"):
                            found.add(block.id)
        for ore in ("gold_ore", "silver_ore", "platinum_ore", "palladium_ore"):
            self.assertIn(ore, found)
        self.assertNotIn("bronze_ore", found)

    def test_skylands_grow_amberite_zekalium_and_arcanium(self):
        from server.blocks import block_from_index
        from server.ores import load_ores
        from server.blocks import ASSETS

        ores = {ore.id: ore for ore in load_ores(ASSETS / "ores" / "skylands")}
        self.assertEqual(set(ores), {"amberite", "zekalium", "arcanium"})
        world = World(seed=7, dimension="skylands", load_entities=False)
        found = set()
        sx, sz, sy = world.find_spawn()
        for cx in range(sx // 16 - 2, sx // 16 + 3):
            for cz in range(sz // 16 - 2, sz // 16 + 3):
                for cy in range(4, 12):
                    chunk = world.generate_chunk(cx, cy, cz)
                    for value in set(chunk.data.flatten().tolist()):
                        block = block_from_index(value)
                        if block is not None:
                            found.add(block.id)
        self.assertTrue(found & {"amberite_ore", "zekalium_ore", "arcanium_ore"})
        self.assertEqual(BLOCKS["amberite_torch"].light[4], 14)
        self.assertGreater(BLOCKS["amberite_torch"].light[0], BLOCKS["amberite_torch"].light[2])
        torch = craft_match(["amberite", "", "", "stick", "", "", "", "", ""])
        self.assertEqual(torch[:2], ("amberite_torch", 4))
        self.assertEqual(smelt_match("raw_zekalium")[0], "zekalium_ingot")
        self.assertIsNone(smelt_match("raw_arcanium"))
        self.assertEqual(smelt_match("raw_arcanium", recipe_types=("blasting",))[0], "arcanium_ingot")
        from server.recipes import fuel_burn_time, fuel_set_of

        self.assertEqual(fuel_set_of("amberite"), "amberite")
        self.assertEqual(fuel_burn_time("amberite"), 80.0)
        self.assertEqual(fuel_burn_time("amberite", fuel_sets=("furnace",)), 0.0)
        self.assertEqual(fuel_burn_time("amberite", fuel_sets=("furnace", "amberite")), 80.0)
        self.assertEqual(fuel_burn_time("coal", fuel_sets=("furnace",)), 80.0)
        from server.entity import Cow, Zombie
        from server.items import ITEMS, attack_damage

        sword = ITEMS["zekalium_sword"]
        self.assertGreater(attack_damage(sword, Zombie()), attack_damage(sword, Cow()))
        self.assertGreater(attack_damage(sword, Zombie()), ITEMS["iron_sword"].attack)
        self.assertLess(attack_damage(sword, Cow()), ITEMS["iron_sword"].attack)

    def test_returning_through_a_portal_remeshes_resident_overworld_chunks(self):
        from unittest.mock import MagicMock

        from client.app import Game

        overworld = World(seed=7, caves=[], load_entities=False)
        sky = World(seed=7, dimension="skylands", caves=[], load_entities=False)
        overworld.start_background_generator = lambda *a, **k: None
        overworld.sync = lambda *a, **k: (None, [])
        keys = []
        for dx in range(-1, 2):
            for dy in range(4, 7):
                for dz in range(-1, 2):
                    overworld.load_chunk(dx, dy, dz)
                    keys.append((dx, dy, dz))
        overworld.dirty.clear()
        player = Player(sky)
        player.uuid = "portal-return"
        player.pos[:] = [8.0, 80.0, 8.0]
        uploaded = []
        gpu = {}
        game = MagicMock()
        game.world = sky
        game.overworld = overworld
        game.skylands = sky
        game.player = player
        game.renderer = MagicMock()
        game.renderer.chunks = gpu
        game.renderer.drop = gpu.pop
        game.network_client = None
        game._smoke = True
        game._fresh_spawn = False
        game._persist_world = lambda: None
        game.set_exclusive_mouse = lambda *_a, **_k: None
        game._bind_local_world = lambda _world: None
        game._upload = lambda key: uploaded.append(key) or gpu.__setitem__(key, True)
        Game._switch_local_world(game, overworld, [8.0, 70.0, 8.0])
        self.assertEqual(game.mode, "loading")
        self.assertFalse(game.ready)
        self.assertFalse(gpu)
        steps = 0
        while game.mode == "loading" and not game.ready and steps < 200:
            Game._bootstrap_step(game)
            steps += 1
        self.assertTrue(game.ready)
        self.assertEqual(game.mode, "play")
        self.assertTrue(set(keys).issubset(set(uploaded)))

    def test_multiplayer_chunks_mesh_on_the_frame_budget(self):
        from unittest.mock import MagicMock

        import numpy as np

        from client.app import Game
        from server.network import encode_chunk
        from server.world import World

        world = World(seed=3, caves=[], ores=[], features=[], load_entities=False)
        world.simulate_blocks = False
        uploaded = []
        game = MagicMock()
        game.world = world
        game.player = Player(world)
        game.player.pos[:] = [8.0, 20.0, 8.0]
        game.network_client = MagicMock()
        game.network_client.connected = True
        game.network_client.poll_events.return_value = [
            {
                "type": "chunk",
                "cx": 0,
                "cy": 1,
                "cz": 0,
                "data": encode_chunk(np.zeros((16, 16, 16), dtype=np.uint16)),
            }
        ]
        game.other_players = {}
        game.mode = "loading"
        game.ready = False
        game._smoke = True
        game._pending_net_events = []
        game.renderer = MagicMock()
        game.renderer.chunks = {}
        game._upload = lambda key: uploaded.append(key)
        game._upload_multiplayer_dirty = lambda limit, budget: Game._upload_multiplayer_dirty(game, limit, budget)
        game._multiplayer_ground_ready = lambda: Game._multiplayer_ground_ready(game)
        game._finish_multiplayer_load = lambda: Game._finish_multiplayer_load(game)

        Game._network_tick(game, 0.016)
        self.assertIn((0, 1, 0), world.chunks)
        self.assertEqual(uploaded, [])
        self.assertIn((0, 1, 0), world.dirty)

        burst = []
        for cy in range(16):
            burst.append(
                {
                    "type": "chunk",
                    "cx": 1,
                    "cy": cy,
                    "cz": 0,
                    "data": encode_chunk(np.zeros((16, 16, 16), dtype=np.uint16)),
                }
            )
        game.network_client.poll_events.return_value = burst
        game._pending_net_events = []
        Game._network_tick(game, 0.016)
        self.assertEqual(sum(1 for key in world.chunks if key[0] == 1), 12)
        self.assertEqual(len(game._pending_net_events), 4)

        Game._upload_multiplayer_dirty(game, 8, 0.012)
        self.assertIn((0, 1, 0), uploaded)
        self.assertLessEqual(len(uploaded), 8)
        self.assertNotIn((0, 1, 0), world.dirty)


class SkylandsClockTests(unittest.TestCase):
    def test_time_set_from_skylands_updates_the_master_clock(self):
        from server.dimension_link import SkylandsSession

        world = World(seed=5, caves=[], load_entities=False, day_time=1000.0)
        session = SkylandsSession(world)
        session.on_packet({"type": "time_set", "day_time": 18000.0})
        self.assertEqual(world.day_time, 18000.0)

    def test_skylands_death_transfers_to_overworld_spawn(self):
        from types import SimpleNamespace

        overworld_spawn = [4.5, 72.0, -2.5]
        world = World(seed=5, dimension="skylands", caves=[], load_entities=False)
        server = MultiplayerServer(host="127.0.0.1", port=0, world=world, dimension="skylands")
        player = Player(world)
        player.uuid = "sky-dead"
        player.dead = True
        player.health = 0.0
        player.pos = [10.0, 80.0, 10.0]
        world.register_player(player)
        sent = []
        arrivals = []
        client = SimpleNamespace(
            uuid="sky-dead",
            username="Faller",
            pos=list(player.pos),
            vel=[0.0, 0.0, 0.0],
            yaw=0.0,
            pitch=0.0,
            transferring=False,
            send=sent.append,
        )
        clock = SimpleNamespace(
            overworld_spawn=overworld_spawn,
            send_arrival=arrivals.append,
        )
        server.master_address = ("127.0.0.1", 25565)
        server.clock_client = clock
        server._send_player_health = lambda *args, **kwargs: None
        server._save_player_data = lambda *args, **kwargs: None
        server._respawn_client_player(client, player, cause="fell out of the world")
        self.assertTrue(client.transferring)
        self.assertEqual(client.pos, overworld_spawn)
        self.assertEqual(arrivals[0]["pos"], overworld_spawn)
        self.assertEqual(arrivals[0]["via"], "respawn")
        self.assertEqual(sent[0]["type"], "dimension_transfer")
        self.assertEqual(sent[0]["dimension"], "overworld")
        self.assertFalse(player.dead)


    def test_transfer_login_without_an_arrival_packet_leaves_the_portal(self):
        import json
        import math

        from client.network import NetworkClient
        from server.portal import build_framed_portal

        with tempfile.TemporaryDirectory() as tmp:
            server = MultiplayerServer(
                host="127.0.0.1",
                port=0,
                saves_dir=tmp,
                seed=7,
                world_name="portal_return",
            )
            server.start()
            try:
                world = server.world
                sx, sy, sz = world.get_spawn_point()
                ox, oz = int(math.floor(sx)), int(math.floor(sz))
                cell = build_framed_portal(world, ox + 2, int(sy), oz + 2, axis="x")
                self.assertIsNotNone(cell)
                inside = [cell[0] + 0.5, float(cell[1]), cell[2] + 0.5]
                self.assertTrue(player_touches_portal(world, inside))
                server.player_dir.mkdir(parents=True, exist_ok=True)
                (server.player_dir / "portal-return.json").write_text(
                    json.dumps({"uuid": "portal-return", "pos": inside, "yaw": 0.0, "pitch": 0.0}),
                    encoding="utf-8",
                )
                client = NetworkClient("127.0.0.1", server.actual_port, "portal-return", "Return")
                self.assertTrue(client.connect(transfer="late-arrival"))
                ack = None
                deadline = time.time() + 4.0
                while time.time() < deadline and ack is None:
                    for packet in client.poll_events():
                        if packet.get("type") == "login_ack":
                            ack = packet
                            break
                    time.sleep(0.02)
                self.assertIsNotNone(ack)
                self.assertFalse(player_touches_portal(world, ack["pos"]))
                joined = server.clients.get("portal-return")
                self.assertIsNotNone(joined)
                self.assertFalse(joined.portal_armed)
                client.disconnect()
            finally:
                server.stop()

    def test_first_skylands_login_without_a_player_file(self):
        from client.network import NetworkClient

        with tempfile.TemporaryDirectory() as tmp:
            server = MultiplayerServer(
                host="127.0.0.1",
                port=0,
                saves_dir=tmp,
                seed=3,
                world_name="sky_login",
                dimension="skylands",
            )
            server.start()
            client = NetworkClient("127.0.0.1", server.actual_port, "sky-first-join", "Sky")
            try:
                self.assertTrue(client.connect())
                ack = None
                deadline = time.time() + 4.0
                while time.time() < deadline and ack is None:
                    for packet in client.poll_events():
                        if packet.get("type") == "login_ack":
                            ack = packet
                            break
                    time.sleep(0.02)
                self.assertIsNotNone(ack)
                self.assertEqual(ack.get("gamemode"), "survival")
                self.assertTrue(server.running)
                self.assertIn("sky-first-join", server.clients)
            finally:
                client.disconnect()
                server.stop()

    def test_skylands_server_follows_the_main_world_clock(self):
        world = World(seed=5, caves=[], load_entities=False)
        server = MultiplayerServer(host="127.0.0.1", port=0, world=world)
        server.start()
        client = None
        try:
            client = ClockClient("127.0.0.1", server.actual_port, "127.0.0.1", 25567)
            deadline = time.time() + 8.0
            while time.time() < deadline and not client.clock.synced:
                client.pump()
                time.sleep(0.02)
            self.assertTrue(client.welcomed)
            self.assertTrue(client.clock.synced)
            self.assertLess(abs(client.clock.offset), 0.25)
            self.assertIsNotNone(server.skylands_session)
            self.assertEqual(server.skylands_session.address, ("127.0.0.1", 25567))
        finally:
            if client is not None:
                client.close()
            server.stop()


if __name__ == "__main__":
    unittest.main()
