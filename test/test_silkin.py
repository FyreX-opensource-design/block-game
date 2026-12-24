import math
import unittest

import numpy as np

from server.ai import SilkinCrushGoal, SilkinHuntGoal
from server.arcana import bind_creature, max_arcana_for
from server.mobs import MOBS
from server.player import Player
from server.silkin import begin_talk, chat_with, hearts_for, is_friendly_to, try_chat
from server.world import World


def _platform(world, x=4, z=4):
    for cx in range((x - 4) // 16, (x + 8) // 16 + 1):
        for cz in range((z - 4) // 16, (z + 8) // 16 + 1):
            for cy in range(0, 2):
                world.load_chunk(cx, cy, cz)
    for dx in range(-4, 8):
        for dz in range(-4, 8):
            world.set_block(x + dx, 4, z + dz, "grass")
            world.set_block(x + dx, 3, z + dz, "dirt")
            for hy in range(5, 10):
                world.set_block(x + dx, hy, z + dz, "air")
    return [float(x) + 0.5, 5.0, float(z) + 0.5]


def _player(world, pos, uuid="player-one"):
    player = Player(world)
    player.uuid = uuid
    player.gamemode = "survival"
    player.pos = list(pos)
    world.register_player(player)
    return player


class SilkinTests(unittest.TestCase):
    def test_silkin_is_a_forest_snake_with_a_lua_body(self):
        spec = MOBS["silkin"]
        self.assertEqual(spec.model.kind, "lua")
        self.assertTrue(spec.spawn.allows_biome("forest"))
        self.assertTrue(spec.spawn.allows_biome("jungle"))
        self.assertFalse(spec.spawn.allows_biome("plains"))
        self.assertFalse(spec.spawn.allows_dimension("skylands"))
        names = {part["name"] for part in spec.model.parts}
        self.assertTrue({"head", "snout", "eyes_l", "eyes_r", "spinneret", "thorax", "cocoon"} <= names)
        self.assertGreaterEqual(sum(1 for name in names if str(name).startswith("tail")), 4)
        arms = {f"arm_{side}{i}" for side in ("l", "r") for i in range(1, 5)}
        self.assertTrue(arms <= names)
        thorax = next(part for part in spec.model.parts if part["name"] == "thorax")
        self.assertGreaterEqual(thorax["box"][1], 12)
        for part in spec.model.parts:
            if not str(part["name"]).startswith("arm_"):
                continue
            self.assertGreaterEqual(part["box"][1], 8, part["name"])
        compiled = spec.model.compile()
        self.assertIsNotNone(compiled)
        waving, _ = compiled.posed_vertices([0.0, 0.0, 0.0], 0.0, 0.4, speed=0.0)
        still, _ = compiled.posed_vertices([0.0, 0.0, 0.0], 0.0, 0.0, speed=0.0)
        self.assertFalse(np.allclose(waving, still))
        held, _ = compiled.posed_vertices([0.0, 0.0, 0.0], 0.0, 0.0, speed=0.0, holding=True)
        self.assertGreater(len(held), len(still))
        self.assertGreaterEqual(spec.height, 2.8)
        self.assertGreaterEqual(spec.radius, 1.0)
        self.assertLess(spec.spawn.weight, 0.25)
        self.assertEqual(spec.spawn.max_count, 1)
        self.assertFalse(spec.spawn.light)
        belly = next(part for part in spec.model.parts if part["name"] == "base")
        x0, y0, z0, x1, y1, z1 = belly["box"]
        self.assertGreaterEqual(abs(x1 - x0), 20)
        self.assertGreaterEqual(abs(y1 - y0), 16)
        self.assertGreaterEqual(abs(z1 - z0), 28)
        from pathlib import Path

        from server.images import read_png

        sheet = read_png(Path("assets/textures/entity/silkin.png"))
        spinneret = next(part for part in spec.model.parts if part["name"] == "spinneret")
        u0, v0, u1, v1 = (int(v) for v in spinneret["uv"]["north"])
        patch = sheet[v0:v1, u0:u1]
        self.assertTrue((patch[:, :, 3] > 200).all())
        self.assertGreater(float(patch[:, :, 1].mean()), float(patch[:, :, 0].mean()))
        wave_len = sum(
            abs(part["box"][5] - part["box"][2])
            for part in spec.model.parts
            if (part.get("pose") or "still") == "wave"
        )
        self.assertGreaterEqual(wave_len, 90)
        cocoon = next(part for part in spec.model.parts if part["name"] == "cocoon")
        cx0, cy0, cz0, cx1, cy1, cz1 = cocoon["box"]
        self.assertGreaterEqual(abs(cx1 - cx0), 12)
        self.assertGreaterEqual(abs(cy1 - cy0), 16)
        self.assertGreaterEqual(abs(cz1 - cz0), 24)
        for part in spec.model.parts:
            if str(part["name"]).endswith("_tip"):
                self.assertEqual(part.get("parent"), part["name"][: -len("_tip")])
        idle, _ = compiled.posed_vertices([0.0, 0.0, 0.0], 0.0, 0.4, speed=0.0)
        walk, _ = compiled.posed_vertices([0.0, 0.0, 0.0], 0.0, 0.4, speed=1.2)
        delta = walk.reshape(-1, 8)[:, :3] - idle.reshape(-1, 8)[:, :3]
        sideways = float(np.abs(delta[:, 0]).mean() + np.abs(delta[:, 2]).mean())
        vertical = float(np.abs(delta[:, 1]).mean())
        self.assertGreater(sideways, vertical)
        downhill, _ = compiled.posed_vertices(
            [0.0, 0.0, 0.0],
            0.0,
            0.0,
            speed=0.0,
            ground_at=lambda x, z: -0.45 * float(z),
        )
        self.assertFalse(np.allclose(still, downhill))

    def test_arcana_is_stable_per_uuid_and_world_seed(self):
        world = World(seed=11, caves=[], load_entities=False)
        other = World(seed=99, caves=[], load_entities=False)
        pos = _platform(world)
        _platform(other)
        player = _player(world, pos)
        twin = _player(other, pos, uuid="player-one")
        zombie = world.spawn_mob("zombie", pos=pos)
        self.assertGreater(player.arcana, 0.0)
        self.assertEqual(player.arcana, player.max_arcana)
        self.assertEqual(player.max_arcana, max_arcana_for("player-one", 11))
        self.assertEqual(twin.max_arcana, max_arcana_for("player-one", 99))
        self.assertNotEqual(max_arcana_for("player-one", 11), max_arcana_for("player-one", 99))
        self.assertGreater(zombie.arcana, 0.0)
        self.assertEqual(zombie.max_arcana, max_arcana_for(zombie.uuid, world.seed))

    def test_silkin_feeds_on_the_player_then_unwraps_them(self):
        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        silkin = world.spawn_mob("silkin", pos=pos)
        player = _player(world, [pos[0] + 0.8, pos[1], pos[2]])
        start = float(player.arcana)
        goal = next(g for _priority, g in silkin.goals.goals if isinstance(g, SilkinHuntGoal))
        goal.feed_duration = 0.4
        silkin.nest_pos = list(silkin.pos)
        silkin.yaw = 0.0
        self.assertTrue(goal._wrap(player))
        self.assertEqual(player.bound_kind, "silkin_silk")
        self.assertIs(player.carried_by, silkin)
        self.assertGreater(player.pos[1], silkin.pos[1] + 0.8)
        goal._swallow(player)
        self.assertEqual(player.bound_kind, "swallowed")
        self.assertGreater(player.pos[2], silkin.pos[2] + 0.8)
        goal.tick(0.2)
        goal.tick(0.3)
        self.assertFalse(player.is_bound())
        self.assertIsNone(player.carried_by)
        self.assertLess(player.arcana, start)
        self.assertTrue(player.health > 0.0)
        self.assertFalse(player.dead)
        silk = [
            entity
            for entity in world.entities
            if getattr(entity, "item", "") == "silkin_silk" and getattr(entity, "count", 0) > 0
        ]
        self.assertTrue(silk)
        from server.items import ITEMS

        self.assertIn("silkin_silk", ITEMS)

    def test_swallowed_timer_tracks_the_full_feed(self):
        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        silkin = world.spawn_mob("silkin", pos=pos)
        player = _player(world, [pos[0] + 0.8, pos[1], pos[2]])
        goal = next(g for _priority, g in silkin.goals.goals if isinstance(g, SilkinHuntGoal))
        goal.feed_duration = 120.0
        silkin.nest_pos = list(silkin.pos)
        self.assertTrue(goal._wrap(player))
        goal._swallow(player)
        for _ in range(30):
            goal.tick(0.05)
        self.assertEqual(player.bound_kind, "swallowed")
        self.assertGreater(player.bound_time, 8.0)
        self.assertLess(player.bound_time, 120.0)
        self.assertAlmostEqual(player.bound_time, 120.0 - 1.5, delta=0.2)

    def test_silkin_may_kill_undead_after_feeding(self):
        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        silkin = world.spawn_mob("silkin", pos=pos)
        zombie = world.spawn_mob("zombie", pos=[pos[0] + 1.0, pos[1], pos[2]])
        bind_creature(zombie, world)
        goal = next(g for _priority, g in silkin.goals.goals if isinstance(g, SilkinHuntGoal))
        goal.feed_duration = 0.2
        silkin.nest_pos = list(silkin.pos)
        silkin.appetite = 18.0
        self.assertTrue(goal._wrap(zombie))
        goal._swallow(zombie)
        goal.tick(0.3)
        self.assertFalse(zombie.alive)

    def test_talking_raises_hearts_and_mentions_dark_arcana(self):
        from server.silkin import reward_willing_feed, set_hearts

        world = World(seed=5, caves=[], load_entities=False)
        pos = _platform(world)
        silkin = world.spawn_mob("silkin", pos=pos)
        player = _player(world, pos)
        greet = begin_talk(silkin, player)
        self.assertIn("Hearts", greet)
        self.assertGreaterEqual(hearts_for(silkin, player), 1)
        before = hearts_for(silkin, player)
        reply = chat_with(silkin, player, "What do zombies taste like?")
        self.assertEqual(hearts_for(silkin, player), before)
        self.assertNotIn("dark", reply.lower())
        set_hearts(silkin, player, 4)
        reply = chat_with(silkin, player, "What do zombies taste like?")
        self.assertIn("dark", reply.lower())
        self.assertEqual(hearts_for(silkin, player), 4)
        for _ in range(3):
            reward_willing_feed(silkin, player)
        self.assertTrue(is_friendly_to(silkin, player))
        nearby = try_chat(world, player, "hello")
        self.assertTrue(nearby)
        hunt = next(g for _priority, g in silkin.goals.goals if isinstance(g, SilkinHuntGoal))
        self.assertFalse(hunt.can_start())

    def test_attacking_a_silkin_constricts_and_zeroes_hearts(self):
        world = World(seed=5, caves=[], load_entities=False)
        pos = _platform(world)
        silkin = world.spawn_mob("silkin", pos=pos)
        player = _player(world, [pos[0] + 0.6, pos[1], pos[2]])
        begin_talk(silkin, player)
        self.assertGreater(hearts_for(silkin, player), 0)
        silkin.take_damage(1.0, attacker=player, world=world)
        crush = next(g for _priority, g in silkin.goals.goals if isinstance(g, SilkinCrushGoal))
        self.assertTrue(crush.can_start())
        crush.start()
        crush.tick(0.05)
        self.assertEqual(player.bound_kind, "constrict")
        self.assertEqual(hearts_for(silkin, player), 0)
        self.assertLess(player.health, player.max_health)

    def test_silkin_can_spawn_in_daylight(self):
        from server.mobs import spawn_allowed

        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        self.assertTrue(
            spawn_allowed(
                MOBS["silkin"],
                world,
                int(pos[0]),
                4,
                int(pos[2]),
                skylight=15,
                blocklight=(0, 0, 0, 0, 0),
            )
        )

    def test_a_nest_stops_a_silkin_from_despawning(self):
        from unittest.mock import MagicMock

        from server.spawner import MobSpawner

        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        nested = world.spawn_mob("silkin", pos=pos)
        nested.nest_pos = list(nested.pos)
        stray = world.spawn_mob("silkin", pos=[pos[0] + 1.0, pos[1], pos[2]])
        world.players["p1"] = MagicMock(pos=[pos[0] + 200.0, pos[1], pos[2]])
        MobSpawner(world).update(0.1)
        self.assertTrue(nested.alive)
        self.assertFalse(stray.alive)

    def test_silkin_wanders_instead_of_standing_on_its_nest(self):
        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        for cx in range(-1, 3):
            for cz in range(-1, 3):
                for cy in range(0, 2):
                    world.load_chunk(cx, cy, cz)
        for dx in range(-16, 17):
            for dz in range(-16, 17):
                world.set_block(int(pos[0]) + dx, 4, int(pos[2]) + dz, "grass")
                world.set_block(int(pos[0]) + dx, 3, int(pos[2]) + dz, "dirt")
                for hy in range(5, 12):
                    world.set_block(int(pos[0]) + dx, hy, int(pos[2]) + dz, "air")
        world.set_block(int(pos[0]) + 2, 5, int(pos[2]), "pine_log")
        world.set_block(int(pos[0]) + 2, 6, int(pos[2]), "pine_log")
        silkin = world.spawn_mob("silkin", pos=pos)
        start = list(silkin.pos)
        moved = False
        for _ in range(240):
            world.update_entities(0.05)
            if math.hypot(silkin.pos[0] - start[0], silkin.pos[2] - start[2]) > 1.0:
                moved = True
                break
        self.assertTrue(moved)
        self.assertIsNotNone(silkin.nest_pos)

    def test_silkin_claims_a_tree_as_a_nest(self):
        from server.silkin import claim_nest, has_claimed_nest

        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        lx, ly, lz = int(pos[0]) + 2, 5, int(pos[2])
        world.set_block(lx, ly, lz, "pine_log")
        world.set_block(lx, ly + 1, lz, "pine_log")
        silkin = world.spawn_mob("silkin", pos=pos)
        self.assertFalse(has_claimed_nest(silkin))
        self.assertTrue(claim_nest(silkin, world))
        self.assertTrue(has_claimed_nest(silkin))
        nest = silkin.nest_pos
        silk = 0
        for dx in range(-1, 2):
            for dz in range(-1, 2):
                x = int(nest[0]) + dx
                z = int(nest[2]) + dz
                for y in range(3, 8):
                    if world.get_block(x, y, z) == "silkin_silk":
                        silk += 1
        self.assertGreater(silk, 0)

    def test_daylight_forest_hostiles_are_not_always_silkin(self):
        import random
        from types import SimpleNamespace
        from unittest.mock import patch

        from server.spawner import MobSpawner

        world = World(seed=3, caves=[], load_entities=False)
        spawner = MobSpawner(world)
        with patch("server.biomes.biome_at", return_value=SimpleNamespace(id="forest")):
            hostiles = spawner.hostile_mob_types(4, 4)
        names = [name for name, _check in hostiles]
        self.assertIn("silkin", names)
        self.assertIn("zombie", names)
        random.seed(7)
        picks = [spawner._pick_hostile(hostiles, "forest")[0] for _ in range(200)]
        self.assertIn("silkin", picks)
        self.assertLess(picks.count("silkin"), picks.count("zombie"))

    def test_a_nearby_silkin_blocks_another_spawn(self):
        from server.spawner import MobSpawner

        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        world.spawn_mob("silkin", pos=pos)
        spawner = MobSpawner(world)
        self.assertTrue(spawner._spawn_cap_reached("silkin", int(pos[0]), int(pos[2])))
        self.assertFalse(spawner._spawn_cap_reached("zombie", int(pos[0]), int(pos[2])))
        far = [pos[0] + 200.0, pos[1], pos[2]]
        self.assertFalse(spawner._spawn_cap_reached("silkin", int(far[0]), int(far[2])))

    def test_tail_links_stay_connected_on_the_path(self):
        from server.silkin import default_tail_joints, tail_reaches, update_tail, tail_joints

        reaches = tail_reaches()
        self.assertGreaterEqual(len(reaches), 6)
        joints = default_tail_joints([0.0, 4.0, 0.0], 0.0, time=0.3, speed=1.0, reaches=reaches)
        self.assertEqual(len(joints), len(reaches) + 1)
        for i, reach in enumerate(reaches):
            span = math.dist(joints[i], joints[i + 1])
            self.assertLessEqual(span, reach + 0.05, i)
        downhill = default_tail_joints(
            [0.0, 4.0, 0.0],
            0.0,
            time=0.0,
            speed=0.0,
            ground_at=lambda x, z: 4.0 - 0.45 * float(z),
            reaches=reaches,
        )
        self.assertLess(downhill[-1][1], downhill[0][1] - 0.5)

        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        silkin = world.spawn_mob("silkin", pos=pos)
        silkin.yaw = 0.0
        update_tail(silkin)
        silkin.pos = [pos[0], pos[1], pos[2] - 3.0]
        update_tail(silkin)
        behind = tail_joints(silkin, time=0.0, speed=1.0)
        self.assertGreater(behind[-1][2], behind[0][2] + 1.0)

    def test_held_arm_tips_stay_on_the_femur(self):
        from server.mob_model import LuaBoxModel

        uv = {face: (0, 0, 2, 2) for face in ("north", "south", "east", "west", "up", "down")}
        model = LuaBoxModel(
            [
                {
                    "name": "arm_r1",
                    "pivot": (-8, 38, -4),
                    "box": (-22, 36, -5, -8, 39, -3),
                    "uv": uv,
                    "pose": "hold",
                },
                {
                    "name": "arm_r1_tip",
                    "pivot": (-22, 38, -4),
                    "box": (-25, 26, -5, -20, 38, -3),
                    "uv": uv,
                    "pose": "hold",
                    "parent": "arm_r1",
                },
            ],
            (16, 16),
        )
        held, _ = model.posed_vertices([0.0, 0.0, 0.0], 0.0, 0.0, speed=0.0, holding=True)
        swallowed, _ = model.posed_vertices([0.0, 0.0, 0.0], 0.0, 0.0, speed=0.0, swallowed=True)
        for mesh in (held, swallowed):
            points = mesh.reshape(-1, 8)[:, :3]
            femur, tip = points[:24], points[24:]
            delta = tip[:, None, :] - femur[None, :, :]
            self.assertLess(float(np.linalg.norm(delta, axis=2).min()), 0.2)

    def test_silkin_wrap_covers_a_lying_player(self):
        from types import SimpleNamespace

        from client.render import silkin_wrap_meshes

        player = SimpleNamespace(pos=[0.0, 10.0, 0.0], height=1.8, radius=0.3)
        meshes = silkin_wrap_meshes(player, 0.0)
        ys = [coord for floats, _color in meshes for coord in floats[1::3]]
        xs = [coord for floats, _color in meshes for coord in floats[0::3]]
        self.assertGreater(max(ys) - min(ys), 1.85)
        self.assertGreater(max(xs) - min(xs), 0.7)

    def test_holding_arms_touch_the_cocoon(self):
        from server.mobs import MOBS

        spec = MOBS["silkin"]
        compiled = spec.model.compile()
        held, _ = compiled.posed_vertices([0.0, 0.0, 0.0], 0.0, 0.0, speed=0.0, holding=True)
        verts = held.reshape(-1, 8)
        ranges = {}
        idx = 0
        for part, (vertices, _indices) in zip(compiled.parts, compiled._built):
            count = len(vertices) // 8
            if count == 0:
                continue
            ranges[part["name"]] = verts[idx : idx + count, :3]
            idx += count
        cocoon = ranges["cocoon"]
        mn, mx = cocoon.min(0), cocoon.max(0)
        for name, pts in ranges.items():
            if not str(name).endswith("_tip"):
                continue
            closest = np.minimum(np.maximum(pts, mn), mx)
            dist = float(np.linalg.norm(pts - closest, axis=1).min())
            self.assertLessEqual(dist, 0.05, name)

    def test_silkin_must_reach_a_stashed_cocoon_to_eat_it(self):
        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        silkin = world.spawn_mob("silkin", pos=pos)
        zombie = world.spawn_mob("zombie", pos=[pos[0] + 6.0, pos[1], pos[2]])
        bind_creature(zombie, world)
        silkin.nest_pos = list(zombie.pos)
        silkin.appetite = 18.0
        silkin.stash_rest = 0.0
        zombie.bind(180.0, "silkin_silk")
        zombie.carried_by = None
        goal = next(g for _priority, g in silkin.goals.goals if isinstance(g, SilkinHuntGoal))
        goal.target = zombie
        goal.phase = "chase"
        goal.tick(0.05)
        self.assertNotEqual(zombie.bound_kind, "swallowed")
        self.assertIsNone(zombie.carried_by)

    def test_willing_feeds_raise_hearts_when_nothing_else_threatens(self):
        from server.silkin import is_friendly_to, reward_willing_feed

        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        silkin = world.spawn_mob("silkin", pos=pos)
        player = _player(world, pos)
        for _ in range(3):
            reward_willing_feed(silkin, player)
        self.assertTrue(is_friendly_to(silkin, player))
        zombie = world.spawn_mob("zombie", pos=[pos[0] + 2.0, pos[1], pos[2]])
        before = hearts_for(silkin, player)
        reward_willing_feed(silkin, player)
        self.assertEqual(hearts_for(silkin, player), before)
        self.assertTrue(zombie.alive)

    def test_talk_options_grow_as_a_silkin_warms_up(self):
        from client.talk import TalkState
        from server.silkin import talk_options, talk_state

        world = World(seed=5, caves=[], load_entities=False)
        pos = _platform(world)
        silkin = world.spawn_mob("silkin", pos=pos)
        player = _player(world, pos)
        self.assertEqual([key for key, _label in talk_options(1)], ["hello", "eat", "bye"])
        self.assertIn("nest", [key for key, _label in talk_options(4)])
        self.assertIn("friend", [key for key, _label in talk_options(6)])
        panel = TalkState()
        panel.open_talk(talk_state(silkin, player, begin_talk(silkin, player)))
        rects, labels = panel.layout(800, 600)
        self.assertTrue(rects)
        self.assertTrue(any(label.text == "Hello." for label in labels))
        self.assertTrue(any(label.text.startswith("Hearts ") for label in labels))
        from server.silkin import set_hearts

        set_hearts(silkin, player, 4)
        panel.open_talk(talk_state(silkin, player, chat_with(silkin, player, "Tell me about your nest.")))
        _rects, labels = panel.layout(800, 600)
        spoken = " ".join(label.text for label in labels)
        self.assertIn("cocoon", spoken.lower())
        self.assertIn("nest", spoken.lower())
        set_hearts(silkin, player, 6)
        replies = [
            chat_with(silkin, player, "Hello."),
            chat_with(silkin, player, "What do you eat?"),
            chat_with(silkin, player, "Tell me about your nest."),
            chat_with(silkin, player, "May I stay a while?"),
            chat_with(silkin, player, "Are we friends?"),
        ]
        self.assertEqual(len(set(replies)), len(replies))
        hello = next(box for box in panel.hits if box.action == "hello")
        self.assertEqual(panel.hit(hello.x + 4, hello.y + 4), "hello")

    def test_silkin_stashes_undead_at_the_nest(self):
        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        lx, ly, lz = int(pos[0]) + 2, 5, int(pos[2])
        world.set_block(lx, ly, lz, "pine_log")
        silkin = world.spawn_mob("silkin", pos=pos)
        zombie = world.spawn_mob("zombie", pos=[pos[0] + 4.0, pos[1], pos[2]])
        bind_creature(zombie, world)
        player = _player(world, [pos[0] + 0.6, pos[1], pos[2]])
        from server.silkin import claim_nest

        self.assertTrue(claim_nest(silkin, world))
        goal = next(g for _priority, g in silkin.goals.goals if isinstance(g, SilkinHuntGoal))
        silkin.appetite = 18.0
        self.assertIs(goal._pick_target(), player)
        player.pos = [pos[0] + 40.0, pos[1], pos[2] + 40.0]
        self.assertIs(goal._pick_target(), zombie)
        for _ in range(360):
            world.update_entities(0.05)
            player.tick_bind(0.05)
            if zombie.carried_by is None and zombie.bound_kind == "silkin_silk" and silkin.prey is None:
                break
        self.assertIsNone(zombie.carried_by)
        self.assertEqual(zombie.bound_kind, "silkin_silk")
        self.assertTrue(zombie.alive)
        self.assertFalse(player.is_bound())
        nest = silkin.nest_pos
        self.assertLess(math.hypot(zombie.pos[0] - nest[0], zombie.pos[2] - nest[2]), 2.0)
        self.assertGreater(float(getattr(silkin, "stash_rest", 0.0) or 0.0), 0.0)
        self.assertIsNone(goal._pick_target())

        silkin.stash_rest = 0.0
        eaten = False
        for _ in range(240):
            world.update_entities(0.05)
            if not zombie.alive or zombie.bound_kind == "swallowed":
                eaten = True
                break
        self.assertTrue(eaten)

    def test_trusted_silkin_ignores_a_stray_hit_and_spins_a_cocoon(self):
        from server.silkin import TRUST_HEARTS, claim_nest, set_hearts, spin_cocoon

        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        world.set_block(int(pos[0]) + 2, 5, int(pos[2]), "pine_log")
        silkin = world.spawn_mob("silkin", pos=pos)
        player = _player(world, pos)
        set_hearts(silkin, player, TRUST_HEARTS)
        before = silkin.health
        self.assertFalse(silkin.take_damage(4.0, attacker=player, world=world))
        self.assertEqual(silkin.health, before)
        self.assertTrue(claim_nest(silkin, world))
        cocoon = spin_cocoon(silkin, world, player)
        self.assertIsNotNone(cocoon)
        from server.blocks import cocoon_partner_pos, get_cocoon_info

        info = get_cocoon_info(world.get_block(*cocoon))
        self.assertIsNotNone(info)
        self.assertEqual(info["half"], "foot")
        partner = cocoon_partner_pos(cocoon[0], cocoon[1], cocoon[2], info)
        partner_info = get_cocoon_info(world.get_block(*partner))
        self.assertIsNotNone(partner_info)
        self.assertEqual(partner_info["half"], "head")
        from server.mesh import build_chunk_mesh

        mesh = build_chunk_mesh(world, cocoon[0] // 16, cocoon[1] // 16, cocoon[2] // 16)
        self.assertIsNotNone(mesh)
        verts = []
        if mesh.vertices is not None and len(mesh.vertices):
            verts.append(mesh.vertices)
        if getattr(mesh, "cutout", None) is not None and mesh.cutout is not None and len(mesh.cutout[0]):
            verts.append(mesh.cutout[0])
        self.assertTrue(verts)

    def test_a_feed_leaves_the_player_alone_for_several_minutes(self):
        from server.silkin import PLAYER_FEED_REST, silkin_should_hunt_player

        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        silkin = world.spawn_mob("silkin", pos=pos)
        player = _player(world, [pos[0] + 0.8, pos[1], pos[2]])
        goal = next(g for _priority, g in silkin.goals.goals if isinstance(g, SilkinHuntGoal))
        goal.feed_duration = 0.4
        silkin.nest_pos = list(silkin.pos)
        silkin.appetite = 18.0
        self.assertTrue(goal._wrap(player))
        goal._swallow(player)
        goal.tick(0.2)
        goal.tick(0.3)
        self.assertFalse(player.is_bound())
        self.assertGreaterEqual(float(silkin.player_feed_rest), PLAYER_FEED_REST - 1.0)
        player.arcana = player.max_arcana
        silkin.appetite = 18.0
        self.assertFalse(silkin_should_hunt_player(silkin, player))
        self.assertFalse(goal.can_start())
        for _ in range(80):
            world.update_entities(0.05)
            player.update(0.05)
        self.assertFalse(player.is_bound())
        self.assertIsNone(player.carried_by)
        self.assertGreater(float(silkin.player_feed_rest), 60.0)

    def test_trusted_silkin_spins_a_nest_cocoon_instead_of_hunting(self):
        from server.silkin import TRUST_HEARTS, claim_nest, find_cocoon_near, set_hearts

        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        world.set_block(int(pos[0]) + 2, 5, int(pos[2]), "pine_log")
        silkin = world.spawn_mob("silkin", pos=pos)
        player = _player(world, pos)
        set_hearts(silkin, player, TRUST_HEARTS)
        self.assertTrue(claim_nest(silkin, world))
        silkin.appetite = 18.0
        player.arcana = player.max_arcana
        hunt = next(g for _priority, g in silkin.goals.goals if isinstance(g, SilkinHuntGoal))
        self.assertFalse(hunt.can_start())
        spun = False
        for _ in range(160):
            world.update_entities(0.05)
            player.update(0.05)
            if find_cocoon_near(world, silkin.nest_pos) is not None:
                spun = True
                break
        self.assertTrue(spun)
        self.assertFalse(player.is_bound())
        self.assertIsNone(player.carried_by)

    def test_cocoon_sets_spawn_and_keeps_hostiles_away(self):
        from server.ai import ZombieAttackGoal
        from server.silkin import enter_cocoon, leave_cocoon, player_in_cocoon

        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        world.set_block(int(pos[0]), 5, int(pos[2]), "silkin_cocoon")
        player = _player(world, [pos[0], pos[1], pos[2]])
        player.pos = [40.0, pos[1], 40.0]
        self.assertTrue(enter_cocoon(player, world, int(pos[0]), 5, int(pos[2])))
        self.assertTrue(player_in_cocoon(player))
        self.assertEqual(player.get_spawn_point(), [int(pos[0]) + 0.5, 6.0, int(pos[2]) + 0.5])
        self.assertAlmostEqual(player.pos[1], 5.0 + 9.0 / 16.0)
        self.assertAlmostEqual(player.eye, 0.42)
        self.assertAlmostEqual(player.yaw, math.pi)
        zombie = world.spawn_mob("zombie", pos=[pos[0] + 1.5, pos[1], pos[2]])
        attack = next((g for _p, g in zombie.goals.goals if isinstance(g, ZombieAttackGoal)), None)
        if attack is not None:
            self.assertIsNone(attack._find_closest_player())
        player.input.jump = True
        player.update(0.05)
        self.assertFalse(player_in_cocoon(player))

    def test_silkin_carries_a_cocoon_around_a_tree(self):
        world = World(seed=3, caves=[], load_entities=False)
        for cx in range(-1, 3):
            for cz in range(-1, 3):
                for cy in range(0, 2):
                    world.load_chunk(cx, cy, cz)
        for x in range(-6, 30):
            for z in range(-10, 20):
                world.set_block(x, 4, z, "grass")
                world.set_block(x, 3, z, "dirt")
                for y in range(5, 14):
                    world.set_block(x, y, z, "air")
        for y in range(5, 10):
            world.set_block(22, y, 4, "log")
        for x in (12, 13):
            for z in (3, 4):
                for y in range(5, 12):
                    world.set_block(x, y, z, "redwood_log")
        silkin = world.spawn_mob("silkin", pos=[6.5, 5.0, 4.5])
        player = _player(world, [7.2, 5.0, 4.5])
        silkin.nest_pos = [22.5, 5.0, 4.5]
        goal = next(g for _priority, g in silkin.goals.goals if isinstance(g, SilkinHuntGoal))
        goal.feed_duration = 30.0
        silkin.appetite = 18.0
        self.assertTrue(goal._wrap(player))
        reached = False
        sidestep = 0.0
        for _ in range(360):
            world.update_entities(0.05)
            player.tick_bind(0.05)
            sidestep = max(sidestep, abs(silkin.pos[2] - 4.5))
            dist = math.hypot(silkin.pos[0] - 22.5, silkin.pos[2] - 4.5)
            if player.bound_kind == "silkin_silk" and dist <= 3.2:
                reached = True
                break
            if player.bound_kind == "swallowed" and dist > 4.0:
                break
        self.assertTrue(reached)
        self.assertGreater(sidestep, 1.2)
        self.assertEqual(player.bound_kind, "silkin_silk")
        self.assertIs(player.carried_by, silkin)

    def test_silkin_carries_a_cocoon_around_a_tree_and_up_a_step(self):
        world = World(seed=3, caves=[], load_entities=False)
        for cx in range(-1, 3):
            for cz in range(-1, 3):
                for cy in range(0, 2):
                    world.load_chunk(cx, cy, cz)
        for x in range(-6, 30):
            for z in range(-12, 22):
                top = 5 if x >= 16 else 4
                world.set_block(x, top, z, "grass")
                world.set_block(x, top - 1, z, "dirt")
                for y in range(top + 1, 14):
                    world.set_block(x, y, z, "air")
                if top == 5:
                    world.set_block(x, 4, z, "dirt")
        for y in range(6, 11):
            world.set_block(22, y, 4, "log")
        for x in (12, 13):
            for z in (3, 4):
                for y in range(5, 12):
                    world.set_block(x, y, z, "redwood_log")
        silkin = world.spawn_mob("silkin", pos=[6.5, 5.0, 4.5])
        player = _player(world, [7.2, 5.0, 4.5])
        silkin.nest_pos = [22.5, 6.0, 4.5]
        goal = next(g for _priority, g in silkin.goals.goals if isinstance(g, SilkinHuntGoal))
        goal.feed_duration = 30.0
        silkin.appetite = 18.0
        self.assertTrue(goal._wrap(player))
        reached = False
        sidestep = 0.0
        for _ in range(420):
            world.update_entities(0.05)
            player.tick_bind(0.05)
            sidestep = max(sidestep, abs(silkin.pos[2] - 4.5))
            dist = math.hypot(silkin.pos[0] - 22.5, silkin.pos[2] - 4.5)
            if player.bound_kind == "silkin_silk" and dist <= 3.2:
                reached = True
                break
            if player.bound_kind == "swallowed" and dist > 4.0:
                break
        self.assertTrue(reached)
        self.assertGreater(sidestep, 1.2)
        self.assertEqual(player.bound_kind, "silkin_silk")
        self.assertGreaterEqual(silkin.pos[1], 5.9)

    def test_swallowed_player_stays_inside_while_the_silkin_moves(self):
        from server.ai import ZombieAttackGoal
        from server.silkin import claim_nest, player_hidden_from_hostiles, prey_hold_pos

        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        world.set_block(int(pos[0]) + 4, 5, int(pos[2]), "pine_log")
        silkin = world.spawn_mob("silkin", pos=pos)
        player = _player(world, [pos[0] + 0.8, pos[1], pos[2]])
        self.assertTrue(claim_nest(silkin, world))
        goal = next(g for _priority, g in silkin.goals.goals if isinstance(g, SilkinHuntGoal))
        goal.feed_duration = 30.0
        silkin.appetite = 18.0
        self.assertTrue(goal._wrap(player))
        self.assertEqual(player.bound_kind, "silkin_silk")
        start = list(silkin.pos)
        saw_wrap = False
        moved_while_wrapped = False
        moved_while_inside = False
        swallow_pos = None
        for _ in range(280):
            world.update_entities(0.05)
            player.tick_bind(0.05)
            if player.bound_kind == "silkin_silk":
                saw_wrap = True
                self.assertIs(player.carried_by, silkin)
                if math.hypot(silkin.pos[0] - start[0], silkin.pos[2] - start[2]) > 1.0:
                    moved_while_wrapped = True
                continue
            if player.bound_kind != "swallowed":
                continue
            if swallow_pos is None:
                swallow_pos = list(silkin.pos)
            self.assertIs(player.carried_by, silkin)
            self.assertTrue(player_hidden_from_hostiles(player))
            self.assertLessEqual(silkin.desired_speed, silkin.walk_speed + 0.05)
            hold = prey_hold_pos(silkin, "swallowed")
            self.assertLess(math.dist(player.pos, hold), 0.2)
            if math.hypot(silkin.pos[0] - swallow_pos[0], silkin.pos[2] - swallow_pos[2]) > 1.0:
                moved_while_inside = True
                break
        self.assertTrue(saw_wrap)
        self.assertTrue(moved_while_wrapped)
        self.assertTrue(moved_while_inside)
        zombie = world.spawn_mob("zombie", pos=[player.pos[0] + 1.2, player.pos[1], player.pos[2]])
        attack = next(g for _p, g in zombie.goals.goals if isinstance(g, ZombieAttackGoal))
        self.assertIsNone(attack._find_closest_player())

    def test_arcana_refills_and_feedings_change_recovery(self):
        from server.silkin import apply_feed_aftereffects, regen_arcana

        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        player = _player(world, pos)
        player.arcana = max(0.0, float(player.arcana) - 8.0)
        before = float(player.arcana)
        regen_arcana(player, 1.0)
        self.assertGreater(player.arcana, before)
        self.assertLess(player.arcana, before + 1.0)
        regen_arcana(player, 600.0)
        self.assertAlmostEqual(player.arcana, player.max_arcana)
        from server.silkin import silkin_should_hunt_player

        silkin = world.spawn_mob("silkin", pos=pos)
        silkin.appetite = 18.0
        player.arcana = float(player.max_arcana) - 1.0
        self.assertFalse(silkin_should_hunt_player(silkin, player))
        player.arcana = player.max_arcana
        self.assertTrue(silkin_should_hunt_player(silkin, player))
        player.hunger = 16.0
        apply_feed_aftereffects(player)
        self.assertTrue(player.effects.has("weakness"))
        self.assertTrue(player.effects.has("slowness"))
        self.assertFalse(player.effects.has("health_boost"))
        apply_feed_aftereffects(player)
        self.assertTrue(player.effects.has("health_boost"))
        self.assertTrue(player.effects.has("regeneration"))
        player.health = 10.0
        player.update_health(2.1)
        self.assertGreater(player.health, 10.0)

    def test_cocoon_lays_the_player_down_and_heals(self):
        from client.player_render import PlayerMeshes
        from server.player_model import limb_pose
        from server.silkin import enter_cocoon, player_in_cocoon

        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        world.set_block(int(pos[0]), 5, int(pos[2]), "silkin_cocoon")
        player = _player(world, pos)
        self.assertTrue(enter_cocoon(player, world, int(pos[0]), 5, int(pos[2])))
        player.update(0.05)
        self.assertTrue(player_in_cocoon(player))
        self.assertAlmostEqual(player.eye, 0.42)
        held_yaw = float(player.yaw)
        player.yaw = held_yaw + 1.2
        player.pitch = 0.8
        player.update(0.05)
        self.assertAlmostEqual(player.yaw, held_yaw)
        self.assertAlmostEqual(player.pitch, 0.0)
        meshes = PlayerMeshes()
        verts, _indices = meshes.posed_vertices(player.pos, player.yaw, limb_pose(0.0, 0.0, player.yaw), sleeping=True)
        points = verts.reshape(-1, 8)[:, :3]
        self.assertLess(float(points[:, 1].max() - points[:, 1].min()), 0.75)
        self.assertGreater(float(points[:, 1].min()), float(player.pos[1]) - 0.08)
        # South-facing bed: head follows the look direction, toward +Z.
        self.assertGreater(float(points[:, 2].max()), float(player.pos[2]) + 0.45)
        self.assertLess(float(points[:, 2].min()), float(player.pos[2]) - 0.45)
        player.health = 6.0
        player.hunger = 20.0
        player.update_health(2.0)
        self.assertGreater(player.health, 6.0)
        self.assertLess(player.health, 7.0)
        player.update_health(180.0)
        self.assertGreaterEqual(player.health, 20.0)

    def _trusted_nest(self):
        from server.silkin import TRUST_HEARTS, claim_nest, set_hearts, spin_cocoon

        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        world.set_block(int(pos[0]) + 2, 5, int(pos[2]), "pine_log")
        silkin = world.spawn_mob("silkin", pos=pos)
        player = _player(world, [pos[0] - 2.0, pos[1], pos[2]])
        set_hearts(silkin, player, TRUST_HEARTS)
        self.assertTrue(claim_nest(silkin, world))
        cocoon = spin_cocoon(silkin, world, player)
        self.assertIsNotNone(cocoon)
        silkin.appetite = 18.0
        player.arcana = player.max_arcana
        return world, silkin, player

    def _wait_until_wrapped(self, world, player, ticks=240):
        from server.silkin import player_cocoon_wrapped

        for _ in range(ticks):
            world.update_entities(0.05)
            player.update(0.05)
            player.update_health(0.05)
            if player_cocoon_wrapped(player):
                return True
        return False

    def test_trusted_silkin_waits_then_wraps_at_nightfall(self):
        from server.silkin import enter_cocoon, find_cocoon_near, player_in_cocoon, silkin_should_hunt_player

        world, silkin, player = self._trusted_nest()
        world.day_time = 11800.0
        for _ in range(40):
            world.update_entities(0.05)
            player.update(0.05)
        self.assertFalse(player_in_cocoon(player))
        self.assertIsNone(player.carried_by)
        self.assertFalse(silkin_should_hunt_player(silkin, player))
        cocoon = find_cocoon_near(world, silkin.nest_pos)
        self.assertTrue(enter_cocoon(player, world, cocoon[0], cocoon[1], cocoon[2]))
        self.assertTrue(self._wait_until_wrapped(world, player))
        self.assertTrue(player_in_cocoon(player))
        self.assertAlmostEqual(player.eye, 0.42)
        self.assertNotEqual(str(player.bound_kind), "swallowed")
        self.assertGreater(player.health, 10.0)

    def test_trusted_silkin_waits_then_wraps_when_hurt(self):
        from server.ai import SilkinHuntGoal
        from server.silkin import (
            cocoon_rest_wanted,
            enter_cocoon,
            find_cocoon_near,
            leave_cocoon,
            player_in_cocoon,
            silkin_should_hunt_player,
        )

        world, silkin, player = self._trusted_nest()
        world.day_time = 2000.0
        player.health = 6.0
        self.assertTrue(cocoon_rest_wanted(silkin, player, world))
        for _ in range(40):
            world.update_entities(0.05)
            player.update(0.05)
        self.assertFalse(player_in_cocoon(player))
        self.assertIsNone(player.carried_by)
        cocoon = find_cocoon_near(world, silkin.nest_pos)
        self.assertTrue(enter_cocoon(player, world, cocoon[0], cocoon[1], cocoon[2]))
        self.assertTrue(self._wait_until_wrapped(world, player))
        self.assertTrue(player_in_cocoon(player))
        player.update_health(2.0)
        self.assertGreater(player.health, 6.0)
        self.assertTrue(leave_cocoon(player))
        self.assertFalse(cocoon_rest_wanted(silkin, player, world))
        self.assertFalse(silkin_should_hunt_player(silkin, player))
        hunt = next(g for _priority, g in silkin.goals.goals if isinstance(g, SilkinHuntGoal))
        self.assertFalse(hunt.can_start())
        for _ in range(30):
            world.update_entities(0.05)
            player.update(0.05)
        self.assertFalse(player.is_bound())
        self.assertIsNone(player.carried_by)
        self.assertGreater(player.health, 6.0)

    def test_cocoon_holds_until_healed_or_daylight(self):
        from server.silkin import enter_cocoon, player_in_cocoon, tick_cocoon_sleep

        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        world.set_block(int(pos[0]), 5, int(pos[2]), "silkin_cocoon")
        player = _player(world, pos)
        player.health = 6.0
        player.hunger = 16.0
        world.day_time = 2000.0
        self.assertTrue(enter_cocoon(player, world, int(pos[0]), 5, int(pos[2])))
        player.input.jump = True
        player.update(0.05)
        self.assertTrue(player_in_cocoon(player))
        player.input.jump = False
        player.hunger = 4.0
        player.input.jump = True
        player.update(0.05)
        self.assertFalse(player_in_cocoon(player))

        player.hunger = 16.0
        player.health = 20.0
        world.day_time = 14000.0
        self.assertTrue(enter_cocoon(player, world, int(pos[0]), 5, int(pos[2])))
        player.input.jump = True
        player.update(0.05)
        self.assertTrue(player_in_cocoon(player))
        self.assertEqual(tick_cocoon_sleep(world), "The night passes.")
        self.assertLess(world.day_time, 2000.0)
        self.assertTrue(player_in_cocoon(player))
        player.input.jump = True
        player.update(0.05)
        self.assertFalse(player_in_cocoon(player))

        world.night_skip = False
        world.day_time = 14000.0
        self.assertTrue(enter_cocoon(player, world, int(pos[0]), 5, int(pos[2])))
        self.assertIsNone(tick_cocoon_sleep(world))
        self.assertTrue(player_in_cocoon(player))
        world.day_time = 1000.0
        player.update_health(0.05)
        self.assertTrue(player_in_cocoon(player))
        player.input.jump = True
        player.update(0.05)
        self.assertFalse(player_in_cocoon(player))

    def test_jump_asks_the_nest_silkin_to_unwrap(self):
        from server.silkin import enter_cocoon, find_cocoon_near, player_cocoon_wrapped, player_in_cocoon, wrap_cocoon_rest

        world, silkin, player = self._trusted_nest()
        world.day_time = 2000.0
        player.health = 20.0
        player.hunger = 16.0
        cocoon = find_cocoon_near(world, silkin.nest_pos)
        self.assertTrue(enter_cocoon(player, world, cocoon[0], cocoon[1], cocoon[2]))
        self.assertTrue(wrap_cocoon_rest(player))
        player._cocoon_feed_ok = False
        player.input.jump = True
        player.update(0.05)
        self.assertTrue(player_in_cocoon(player))
        self.assertTrue(getattr(player, "_cocoon_leave_request", False))
        released = False
        for _ in range(160):
            world.update_entities(0.05)
            player.update(0.05)
            if not player_in_cocoon(player):
                released = True
                break
        self.assertTrue(released)
        self.assertFalse(player_cocoon_wrapped(player))
        self.assertIsNone(player.carried_by)

    def test_silkin_roams_the_nest_after_wrapping_a_sleeper(self):
        from server.silkin import enter_cocoon, find_cocoon_near, player_cocoon_wrapped, player_in_cocoon, wrap_cocoon_rest

        world, silkin, player = self._trusted_nest()
        world.day_time = 2000.0
        player.health = 20.0
        player.hunger = 16.0
        cocoon = find_cocoon_near(world, silkin.nest_pos)
        self.assertTrue(enter_cocoon(player, world, cocoon[0], cocoon[1], cocoon[2]))
        self.assertTrue(wrap_cocoon_rest(player))
        player._cocoon_feed_ok = False
        start = list(silkin.pos)
        moved = 0.0
        for _ in range(200):
            world.update_entities(0.05)
            player.update(0.05)
            moved = max(moved, math.hypot(silkin.pos[0] - start[0], silkin.pos[2] - start[2]))
            if moved > 1.6:
                break
        self.assertTrue(player_in_cocoon(player))
        self.assertTrue(player_cocoon_wrapped(player))
        self.assertGreater(moved, 1.6)
        self.assertIsNone(player.carried_by)

    def test_hungry_silkin_may_swallow_a_wrapped_cocoon_sleeper(self):
        from server.silkin import enter_cocoon, find_cocoon_near, player_in_cocoon, silkin_should_hunt_player

        world, silkin, player = self._trusted_nest()
        world.day_time = 11800.0
        player.health = 6.0
        cocoon = find_cocoon_near(world, silkin.nest_pos)
        self.assertTrue(enter_cocoon(player, world, cocoon[0], cocoon[1], cocoon[2]))
        self.assertTrue(self._wait_until_wrapped(world, player))
        player._cocoon_feed_ok = True
        player._cocoon_rest = 18.0
        silkin.appetite = 18.0
        self.assertTrue(silkin_should_hunt_player(silkin, player))
        taken = False
        for _ in range(200):
            world.update_entities(0.05)
            player.update(0.05)
            player.update_health(0.05)
            if str(getattr(player, "bound_kind", "") or "") in ("silkin_silk", "swallowed"):
                taken = True
                break
        self.assertTrue(taken)
        self.assertIs(player.carried_by, silkin)
        self.assertTrue(getattr(player, "_cocoon_fed", False))
        hunt = next(g for _priority, g in silkin.goals.goals if isinstance(g, SilkinHuntGoal))
        hunt.feed_duration = 0.2
        hunt.phase = "feed"
        hunt.feed_timer = 0.0
        hunt.tick(0.3)
        self.assertTrue(player_in_cocoon(player))
        self.assertIsNone(player.carried_by)
        self.assertTrue(getattr(player, "_cocoon_fed", False))
        self.assertAlmostEqual(player.eye, 0.42)

    def test_daytime_cocoon_company_keeps_the_bed_and_is_talked_about(self):
        from server.ai import SilkinHuntGoal
        from server.silkin import (
            begin_talk,
            chat_with,
            enter_cocoon,
            find_cocoon_near,
            player_in_cocoon,
            wrap_cocoon_rest,
        )

        world, silkin, player = self._trusted_nest()
        world.day_time = 2000.0
        player.health = 20.0
        player.hunger = 16.0
        cocoon = find_cocoon_near(world, silkin.nest_pos)
        self.assertTrue(enter_cocoon(player, world, cocoon[0], cocoon[1], cocoon[2]))
        self.assertTrue(wrap_cocoon_rest(player))
        player._cocoon_feed_ok = True
        player._cocoon_rest = 18.0
        silkin.appetite = 18.0
        hunt = next(g for _priority, g in silkin.goals.goals if isinstance(g, SilkinHuntGoal))
        taken = False
        for _ in range(200):
            world.update_entities(0.05)
            player.update(0.05)
            player.update_health(0.05)
            if str(getattr(player, "bound_kind", "") or "") in ("silkin_silk", "swallowed"):
                taken = True
                break
        self.assertTrue(taken)
        hunt.feed_duration = 0.2
        hunt.phase = "feed"
        hunt.feed_timer = 0.0
        hunt.target = player
        hunt.tick(0.3)
        self.assertTrue(player_in_cocoon(player))
        self.assertIsNone(player.carried_by)
        player.input.jump = True
        player.update(0.05)
        self.assertTrue(player_in_cocoon(player))
        greet = begin_talk(silkin, player)
        spoken = greet + " " + chat_with(silkin, player, "Do you like company in the nest?")
        self.assertIn("company", spoken.lower())
        self.assertTrue("stash" in spoken.lower() or "willingly" in spoken.lower() or "yourself" in spoken.lower())

    def test_silkin_packet_names_the_carried_player(self):
        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        silkin = world.spawn_mob("silkin", pos=pos)
        player = _player(world, [pos[0] + 0.8, pos[1], pos[2]])
        goal = next(g for _priority, g in silkin.goals.goals if isinstance(g, SilkinHuntGoal))
        self.assertTrue(goal._wrap(player))
        goal._swallow(player)
        packet = silkin.to_dict()
        self.assertEqual(packet.get("prey"), player.uuid)
        self.assertEqual(packet.get("prey_kind"), "swallowed")

    def test_remote_client_hides_a_swallowed_player_on_the_silkin(self):
        from client.app import Game
        from server.silkin import prey_hold_pos

        world = World(seed=3, caves=[], load_entities=False)
        pos = _platform(world)
        silkin = world.spawn_mob("silkin", pos=pos)
        silkin.yaw = 0.0
        grab = [pos[0] + 0.8, pos[1], pos[2]]
        game = Game.__new__(Game)
        game.world = world
        game.player = Player(world)
        game.player.apply_identity("player-two", None)
        game.profile = {"uuid": "player-two"}
        game.other_players = {}
        game.renderer = type("Renderer", (), {"set_skin": lambda *args, **kwargs: None})()
        game._add_remote_player({"uuid": "player-one", "pos": list(grab), "username": "One"})
        remote = game.other_players["player-one"]
        game._link_mob_prey(silkin, {"prey": "player-one", "prey_kind": "swallowed"})
        game._apply_remote_bind(
            remote,
            {
                "bound_kind": "swallowed",
                "bound_time": 8.0,
                "carried_by": silkin.id,
                "pos": prey_hold_pos(silkin, "swallowed"),
            },
        )
        remote.pos = prey_hold_pos(silkin, "swallowed")
        self.assertEqual(remote.bound_kind, "swallowed")
        self.assertIs(remote.carried_by, silkin)
        self.assertIs(silkin.prey, remote)
        self.assertGreater(abs(remote.pos[2] - grab[2]), 0.5)

    def test_remote_bound_player_emits_silkin_particles(self):
        from server.particles import ParticleSystem

        remote = Player(World(seed=1, caves=[]))
        remote.pos = [1.0, 5.0, 1.0]
        remote.bound_kind = "silkin_silk"
        remote.bound_time = 8.0
        sparks = ParticleSystem()
        sparks.emit_mob_effects([remote], 0.4)
        self.assertTrue(sparks.particles)
        self.assertIn((214, 196, 140), {tuple(p.color) for p in sparks.particles})
