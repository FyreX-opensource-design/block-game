import unittest

from server.ai import CatchGoal, OrbShootGoal, RetaliateGoal, near_island_edge
from server.entity import ArrowEntity
from server.items import ITEMS
from server.mobs import MOBS, spawn_allowed
from server.player import Player
from server.skylands import island_top
from server.spawner import MobSpawner
from server.world import World


def _interior(world, origin_x, origin_z):
    for radius in range(0, 48):
        for dx in range(-radius, radius + 1):
            for dz in range(-radius, radius + 1):
                if radius and max(abs(dx), abs(dz)) != radius:
                    continue
                x, z = origin_x + dx, origin_z + dz
                top = island_top(x, z, world.seed)
                if top > 0 and not near_island_edge(world, x, z, margin=4):
                    return x, top + 1, z
    raise AssertionError("skylands spawn island needs an interior")


def _skylands():
    world = World(seed=7, dimension="skylands", load_entities=False)
    ox, oz, oy = world.find_spawn()
    sx, sy, sz = _interior(world, ox, oz)
    for cx in range(sx // 16 - 1, sx // 16 + 2):
        for cz in range(sz // 16 - 1, sz // 16 + 2):
            for cy in range(sy // 16 - 1, sy // 16 + 2):
                world.load_chunk(cx, cy, cz)
    return world, sx, sy, sz


def _stand(world, x, z):
    top = island_top(int(x), int(z), world.seed)
    if top <= 0:
        raise AssertionError(f"no island at {x},{z}")
    for cx in range(int(x) // 16 - 1, int(x) // 16 + 2):
        for cz in range(int(z) // 16 - 1, int(z) // 16 + 2):
            for cy in range(top // 16 - 1, top // 16 + 2):
                world.load_chunk(cx, cy, cz)
    return [float(x) + 0.5 if float(x) == int(x) else float(x), float(top + 1), float(z) + 0.5 if float(z) == int(z) else float(z)]


def _player(world, pos, hunger=20.0):
    player = Player(world)
    player.uuid = "prey"
    player.gamemode = "survival"
    player.pos = list(pos)
    player.hunger = float(hunger)
    world.register_player(player)
    return player


class SkylandsMobTests(unittest.TestCase):
    def test_overworld_hostiles_stay_out_of_the_skylands(self):
        sky = World(seed=7, dimension="skylands", load_entities=False)
        overworld = World(seed=1, caves=[])
        sky_spawn = MobSpawner(sky)
        over_spawn = MobSpawner(overworld)
        sky_hostiles = [name for name, _check in sky_spawn.hostile_mob_types(0, 0)]
        over_hostiles = [name for name, _check in over_spawn.hostile_mob_types(0, 0)]
        self.assertEqual(sky_hostiles, ["arcane_arachnid", "cloud_spirit"])
        self.assertEqual(over_hostiles, ["zombie", "skeleton", "spider"])
        sky_passive, _weights = sky_spawn.passive_mob_weights("sky_meadow")
        over_passive, _weights = over_spawn.passive_mob_weights("plains")
        self.assertEqual(set(sky_passive), {"winged_cow", "winged_pig"})
        self.assertTrue({"cow", "pig", "sheep"} <= set(over_passive))
        self.assertFalse(MOBS["zombie"].spawn.allows_dimension("skylands"))
        self.assertTrue(MOBS["cloud_spirit"].spawn.allows_dimension("skylands"))
        self.assertFalse(MOBS["cloud_spirit"].spawn.allows_dimension("overworld"))

    def test_cloud_spirit_fires_a_holy_orb_that_knocks_back(self):
        world, sx, sy, sz = _skylands()
        spirit = world.spawn_mob("cloud_spirit", pos=_stand(world, sx, sz))
        self.assertTrue(spirit.can_fly)
        self.assertIsInstance(spirit.goals.goals[0][1], OrbShootGoal)
        player = _player(world, _stand(world, sx + 3, sz))
        health = player.health
        start = list(player.pos)
        for _ in range(80):
            world.update_entities(0.05)
            player.update(0.05)
            if player.health < health:
                break
        self.assertLess(player.health, health)
        orbs = [entity for entity in world.entities if isinstance(entity, ArrowEntity)]
        if orbs:
            self.assertEqual(orbs[0].arrow_id, "holy_orb")
            self.assertEqual(orbs[0].gravity, 0.0)
            self.assertGreater(orbs[0].knockback, 6.0)
        knocked = abs(player.vel[0]) + abs(player.vel[2])
        moved = abs(player.pos[0] - start[0]) + abs(player.pos[2] - start[2])
        self.assertTrue(knocked > 4.0 or moved > 0.4 or player.hurt_time > 0.0)

    def test_arachnid_catches_feeds_and_releases_silk(self):
        world, sx, sy, sz = _skylands()
        stand = _stand(world, sx + 3, sz)
        world.set_block(sx + 3, int(stand[1]), sz, "skyroot_log")
        world.set_block(sx + 3, int(stand[1]) + 1, sz, "skyroot_log")
        spider = world.spawn_mob("arcane_arachnid", pos=_stand(world, sx, sz))
        self.assertIsInstance(spider.goals.goals[0][1], RetaliateGoal)
        self.assertIsInstance(spider.goals.goals[1][1], CatchGoal)
        prey_pos = _stand(world, sx + 1, sz)
        prey_pos[0] = sx + 1.4
        player = _player(world, prey_pos, hunger=20.0)
        wrapped = False
        released = False
        for _ in range(500):
            world.update_entities(0.05)
            player.update(0.05)
            if player.carried_by is spider or player.bound_kind == "silk":
                wrapped = True
            if wrapped and player.carried_by is None and player.hunger <= 6.0:
                released = True
                break
        self.assertTrue(wrapped)
        self.assertTrue(released)
        self.assertLessEqual(player.hunger, 6.0)
        self.assertFalse(player.is_bound())
        silk = [
            entity
            for entity in world.entities
            if getattr(entity, "item", "") == "magenta_silk" and getattr(entity, "count", 0) > 0
        ]
        self.assertTrue(silk)
        self.assertIn("magenta_silk", ITEMS)

    def test_arachnid_skips_hungry_players_and_island_edges(self):
        world, sx, sy, sz = _skylands()
        spider = world.spawn_mob("arcane_arachnid", pos=_stand(world, sx, sz))
        goal = next(g for _priority, g in spider.goals.goals if isinstance(g, CatchGoal))
        hungry = _player(world, _stand(world, sx + 1, sz), hunger=11.0)
        self.assertFalse(goal.can_start())
        hungry.hunger = 20.0
        edge = None
        for radius in range(0, 48):
            for dx in range(-radius, radius + 1):
                for dz in (-radius, radius) if radius else (0,):
                    x, z = sx + dx, sz + dz
                    if island_top(x, z, world.seed) > 0 and near_island_edge(world, x, z):
                        edge = (x, z)
                        break
                if edge:
                    break
            if edge:
                break
        self.assertIsNotNone(edge, "spawn island should have an edge")
        hungry.pos = _stand(world, edge[0], edge[1])
        spider.pos = list(hungry.pos)
        spider.pos[0] += 0.4
        self.assertTrue(near_island_edge(world, hungry.pos[0], hungry.pos[2]))
        self.assertFalse(goal.can_start())

    def test_arachnid_venom_binds_after_it_hits_back(self):
        world, sx, sy, sz = _skylands()
        spider = world.spawn_mob("arcane_arachnid", pos=_stand(world, sx, sz))
        player = _player(world, _stand(world, sx + 1, sz), hunger=8.0)
        self.assertTrue(spider.take_damage(1.0, attacker=player, world=world))
        self.assertFalse(player.is_bound())
        self.assertIs(spider.aggro, player)
        spider.pos = list(player.pos)
        spider.pos[0] += 0.5
        goal = next(g for _priority, g in spider.goals.goals if isinstance(g, RetaliateGoal))
        self.assertTrue(goal.can_start())
        goal.start()
        goal.tick(0.05)
        self.assertTrue(player.is_bound())
        self.assertEqual(player.bound_kind, "venom")
        player.input.forward = True
        start = list(player.pos)
        player.update(0.2)
        self.assertEqual(player.pos[0], start[0])
        self.assertEqual(player.pos[2], start[2])
        player.tick_bind(3.3)
        self.assertFalse(player.is_bound())

    def test_winged_livestock_and_holy_tall_grass(self):
        cow = MOBS["winged_cow"]
        pig = MOBS["winged_pig"]
        self.assertTrue(cow.can_fly)
        self.assertTrue(pig.can_fly)
        self.assertIsNotNone(cow.breed)
        self.assertIsNotNone(pig.breed)
        world, sx, sy, sz = _skylands()
        spawned = world.spawn_mob("winged_cow", pos=_stand(world, sx, sz))
        self.assertTrue(spawned.can_fly)
        found_grass = False
        for cx in range(sx // 16 - 2, sx // 16 + 3):
            for cz in range(sz // 16 - 2, sz // 16 + 3):
                for cy in range(sy // 16 - 1, sy // 16 + 2):
                    world.load_chunk(cx, cy, cz)
                    chunk = world.chunks[(cx, cy, cz)]
                    from server.blocks import block_from_index

                    if any(block_from_index(value) and block_from_index(value).id == "holy_tall_grass" for value in set(chunk.data.flatten().tolist())):
                        found_grass = True
                        break
                if found_grass:
                    break
            if found_grass:
                break
        self.assertTrue(found_grass, "skylands should grow holy tall grass")
        self.assertFalse(spawn_allowed(MOBS["cow"], world, sx, sy - 1, sz))

    def test_skylands_daylight_can_spawn_winged_livestock(self):
        world, sx, sy, sz = _skylands()
        stand = _stand(world, sx, sz)
        gy = int(stand[1]) - 1
        self.assertTrue(
            spawn_allowed(MOBS["winged_cow"], world, sx, gy, sz)
            or spawn_allowed(MOBS["winged_pig"], world, sx, gy, sz)
        )
        spawner = MobSpawner(world)
        self.assertTrue(spawner._can_spawn_at(sx, gy, sz))
        kinds, _weights = spawner.passive_mob_weights("sky_meadow")
        self.assertEqual(set(kinds), {"winged_cow", "winged_pig"})

    def test_winged_livestock_uvs_match_box_sizes(self):
        for mob_id in ("winged_pig", "winged_cow"):
            for part in MOBS[mob_id].model.parts:
                x0, y0, z0, x1, y1, z1 = part["box"]
                width, height, depth = abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)
                uv = part["uv"]

                def size(face):
                    u0, v0, u1, v1 = uv[face]
                    return (abs(u1 - u0), abs(v1 - v0))

                self.assertEqual(size("north"), (width, height), f"{mob_id} {part['name']} north")
                self.assertEqual(size("south"), (width, height), f"{mob_id} {part['name']} south")
                self.assertEqual(size("east"), (depth, height), f"{mob_id} {part['name']} east")
                self.assertEqual(size("west"), (depth, height), f"{mob_id} {part['name']} west")
                self.assertEqual(size("up"), (width, depth), f"{mob_id} {part['name']} up")
                self.assertEqual(size("down"), (width, depth), f"{mob_id} {part['name']} down")

    def test_pig_faces_use_the_pig_sheet(self):
        from pathlib import Path

        from server.images import read_png

        pig = read_png(Path("assets/textures/entity/pig.png"))
        winged = read_png(Path("assets/textures/entity/winged_pig.png"))
        # Eyes sit on row 10 of the north face, not the paint-script white/black stack.
        self.assertEqual(tuple(int(v) for v in pig[10, 10][:3]), (255, 255, 255))
        self.assertEqual(tuple(int(v) for v in pig[10, 9][:3]), (40, 20, 30))
        self.assertNotEqual(tuple(int(v) for v in pig[11, 10][:3]), (248, 244, 236))
        names = {part["name"] for part in MOBS["winged_pig"].model.parts}
        self.assertIn("snout", names)
        # Winged north face is the pig north face, packed at (8, 22).
        self.assertTrue((winged[22:30, 8:16] == pig[8:16, 8:16]).all())
        self.assertTrue((winged[16:19, 48:52] == pig[17:20, 17:21]).all())

    def test_silk_cocoon_is_a_closed_shell(self):
        from client.render import _box_tris, _box_wrap_tris

        shell = _box_tris(-0.6, 0.0, -0.6, 0.6, 2.1, 0.6)
        self.assertEqual(len(shell) // 9, 12)
        wrap = _box_wrap_tris(-0.6, 0.0, -0.6, 0.6, 2.1, 0.6, "silk")
        self.assertGreater(len(wrap), 0)
        xs = shell[0::3]
        ys = shell[1::3]
        self.assertAlmostEqual(min(xs), -0.6)
        self.assertAlmostEqual(max(xs), 0.6)
        self.assertAlmostEqual(min(ys), 0.0)
        self.assertAlmostEqual(max(ys), 2.1)

    def test_silk_cocoon_is_opaque_and_fits_the_player(self):
        from types import SimpleNamespace

        from client.render import bind_crate_bounds, bind_crate_colors

        silk, silk_wrap = bind_crate_colors("silk")
        venom, venom_wrap = bind_crate_colors("venom")
        self.assertEqual(silk[3], 1.0)
        self.assertEqual(silk_wrap[3], 1.0)
        self.assertEqual(venom[3], 1.0)
        self.assertEqual(venom_wrap[3], 1.0)

        player = SimpleNamespace(pos=[0.0, 10.0, 0.0], height=1.8, radius=0.3)
        x0, y0, z0, x1, y1, z1 = bind_crate_bounds(player, 0.0)
        self.assertAlmostEqual(x1 - x0, 1.0, places=2)
        self.assertAlmostEqual(z1 - z0, 1.0, places=2)
        self.assertLess(x1 - x0, 1.2)
        self.assertLess(y1 - y0, 2.05)
        self.assertGreater(y1 - y0, 1.85)
        self.assertAlmostEqual(y0, 10.0 - 0.02, places=3)

    def test_skylands_hostiles_need_darkness(self):
        world, sx, sy, sz = _skylands()
        stand = _stand(world, sx, sz)
        gy = int(stand[1]) - 1
        self.assertFalse(world.is_night())
        self.assertFalse(spawn_allowed(MOBS["arcane_arachnid"], world, sx, gy, sz, skylight=15, blocklight=(0, 0, 0, 0, 0)))
        self.assertFalse(spawn_allowed(MOBS["cloud_spirit"], world, sx, gy, sz, skylight=15, blocklight=(0, 0, 0, 0, 0)))
        world.set_block(sx, gy, sz, "holystone")
        self.assertTrue(spawn_allowed(MOBS["arcane_arachnid"], world, sx, gy, sz, skylight=0, blocklight=(0, 0, 0, 0, 0)))
        self.assertTrue(spawn_allowed(MOBS["cloud_spirit"], world, sx, gy, sz, skylight=0, blocklight=(0, 0, 0, 0, 0)))
        world.day_time = 18000.0
        self.assertTrue(world.is_night())
        self.assertLess(world.get_sky_light_level(), 8.0)
        overworld = World(seed=7, caves=[], load_entities=False, day_time=18000.0)
        world.day_time = overworld.day_time
        self.assertTrue(world.is_night())
        self.assertAlmostEqual(world.get_sky_light_level(), overworld.get_sky_light_level())


if __name__ == "__main__":
    unittest.main()
