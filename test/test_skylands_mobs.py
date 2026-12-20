import unittest

from server.ai import CatchGoal, OrbShootGoal, near_island_edge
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
        self.assertIsInstance(spider.goals.goals[0][1], CatchGoal)
        prey_pos = _stand(world, sx + 1, sz)
        prey_pos[0] = sx + 1.4
        player = _player(world, prey_pos, hunger=20.0)
        wrapped = False
        released = False
        for _ in range(240):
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
        goal = spider.goals.goals[0][1]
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

    def test_arachnid_venom_binds_when_attacked(self):
        world, sx, sy, sz = _skylands()
        spider = world.spawn_mob("arcane_arachnid", pos=_stand(world, sx, sz))
        player = _player(world, _stand(world, sx + 1, sz), hunger=8.0)
        self.assertTrue(spider.take_damage(1.0, attacker=player, world=world))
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


if __name__ == "__main__":
    unittest.main()
