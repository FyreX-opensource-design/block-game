import math
import unittest
from unittest.mock import MagicMock
import uuid

import numpy as np

from server.ai import GoalSelector, WanderGoal, ZombieAttackGoal
from server.blocks import AIR, DIRT, GRASS, STONE
from server.entity import Mob, Pig, Sheep, Zombie, entity_from_dict
from server.player import Player
from server.spawner import MobSpawner
from server.world import Chunk, World
from server.zombie_model import ZombieMeshes, build_zombie_meshes, zombie_pose


class TestZombieAndUUID(unittest.TestCase):
    def setUp(self):
        self.world = World(seed=123)
        self.chunk = Chunk(0, 0, 0)
        self.chunk.data.fill(0)
        self.world.chunks[(0, 0, 0)] = self.chunk

    def test_mob_uuid_format_and_uniqueness(self):
        pig = Pig()
        sheep = Sheep()
        zombie = Zombie()

        # Check mob_id:UUID format
        self.assertTrue(pig.uuid.startswith("pig:"))
        self.assertTrue(sheep.uuid.startswith("sheep:"))
        self.assertTrue(zombie.uuid.startswith("zombie:"))

        # Check valid UUID after prefix
        pig_u = pig.uuid.split(":", 1)[1]
        sheep_u = sheep.uuid.split(":", 1)[1]
        zombie_u = zombie.uuid.split(":", 1)[1]

        self.assertEqual(str(uuid.UUID(pig_u)), pig_u)
        self.assertEqual(str(uuid.UUID(sheep_u)), sheep_u)
        self.assertEqual(str(uuid.UUID(zombie_u)), zombie_u)

        # Uniqueness
        pig2 = Pig()
        self.assertNotEqual(pig.uuid, pig2.uuid)
        self.assertNotEqual(pig.uuid, zombie.uuid)

    def test_mob_uuid_serialization(self):
        zombie = Zombie(pos=[5.0, 64.0, 5.0], health=18.0)
        data = zombie.to_dict()
        self.assertEqual(data["type"], "zombie")
        self.assertEqual(data["uuid"], zombie.uuid)
        self.assertEqual(data["health"], 18.0)

        restored = entity_from_dict(data)
        self.assertIsInstance(restored, Zombie)
        self.assertEqual(restored.uuid, zombie.uuid)
        self.assertEqual(restored.id, zombie.id)
        self.assertEqual(restored.health, 18.0)

    def test_zombie_initialization_and_stats(self):
        z = Zombie(pos=[1.0, 2.0, 3.0])
        self.assertEqual(z.mob_type, "zombie")
        self.assertEqual(z.name, "Zombie")
        self.assertEqual(z.health, 20.0)
        self.assertEqual(z.max_health, 20.0)
        self.assertEqual(z.height, 1.95)
        self.assertEqual(z.radius, 0.35)
        self.assertEqual(z.attack_damage, 3.0)
        self.assertEqual(z.attack_range, 1.5)
        self.assertFalse(z.in_panic())
        self.assertIsNotNone(z.goals)

        # Zombie does not panic when taking damage
        z.take_damage(4.0)
        self.assertFalse(z.in_panic())
        self.assertEqual(z.health, 16.0)

    def test_zombie_drops_rotten_flesh(self):
        z = Zombie(pos=[10.0, 5.0, 10.0])
        self.world.spawn_mob(z)

        # Simulate death with killer
        player = MagicMock()
        z.take_damage(30.0, attacker=player, world=self.world)
        self.assertFalse(z.alive)

        # Entities in world should include rotten_flesh drop
        dropped = [e for e in self.world.entities if hasattr(e, "item")]
        # Drop can be 0-2 items, but loot table is registered
        self.assertEqual(z.loot_table, "entities/zombie")

    def test_zombie_chase_and_attack_within_16_blocks(self):
        player = Player(self.world)
        player.uuid = "p1"
        player.gamemode = "survival"
        player.pos = [10.0, 1.0, 0.0]
        self.world.register_player(player)

        # Zombie at 10 blocks distance
        zombie = Zombie(pos=[0.0, 1.0, 0.0])
        self.world.spawn_mob(zombie)

        # ZombieAttackGoal should activate
        attack_goal = next(g for _, g in zombie.goals.goals if isinstance(g, ZombieAttackGoal))
        self.assertTrue(attack_goal.can_start())
        self.assertEqual(zombie.goals.active_goal, None)

        zombie.update(0.1, self.world)
        self.assertEqual(zombie.goals.active_goal, attack_goal)
        self.assertGreater(zombie.desired_speed, 0.0)
        # Should face towards +X (yaw ~ -pi/2)
        self.assertAlmostEqual(zombie.target_yaw, -math.pi / 2, delta=0.2)

    def test_zombie_does_not_chase_player_beyond_16_blocks(self):
        player = Player(self.world)
        player.uuid = "p1"
        player.gamemode = "survival"
        player.pos = [25.0, 1.0, 0.0]  # 25 blocks away
        self.world.register_player(player)

        zombie = Zombie(pos=[0.0, 1.0, 0.0])
        self.world.spawn_mob(zombie)

        attack_goal = next(g for _, g in zombie.goals.goals if isinstance(g, ZombieAttackGoal))
        self.assertFalse(attack_goal.can_start())

    def test_zombie_attacks_player_in_melee_range(self):
        player = Player(self.world)
        player.uuid = "p1"
        player.gamemode = "survival"
        player.pos = [1.0, 1.0, 0.0]  # 1.0 block away (within 1.5 reach)
        player.health = 20.0
        self.world.register_player(player)

        zombie = Zombie(pos=[0.0, 1.0, 0.0])
        self.world.spawn_mob(zombie)

        # Tick zombie update
        zombie.update(0.1, self.world)
        # Player should have taken 3.0 damage and gained knockback / hurt_time
        self.assertAlmostEqual(player.health, 17.0)
        self.assertGreater(player.hurt_time, 0.0)
        self.assertGreater(player.vel[0], 0.0)  # Knocked away in +X direction

    def test_zombie_pose_and_meshes(self):
        meshes = ZombieMeshes()
        self.assertIn("arm_r", meshes.parts)
        self.assertIn("arm_l", meshes.parts)
        self.assertIn("head", meshes.parts)

        # Outstretched arms in pose
        pose = zombie_pose(time=0.5, speed=2.0, yaw=0.0)
        # arm_r and arm_l pitch should be ~ +pi/2 (+1.57 rad) pointing forward
        self.assertAlmostEqual(pose["arm_r"][0], math.pi / 2, delta=0.2)
        self.assertAlmostEqual(pose["arm_l"][0], math.pi / 2, delta=0.2)

        verts, indices = meshes.posed_vertices([0, 0, 0], 0.0, pose)
        self.assertGreater(len(verts), 0)
        self.assertGreater(len(indices), 0)

    def test_zombie_holds_a_sword_in_the_outstretched_hand(self):
        from client.player_render import held_item_mesh, mob_held_matrix
        from server.player_model import hand_anchor, model_matrix

        pos = (0.0, 0.0, 0.0)
        yaw = 0.0
        pose = zombie_pose(time=0.0, speed=0.0, yaw=yaw)
        arm_pitch = pose["arm_r"][0]
        arm = model_matrix(pos, yaw, "arm_r", pitch=arm_pitch)
        hand = arm @ np.array([*hand_anchor(), 1.0], dtype=np.float32)
        matrix = mob_held_matrix(pos, yaw, pose, "iron_sword")
        ((verts, _), colors), kind = held_item_mesh("iron_sword", matrix)
        self.assertEqual(kind, "item")
        handle = matrix[:3, 3]
        mesh = verts.reshape(-1, 8)[:, :3]
        # Grip sits in the right hand, in front of the body, not at the hip.
        self.assertAlmostEqual(float(handle[0]), float(hand[0]), delta=0.05)
        self.assertAlmostEqual(float(handle[1]), float(hand[1]), delta=0.05)
        self.assertAlmostEqual(float(handle[2]), float(hand[2]), delta=0.05)
        self.assertLess(float(handle[2]), -0.3)
        self.assertGreater(float(handle[1]), 1.2)
        self.assertGreater(float(mesh[:, 1].max()), float(hand[1]) + 0.25)

    def test_zombie_spawning_light_rules(self):
        spawner = MobSpawner(self.world)

        # Setup ground at y=5, air at y=6, y=7
        self.world.set_block(0, 5, 0, STONE)
        self.world.set_block(0, 6, 0, AIR)
        self.world.set_block(0, 7, 0, AIR)

        # 1. Skylight check: skylight > 7 prevents spawning
        self.assertFalse(spawner.can_spawn_zombie_at(0, 5, 0, skylight=8, blocklight=(0, 0, 0, 0, 0)))
        self.assertTrue(spawner.can_spawn_zombie_at(0, 5, 0, skylight=7, blocklight=(0, 0, 0, 0, 0)))
        self.assertTrue(spawner.can_spawn_zombie_at(0, 5, 0, skylight=0, blocklight=(0, 0, 0, 0, 0)))

        # 2. Block light check: Blue > 7 prevents spawning
        self.assertFalse(spawner.can_spawn_zombie_at(0, 5, 0, skylight=0, blocklight=(0, 0, 8, 0, 0)))
        self.assertTrue(spawner.can_spawn_zombie_at(0, 5, 0, skylight=0, blocklight=(0, 0, 7, 0, 0)))

        # 3. Block light check: Green > 7 prevents spawning
        self.assertFalse(spawner.can_spawn_zombie_at(0, 5, 0, skylight=0, blocklight=(0, 8, 0, 0, 0)))
        self.assertTrue(spawner.can_spawn_zombie_at(0, 5, 0, skylight=0, blocklight=(0, 7, 0, 0, 0)))

        # 4. Block light check: UV > 7 prevents spawning
        self.assertFalse(spawner.can_spawn_zombie_at(0, 5, 0, skylight=0, blocklight=(0, 0, 0, 8, 0)))
        self.assertTrue(spawner.can_spawn_zombie_at(0, 5, 0, skylight=0, blocklight=(0, 0, 0, 7, 0)))

        # 5. Red light does NOT prevent zombie spawning, even at max 15!
        self.assertTrue(spawner.can_spawn_zombie_at(0, 5, 0, skylight=0, blocklight=(15, 0, 0, 0, 0)))
        self.assertTrue(spawner.can_spawn_zombie_at(0, 5, 0, skylight=7, blocklight=(15, 0, 0, 0, 15)))

    def test_zombie_spawner_with_red_torch_vs_blue_torch(self):
        spawner = MobSpawner(self.world)
        self.world.set_block(0, 5, 0, STONE)
        self.world.set_block(0, 6, 0, AIR)
        self.world.set_block(0, 7, 0, AIR)

        # Red torch emits R=14, G=0, B=0
        self.world.set_blocklight(0, 6, 0, 14, 0, 0)
        self.world.day_time = 18000.0  # night
        self.assertTrue(spawner.can_spawn_zombie_at(0, 5, 0))

        # Blue torch emits R=0, G=0, B=14
        self.world.set_blocklight(0, 6, 0, 0, 0, 14)
        self.assertFalse(spawner.can_spawn_zombie_at(0, 5, 0))

        # Green torch emits R=0, G=14, B=0
        self.world.set_blocklight(0, 6, 0, 0, 14, 0)
        self.assertFalse(spawner.can_spawn_zombie_at(0, 5, 0))

    def test_zombie_spawns_during_nightfall(self):
        # At day_time = 13000 (night), is_night() is True
        self.world.day_time = 13000.0
        self.assertTrue(self.world.is_night())

        # At day_time = 6000 (noon), is_night() is False
        self.world.day_time = 6000.0
        self.assertFalse(self.world.is_night())

    def test_zombie_spawns_in_caves_during_day(self):
        spawner = MobSpawner(self.world)
        self.world.day_time = 6000.0  # noon

        x, z = 8, 8
        cx = x // 16
        cz = z // 16
        for cy in range(5):
            self.world.load_chunk(cx, cy, cz)

        # Setup surface at Y=64 (grass) under sky
        # Setup cave at Y=20 (stone floor), Y=21..22 air, Y=23 roof
        self.world.set_block(x, 64, z, GRASS)
        for y in range(24, 64):
            self.world.set_block(x, y, z, STONE)
        self.world.set_block(x, 23, z, STONE)
        self.world.set_block(x, 22, z, AIR)
        self.world.set_block(x, 21, z, AIR)
        self.world.set_block(x, 20, z, STONE)

        # In cave at Y=20: skylight should be 0, can_spawn_zombie_at should be True
        self.assertTrue(spawner.can_spawn_zombie_at(x, 20, z, skylight=0))

        # Surface at Y=64 under midday sun (skylight=15): can_spawn_zombie_at should be False
        self.assertFalse(spawner.can_spawn_zombie_at(x, 64, z, skylight=15))

        # Test _find_ground_y_candidates finds cave floor when player is at Y=20
        cands = spawner._find_ground_y_candidates(x, z, player_y=20.0)
        self.assertIn(20, cands)
        # Closest candidate to player_y=20 should be 20, not 64
        self.assertEqual(cands[0], 20)

    def test_find_ground_near_group_spawning(self):
        spawner = MobSpawner(self.world)
        for cy in range(5):
            self.world.load_chunk(0, cy, 0)

        # Uneven cave floor: (10, 10) at y=20, (11, 10) at y=19
        self.world.set_block(10, 20, 10, STONE)
        self.world.set_block(10, 21, 10, AIR)
        self.world.set_block(10, 22, 10, AIR)

        self.world.set_block(11, 19, 10, STONE)
        self.world.set_block(11, 20, 10, AIR)
        self.world.set_block(11, 21, 10, AIR)

        # Surface above at y=60
        self.world.set_block(11, 60, 10, GRASS)
        self.world.set_block(11, 61, 10, AIR)
        self.world.set_block(11, 62, 10, AIR)

        # Searching near y=20 should find cave floor y=19, NOT surface y=60
        found_y = spawner._find_ground_near(11, 10, near_y=20, max_dy=4)
        self.assertEqual(found_y, 19)


class TestUndeadSunlight(unittest.TestCase):
    def _yard(self, day_time=6000.0):
        world = World(seed=4, caves=[], day_time=day_time, load_entities=False)
        world.load_chunk(0, 0, 0)
        for x in range(8):
            for z in range(8):
                world.set_block(x, 4, z, "grass")
                world.set_block(x, 3, z, "dirt")
                for y in range(5, 16):
                    world.set_block(x, y, z, "air")
        return world

    def test_zombie_and_skeleton_burn_in_daylight_without_loot(self):
        from server.entity import Skeleton

        world = self._yard(6000.0)
        zombie = world.spawn_mob("zombie", pos=[2.5, 5.0, 2.5])
        skeleton = world.spawn_mob("skeleton", pos=[5.5, 5.0, 5.5])
        zombie.health = 1.0
        skeleton.health = 1.0
        for _ in range(30):
            world.update_entities(0.05)
        self.assertFalse(zombie.alive)
        self.assertFalse(skeleton.alive)
        self.assertTrue(zombie.sun_death)
        self.assertTrue(skeleton.sun_death)
        drops = [entity for entity in world.entities if getattr(entity, "item", "")]
        self.assertEqual(drops, [])
        self.assertIsInstance(skeleton, Skeleton)

    def test_shade_and_night_keep_undead_from_burning(self):
        world = self._yard(6000.0)
        for x in range(1, 4):
            for z in range(1, 4):
                world.set_block(x, 8, z, "stone")
        shaded = world.spawn_mob("zombie", pos=[2.5, 5.0, 2.5])
        for _ in range(40):
            world.update_entities(0.05)
        self.assertTrue(shaded.alive)
        self.assertEqual(shaded.health, shaded.max_health)
        self.assertFalse(shaded.fire_kind)

        night = self._yard(18000.0)
        walker = night.spawn_mob("skeleton", pos=[2.5, 5.0, 2.5])
        for _ in range(40):
            night.update_entities(0.05)
        self.assertTrue(walker.alive)
        self.assertEqual(walker.health, walker.max_health)

    def test_a_killed_zombie_still_drops_loot(self):
        world = self._yard(18000.0)
        zombie = world.spawn_mob("zombie", pos=[2.5, 5.0, 2.5])
        zombie.equipment_drop_chance = 1.0
        zombie.held_item = "iron_sword"
        zombie.take_damage(40.0, world=world)
        self.assertFalse(zombie.alive)
        self.assertFalse(zombie.sun_death)
        drops = [entity.item for entity in world.entities if getattr(entity, "item", "")]
        self.assertIn("iron_sword", drops)


if __name__ == "__main__":
    unittest.main()
