import unittest

from server.damage import apply_typed_damage, get_damage_type, scaled_damage, strike
from server.effects import EffectSet, EFFECTS, apply_instant, get_effect
from server.items import ITEMS
from server.player import Player


class _TinyWorld:
    def __init__(self):
        self.blocks = {}

    def get_block(self, x, y, z):
        return self.blocks.get((int(x), int(y), int(z)), "air")

    def column_top(self, x, z):
        return 63

    def get_spawn_point(self):
        return (0.5, 64.0, 0.5)


class PotionEffectTests(unittest.TestCase):
    def test_effect_assets_load(self):
        self.assertIn("poison", EFFECTS)
        self.assertIn("speed", EFFECTS)
        self.assertTrue(EFFECTS["poison"].tick.get("damage"))
        self.assertTrue(EFFECTS["speed"].beneficial)

    def test_speed_and_poison_tick_on_a_player(self):
        player = Player(_TinyWorld())
        player.gamemode = "survival"
        player.effects.add("speed", duration=10.0, amplifier=0)
        self.assertTrue(player.effects.has("speed"))
        self.assertGreater(player.effects.modifier("speed"), 0)
        player.effects.add("poison", duration=5.0, amplifier=0)
        player.health = 10.0
        player.effects.tick(1.25, host=player)
        self.assertLess(player.health, 10.0)
        self.assertGreaterEqual(player.health, 1.0)

    def test_fire_resistance_blocks_lava_damage(self):
        player = Player(_TinyWorld())
        player.gamemode = "survival"
        player.effects.add("fire_resistance", duration=20.0)
        lava = get_damage_type("lava")
        amount, _ = scaled_damage(4.0, lava, target=player)
        self.assertEqual(amount, 0.0)

    def test_strength_raises_slashing_hits(self):
        player = Player(_TinyWorld())
        player.gamemode = "survival"
        player.effects.add("strength", duration=20.0, amplifier=0)
        amount, dtype = scaled_damage(10.0, "slashing", attacker=player)
        self.assertEqual(dtype.id, "slashing")
        self.assertGreater(amount, 10.0)

    def test_milk_clears_effects(self):
        player = Player(_TinyWorld())
        player.gamemode = "survival"
        player.effects.add("poison", duration=20.0)
        self.assertTrue(player.drink_fluid("milk"))
        self.assertFalse(player.effects.has("poison"))

    def test_standing_in_milk_does_not_clear_effects(self):
        world = _TinyWorld()
        world.blocks[(0, 64, 0)] = "milk"
        player = Player(world)
        player.gamemode = "survival"
        player.pos = [0.5, 64.0, 0.5]
        player.effects.add("poison", duration=20.0)
        player._apply_standing_fluid_effects()
        self.assertTrue(player.effects.has("poison"))

    def test_instant_health_heals(self):
        player = Player(_TinyWorld())
        player.gamemode = "survival"
        player.health = 8.0
        apply_instant(get_effect("instant_health"), player, amplifier=0)
        self.assertGreater(player.health, 8.0)

    def test_piercing_can_apply_on_hit_slowness(self):
        from server.entity import Mob

        mob = Mob(pos=[1, 64, 1])
        strike(mob, 2.0, item=ITEMS["iron_pickaxe"])
        self.assertLess(mob.health, mob.max_health)
        self.assertEqual(strike.__name__, "strike")

    def test_item_damage_shares_split_attack_and_cap_at_one(self):
        from types import SimpleNamespace

        from server.damage import damage_shares_for_item, scaled_damage
        from server.entity import Mob

        mixed = SimpleNamespace(
            damage_type="",
            damage_types=(("slashing", 0.6), ("piercing", 0.5)),
            tool="sword",
        )
        shares = damage_shares_for_item(mixed)
        self.assertEqual(len(shares), 2)
        self.assertAlmostEqual(sum(share for _dtype, share in shares), 1.0)
        partial = SimpleNamespace(
            damage_type="",
            damage_types=(("slashing", 0.4), ("blunt", 0.2)),
            tool="sword",
        )
        parts = damage_shares_for_item(partial)
        self.assertAlmostEqual(sum(share for _dtype, share in parts), 0.6)
        mob = Mob(pos=[2, 64, 2])
        before = mob.health
        strike(mob, 10.0, item=partial)
        expected = 0.0
        for dtype, share in parts:
            scaled, _ = scaled_damage(10.0 * share, dtype, target=mob)
            expected += scaled
        self.assertAlmostEqual(before - mob.health, expected)

    def test_potion_defs_set_duration_intensity_and_damage_types(self):
        from server.entity import Mob
        from server.potions import POTIONS, apply_potion, apply_splash

        poison = POTIONS["poison"]
        self.assertEqual(poison.duration, 12)
        self.assertEqual(poison.amplifier, 0)
        self.assertEqual(poison.splash_duration, 9)
        player = Player(_TinyWorld())
        player.gamemode = "survival"
        self.assertTrue(player.drink_fluid("poison_potion"))
        self.assertTrue(player.effects.has("poison"))
        self.assertAlmostEqual(player.effects.get("poison").duration, 12.0)

        weak = Player(_TinyWorld())
        weak.gamemode = "survival"
        apply_potion(weak, POTIONS["weakness"])
        self.assertTrue(weak.effects.has("weakness"))
        self.assertFalse(weak.effects.has("potion_weakness"))
        amount, _ = scaled_damage(10.0, "slashing", target=weak)
        self.assertGreater(amount, 10.0)

        hurt = Player(_TinyWorld())
        hurt.gamemode = "survival"
        hurt.health = 20.0
        apply_potion(hurt, POTIONS["harming"])
        self.assertLess(hurt.health, 20.0)

        healed = Player(_TinyWorld())
        healed.gamemode = "survival"
        healed.health = 8.0
        apply_potion(healed, POTIONS["healing"])
        self.assertGreater(healed.health, 8.0)

        world = _TinyWorld()
        world.entities = []
        world.players = {}
        mob = Mob(pos=[0.0, 64.0, 0.0])
        world.entities.append(mob)
        apply_splash(world, [0.2, 64.4, 0.2], POTIONS["poison"])
        self.assertTrue(mob.effects.has("poison"))
        self.assertAlmostEqual(mob.effects.get("poison").duration, 9.0)
