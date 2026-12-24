import math

from server.damage import DEFAULT_MAX_HEALTH, get_damage_type
from server.effects import EffectSet

GRAVITY = 28.0
JUMP = 8.5
WALK = 4.6
SPRINT = 7.2
SNEAK = 1.3
HEIGHT = 1.8
RADIUS = 0.3
EYE = 1.62
SNEAK_EYE = 1.27


def look_direction(yaw, pitch):
    cp = math.cos(pitch)
    return (-math.sin(yaw) * cp, math.sin(pitch), -math.cos(yaw) * cp)


class DamageEvent:
    """One environmental damage hit applied to a player."""

    __slots__ = ("damage_type", "amount", "fatal")

    def __init__(self, damage_type, amount, fatal=False):
        self.damage_type = damage_type
        self.amount = float(amount)
        self.fatal = bool(fatal)

    @property
    def message(self):
        return getattr(self.damage_type, "message", "") or ""

    def __repr__(self):
        return f"DamageEvent({getattr(self.damage_type, 'id', '?')!r}, {self.amount}, fatal={self.fatal})"



class Input:
    def __init__(self):
        self.forward = False
        self.back = False
        self.left = False
        self.right = False
        self.jump = False
        self.sprint = False
        self.sneak = False
        self.down = False


class Player:
    def __init__(self, world):
        self.world = world
        self.pos = [0.5, 30.0, 0.5]
        self.vel = [0.0, 0.0, 0.0]
        self.yaw = 0.0
        self.pitch = 0.0
        self.on_ground = False
        self.radius = RADIUS
        self.height = HEIGHT
        self.eye = EYE
        self.input = Input()
        self.actual_speed = None
        self.uuid = ""
        self.held_item = ""
        self.skin = None
        self.gamemode = None
        # Bed/cocoon spawn. /home uses home_point, a personal warp.
        self.spawn_point = None
        self.home_point = None
        self.silkin_feedings = 0
        self.cocoon_pos = None
        # Survival health. Damage types live in assets/damage (see server.damage).
        self.max_health = float(DEFAULT_MAX_HEALTH)
        self.health = float(DEFAULT_MAX_HEALTH)
        self.hurt_time = 0.0
        self.fire_kind = ""
        self.fire_left = 0.0
        self.dead = False
        self.death_cause = ""
        self._fall_peak = None
        self._suffocation_timer = 0.0
        self._cactus_timer = 0.0
        self._lava_timer = 0.0
        # Hunger system (survival only)
        self.max_hunger = 20.0
        self.hunger = 20.0
        self.saturation = 5.0
        self.exhaustion = 0.0
        self._starve_timer = 0.0
        self._regen_timer = 0.0
        self.bound_time = 0.0
        self.bound_kind = ""
        self.carried_by = None
        self.talking_to = ""
        self.arcana = None
        self.max_arcana = None
        self.effects = EffectSet()

    @property
    def effective_gamemode(self):
        return str(getattr(self, "gamemode", None) or "survival").lower()

    def apply_identity(self, player_id, skin_rgba):
        self.uuid = str(player_id)
        self.skin = skin_rgba

    @property
    def x(self):
        return self.pos[0]

    @x.setter
    def x(self, val):
        self.pos[0] = float(val)

    @property
    def y(self):
        return self.pos[1]

    @y.setter
    def y(self, val):
        self.pos[1] = float(val)

    @property
    def z(self):
        return self.pos[2]

    @z.setter
    def z(self, val):
        self.pos[2] = float(val)

    def spawn(self, x, z):
        ground = self.world.column_top(x, z)
        self.pos[0] = x + 0.5
        self.pos[1] = ground + 1
        self.pos[2] = z + 0.5
        self.vel = [0.0, 0.0, 0.0]
        self.on_ground = True

    def set_spawn_point(self, x, y, z):
        self.spawn_point = [float(x), float(y), float(z)]
        return list(self.spawn_point)

    def get_spawn_point(self):
        if not self.spawn_point:
            return None
        return [float(v) for v in self.spawn_point]

    def clear_spawn_point(self):
        self.spawn_point = None

    def set_home_point(self, x, y, z):
        self.home_point = [float(x), float(y), float(z)]
        return list(self.home_point)

    def get_home_point(self):
        if not self.home_point:
            return None
        return [float(v) for v in self.home_point]

    def clear_home_point(self):
        self.home_point = None

    # ------------------------------------------------------------------
    # Health and environmental damage
    # ------------------------------------------------------------------
    @property
    def survival(self):
        return self.effective_gamemode == "survival"

    @survival.setter
    def survival(self, value):
        self.gamemode = "survival" if value else "creative"

    @property
    def health_fraction(self):
        if self.max_health <= 0:
            return 0.0
        return max(0.0, min(1.0, float(self.health) / float(self.max_health)))

    def health_boost(self):
        boost = 0.0
        if getattr(self, "effects", None) is not None:
            boost = max(0.0, float(self.effects.modifier("max_health") or 0.0))
        synced = max(0.0, float(getattr(self, "_net_health_boost", 0.0) or 0.0))
        return max(boost, synced)

    def health_cap(self):
        return float(self.max_health) + self.health_boost()

    def sync_health_boost(self):
        """Grant Health Boost hearts when the effect starts, and drop them when it ends."""
        boost = self.health_boost()
        previous = float(getattr(self, "_health_boost_seen", 0.0) or 0.0)
        if boost > previous:
            self.health = min(self.health_cap(), float(self.health) + (boost - previous))
        elif boost < previous:
            self.health = min(float(self.health), self.health_cap())
            self.dead = self.health <= 0.0
        self._health_boost_seen = boost
        return boost

    def set_health(self, value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = self.max_health
        cap = self.health_cap()
        self.health = max(0.0, min(cap, value))
        self.dead = self.health <= 0.0
        return self.health

    @property
    def hunger_fraction(self):
        if self.max_hunger <= 0.0:
            return 0.0
        return max(0.0, min(1.0, float(self.hunger) / float(self.max_hunger)))

    def set_hunger(self, value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = self.max_hunger
        self.hunger = max(0.0, min(float(self.max_hunger), value))
        return self.hunger

    def add_exhaustion(self, amount):
        if not self.survival or self.dead:
            return
        try:
            self.exhaustion += float(amount)
        except (TypeError, ValueError):
            return
        while self.exhaustion >= 4.0:
            self.exhaustion -= 4.0
            if self.saturation > 0.0:
                self.saturation = max(0.0, self.saturation - 1.0)
            else:
                self.hunger = max(0.0, self.hunger - 1.0)

    def eat(self, nutrition=0.0, saturation=None):
        """Absorb food and restore hunger and saturation.

        Food items carry a ``food`` value (hunger points restored per item)
        and optional ``saturation``.
        Returns the amount of hunger restored this call.
        """
        if not self.survival or self.dead:
            return 0.0
        try:
            nutrition = float(nutrition)
        except (TypeError, ValueError):
            return 0.0
        if nutrition <= 0:
            return 0.0
        before = self.hunger
        self.set_hunger(self.hunger + nutrition)
        restored = float(self.hunger - before)

        if saturation is None:
            saturation = round(nutrition * 0.6, 1)
        try:
            sat_val = float(saturation)
        except (TypeError, ValueError):
            sat_val = 0.0
        self.saturation = min(float(self.hunger), self.saturation + max(0.0, sat_val))
        return max(0.0, restored)

    def reset_damage_state(self):
        self._fall_peak = None
        self._suffocation_timer = 0.0
        self._cactus_timer = 0.0
        self._lava_timer = 0.0
        self._starve_timer = 0.0
        self._regen_timer = 0.0
        self.fire_kind = ""
        self.fire_left = 0.0
        self.bound_time = 0.0
        self.bound_kind = ""
        self.carried_by = None

    def bind(self, duration, kind="venom"):
        self.bound_time = max(float(self.bound_time), float(duration))
        self.bound_kind = str(kind or "venom")
        self.vel = [0.0, 0.0, 0.0]

    def is_bound(self):
        return float(getattr(self, "bound_time", 0.0) or 0.0) > 0.0 or self.carried_by is not None

    def tick_bind(self, dt):
        carrier = self.carried_by
        if carrier is not None:
            if not getattr(carrier, "alive", True) or getattr(carrier, "dead", False):
                self.carried_by = None
                if self.bound_kind in ("silk", "silkin_silk", "swallowed", "constrict"):
                    self.bound_time = 0.0
                    self.bound_kind = ""
            else:
                from server.silkin import prey_hold_pos

                self.pos = prey_hold_pos(carrier, self.bound_kind)
                self.vel = [0.0, 0.0, 0.0]
        if self.bound_time > 0.0:
            self.bound_time = max(0.0, self.bound_time - max(0.0, float(dt)))
            if self.bound_time <= 0.0 and self.carried_by is None:
                self.bound_kind = ""

    def standing_fluid(self):
        if self.world is None:
            return ""
        from server.fluid import get_fluid_type

        x = math.floor(self.pos[0])
        y = math.floor(self.pos[1] + 0.05)
        z = math.floor(self.pos[2])
        return get_fluid_type(self.world.get_block(x, y, z)) or ""

    def drink_fluid(self, fluid_id):
        """Apply a fluid's drink/contact effects once (bucket or bottle sip)."""
        from server.potions import apply_potion_from_fluid
        from server.effects import apply_fluid_contact

        if apply_potion_from_fluid(self, fluid_id, splash=False):
            return True
        return apply_fluid_contact(self, fluid_id, drink=True)

    def _apply_standing_fluid_effects(self):
        from server.effects import apply_fluid_contact

        apply_fluid_contact(self, self.standing_fluid(), drink=False)

    def status_effects(self):
        """Active potion effects plus binds, for the HUD."""
        from server.effects import EFFECTS

        rows = []
        effects = getattr(self, "effects", None)
        if effects is not None:
            for inst in effects:
                spec = EFFECTS.get(inst.id)
                name = spec.name if spec is not None else inst.id.replace("_", " ").title()
                color = spec.color if spec is not None else (180, 180, 180)
                rows.append(
                    {
                        "id": inst.id,
                        "name": name,
                        "duration": float(inst.duration),
                        "amplifier": int(inst.amplifier),
                        "color": tuple(int(c) for c in color[:3]),
                        "beneficial": bool(spec.beneficial) if spec is not None else True,
                    }
                )
        if self.is_bound():
            kind = self.bound_kind or "bound"
            names = {
                "silk": "Silk Wrap",
                "silkin_silk": "Silkin Silk",
                "venom": "Venom Bind",
                "swallowed": "Swallowed",
                "constrict": "Constriction",
                "cocoon_bed": "Cocoon",
            }
            colors = {
                "silk": (196, 48, 168),
                "silkin_silk": (196, 176, 128),
                "venom": (86, 168, 42),
                "swallowed": (92, 28, 48),
                "constrict": (148, 48, 48),
                "cocoon_bed": (214, 196, 168),
            }
            rows.append(
                {
                    "id": kind,
                    "name": names.get(kind, kind.replace("_", " ").title()),
                    "duration": float(self.bound_time or 0.0),
                    "amplifier": 0,
                    "color": colors.get(kind, (200, 200, 200)),
                    "beneficial": False,
                }
            )
        return rows

    def _touching_water(self):
        """Water puts a body out. Lava is a fluid too, and it does not."""
        if self.world is None:
            return False
        from server.fluid import is_water

        min_x = math.floor(self.pos[0] - self.radius)
        max_x = math.floor(self.pos[0] + self.radius - 1e-6)
        min_y = math.floor(self.pos[1])
        max_y = math.floor(self.pos[1] + self.height - 1e-4)
        min_z = math.floor(self.pos[2] - self.radius)
        max_z = math.floor(self.pos[2] + self.radius - 1e-6)
        for y in range(min_y, max_y + 1):
            for z in range(min_z, max_z + 1):
                for x in range(min_x, max_x + 1):
                    if is_water(self.world.get_block(x, y, z)):
                        return True
        return False

    def _update_body_fire(self, dt):
        """Stay alight for a bit after stepping out of lava or a flame."""
        from server.fire import body_flame, fire_type

        if self._touching_water():
            self.fire_kind = ""
            self.fire_left = 0.0
            return
        standing = body_flame(self.world, self.pos, self.radius, self.height)
        if standing:
            self.fire_kind = standing
            self.fire_left = fire_type(standing).body_burn
            return
        if self.fire_kind and self.fire_left > 0.0:
            self.fire_left = max(0.0, self.fire_left - max(0.0, float(dt)))
            if self.fire_left <= 0.0:
                self.fire_kind = ""
            return
        self.fire_kind = ""
        self.fire_left = 0.0

    def head_in_block(self):
        """Return True when the player's head is inside a solid block."""
        if self.world is None:
            return False
        from server.blocks import AIR, BLOCKS

        x = math.floor(self.pos[0])
        y = math.floor(self.pos[1] + self.height - 0.1)
        z = math.floor(self.pos[2])
        try:
            block_id = self.world.get_block(x, y, z)
        except Exception:
            return False
        if not block_id or block_id == AIR:
            return False
        block = BLOCKS.get(block_id)
        if block is None or not bool(getattr(block, "solid", False)):
            return False
        props = getattr(block, "properties", None) or {}
        if props.get("leaf"):
            return False
        return True

    def is_touching_cactus(self, margin=0.08):
        """Return True when player bounding box touches or intersects a cactus block."""
        if self.world is None:
            return False
        min_x = math.floor(self.pos[0] - self.radius - margin)
        max_x = math.floor(self.pos[0] + self.radius + margin - 1e-6)
        min_y = math.floor(self.pos[1] - margin)
        max_y = math.floor(self.pos[1] + self.height + margin - 1e-6)
        min_z = math.floor(self.pos[2] - self.radius - margin)
        max_z = math.floor(self.pos[2] + self.radius + margin - 1e-6)
        for x in range(min_x, max_x + 1):
            for y in range(min_y, max_y + 1):
                for z in range(min_z, max_z + 1):
                    try:
                        blk = self.world.get_block(x, y, z)
                    except Exception:
                        continue
                    if blk == "cactus":
                        return True
        return False

    def take_damage(self, amount, damage_type=None):
        """Apply damage to a survival player. Returns the amount dealt."""
        if not self.survival or self.dead:
            return 0.0
        try:
            amount = float(amount)
        except (TypeError, ValueError):
            return 0.0
        if amount <= 0:
            return 0.0
        if getattr(self, "effects", None) is not None and damage_type is not None:
            dtype_id = getattr(damage_type, "id", damage_type)
            amount *= max(0.0, float(self.effects.damage_taken(dtype_id)))
            if amount <= 0:
                return 0.0
        before = self.health
        self.health = max(0.0, self.health - amount)
        self.hurt_time = 0.4
        if self.health <= 0.0:
            self.dead = True
        return before - self.health

    def update_health(self, dt, grounded=None, in_water=None):
        """Advance fall and suffocation damage.

        Returns the list of :class:`DamageEvent` objects applied this step.
        ``grounded`` and ``in_water`` may be supplied by callers that do not run
        the client physics simulation (for example the multiplayer server).
        """
        events = []
        self.hurt_time = max(0.0, self.hurt_time - max(0.0, float(dt)))
        from server.silkin import regen_arcana, tick_cocoon_rest

        regen_arcana(self, dt)
        self.sync_health_boost()
        tick_cocoon_rest(self, dt)
        if not self.survival or self.dead:
            self.reset_damage_state()
            return events
        try:
            self._update_body_fire(dt)
        except Exception:
            self.fire_kind = ""
            self.fire_left = 0.0

        if grounded is None:
            grounded = bool(self.on_ground)
        if in_water is None:
            try:
                in_water = self.in_water()
            except Exception:
                in_water = False

        # Fall damage: remember the highest point while airborne and apply
        # damage once when the player lands (not when landing in water).
        if in_water:
            self._fall_peak = None
        elif not grounded:
            y = float(self.pos[1])
            if self._fall_peak is None or y > self._fall_peak:
                self._fall_peak = y
        else:
            peak = self._fall_peak
            self._fall_peak = None
            if peak is not None:
                distance = peak - float(self.pos[1])
                on_stalagmite = self.is_landing_on_stalagmite()
                dmg_type = (get_damage_type("stalagmite") if on_stalagmite else None) or get_damage_type("fall")
                if dmg_type is not None and distance > dmg_type.min_distance:
                    if dmg_type.per_block:
                        amount = dmg_type.damage * math.floor(distance - dmg_type.min_distance + (1.0 if on_stalagmite else 0.0))
                    else:
                        amount = dmg_type.damage
                    dealt = self.take_damage(amount, dmg_type)
                    if dealt > 0:
                        events.append(DamageEvent(dmg_type, dealt, self.dead))

        # Suffocation: the head being inside a solid block deals damage once
        # every `interval` seconds.
        suffocation = get_damage_type("suffocation")
        if suffocation is not None and self.head_in_block():
            self._suffocation_timer += max(0.0, float(dt))
            interval = max(0.05, suffocation.interval)
            while self._suffocation_timer + 1e-9 >= interval and not self.dead:
                self._suffocation_timer -= interval
                dealt = self.take_damage(suffocation.damage, suffocation)
                if dealt > 0:
                    events.append(DamageEvent(suffocation, dealt, self.dead))
        else:
            self._suffocation_timer = 0.0

        # Cactus contact damage
        cactus = get_damage_type("cactus")
        if cactus is not None and self.is_touching_cactus():
            interval = max(0.05, cactus.interval)
            if self._cactus_timer <= 0.0:
                dealt = self.take_damage(cactus.damage, cactus)
                if dealt > 0:
                    events.append(DamageEvent(cactus, dealt, self.dead))
                self._cactus_timer = interval
            else:
                self._cactus_timer -= max(0.0, float(dt))
                while self._cactus_timer <= 0.0 and not self.dead:
                    dealt = self.take_damage(cactus.damage, cactus)
                    if dealt > 0:
                        events.append(DamageEvent(cactus, dealt, self.dead))
                    self._cactus_timer += interval
        else:
            self._cactus_timer = 0.0

        lava = get_damage_type("lava")
        if lava is not None and self.fire_kind:
            interval = max(0.05, lava.interval)
            if self._lava_timer <= 0.0:
                dealt = self.take_damage(lava.damage, lava)
                if dealt > 0:
                    events.append(DamageEvent(lava, dealt, self.dead))
                self._lava_timer = interval
            else:
                self._lava_timer -= max(0.0, float(dt))
                while self._lava_timer <= 0.0 and not self.dead:
                    dealt = self.take_damage(lava.damage, lava)
                    if dealt > 0:
                        events.append(DamageEvent(lava, dealt, self.dead))
                    self._lava_timer += interval
        else:
            self._lava_timer = 0.0

        # Natural health regeneration when well-fed (hunger >= 18)
        boost = 0.0
        if getattr(self, "effects", None) is not None:
            boost = max(0.0, float(self.effects.modifier("max_health") or 0.0))
        cap = float(self.max_health) + boost
        blessed = (
            int(getattr(self, "silkin_feedings", 0) or 0) >= 2
            and self.hunger > 15.0
            and getattr(self, "effects", None) is not None
            and self.effects.has("health_boost")
        )
        regen_need = 15.0 if blessed else 18.0
        regen_wait = 2.0 if blessed else 4.0
        from server.silkin import player_in_cocoon

        if player_in_cocoon(self):
            self._regen_timer = 0.0
        elif self.hunger >= regen_need and self.health < cap:
            self._regen_timer += max(0.0, float(dt))
            if self._regen_timer >= regen_wait:
                self._regen_timer = 0.0
                self.set_health(min(cap, self.health + 1.0))
                self.add_exhaustion(3.0)
        else:
            self._regen_timer = 0.0

        # Starvation damage when hunger is completely depleted
        if self.hunger <= 0.0:
            self._starve_timer += max(0.0, float(dt))
            starve = get_damage_type("starvation")
            interval = starve.interval if starve is not None and starve.interval > 0 else 4.0
            while self._starve_timer + 1e-9 >= interval and not self.dead:
                self._starve_timer -= interval
                # In standard survival, starves down to 1 HP
                if self.health > 1.0:
                    damage_amt = starve.damage if starve is not None else 1.0
                    dealt = self.take_damage(damage_amt, starve)
                    if dealt > 0:
                        events.append(DamageEvent(starve, dealt, self.dead))
        else:
            self._starve_timer = 0.0

        return events

    def respawn_position(self, world=None):
        """Where this player should reappear after dying.

        A bed or cocoon spawn wins. Otherwise use ``world`` (the overworld when
        dying in the skylands) or the player's current world.
        """
        spawn = self.get_spawn_point()
        if spawn is not None:
            return spawn
        world = world if world is not None else self.world
        if world is not None and hasattr(world, "get_spawn_point"):
            try:
                x, y, z = world.get_spawn_point()
                ground = world.column_top(int(math.floor(x)), int(math.floor(z)))
                return [float(x), float(max(float(y), float(ground) + 1.0)), float(z)]
            except Exception:
                pass
        return [0.5, 30.0, 0.5]

    def respawn(self):
        """Restore health and move the player to their respawn point."""
        pos = self.respawn_position()
        self.pos = [float(pos[0]), float(pos[1]), float(pos[2])]
        self.vel = [0.0, 0.0, 0.0]
        self.health = float(self.max_health)
        self.hunger = float(self.max_hunger)
        self.saturation = 5.0
        self.exhaustion = 0.0
        self.dead = False
        self.death_cause = ""
        self.hurt_time = 0.0
        self.on_ground = False
        self.bound_time = 0.0
        self.bound_kind = ""
        self.carried_by = None
        if getattr(self, "effects", None) is not None:
            self.effects.clear()
        self.reset_damage_state()
        return list(self.pos)

    def collides_blocks(self, px, py, pz):
        if self.world is None:
            return False
        if isinstance(getattr(self.world, "chunks", None), dict) and hasattr(self.world, "collides_box"):
            return self.world.collides_box(
                px - self.radius,
                py,
                pz - self.radius,
                px + self.radius,
                py + self.height,
                pz + self.radius,
            )
        min_x = math.floor(px - self.radius)
        max_x = math.floor(px + self.radius - 1e-6)
        min_y = math.floor(py)
        max_y = math.floor(py + self.height - 1e-4)
        min_z = math.floor(pz - self.radius)
        max_z = math.floor(pz + self.radius - 1e-6)
        blocks = self.world.blocks_movement
        for y in range(min_y, max_y + 1):
            for z in range(min_z, max_z + 1):
                for x in range(min_x, max_x + 1):
                    if blocks(x, y, z):
                        return True
        return False

    def collides_at(self, px, py, pz):
        if self.collides_blocks(px, py, pz):
            return True
        from server.collision import hits_body

        return hits_body(self, px, py, pz, self.world)

    def _axis_blocked(self, axis, value):
        x, y, z = self.pos
        if axis == 0:
            x = value
        elif axis == 1:
            y = value
        else:
            z = value
        return self.collides_at(x, y, z)

    def sweep(self, axis, delta):
        if delta == 0:
            return False
        max_step = 0.35
        left = delta
        while abs(left) > 1e-8:
            step = math.copysign(min(abs(left), max_step), left)
            start = self.pos[axis]
            if not self._axis_blocked(axis, start + step):
                self.pos[axis] = start + step
                left -= step
                continue
            lo = 0.0
            hi = step
            for _ in range(14):
                mid = (lo + hi) * 0.5
                if self._axis_blocked(axis, start + mid):
                    hi = mid
                else:
                    lo = mid
            self.pos[axis] = start + lo - math.copysign(1e-4, step)
            self.vel[axis] = 0.0
            return True
        return False

    def _climb(self, start_x, start_y, start_z, dx, dz, lift):
        self.pos[1] = start_y + lift
        if self.collides_at(*self.pos):
            self.pos[0], self.pos[1], self.pos[2] = start_x, start_y, start_z
            return False
        self.sweep(0, dx)
        self.sweep(2, dz)
        moved = math.hypot(self.pos[0] - start_x, self.pos[2] - start_z)
        if moved < max(0.02, math.hypot(dx, dz) * 0.35):
            self.pos[0], self.pos[1], self.pos[2] = start_x, start_y, start_z
            return False
        self.sweep(1, -(lift + 0.05))
        # Back on the floor we started from means the move did not climb.
        # Snow on that same floor only raises the feet a little, and that still counts.
        if self.pos[1] < start_y + 0.05:
            self.pos[0], self.pos[1], self.pos[2] = start_x, start_y, start_z
            return False
        return True

    def step_up(self, dx, dz):
        start_x, start_y, start_z = self.pos
        if self._climb(start_x, start_y, start_z, dx, dz, 1.0):
            return True
        from server.snow import snow_rise

        extra = snow_rise(self.world, start_x, start_y + 1.0, start_z, dx, dz, self.radius)
        if extra <= 1e-4:
            return False
        return self._climb(start_x, start_y, start_z, dx, dz, 1.0 + extra)

    def _supported_at(self, px, pz):
        return self.collides_blocks(px, self.pos[1] - 0.06, pz)

    def _clip_sneak_axis(self, delta, supported):
        if delta == 0.0 or supported(delta):
            return delta
        step = 0.05
        while abs(delta) > 1e-8:
            if abs(delta) <= step:
                return 0.0
            delta -= math.copysign(step, delta)
            if supported(delta):
                return delta
        return 0.0

    def clip_sneak(self, dx, dz):
        """Keep a crouching player on the block they are standing on."""
        x, z = self.pos[0], self.pos[2]
        dx = self._clip_sneak_axis(dx, lambda d: self._supported_at(x + d, z))
        dz = self._clip_sneak_axis(dz, lambda d: self._supported_at(x + dx, z + d))
        if not self._supported_at(x + dx, z + dz):
            dx = self._clip_sneak_axis(dx, lambda d: self._supported_at(x + d, z + dz))
        return dx, dz

    def move_horizontal(self, dx, dz):
        start_x, start_y, start_z = self.pos
        hit_x = self.sweep(0, dx)
        hit_z = self.sweep(2, dz)
        if not hit_x and not hit_z:
            return
        moved = math.hypot(self.pos[0] - start_x, self.pos[2] - start_z)
        want = math.hypot(dx, dz)
        if want < 1e-6 or moved > want * 0.85:
            return
        self.pos[0], self.pos[1], self.pos[2] = start_x, start_y, start_z
        if not self.step_up(dx, dz):
            self.sweep(0, dx)
            self.sweep(2, dz)

    def in_water(self):
        if self.world is None:
            return False
        min_x = math.floor(self.pos[0] - self.radius)
        max_x = math.floor(self.pos[0] + self.radius - 1e-6)
        min_y = math.floor(self.pos[1])
        max_y = math.floor(self.pos[1] + self.height - 1e-4)
        min_z = math.floor(self.pos[2] - self.radius)
        max_z = math.floor(self.pos[2] + self.radius - 1e-6)
        from server.fluid import is_fluid

        for y in range(min_y, max_y + 1):
            for z in range(min_z, max_z + 1):
                for x in range(min_x, max_x + 1):
                    if is_fluid(self.world.get_block(x, y, z)):
                        return True
        return False

    def in_lava(self):
        if self.world is None:
            return False
        from server.fluid import is_lava

        min_x = math.floor(self.pos[0] - self.radius)
        max_x = math.floor(self.pos[0] + self.radius - 1e-6)
        min_y = math.floor(self.pos[1])
        max_y = math.floor(self.pos[1] + self.height - 1e-4)
        min_z = math.floor(self.pos[2] - self.radius)
        max_z = math.floor(self.pos[2] + self.radius - 1e-6)
        for y in range(min_y, max_y + 1):
            for z in range(min_z, max_z + 1):
                for x in range(min_x, max_x + 1):
                    if is_lava(self.world.get_block(x, y, z)):
                        return True
        return False

    def is_landing_on_stalagmite(self):
        if self.world is None:
            return False
        from server.blocks import is_stalagmite
        min_x = math.floor(self.pos[0] - self.radius)
        max_x = math.floor(self.pos[0] + self.radius - 1e-6)
        min_z = math.floor(self.pos[2] - self.radius)
        max_z = math.floor(self.pos[2] + self.radius - 1e-6)
        py = float(self.pos[1])
        check_ys = {math.floor(py), math.floor(py - 0.05), math.floor(py - 0.2)}
        for y in check_ys:
            for z in range(min_z, max_z + 1):
                for x in range(min_x, max_x + 1):
                    blk = self.world.get_block(x, y, z)
                    if is_stalagmite(blk):
                        return True
        return False

    def update(self, dt):
        inp = self.input
        self.tick_bind(dt)
        if getattr(self, "effects", None) is not None:
            self.effects.tick(dt, host=self)
            fluid_id = self.standing_fluid()
            if fluid_id:
                from server.effects import apply_fluid_contact

                apply_fluid_contact(self, fluid_id, drink=False)
        speed_scale = 1.0
        jump_scale = 1.0
        gravity_scale = 1.0
        if getattr(self, "effects", None) is not None:
            speed_scale = max(0.15, 1.0 + self.effects.modifier("speed"))
            jump_scale = max(0.4, 1.0 + self.effects.modifier("jump"))
            gravity_scale = max(0.15, 1.0 + self.effects.modifier("gravity"))
        if self.is_bound():
            from server.silkin import COCOON_BED, leave_cocoon

            if str(getattr(self, "bound_kind", "") or "") == COCOON_BED and (inp.jump or inp.sneak):
                from server.silkin import try_leave_cocoon

                try_leave_cocoon(self)
            else:
                inp.forward = False
                inp.back = False
                inp.left = False
                inp.right = False
                inp.jump = False
                inp.sprint = False
                inp.sneak = False
                inp.down = False
            if str(getattr(self, "bound_kind", "") or "") == COCOON_BED:
                from server.silkin import hold_cocoon_pose

                self.vel = [0.0, 0.0, 0.0]
                hold_cocoon_pose(self)
                return
            if self.carried_by is not None:
                from server.silkin import prey_hold_pos

                carrier = self.carried_by
                self.pos = prey_hold_pos(carrier, self.bound_kind)
                self.vel = [0.0, 0.0, 0.0]
                return
            self.vel = [0.0, 0.0, 0.0]
        sneaking = bool(getattr(inp, "sneak", False))
        self.eye = SNEAK_EYE if sneaking else EYE
        if sneaking:
            inp.sprint = False
        if self.survival and self.hunger <= 6.0:
            inp.sprint = False
        ix = (-1 if inp.left else 0) + (1 if inp.right else 0)
        iz = (1 if inp.forward else 0) + (-1 if inp.back else 0)
        length = math.hypot(ix, iz)
        if length > 0:
            ix /= length
            iz /= length
        yaw = self.yaw
        fx, fz = -math.sin(yaw), -math.cos(yaw)
        rx, rz = math.cos(yaw), -math.sin(yaw)

        in_water = self.in_water()

        if in_water:
            speed = (SNEAK if sneaking else (SPRINT if inp.sprint else WALK)) * 0.65 * speed_scale
            self.vel[0] = (rx * ix + fx * iz) * speed
            self.vel[2] = (rz * ix + fz * iz) * speed

            flow_y = 0.0
            if self.world is not None:
                from server.fluid import get_entity_fluid_flow
                min_x = math.floor(self.pos[0] - self.radius)
                max_x = math.floor(self.pos[0] + self.radius - 1e-6)
                min_y = math.floor(self.pos[1])
                max_y = math.floor(self.pos[1] + self.height - 1e-4)
                min_z = math.floor(self.pos[2] - self.radius)
                max_z = math.floor(self.pos[2] + self.radius - 1e-6)
                flow_x, flow_y, flow_z = get_entity_fluid_flow(self.world, min_x, min_y, min_z, max_x, max_y, max_z)
                if flow_x != 0.0 or flow_z != 0.0:
                    flow_push = 1.4
                    self.vel[0] += flow_x * flow_push
                    self.vel[2] += flow_z * flow_push
                if flow_y < 0 and not inp.jump and not (inp.forward and self.pitch > 0.15):
                    self.vel[1] = max(-6.0, self.vel[1] + flow_y * 12.0 * dt)

            is_down = getattr(inp, "down", False) or getattr(inp, "sneak", False)
            if inp.jump:
                head_y = math.floor(self.pos[1] + self.eye)
                from server.fluid import is_fluid

                head_in_water = is_fluid(self.world.get_block(math.floor(self.pos[0]), head_y, math.floor(self.pos[2])))
                if not head_in_water:
                    self.vel[1] = max(self.vel[1], 5.5)
                else:
                    self.vel[1] = min(self.vel[1] + 18.0 * dt, 4.0) if self.vel[1] >= 0 else min(self.vel[1] + 28.0 * dt, 4.0)
                self.on_ground = False
            elif is_down:
                self.vel[1] = max(self.vel[1] - 18.0 * dt, -4.0)
            elif inp.forward and abs(self.pitch) > 0.15:
                target_vy = math.sin(self.pitch) * speed
                self.vel[1] += (target_vy - self.vel[1]) * min(1.0, 5.0 * dt)
                self.vel[1] = max(-4.0, min(4.0, self.vel[1]))
            else:
                if self.vel[1] > 0:
                    self.vel[1] = max(0.0, self.vel[1] - 10.0 * dt)
                else:
                    min_down = -6.0 if flow_y < 0 else -2.0
                    self.vel[1] = max(min_down, self.vel[1] - (8.0 if flow_y < 0 else 4.0) * dt)

            dx = self.vel[0] * dt
            dy = self.vel[1] * dt
            dz = self.vel[2] * dt

            start_x, start_z = self.pos[0], self.pos[2]
            if self.on_ground and dy <= 0:
                if not self.step_up(dx, dz):
                    self.sweep(0, dx)
                    self.sweep(2, dz)
            else:
                self.sweep(0, dx)
                self.sweep(2, dz)

            hit_vert = self.sweep(1, dy)
            actual_moved = math.hypot(self.pos[0] - start_x, self.pos[2] - start_z)
            self.actual_speed = actual_moved / max(dt, 0.001)

            self.pos[1] -= 0.06
            grounded = self.collides_at(*self.pos)
            self.pos[1] += 0.06
            self.on_ground = grounded or (hit_vert and dy < 0)
            if self.on_ground and self.vel[1] < 0:
                self.vel[1] = 0.0
        else:
            if sneaking:
                speed = SNEAK
            else:
                speed = SPRINT if inp.sprint else WALK
            speed *= speed_scale
            self.vel[0] = (rx * ix + fx * iz) * speed
            self.vel[2] = (rz * ix + fz * iz) * speed

            jumping = inp.jump and self.on_ground
            if jumping:
                self.vel[1] = JUMP * jump_scale
                self.on_ground = False
                if self.survival:
                    self.add_exhaustion(0.2 if inp.sprint else 0.05)
            elif self.on_ground and self.vel[1] < 0:
                self.vel[1] = 0.0
            self.vel[1] -= GRAVITY * gravity_scale * dt
            if self.vel[1] < -40:
                self.vel[1] = -40

            dx = self.vel[0] * dt
            dy = self.vel[1] * dt
            dz = self.vel[2] * dt
            if sneaking and self.on_ground and not jumping:
                dx, dz = self.clip_sneak(dx, dz)
            start_x, start_z = self.pos[0], self.pos[2]
            if self.on_ground and not jumping:
                self.move_horizontal(dx, dz)
            else:
                self.sweep(0, dx)
                self.sweep(2, dz)
            hit_ground = self.sweep(1, dy) and dy < 0
            actual_moved = math.hypot(self.pos[0] - start_x, self.pos[2] - start_z)
            self.actual_speed = actual_moved / max(dt, 0.001)
            if self.survival and actual_moved > 0:
                self.add_exhaustion((0.08 if inp.sprint else 0.01) * actual_moved)

            self.pos[1] -= 0.06
            grounded = self.collides_at(*self.pos)
            self.pos[1] += 0.06
            self.on_ground = grounded or hit_ground
            if self.on_ground and self.vel[1] < 0:
                self.vel[1] = 0.0

        if not self.is_bound():
            from server.collision import separate_from_bodies

            separate_from_bodies(self, self.world)

        if self.on_ground and self.world is not None:
            by = math.floor(self.pos[1] - 0.05)
            min_x = math.floor(self.pos[0] - self.radius)
            max_x = math.floor(self.pos[0] + self.radius - 1e-6)
            min_z = math.floor(self.pos[2] - self.radius)
            max_z = math.floor(self.pos[2] + self.radius - 1e-6)
            for x in range(min_x, max_x + 1):
                for z in range(min_z, max_z + 1):
                    if hasattr(self.world, "notify_neighbors_falling"):
                        self.world.notify_neighbors_falling(x, by, z)

    def overlaps_block(self, x, y, z):
        return (
            self.pos[0] - self.radius < x + 1
            and self.pos[0] + self.radius > x
            and self.pos[1] < y + 1
            and self.pos[1] + self.height > y
            and self.pos[2] - self.radius < z + 1
            and self.pos[2] + self.radius > z
        )
