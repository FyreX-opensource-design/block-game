import math
import random
import uuid

GRAVITY = 20.0
TERMINAL_VELOCITY = -25.0
DESPAWN_TIME = 300.0  # 5 minutes
EQUIPMENT_DROP_CHANCE = 0.05


def _has_collision_boxes(world):
    return isinstance(getattr(world, "chunks", None), dict) and hasattr(world, "get_collision_boxes")


def _has_box_collision(world):
    return isinstance(getattr(world, "chunks", None), dict) and hasattr(world, "collides_box")


def _column_sees_sky(world, x, y, z):
    """True when nothing solid stands between this point and the sky."""
    from server.world import WORLD_HEIGHT

    top = int(WORLD_HEIGHT)
    start = max(0, int(y))
    chunks = getattr(world, "chunks", None)
    solid = getattr(world, "is_solid", None)
    chunk_key = getattr(world, "chunk_key", None)
    for yy in range(start, top):
        if isinstance(chunks, dict) and callable(chunk_key):
            if chunk_key(x, yy, z) not in chunks:
                continue
        if solid is not None:
            if solid(x, yy, z):
                return False
        elif world.get_block(x, yy, z) not in (None, "", "air"):
            return False
    return True


class ItemEntity:
    _next_id = 1

    def __init__(
        self,
        item,
        count=1,
        pos=None,
        vel=None,
        despawn_timer=DESPAWN_TIME,
        pickup_delay=0.0,
        entity_id=None,
        damage=0,
    ):
        if entity_id is None:
            self.id = ItemEntity._next_id
            ItemEntity._next_id += 1
        else:
            self.id = int(entity_id)
            if self.id >= ItemEntity._next_id:
                ItemEntity._next_id = self.id + 1

        self.item = str(item)
        self.count = max(1, int(count))
        self.pos = list(pos) if pos is not None else [0.0, 0.0, 0.0]
        self.vel = list(vel) if vel is not None else [0.0, 0.0, 0.0]
        self.despawn_timer = float(despawn_timer)
        self.pickup_delay = float(pickup_delay)
        self.damage = int(damage or 0)
        self.on_ground = False
        self.age = 0.0
        self.radius = 0.15
        self.height = 0.25

    def in_water(self, world):
        if world is None:
            return False
        from server.fluid import is_water

        min_x = math.floor(self.pos[0] - self.radius)
        max_x = math.floor(self.pos[0] + self.radius)
        min_y = math.floor(self.pos[1])
        max_y = math.floor(self.pos[1] + self.height)
        min_z = math.floor(self.pos[2] - self.radius)
        max_z = math.floor(self.pos[2] + self.radius)
        for y in range(min_y, max_y + 1):
            for z in range(min_z, max_z + 1):
                for x in range(min_x, max_x + 1):
                    if is_water(world.get_block(x, y, z)):
                        return True
        return False

    def in_lava(self, world):
        if world is None:
            return False
        from server.fluid import is_lava

        min_x = math.floor(self.pos[0] - self.radius)
        max_x = math.floor(self.pos[0] + self.radius)
        min_y = math.floor(self.pos[1])
        max_y = math.floor(self.pos[1] + self.height)
        min_z = math.floor(self.pos[2] - self.radius)
        max_z = math.floor(self.pos[2] + self.radius)
        for y in range(min_y, max_y + 1):
            for z in range(min_z, max_z + 1):
                for x in range(min_x, max_x + 1):
                    if is_lava(world.get_block(x, y, z)):
                        return True
        return False

    def update(self, dt, world=None):
        self.age += dt
        self.despawn_timer -= dt
        if world is not None and self.in_lava(world):
            self.count = 0
            return
        if self.pickup_delay > 0:
            self.pickup_delay = max(0.0, self.pickup_delay - dt)

        water = self.in_water(world) if world is not None else False
        flow_x, flow_y, flow_z = 0.0, 0.0, 0.0
        if water and world is not None:
            from server.fluid import get_entity_fluid_flow

            min_x = math.floor(self.pos[0] - self.radius)
            max_x = math.floor(self.pos[0] + self.radius)
            min_y = math.floor(self.pos[1])
            max_y = math.floor(self.pos[1] + self.height)
            min_z = math.floor(self.pos[2] - self.radius)
            max_z = math.floor(self.pos[2] + self.radius)
            flow_x, flow_y, flow_z = get_entity_fluid_flow(world, min_x, min_y, min_z, max_x, max_y, max_z)

        if water:
            if flow_y < 0:
                self.vel[1] = max(-6.0, self.vel[1] + flow_y * 10.0 * dt)
            else:
                self.vel[1] = min(1.5, self.vel[1] + 8.0 * dt)

            water_drag = math.exp(-3.0 * dt)
            self.vel[0] *= water_drag
            self.vel[2] *= water_drag
            if flow_x != 0.0 or flow_z != 0.0:
                self.vel[0] += flow_x * 4.5 * dt
                self.vel[2] += flow_z * 4.5 * dt
            if abs(self.vel[0]) < 0.005 and flow_x == 0.0:
                self.vel[0] = 0.0
            if abs(self.vel[2]) < 0.005 and flow_z == 0.0:
                self.vel[2] = 0.0
        else:
            # Apply gravity
            if not self.on_ground:
                self.vel[1] = max(TERMINAL_VELOCITY, self.vel[1] - GRAVITY * dt)

            # Friction
            if self.on_ground:
                friction = math.exp(-12.0 * dt)
                self.vel[0] *= friction
                self.vel[2] *= friction
                if abs(self.vel[0]) < 0.01:
                    self.vel[0] = 0.0
                if abs(self.vel[2]) < 0.01:
                    self.vel[2] = 0.0
            else:
                air_drag = math.exp(-1.5 * dt)
                self.vel[0] *= air_drag
                self.vel[2] *= air_drag

        # Move with collision against world
        if world is not None:
            self._move(dt, world)
            if self.on_ground and hasattr(world, "notify_neighbors_falling"):
                by = math.floor(self.pos[1] - 0.05)
                bx = math.floor(self.pos[0])
                bz = math.floor(self.pos[2])
                world.notify_neighbors_falling(bx, by, bz)
        else:
            self.pos[0] += self.vel[0] * dt
            self.pos[1] += self.vel[1] * dt
            self.pos[2] += self.vel[2] * dt

    def _move(self, dt, world):
        # Y movement
        dy = self.vel[1] * dt
        if dy != 0:
            new_y = self.pos[1] + dy
            if dy < 0:
                # Falling down
                check_y = math.floor(new_y)
                min_x = math.floor(self.pos[0] - self.radius)
                max_x = math.floor(self.pos[0] + self.radius)
                min_z = math.floor(self.pos[2] - self.radius)
                max_z = math.floor(self.pos[2] + self.radius)
                hit = False
                highest_y = None
                for x in range(min_x, max_x + 1):
                    for z in range(min_z, max_z + 1):
                        for cy in (check_y, check_y + 1):
                            boxes = (
                                world.get_collision_boxes(x, cy, z)
                                if _has_collision_boxes(world)
                                else (
                                    [(float(x), float(cy), float(z), float(x + 1), float(cy + 1), float(z + 1))]
                                    if world.is_solid(x, cy, z)
                                    else []
                                )
                            )
                            for bx0, by0, bz0, bx1, by1, bz1 in boxes:
                                if new_y < by1 and self.pos[1] >= by0 - 1e-4:
                                    hit = True
                                    if highest_y is None or by1 > highest_y:
                                        highest_y = by1
                if hit and highest_y is not None:
                    self.pos[1] = highest_y
                    self.vel[1] = 0.0
                    self.on_ground = True
                else:
                    self.pos[1] = new_y
                    self.on_ground = False
            else:
                # Rising up
                check_y = math.floor(new_y + self.height)
                min_x = math.floor(self.pos[0] - self.radius)
                max_x = math.floor(self.pos[0] + self.radius)
                min_z = math.floor(self.pos[2] - self.radius)
                max_z = math.floor(self.pos[2] + self.radius)
                hit = False
                lowest_y = None
                for x in range(min_x, max_x + 1):
                    for z in range(min_z, max_z + 1):
                        for cy in (check_y, check_y + 1):
                            boxes = (
                                world.get_collision_boxes(x, cy, z)
                                if _has_collision_boxes(world)
                                else (
                                    [(float(x), float(cy), float(z), float(x + 1), float(cy + 1), float(z + 1))]
                                    if world.is_solid(x, cy, z)
                                    else []
                                )
                            )
                            for bx0, by0, bz0, bx1, by1, bz1 in boxes:
                                if (new_y + self.height) > by0 and (self.pos[1] + self.height) <= by1 + 1e-4:
                                    hit = True
                                    if lowest_y is None or by0 < lowest_y:
                                        lowest_y = by0
                if hit and lowest_y is not None:
                    self.pos[1] = lowest_y - self.height - 1e-4
                    self.vel[1] = 0.0
                else:
                    self.pos[1] = new_y
                    self.on_ground = False
        else:
            # Check if ground underneath is still solid
            if _has_box_collision(world):
                self.on_ground = world.collides_box(
                    self.pos[0] - self.radius,
                    self.pos[1] - 0.05,
                    self.pos[2] - self.radius,
                    self.pos[0] + self.radius,
                    self.pos[1],
                    self.pos[2] + self.radius,
                )
            else:
                check_y = math.floor(self.pos[1] - 0.05)
                min_x = math.floor(self.pos[0] - self.radius)
                max_x = math.floor(self.pos[0] + self.radius)
                min_z = math.floor(self.pos[2] - self.radius)
                max_z = math.floor(self.pos[2] + self.radius)
                has_ground = False
                for x in range(min_x, max_x + 1):
                    for z in range(min_z, max_z + 1):
                        if world.is_solid(x, check_y, z):
                            has_ground = True
                            break
                    if has_ground:
                        break
                self.on_ground = has_ground

        # X movement
        dx = self.vel[0] * dt
        if dx != 0:
            new_x = self.pos[0] + dx
            if _has_box_collision(world):
                hit = world.collides_box(
                    new_x - self.radius,
                    self.pos[1],
                    self.pos[2] - self.radius,
                    new_x + self.radius,
                    self.pos[1] + self.height,
                    self.pos[2] + self.radius,
                )
            else:
                check_x = math.floor(new_x + math.copysign(self.radius, dx))
                min_y = math.floor(self.pos[1])
                max_y = math.floor(self.pos[1] + self.height)
                min_z = math.floor(self.pos[2] - self.radius)
                max_z = math.floor(self.pos[2] + self.radius)
                hit = False
                for y in range(min_y, max_y + 1):
                    for z in range(min_z, max_z + 1):
                        if world.is_solid(check_x, y, z):
                            hit = True
                            break
                    if hit:
                        break
            if hit:
                self.vel[0] = 0.0
            else:
                self.pos[0] = new_x

        # Z movement
        dz = self.vel[2] * dt
        if dz != 0:
            new_z = self.pos[2] + dz
            if _has_box_collision(world):
                hit = world.collides_box(
                    self.pos[0] - self.radius,
                    self.pos[1],
                    new_z - self.radius,
                    self.pos[0] + self.radius,
                    self.pos[1] + self.height,
                    new_z + self.radius,
                )
            else:
                check_z = math.floor(new_z + math.copysign(self.radius, dz))
                min_y = math.floor(self.pos[1])
                max_y = math.floor(self.pos[1] + self.height)
                min_x = math.floor(self.pos[0] - self.radius)
                max_x = math.floor(self.pos[0] + self.radius)
                hit = False
                for y in range(min_y, max_y + 1):
                    for x in range(min_x, max_x + 1):
                        if world.is_solid(x, y, check_z):
                            hit = True
                            break
                    if hit:
                        break
            if hit:
                self.vel[2] = 0.0
            else:
                self.pos[2] = new_z

    def try_merge(self, other):
        from server.items import stack_limit

        if self.item != other.item or self.id == other.id or other.count <= 0:
            return False
        limit = stack_limit(self.item)
        if self.count >= limit:
            return False
        dist_sq = (
            (self.pos[0] - other.pos[0]) ** 2
            + (self.pos[1] - other.pos[1]) ** 2
            + (self.pos[2] - other.pos[2]) ** 2
        )
        if dist_sq < 0.65 * 0.65:
            transfer = min(limit - self.count, other.count)
            self.count += transfer
            other.count -= transfer
            self.despawn_timer = max(self.despawn_timer, other.despawn_timer)
            return True
        return False

    def to_dict(self):
        d = {
            "id": self.id,
            "item": self.item,
            "count": self.count,
            "pos": [round(v, 4) for v in self.pos],
            "vel": [round(v, 4) for v in self.vel],
            "despawn_timer": round(self.despawn_timer, 2),
            "pickup_delay": round(self.pickup_delay, 2),
        }
        if self.damage:
            d["damage"] = self.damage
        return d

    @classmethod
    def from_dict(cls, data):
        return cls(
            item=data["item"],
            count=data.get("count", 1),
            pos=data.get("pos"),
            vel=data.get("vel"),
            despawn_timer=data.get("despawn_timer", DESPAWN_TIME),
            pickup_delay=data.get("pickup_delay", 0.0),
            entity_id=data.get("id"),
            damage=data.get("damage", 0),
        )


class FallingBlockEntity:
    def __init__(
        self,
        block_id,
        pos=None,
        vel=None,
        time_falling=0.0,
        drop_on_fail=True,
        entity_id=None,
    ):
        if entity_id is None:
            self.id = ItemEntity._next_id
            ItemEntity._next_id += 1
        else:
            self.id = int(entity_id)
            if self.id >= ItemEntity._next_id:
                ItemEntity._next_id = self.id + 1

        self.block_id = str(block_id)
        self.item = ""
        # Position is center of block horizontally, bottom of block vertically
        self.pos = list(pos) if pos is not None else [0.5, 0.0, 0.5]
        self.vel = list(vel) if vel is not None else [0.0, 0.0, 0.0]
        self.time_falling = float(time_falling)
        self.drop_on_fail = bool(drop_on_fail)
        self.alive = True
        self.count = 1
        self.pickup_delay = 999999.0
        self.despawn_timer = 60.0

    @property
    def is_falling_block(self):
        return True

    def update(self, dt, world=None):
        if not self.alive:
            return

        self.time_falling += dt
        self.despawn_timer -= dt
        if self.despawn_timer <= 0:
            self.alive = False
            return

        # Acceleration downwards
        self.vel[1] = max(TERMINAL_VELOCITY, self.vel[1] - GRAVITY * dt)

        # Move vertically
        dy = self.vel[1] * dt
        new_y = self.pos[1] + dy

        if world is None:
            self.pos[1] = new_y
            return

        bx = math.floor(self.pos[0])
        bz = math.floor(self.pos[2])

        # Check landing:
        target_y = math.floor(new_y)
        if target_y <= 0:
            place_y = max(1, target_y)
            self._land(world, bx, place_y, bz)
            return

        if world.is_solid(bx, target_y, bz):
            place_y = target_y + 1
            self._land(world, bx, place_y, bz)
        else:
            self.pos[1] = new_y

    def _land(self, world, bx, by, bz):
        from server.blocks import BLOCKS

        self.alive = False
        if by <= 0 or by >= 16 * 16:
            return
        # A non-simulating world (multiplayer client) must not write the landed
        # block itself: the server owns placement and broadcasts the landing as
        # a block_change. Writing here would create phantom blocks.
        if not getattr(world, "simulate_blocks", True):
            return

        cur_id = world.get_block(bx, by, bz)
        cur_block = BLOCKS.get(cur_id)

        # If landing spot is air, fluid, or non-solid, place block here
        if cur_id in ("", "air", None) or (cur_block is not None and not cur_block.solid):
            world.set_block(bx, by, bz, self.block_id)
        else:
            above_id = world.get_block(bx, by + 1, bz)
            above_block = BLOCKS.get(above_id)
            if above_id in ("", "air", None) or (above_block is not None and not above_block.solid):
                world.set_block(bx, by + 1, bz, self.block_id)
            elif self.drop_on_fail:
                world.spawn_item(self.block_id, 1, pos=[bx + 0.5, by + 0.5, bz + 0.5])

    def to_dict(self):
        return {
            "type": "falling_block",
            "id": self.id,
            "block": self.block_id,
            "pos": [round(v, 4) for v in self.pos],
            "vel": [round(v, 4) for v in self.vel],
            "time": round(self.time_falling, 2),
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            block_id=data.get("block", data.get("item", "sand")),
            pos=data.get("pos"),
            vel=data.get("vel"),
            time_falling=data.get("time", 0.0),
            entity_id=data.get("id"),
        )


class Mob:
    """Base class for living mobs."""

    def __init__(
        self,
        mob_type="pig",
        pos=None,
        vel=None,
        yaw=0.0,
        pitch=0.0,
        health=10.0,
        max_health=10.0,
        entity_id=None,
        uuid_val=None,
    ):
        if entity_id is None:
            self.id = ItemEntity._next_id
            ItemEntity._next_id += 1
        else:
            self.id = int(entity_id)
            if self.id >= ItemEntity._next_id:
                ItemEntity._next_id = self.id + 1

        self.mob_type = str(mob_type)
        self.type = self.mob_type
        if uuid_val is None:
            self.uuid = f"{self.mob_type}:{uuid.uuid4()}"
        else:
            self.uuid = str(uuid_val)
        self.pos = list(pos) if pos is not None else [0.5, 0.0, 0.5]
        self.vel = list(vel) if vel is not None else [0.0, 0.0, 0.0]
        self.yaw = float(yaw)
        self.pitch = float(pitch)
        self.target_yaw = self.yaw
        self.health = float(health)
        self.max_health = float(max_health)
        self.hurt_time = 0.0
        self.fire_kind = ""
        self.sun_burn = 0.0
        self.sun_death = False
        self.panic_timer = 0.0
        self.panic_source = None
        self.desired_speed = 0.0
        self.walk_speed = 1.2
        self.run_speed = 2.8
        self.walk_time = 0.0
        self.idle_time = 0.0
        self.radius = 0.45
        self.height = 0.9
        self.adult_radius = self.radius
        self.adult_height = self.height
        self.age = 0.0
        self.love_time = 0.0
        self.grow_time = 1200.0
        self.love_duration = 30.0
        self.breed_cooldown = 300.0
        self.breed_food = ()
        self.baby_count = (1, 1)
        self.alive = True
        self.on_ground = False
        self.is_remote = False
        self.target_pos = None
        self.target_yaw = self.yaw
        self.target_pitch = self.pitch
        self.count = 1
        self.despawn_timer = 999999.0
        self.loot_table = f"entities/{mob_type}"
        self.goals = None
        self.can_fly = False
        self.fly_height = 1.6
        self.fly_target_y = None
        self.aggro = None
        self.bound_time = 0.0
        self.bound_kind = ""
        self.carried_by = None
        self.prey = None
        self.relations = {}
        self.appetite = 16.0
        self.player_feed_rest = 0.0
        self.nest_pos = None
        self.arcana = None
        self.max_arcana = None
        from server.effects import EffectSet
        from server.attributes import AttributeSet, empty_equipment

        self.effects = EffectSet()
        self.attributes = AttributeSet()
        self.equipment = empty_equipment()

    @property
    def is_mob(self):
        return True

    @property
    def is_baby(self):
        return self.age < 0.0

    def accepts_food(self, item_id):
        if not self.breed_food or not item_id:
            return False
        from server.tags import matches_ingredient

        return any(matches_ingredient(pattern, item_id) for pattern in self.breed_food)

    def feed(self, item_id):
        """Offer food. Returns ``love``, ``grow``, or ``\"\"`` when nothing is eaten."""
        if not self.alive or not self.accepts_food(item_id):
            return ""
        if self.is_baby:
            remaining = -self.age
            self.age += remaining * 0.1
            if self.age >= 0.0:
                self.grow_up()
            return "grow"
        if self.love_time > 0.0 or self.age > 0.0:
            return ""
        self.love_time = float(self.love_duration)
        return "love"

    def make_baby(self):
        self.age = -float(self.grow_time)
        self.love_time = 0.0
        self._apply_growth_size()

    def grow_up(self):
        self.age = 0.0
        self.love_time = 0.0
        self._apply_growth_size()

    def _apply_growth_size(self):
        scale = 0.5 if self.is_baby else 1.0
        if getattr(self, "attributes", None) is not None and self.attributes.has("scale"):
            scale *= self.attributes.get("scale", 1.0)
        self.radius = self.adult_radius * scale
        self.height = self.adult_height * scale

    def _tick_breeding(self, dt):
        if self.love_time > 0.0:
            self.love_time = max(0.0, self.love_time - dt)
        if self.age < 0.0:
            self.age = min(0.0, self.age + dt)
            if self.age >= 0.0:
                self.grow_up()
        elif self.age > 0.0:
            self.age = max(0.0, self.age - dt)

    def restore_breeding(self, data):
        self.age = float(data.get("age", 0.0) or 0.0)
        self.love_time = float(data.get("love", data.get("love_time", 0.0)) or 0.0)
        self.restore_instance(data)
        self._apply_growth_size()

    def restore_instance(self, data):
        from server.attributes import AttributeSet, equipment_from_mapping

        data = data or {}
        self.attributes = AttributeSet.from_mapping(data.get("attributes"))
        self.equipment = equipment_from_mapping(data.get("equipment"))
        if self.attributes.values:
            self.apply_attributes()
        if data.get("max_health") is not None:
            try:
                self.max_health = float(data.get("max_health"))
            except (TypeError, ValueError):
                pass
        if data.get("health") is not None:
            try:
                self.health = min(float(data.get("health")), self.max_health)
            except (TypeError, ValueError):
                pass
        from server.arcana import restore_arcana

        restore_arcana(self, data)
        if isinstance(data.get("relations"), dict):
            self.relations = {str(key): int(value) for key, value in data["relations"].items()}
        if data.get("appetite") is not None:
            try:
                self.appetite = float(data.get("appetite"))
            except (TypeError, ValueError):
                pass
        if data.get("player_feed_rest") is not None:
            try:
                self.player_feed_rest = max(0.0, float(data.get("player_feed_rest")))
            except (TypeError, ValueError):
                pass
        nest = data.get("nest")
        if isinstance(nest, (list, tuple)) and len(nest) >= 3:
            self.nest_pos = [float(nest[0]), float(nest[1]), float(nest[2])]

    def apply_attributes(self):
        attrs = getattr(self, "attributes", None)
        if attrs is None:
            return
        if attrs.has("max_health"):
            full = abs(self.health - self.max_health) < 1e-6
            self.max_health = max(1.0, attrs.get("max_health", self.max_health))
            if full:
                self.health = self.max_health
            else:
                self.health = min(self.health, self.max_health)
        if attrs.has("walk_speed"):
            self.walk_speed = max(0.05, attrs.get("walk_speed", self.walk_speed))
        if attrs.has("run_speed"):
            self.run_speed = max(0.05, attrs.get("run_speed", self.run_speed))
        self._apply_growth_size()

    def roll_instance(self):
        """Give this UUID a small unique spread of stats and maybe a held item."""
        import hashlib
        import random

        from server.attributes import AttributeSet
        from server.stacks import make_stack

        if getattr(self, "attributes", None) is None:
            self.attributes = AttributeSet()
        seed = int(hashlib.sha1(str(self.uuid).encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(seed)
        self.attributes.set("max_health", round(self.max_health * rng.uniform(0.92, 1.10), 2))
        self.attributes.set("walk_speed", round(self.walk_speed * rng.uniform(0.94, 1.06), 4))
        self.attributes.set("run_speed", round(self.run_speed * rng.uniform(0.94, 1.06), 4))
        self.attributes.set("scale", round(rng.uniform(0.96, 1.05), 4))
        kind = str(self.mob_type)
        if kind in ("skeleton", "desert_skeleton"):
            self.equipment["mainhand"] = make_stack("wood_bow", 1)
        elif kind in ("zombie", "desert_zombie"):
            roll = rng.random()
            if roll < 0.12:
                self.equipment["mainhand"] = make_stack("iron_sword", 1)
            elif roll < 0.28:
                self.equipment["mainhand"] = make_stack("stone_sword", 1)
        self.apply_attributes()

    def ensure_instance(self):
        attrs = getattr(self, "attributes", None)
        if attrs is None or not attrs.values:
            self.roll_instance()
        else:
            self.apply_attributes()

    @property
    def held_item(self):
        from server.stacks import stack_id

        gear = getattr(self, "equipment", None) or {}
        return stack_id(gear.get("mainhand"))

    @held_item.setter
    def held_item(self, item_id):
        from server.attributes import empty_equipment
        from server.stacks import empty_stack, make_stack

        if getattr(self, "equipment", None) is None:
            self.equipment = empty_equipment()
        if not item_id:
            self.equipment["mainhand"] = empty_stack()
        else:
            self.equipment["mainhand"] = make_stack(str(item_id), 1)

    def bind(self, duration, kind="silk"):
        self.bound_time = max(float(getattr(self, "bound_time", 0.0) or 0.0), float(duration))
        self.bound_kind = str(kind or "silk")
        self.vel = [0.0, 0.0, 0.0]
        self.desired_speed = 0.0

    def is_bound(self):
        return float(getattr(self, "bound_time", 0.0) or 0.0) > 0.0 or getattr(self, "carried_by", None) is not None

    def _tick_bind(self, dt):
        carrier = getattr(self, "carried_by", None)
        if carrier is not None:
            if not getattr(carrier, "alive", True) or getattr(carrier, "dead", False):
                self.carried_by = None
                self.bound_time = 0.0
                self.bound_kind = ""
            else:
                from server.silkin import prey_hold_pos

                self.pos = prey_hold_pos(carrier, getattr(self, "bound_kind", ""))
                self.vel = [0.0, 0.0, 0.0]
                self.desired_speed = 0.0
                return True
        remaining = float(getattr(self, "bound_time", 0.0) or 0.0)
        if remaining > 0.0:
            self.bound_time = max(0.0, remaining - max(0.0, float(dt)))
            if self.bound_time <= 0.0:
                self.bound_kind = ""
            else:
                self.vel = [0.0, 0.0, 0.0]
                self.desired_speed = 0.0
                return True
        return False

    def in_panic(self):
        return self.panic_timer > 0

    def set_health(self, value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = self.max_health
        self.health = max(0.0, min(float(self.max_health), value))
        if self.health <= 0.0:
            self.alive = False
        return self.health

    def take_damage(self, amount, attacker=None, knockback_dir=None, world=None):
        if self.hurt_time > 0 or not self.alive:
            return False

        self.health -= float(amount)
        self.hurt_time = 0.4
        self.panic_timer = 5.0

        if attacker is not None and hasattr(attacker, "pos"):
            self.panic_source = [attacker.pos[0], attacker.pos[1], attacker.pos[2]]
            # Creative players are not a fight. Leave any real target alone.
            if getattr(attacker, "survival", True):
                self.aggro = attacker
        elif knockback_dir is not None:
            self.panic_source = [self.pos[0] - knockback_dir[0], self.pos[1], self.pos[2] - knockback_dir[1]]

        # Apply knockback
        if knockback_dir is not None:
            kdx, kdz = knockback_dir[0], knockback_dir[1]
        elif attacker is not None and hasattr(attacker, "pos"):
            kdx = self.pos[0] - attacker.pos[0]
            kdz = self.pos[2] - attacker.pos[2]
        else:
            kdx = random.uniform(-1, 1)
            kdz = random.uniform(-1, 1)

        klen = math.hypot(kdx, kdz) or 1.0
        self.vel[0] = (kdx / klen) * 5.5
        self.vel[2] = (kdz / klen) * 5.5
        self.vel[1] = 4.0
        self.on_ground = False

        if self.health <= 0:
            self.health = 0.0
            self.alive = False
            self.on_death(world=world, killer=attacker)

        return True

    def _undead_burns_in_sun(self):
        from server.arcana import is_undead

        return is_undead(self)

    def _sun_exposed(self, world):
        if world is None or getattr(world, "is_night", None) is None:
            return False
        if world.is_night():
            return False
        if hasattr(world, "get_sky_light_level") and world.get_sky_light_level() < 11.0:
            return False
        if self.in_water(world):
            return False
        from server.stacks import stack_id

        head = (getattr(self, "equipment", None) or {}).get("head")
        if stack_id(head):
            return False
        x = int(math.floor(self.pos[0]))
        y = int(math.floor(self.pos[1] + self.height * 0.85))
        z = int(math.floor(self.pos[2]))
        return _column_sees_sky(world, x, y, z)

    def _tick_sun_burn(self, dt, world):
        """Zombies and skeletons catch fire in open daylight and leave no loot."""
        if not self.alive or not self._undead_burns_in_sun():
            self.sun_burn = 0.0
            return
        if not self._sun_exposed(world):
            self.sun_burn = 0.0
            return
        self.fire_kind = "fire"
        self.sun_burn = float(getattr(self, "sun_burn", 0.0) or 0.0) + max(0.0, float(dt))
        if self.sun_burn < 1.0:
            return
        self.sun_burn -= 1.0
        self.health = max(0.0, float(self.health) - 1.0)
        self.hurt_time = max(float(self.hurt_time), 0.4)
        if self.health > 0.0:
            return
        self.alive = False
        self.sun_death = True
        self.on_death(world=world, killer=None)

    def on_death(self, world=None, killer=None):
        if getattr(self, "sun_death", False):
            return
        if world is not None and self.loot_table:
            from server.loot import get_mob_drops

            drops = get_mob_drops(self, killer=killer)
            for drop_id, count in drops:
                if count > 0:
                    world.spawn_item(
                        drop_id,
                        count=count,
                        pos=[self.pos[0], self.pos[1] + 0.3, self.pos[2]],
                    )
        self._drop_equipment(world)

    def _drop_equipment(self, world):
        if world is None or not hasattr(world, "spawn_item"):
            return
        from server.stacks import stack_count, stack_id

        chance = float(getattr(self, "equipment_drop_chance", EQUIPMENT_DROP_CHANCE))
        gear = getattr(self, "equipment", None) or {}
        rng = random.Random()
        for stack in gear.values():
            item_id = stack_id(stack)
            count = stack_count(stack)
            if not item_id or count <= 0:
                continue
            if chance < 1.0 and rng.random() >= chance:
                continue
            world.spawn_item(
                item_id,
                count=count,
                pos=[self.pos[0], self.pos[1] + 0.3, self.pos[2]],
            )

    def collides_blocks(self, px, py, pz, world=None):
        world = world if world is not None else getattr(self, "world", None)
        if world is None:
            return False
        if _has_box_collision(world):
            return world.collides_box(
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
        blocks = getattr(world, "blocks_movement", world.is_solid)
        for y in range(min_y, max_y + 1):
            for z in range(min_z, max_z + 1):
                for x in range(min_x, max_x + 1):
                    if blocks(x, y, z):
                        return True
        return False

    def collides_at(self, px, py, pz, world, bodies=True):
        if self.collides_blocks(px, py, pz, world):
            return True
        if not bodies:
            return False
        from server.collision import hits_body

        return hits_body(self, px, py, pz, world)

    def is_touching_cactus(self, world=None, margin=0.05):
        w = world or getattr(self, "world", None)
        if w is None:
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
                        blk = w.get_block(x, y, z)
                    except Exception:
                        continue
                    if blk == "cactus":
                        return True
        return False

    def _axis_blocked(self, axis, value, world):
        x, y, z = self.pos
        if axis == 0:
            x = value
        elif axis == 1:
            y = value
        else:
            z = value
        return self.collides_at(x, y, z, world)

    def sweep(self, axis, delta, world):
        if delta == 0 or world is None:
            return False
        max_step = 0.35
        left = delta
        while abs(left) > 1e-8:
            step = math.copysign(min(abs(left), max_step), left)
            start = self.pos[axis]
            if not self._axis_blocked(axis, start + step, world):
                self.pos[axis] = start + step
                left -= step
                continue
            lo = 0.0
            hi = step
            for _ in range(12):
                mid = (lo + hi) * 0.5
                if self._axis_blocked(axis, start + mid, world):
                    hi = mid
                else:
                    lo = mid
            self.pos[axis] = start + lo - math.copysign(1e-4, step)
            self.vel[axis] = 0.0
            return True
        return False

    def _climb(self, start_x, start_y, start_z, dx, dz, world, lift):
        self.pos[1] = start_y + lift
        if self.collides_at(*self.pos, world):
            self.pos[0], self.pos[1], self.pos[2] = start_x, start_y, start_z
            return False
        self.sweep(0, dx, world)
        self.sweep(2, dz, world)
        moved = math.hypot(self.pos[0] - start_x, self.pos[2] - start_z)
        if moved < max(0.02, math.hypot(dx, dz) * 0.35):
            self.pos[0], self.pos[1], self.pos[2] = start_x, start_y, start_z
            return False
        self.sweep(1, -(lift + 0.05), world)
        # Back on the floor we started from means the move did not climb.
        # Snow on that same floor only raises the feet a little, and that still counts.
        if self.pos[1] < start_y + 0.05:
            self.pos[0], self.pos[1], self.pos[2] = start_x, start_y, start_z
            return False
        return True

    def step_up(self, dx, dz, world):
        if world is None:
            return False
        start_x, start_y, start_z = self.pos
        if self._climb(start_x, start_y, start_z, dx, dz, world, 1.05):
            return True
        from server.snow import snow_rise

        extra = snow_rise(world, start_x, start_y + 1.05, start_z, dx, dz, self.radius)
        if extra <= 1e-4:
            return False
        return self._climb(start_x, start_y, start_z, dx, dz, world, 1.05 + extra)

    def move_horizontal(self, dx, dz, world, avoid_hazards=False):
        if world is None:
            self.pos[0] += dx
            self.pos[2] += dz
            return
        start_x, start_y, start_z = self.pos

        if avoid_hazards and self.on_ground and self.hurt_time <= 0 and not self.in_water(world) and not getattr(self, "can_climb", False):
            from server.ai import is_position_hazardous

            # Look slightly ahead along the movement vector so the mob stops before stepping into water or off a >4 block cliff
            dist = math.hypot(dx, dz)
            if dist > 1e-6:
                ux, uz = dx / dist, dz / dist
                check_x = start_x + dx + ux * self.radius
                check_z = start_z + dz + uz * self.radius
                if is_position_hazardous(world, check_x, start_y, check_z, max_fall=4, already_in_water=False) or is_position_hazardous(
                    world, start_x + dx, start_y, start_z + dz, max_fall=4, already_in_water=False
                ):
                    self.vel[0] = 0.0
                    self.vel[2] = 0.0
                    self.desired_speed = 0.0
                    return

        hit_x = self.sweep(0, dx, world)
        hit_z = self.sweep(2, dz, world)
        if not hit_x and not hit_z:
            return
        moved = math.hypot(self.pos[0] - start_x, self.pos[2] - start_z)
        want = math.hypot(dx, dz)
        if want < 1e-6 or moved > want * 0.85:
            return
        self.pos[0], self.pos[1], self.pos[2] = start_x, start_y, start_z
        if not self.step_up(dx, dz, world):
            self.sweep(0, dx, world)
            self.sweep(2, dz, world)

    def _hover_floor(self, world):
        """The ground under a flying mob, or its own feet when the drop is deep."""
        if world is None:
            return self.pos[1]
        bx = math.floor(self.pos[0])
        bz = math.floor(self.pos[2])
        start = math.floor(self.pos[1])
        for drop in range(0, 12):
            gy = start - drop
            if gy < 0:
                break
            if world.is_solid(bx, gy, bz):
                return float(gy + 1)
        return self.pos[1]

    def in_water(self, world):
        if world is None:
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
                    if is_water(world.get_block(x, y, z)):
                        return True
        return False

    def in_lava(self, world):
        if world is None:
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
                    if is_lava(world.get_block(x, y, z)):
                        return True
        return False

    def update(self, dt, world=None):
        if not self.alive:
            return
        if world is not None:
            self.world = world

        dt = min(dt, 0.05)
        if self.hurt_time > 0:
            self.hurt_time = max(0.0, self.hurt_time - dt)
        if self.panic_timer > 0:
            self.panic_timer = max(0.0, self.panic_timer - dt)
        if getattr(self, "regrow_cooldown", 0.0) > 0:
            self.regrow_cooldown = max(0.0, self.regrow_cooldown - dt)

        if not getattr(self, "is_remote", False):
            self._tick_breeding(dt)

        if self._tick_bind(dt):
            self._tick_sun_burn(dt, world)
            return

        if getattr(self, "is_remote", False):
            target_pos = getattr(self, "target_pos", None)
            if target_pos is not None:
                dx = target_pos[0] - self.pos[0]
                dy = target_pos[1] - self.pos[1]
                dz = target_pos[2] - self.pos[2]
                dist_sq = dx * dx + dy * dy + dz * dz
                if dist_sq > 9.0:
                    self.pos[0] = target_pos[0]
                    self.pos[1] = target_pos[1]
                    self.pos[2] = target_pos[2]
                elif dist_sq > 1e-6:
                    blend = min(1.0, 15.0 * dt)
                    self.pos[0] += dx * blend
                    self.pos[1] += dy * blend
                    self.pos[2] += dz * blend
                else:
                    self.pos[0] = target_pos[0]
                    self.pos[1] = target_pos[1]
                    self.pos[2] = target_pos[2]

            target_yaw = getattr(self, "target_yaw", None)
            if target_yaw is not None:
                yaw_diff = (target_yaw - self.yaw + math.pi) % (2 * math.pi) - math.pi
                self.yaw += yaw_diff * min(1.0, 15.0 * dt)

            target_pitch = getattr(self, "target_pitch", None)
            if target_pitch is not None:
                self.pitch += (target_pitch - self.pitch) * min(1.0, 15.0 * dt)

            hspeed = math.hypot(self.vel[0], self.vel[2])
            if hspeed > 0.05:
                self.walk_time += dt * hspeed * 2.5
            return

        # Tick AI goals
        if self.goals is not None:
            self.goals.tick(dt)
        from server.silkin import regen_arcana

        regen_arcana(self, dt)
        if str(getattr(self, "mob_type", "") or "") == "silkin":
            from server.silkin import claim_nest, update_tail

            claim_nest(self, world)
            update_tail(self, world)
            appetite = float(getattr(self, "appetite", 16.0) or 0.0)
            self.appetite = min(20.0, appetite + 0.15 * dt)
            rest = float(getattr(self, "stash_rest", 0.0) or 0.0)
            if rest > 0.0:
                self.stash_rest = max(0.0, rest - dt)
            fed_rest = float(getattr(self, "player_feed_rest", 0.0) or 0.0)
            if fed_rest > 0.0:
                self.player_feed_rest = max(0.0, fed_rest - dt)
            cocoon_wait = float(getattr(self, "_cocoon_upgrade_wait", 0.0) or 0.0)
            if cocoon_wait > 0.0:
                self._cocoon_upgrade_wait = max(0.0, cocoon_wait - dt)

        # Smooth yaw turning towards target_yaw
        yaw_diff = (self.target_yaw - self.yaw + math.pi) % (2 * math.pi) - math.pi
        turn_speed = 6.0 if self.in_panic() else 3.5
        self.yaw += max(-turn_speed * dt, min(turn_speed * dt, yaw_diff))

        water = self.in_water(world) if world else False
        flow_x, flow_y, flow_z = 0.0, 0.0, 0.0
        if water and world is not None:
            from server.fluid import get_entity_fluid_flow

            min_x = math.floor(self.pos[0] - self.radius)
            max_x = math.floor(self.pos[0] + self.radius - 1e-6)
            min_y = math.floor(self.pos[1])
            max_y = math.floor(self.pos[1] + self.height - 1e-4)
            min_z = math.floor(self.pos[2] - self.radius)
            max_z = math.floor(self.pos[2] + self.radius - 1e-6)
            flow_x, flow_y, flow_z = get_entity_fluid_flow(world, min_x, min_y, min_z, max_x, max_y, max_z)

        # Desired horizontal movement
        if self.desired_speed > 0:
            fx = -math.sin(self.yaw)
            fz = -math.cos(self.yaw)
            want_vx = fx * self.desired_speed
            want_vz = fz * self.desired_speed
            blend = min(1.0, 10.0 * dt) if (self.on_ground and not water) else min(1.0, 3.0 * dt)
            self.vel[0] += (want_vx - self.vel[0]) * blend
            self.vel[2] += (want_vz - self.vel[2]) * blend
        elif not water:
            friction = math.exp(-10.0 * dt) if self.on_ground else math.exp(-1.5 * dt)
            self.vel[0] *= friction
            self.vel[2] *= friction
            if abs(self.vel[0]) < 0.01:
                self.vel[0] = 0.0
            if abs(self.vel[2]) < 0.01:
                self.vel[2] = 0.0

        # Gravity / Buoyancy
        if water:
            if flow_y < 0:
                self.vel[1] = max(-6.0, self.vel[1] + flow_y * 12.0 * dt)
            else:
                self.vel[1] = min(self.vel[1] + 10.0 * dt, 2.0)
            self.vel[0] *= math.exp(-4.0 * dt)
            self.vel[2] *= math.exp(-4.0 * dt)
            if flow_x != 0.0 or flow_z != 0.0:
                self.vel[0] += flow_x * 4.5 * dt
                self.vel[2] += flow_z * 4.5 * dt
            if abs(self.vel[0]) < 0.01 and flow_x == 0.0:
                self.vel[0] = 0.0
            if abs(self.vel[2]) < 0.01 and flow_z == 0.0:
                self.vel[2] = 0.0
        elif getattr(self, "can_fly", False):
            goal_y = getattr(self, "fly_target_y", None)
            if goal_y is None:
                goal_y = self._hover_floor(world) + float(getattr(self, "fly_height", 1.6))
            self.vel[1] = max(-3.0, min(3.0, (goal_y - self.pos[1]) * 3.0))
            climb = float(goal_y) - self.pos[1]
            self.pitch = max(-0.6, min(0.6, climb * 0.35))
            self.target_pitch = self.pitch
        else:
            self.vel[1] = max(TERMINAL_VELOCITY, self.vel[1] - GRAVITY * dt)

        # Collision & movement
        if world is not None:
            # Horizontal move
            dx = self.vel[0] * dt
            dz = self.vel[2] * dt
            if dx != 0 or dz != 0:
                self.move_horizontal(dx, dz, world, avoid_hazards=True)

            # Vertical move
            dy = self.vel[1] * dt
            if dy != 0:
                hit_y = self.sweep(1, dy, world)
                if hit_y:
                    if dy < 0:
                        self.on_ground = True
                        self.vel[1] = 0.0
                    else:
                        self.vel[1] = 0.0
                else:
                    self.on_ground = False
            else:
                self.on_ground = self.collides_at(self.pos[0], self.pos[1] - 0.05, self.pos[2], world)
        else:
            self.pos[0] += self.vel[0] * dt
            self.pos[1] += self.vel[1] * dt
            self.pos[2] += self.vel[2] * dt

        from server.collision import separate_from_bodies

        separate_from_bodies(self, world)

        # Walk animation tracking. Fliers keep flapping while they climb, dive, or hover.
        hspeed = math.hypot(self.vel[0], self.vel[2])
        if getattr(self, "can_fly", False):
            speed = max(0.55, math.hypot(self.vel[0], self.vel[1], self.vel[2]))
            self.walk_time += dt * speed * 2.5
        elif self.on_ground and hspeed > 0.05:
            self.walk_time += dt * hspeed * 2.5

        # Cactus contact damage
        if world is not None and self.is_touching_cactus(world):
            self.take_damage(1.0, world=world)

        self.fire_kind = ""
        if world is not None:
            from server.fire import body_flame

            self.fire_kind = body_flame(world, self.pos, self.radius, self.height)
        if self.fire_kind:
            from server.damage import get_damage_type

            burn = get_damage_type("lava")
            self.take_damage(burn.damage if burn is not None else 4.0, world=world)

        self._tick_sun_burn(dt, world)

        # Void despawn
        if self.pos[1] < -32.0:
            self.alive = False

    def to_dict(self):
        from server.attributes import equipment_to_mapping

        data = {
            "type": self.mob_type,
            "id": self.id,
            "uuid": self.uuid,
            "pos": [round(v, 4) for v in self.pos],
            "vel": [round(v, 4) for v in self.vel],
            "yaw": round(self.yaw, 4),
            "pitch": round(self.pitch, 4),
            "health": round(self.health, 2),
            "max_health": round(self.max_health, 2),
            "hurt_time": round(self.hurt_time, 2),
            "age": round(self.age, 2),
            "love": round(self.love_time, 2),
        }
        attrs = getattr(self, "attributes", None)
        if attrs is not None and attrs.values:
            data["attributes"] = attrs.to_mapping()
        gear = equipment_to_mapping(getattr(self, "equipment", None))
        if gear:
            data["equipment"] = gear
        if getattr(self, "max_arcana", None) is not None:
            data["arcana"] = round(float(getattr(self, "arcana", 0.0) or 0.0), 2)
            data["max_arcana"] = round(float(self.max_arcana), 2)
        relations = getattr(self, "relations", None)
        if relations:
            data["relations"] = {str(key): int(value) for key, value in relations.items()}
        if getattr(self, "appetite", None) is not None and str(self.mob_type) == "silkin":
            data["appetite"] = round(float(self.appetite), 2)
            fed_rest = float(getattr(self, "player_feed_rest", 0.0) or 0.0)
            if fed_rest > 0.0:
                data["player_feed_rest"] = round(fed_rest, 2)
        nest = getattr(self, "nest_pos", None)
        if nest:
            data["nest"] = [round(float(v), 2) for v in nest[:3]]
        if str(self.mob_type) == "silkin":
            prey = getattr(self, "prey", None)
            data["prey"] = str(getattr(prey, "uuid", "") or getattr(prey, "id", "") or "") if prey is not None else ""
            data["prey_kind"] = str(getattr(prey, "bound_kind", "") or "") if prey is not None else ""
        return data

    @classmethod
    def from_dict(cls, data):
        mob_type = data.get("mob_type") or data.get("type", "pig")
        if mob_type == "pig":
            return Pig.from_dict(data)
        if mob_type == "cow":
            return Cow.from_dict(data)
        if mob_type == "sheep":
            return Sheep.from_dict(data)
        if mob_type == "zombie":
            return Zombie.from_dict(data)
        if mob_type == "desert_zombie":
            return DesertZombie.from_dict(data)
        if mob_type in ("spider", "arcane_arachnid"):
            return Spider.from_dict(data)
        if mob_type == "desert_spider":
            return DesertSpider.from_dict(data)
        if mob_type == "skeleton":
            return Skeleton.from_dict(data)
        if mob_type == "desert_skeleton":
            return DesertSkeleton.from_dict(data)
        mob = cls(
            mob_type=mob_type,
            pos=data.get("pos"),
            vel=data.get("vel"),
            yaw=data.get("yaw", 0.0),
            pitch=data.get("pitch", 0.0),
            health=data.get("health", 10.0),
            max_health=data.get("max_health", 10.0),
            entity_id=data.get("id"),
            uuid_val=data.get("uuid"),
        )
        mob.hurt_time = float(data.get("hurt_time", 0.0))
        mob.restore_breeding(data)
        return mob


class Pig(Mob):
    """Pig mob entity with wander and panic goals."""

    def __init__(
        self,
        pos=None,
        vel=None,
        yaw=0.0,
        pitch=0.0,
        health=10.0,
        max_health=10.0,
        entity_id=None,
        uuid_val=None,
    ):
        super().__init__(
            mob_type="pig",
            pos=pos,
            vel=vel,
            yaw=yaw,
            pitch=pitch,
            health=health,
            max_health=max_health,
            entity_id=entity_id,
            uuid_val=uuid_val,
        )
        self.walk_speed = 1.2
        self.run_speed = 2.8
        self.radius = 0.45
        self.height = 0.9
        from server.mobs import apply_mob_asset

        if not apply_mob_asset(self):
            from server.ai import GoalSelector, PanicGoal, WanderGoal

            self.goals = GoalSelector()
            self.goals.add_goal(1, PanicGoal(self, speed_mult=2.3))
            self.goals.add_goal(2, WanderGoal(self))
        self.adult_radius = self.radius
        self.adult_height = self.height

    @classmethod
    def from_dict(cls, data):
        pig = cls(
            pos=data.get("pos"),
            vel=data.get("vel"),
            yaw=data.get("yaw", 0.0),
            pitch=data.get("pitch", 0.0),
            health=data.get("health", 10.0),
            max_health=data.get("max_health", 10.0),
            entity_id=data.get("id"),
            uuid_val=data.get("uuid"),
        )
        pig.hurt_time = float(data.get("hurt_time", 0.0))
        pig.restore_breeding(data)
        return pig


class Cow(Mob):
    """Passive cow. An empty bucket milks it, and it drops beef and leather."""

    def __init__(
        self,
        pos=None,
        vel=None,
        yaw=0.0,
        pitch=0.0,
        health=10.0,
        max_health=10.0,
        entity_id=None,
        uuid_val=None,
    ):
        super().__init__(
            mob_type="cow",
            pos=pos,
            vel=vel,
            yaw=yaw,
            pitch=pitch,
            health=health,
            max_health=max_health,
            entity_id=entity_id,
            uuid_val=uuid_val,
        )
        self.walk_speed = 1.05
        self.run_speed = 2.4
        self.radius = 0.5
        self.height = 1.4
        from server.mobs import apply_mob_asset

        if not apply_mob_asset(self):
            from server.ai import GoalSelector, PanicGoal, WanderGoal

            self.goals = GoalSelector()
            self.goals.add_goal(1, PanicGoal(self, speed_mult=2.1))
            self.goals.add_goal(2, WanderGoal(self))
        self.adult_radius = self.radius
        self.adult_height = self.height

    def milk(self, bucket_id):
        """Return the milk-bucket item for an empty bucket, or None."""
        if not self.alive or self.is_baby:
            return None
        from server.fluid import get_filled_bucket, is_empty_bucket

        if not is_empty_bucket(bucket_id):
            return None
        return get_filled_bucket(bucket_id, "milk")

    @classmethod
    def from_dict(cls, data):
        cow = cls(
            pos=data.get("pos"),
            vel=data.get("vel"),
            yaw=data.get("yaw", 0.0),
            pitch=data.get("pitch", 0.0),
            health=data.get("health", 10.0),
            max_health=data.get("max_health", 10.0),
            entity_id=data.get("id"),
            uuid_val=data.get("uuid"),
        )
        cow.hurt_time = float(data.get("hurt_time", 0.0))
        cow.restore_breeding(data)
        return cow


SHEEP_WOOL_BLOCKS = {
    "white": "wool",
    "light_gray": "light_gray_wool",
    "gray": "gray_wool",
    "black": "black_wool",
    "brown": "brown_wool",
    "red": "red_wool",
    "orange": "orange_wool",
    "yellow": "yellow_wool",
    "lime": "lime_wool",
    "green": "green_wool",
    "cyan": "cyan_wool",
    "light_blue": "light_blue_wool",
    "blue": "blue_wool",
    "purple": "purple_wool",
    "magenta": "magenta_wool",
    "pink": "pink_wool",
    "amber": "amber_wool",
    "aquamarine": "aquamarine_wool",
    "bubblegum": "bubblegum_wool",
    "conifer": "conifer_wool",
    "fluorescent": "fluorescent_wool",
    "honey": "honey_wool",
    "lavender": "lavender_wool",
    "maroon": "maroon_wool",
    "mint": "mint_wool",
    "navy": "navy_wool",
    "peach": "peach_wool",
    "persimmon": "persimmon_wool",
    "rose": "rose_wool",
    "spring_green": "spring_green_wool",
    "ultramarine": "ultramarine_wool",
    "wine": "wine_wool",
}

DYE_TO_SHEEP_COLOR = {f"{color}_dye": color for color in SHEEP_WOOL_BLOCKS}


class Sheep(Mob):
    """Sheep mob entity with panic, eat grass (regrow wool), and wander goals."""

    def __init__(
        self,
        pos=None,
        vel=None,
        yaw=0.0,
        pitch=0.0,
        health=8.0,
        max_health=8.0,
        entity_id=None,
        sheared=False,
        color="white",
        regrow_cooldown=0.0,
        uuid_val=None,
    ):
        super().__init__(
            mob_type="sheep",
            pos=pos,
            vel=vel,
            yaw=yaw,
            pitch=pitch,
            health=health,
            max_health=max_health,
            entity_id=entity_id,
            uuid_val=uuid_val,
        )
        self.walk_speed = 1.2
        self.run_speed = 2.8
        self.radius = 0.45
        self.height = 1.1
        self.sheared = bool(sheared)
        self.color = str(color) if color in SHEEP_WOOL_BLOCKS else "white"
        self.regrow_cooldown = float(regrow_cooldown)

        from server.mobs import apply_mob_asset

        if not apply_mob_asset(self):
            from server.ai import EatGrassGoal, GoalSelector, PanicGoal, WanderGoal

            self.goals = GoalSelector()
            self.goals.add_goal(1, PanicGoal(self, speed_mult=2.3))
            self.goals.add_goal(2, EatGrassGoal(self))
            self.goals.add_goal(3, WanderGoal(self))
        self.adult_radius = self.radius
        self.adult_height = self.height

    @property
    def wool_block(self):
        return SHEEP_WOOL_BLOCKS.get(self.color, "wool")

    def shear(self, world=None, rng=None):
        """Shear the sheep for 1-3 wool blocks if not already sheared.

        Returns list of (wool_block_id, count) drops, or empty list if unable to shear.
        """
        if not self.alive or self.sheared:
            return []
        rng = rng or random
        self.sheared = True
        self.regrow_cooldown = rng.uniform(5.0, 15.0)
        count = rng.randint(1, 3)
        wool_id = self.wool_block
        if world is not None:
            for _ in range(count):
                vx = rng.uniform(-1.2, 1.2)
                vy = rng.uniform(2.0, 3.5)
                vz = rng.uniform(-1.2, 1.2)
                world.spawn_item(
                    wool_id,
                    count=1,
                    pos=[self.pos[0], self.pos[1] + 0.5, self.pos[2]],
                    vel=[vx, vy, vz],
                    pickup_delay=0.3,
                )
        return [(wool_id, count)]

    def dye(self, dye_item_id):
        """Dye the sheep's wool with a dye item."""
        if not self.alive:
            return False
        new_color = DYE_TO_SHEEP_COLOR.get(str(dye_item_id))
        if not new_color or new_color == self.color:
            return False
        self.color = new_color
        return True

    def on_death(self, world=None, killer=None):
        if world is not None:
            super().on_death(world=world, killer=killer)
            if not self.sheared:
                world.spawn_item(
                    self.wool_block,
                    count=1,
                    pos=[self.pos[0], self.pos[1] + 0.3, self.pos[2]],
                )

    def to_dict(self):
        d = super().to_dict()
        d["sheared"] = self.sheared
        d["color"] = self.color
        d["regrow_cooldown"] = round(self.regrow_cooldown, 2)
        return d

    @classmethod
    def from_dict(cls, data):
        sheep = cls(
            pos=data.get("pos"),
            vel=data.get("vel"),
            yaw=data.get("yaw", 0.0),
            pitch=data.get("pitch", 0.0),
            health=data.get("health", 8.0),
            max_health=data.get("max_health", 8.0),
            entity_id=data.get("id"),
            sheared=data.get("sheared", False),
            color=data.get("color", "white"),
            regrow_cooldown=data.get("regrow_cooldown", 0.0),
            uuid_val=data.get("uuid"),
        )
        sheep.hurt_time = float(data.get("hurt_time", 0.0))
        sheep.restore_breeding(data)
        return sheep


class Zombie(Mob):
    """Hostile zombie mob that chases and attacks players within 16 blocks."""

    def __init__(
        self,
        pos=None,
        vel=None,
        yaw=0.0,
        pitch=0.0,
        health=20.0,
        max_health=20.0,
        entity_id=None,
        uuid_val=None,
        mob_type="zombie",
        name="Zombie",
    ):
        super().__init__(
            mob_type=mob_type,
            pos=pos,
            vel=vel,
            yaw=yaw,
            pitch=pitch,
            health=health,
            max_health=max_health,
            entity_id=entity_id,
            uuid_val=uuid_val,
        )
        self.name = name
        self.walk_speed = 1.2
        self.run_speed = 2.4
        self.radius = 0.35
        self.height = 1.95
        self.attack_damage = 3.0
        self.attack_range = 1.5
        self.loot_table = f"entities/{mob_type}"

        from server.mobs import apply_mob_asset

        if not apply_mob_asset(self):
            from server.ai import GoalSelector, WanderGoal, ZombieAttackGoal

            self.goals = GoalSelector()
            self.goals.add_goal(1, ZombieAttackGoal(self, target_range=16.0, reach=1.5, damage=3.0))
            self.goals.add_goal(2, WanderGoal(self))

    def in_panic(self):
        return False

    def take_damage(self, amount, attacker=None, knockback_dir=None, world=None):
        res = super().take_damage(amount, attacker=attacker, knockback_dir=knockback_dir, world=world)
        self.panic_timer = 0.0
        if attacker is not None and self.goals is not None:
            # Retaliate / focus target on attacker if within goals
            for _, goal in self.goals.goals:
                if hasattr(goal, "target"):
                    goal.target = attacker
        return res

    @classmethod
    def from_dict(cls, data):
        zombie = cls(
            pos=data.get("pos"),
            vel=data.get("vel"),
            yaw=data.get("yaw", 0.0),
            pitch=data.get("pitch", 0.0),
            health=data.get("health", 20.0),
            max_health=data.get("max_health", 20.0),
            entity_id=data.get("id"),
            uuid_val=data.get("uuid"),
        )
        zombie.hurt_time = float(data.get("hurt_time", 0.0))
        zombie.restore_instance(data)
        return zombie


class DesertZombie(Zombie):
    """Zombie that walks the desert. Same hunt, dried hide."""

    def __init__(
        self,
        pos=None,
        vel=None,
        yaw=0.0,
        pitch=0.0,
        health=20.0,
        max_health=20.0,
        entity_id=None,
        uuid_val=None,
    ):
        super().__init__(
            pos=pos,
            vel=vel,
            yaw=yaw,
            pitch=pitch,
            health=health,
            max_health=max_health,
            entity_id=entity_id,
            uuid_val=uuid_val,
            mob_type="desert_zombie",
            name="Desert Zombie",
        )


class Spider(Mob):
    """Hostile spider mob that can climb walls and ceilings.

    Only targets the player in low skylight (<= 10) and low infrared light (<= 10).
    If either skylight or infrared light is above 10, it will not target the player.
    Drops string and sometimes spider eyes and spider fangs.
    """

    def __init__(
        self,
        pos=None,
        vel=None,
        yaw=0.0,
        pitch=0.0,
        health=16.0,
        max_health=16.0,
        entity_id=None,
        uuid_val=None,
        mob_type="spider",
        name="Spider",
    ):
        super().__init__(
            mob_type=mob_type,
            pos=pos,
            vel=vel,
            yaw=yaw,
            pitch=pitch,
            health=health,
            max_health=max_health,
            entity_id=entity_id,
            uuid_val=uuid_val,
        )
        self.name = name
        self.walk_speed = 1.4
        self.run_speed = 3.0
        self.climb_speed = 2.4
        self.radius = 0.6
        self.height = 0.8
        self.attack_damage = 2.5
        self.attack_range = 1.8
        self.loot_table = f"entities/{mob_type}"
        self.climbing = False
        self.on_ceiling = False
        self.can_climb = True

        from server.mobs import apply_mob_asset

        if not apply_mob_asset(self):
            from server.ai import GoalSelector, SpiderAttackGoal, WanderGoal

            self.goals = GoalSelector()
            self.goals.add_goal(1, SpiderAttackGoal(self, target_range=16.0, reach=1.8, damage=2.5))
            self.goals.add_goal(2, WanderGoal(self))

    def in_panic(self):
        return False

    def can_target_player(self, player=None, world=None):
        w = world or getattr(self, "world", None)
        if w is None:
            return True
        sx, sy, sz = int(self.pos[0]), int(self.pos[1]), int(self.pos[2])
        sky = 0
        ir = 0
        if hasattr(w, "get_light"):
            l = w.get_light(sx, sy, sz)
            if isinstance(l, dict):
                ir = l.get("ir", 0)
                sky = l.get("current_sky", l.get("sky", 0))
        else:
            if hasattr(w, "get_current_skylight"):
                sky = w.get_current_skylight(sx, sy, sz)
            elif hasattr(w, "get_skylight"):
                sky = w.get_skylight(sx, sy, sz)
            if hasattr(w, "get_blocklight"):
                bl = w.get_blocklight(sx, sy, sz)
                if isinstance(bl, (list, tuple)) and len(bl) > 4:
                    ir = bl[4]
                elif isinstance(bl, dict):
                    ir = bl.get("ir", 0)

        # "only target the player in low skylight and low infrared light, if either one is above 10, it won't target the player."
        if sky > 10 or ir > 10:
            return False

        if player is not None:
            if not getattr(player, "alive", True) or getattr(player, "dead", False):
                return False
            if not getattr(player, "survival", True):
                return False

        return True

    def is_touching_wall(self, world):
        if world is None:
            return False
        px, py, pz = self.pos
        blocks = getattr(world, "blocks_movement", world.is_solid)
        min_y = math.floor(py)
        max_y = math.floor(py + self.height - 1e-4)
        reach = self.radius + 0.15
        for y in range(min_y, max_y + 1):
            for dx, dz in ((reach, 0), (-reach, 0), (0, reach), (0, -reach)):
                bx = math.floor(px + dx)
                bz = math.floor(pz + dz)
                if blocks(bx, y, bz):
                    return True
        return False

    def get_wall_direction(self, world):
        if world is None:
            return None
        px, py, pz = self.pos
        blocks = getattr(world, "blocks_movement", world.is_solid)
        min_y = math.floor(py)
        max_y = math.floor(py + self.height - 1e-4)
        reach = self.radius + 0.18
        for y in range(min_y, max_y + 1):
            for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                bx = math.floor(px + dx * reach)
                bz = math.floor(pz + dz * reach)
                if blocks(bx, y, bz):
                    return (dx, dz)
        return None

    def get_ceiling_y(self, world):
        if world is None:
            return None
        px, py, pz = self.pos
        blocks = getattr(world, "blocks_movement", world.is_solid)
        check_y = math.floor(py + self.height + 0.35)
        bx = math.floor(px)
        bz = math.floor(pz)
        if blocks(bx, check_y, bz):
            return float(check_y)
        r = self.radius * 0.7
        for dx in (-r, r):
            for dz in (-r, r):
                cbx = math.floor(px + dx)
                cbz = math.floor(pz + dz)
                if blocks(cbx, check_y, cbz):
                    return float(check_y)
        return None

    def is_touching_ceiling(self, world):
        return self.get_ceiling_y(world) is not None

    def update(self, dt, world=None):
        if not self.alive:
            return
        if world is not None:
            self.world = world

        w = getattr(self, "world", None)
        ceil_y = self.get_ceiling_y(w)
        touch_ceiling = ceil_y is not None
        touch_wall = self.is_touching_wall(w)
        is_moving = self.desired_speed > 0 or math.hypot(self.vel[0], self.vel[2]) > 0.02

        # If climbing a wall towards a ceiling, continue climbing until snug against the ceiling
        if touch_wall and touch_ceiling and ceil_y is not None:
            target_py = ceil_y - self.height
            if self.pos[1] < target_py - 0.06:
                self.climbing = True
                self.on_ceiling = False
            else:
                self.pos[1] = target_py
                self.on_ceiling = True
                self.climbing = False
        elif touch_ceiling and ceil_y is not None:
            target_py = ceil_y - self.height
            self.pos[1] = target_py
            self.on_ceiling = True
            self.climbing = False
        elif touch_wall:
            self.climbing = True
            self.on_ceiling = False
        else:
            self.climbing = False
            self.on_ceiling = False

        if self.on_ceiling:
            # Clinging to ceiling: counteract downward gravity
            self.vel[1] = max(0.0, self.vel[1]) + GRAVITY * dt
            self.on_ground = True
        elif self.climbing:
            wdir = self.get_wall_direction(w)
            if wdir is not None:
                wall_yaw = math.atan2(-wdir[0], -wdir[1])
                self.yaw = wall_yaw
                self.target_yaw = wall_yaw
                if w is not None:
                    push = 0.8 * dt
                    self.move_horizontal(wdir[0] * push, wdir[1] * push, w, avoid_hazards=False)
            if is_moving:
                self.vel[1] = self.climb_speed + GRAVITY * dt
            else:
                self.vel[1] = max(0.0, self.vel[1]) + GRAVITY * dt
            self.on_ground = True

        super().update(dt, world=world)

        # Update animation walk_time with vertical climb speed if climbing
        v_speed = abs(self.vel[1]) if self.climbing else 0.0
        h_speed = math.hypot(self.vel[0], self.vel[2])
        effective_speed = max(h_speed, v_speed)
        if effective_speed > 0.05:
            self.walk_time += dt * effective_speed * 2.5

        # Re-check and enforce ceiling snap and wall contact after movement
        ceil_y = self.get_ceiling_y(w)
        touch_ceiling = ceil_y is not None
        touch_wall = self.is_touching_wall(w)
        if touch_wall and touch_ceiling and ceil_y is not None:
            target_py = ceil_y - self.height
            if self.pos[1] >= target_py - 0.06:
                self.pos[1] = target_py
                self.on_ceiling = True
                self.climbing = False
                self.vel[1] = 0.0
                self.on_ground = True
        elif touch_ceiling and ceil_y is not None:
            target_py = ceil_y - self.height
            self.pos[1] = target_py
            self.on_ceiling = True
            self.climbing = False
            self.vel[1] = 0.0
            self.on_ground = True
        elif touch_wall:
            self.climbing = True
            self.on_ceiling = False
            self.on_ground = True
        else:
            self.climbing = False
            self.on_ceiling = False

    def take_damage(self, amount, attacker=None, knockback_dir=None, world=None):
        res = super().take_damage(amount, attacker=attacker, knockback_dir=knockback_dir, world=world)
        self.panic_timer = 0.0
        if attacker is not None and self.goals is not None:
            for _, goal in self.goals.goals:
                if hasattr(goal, "target"):
                    goal.target = attacker
        return res

    def on_death(self, world=None, killer=None):
        prey = getattr(self, "prey", None)
        if prey is not None:
            prey.carried_by = None
            prey.bound_time = 0.0
            prey.bound_kind = ""
            self.prey = None
        super().on_death(world=world, killer=killer)

    def to_dict(self):
        d = super().to_dict()
        d["climbing"] = self.climbing
        d["on_ceiling"] = self.on_ceiling
        return d

    @classmethod
    def from_dict(cls, data):
        kwargs = {
            "pos": data.get("pos"),
            "vel": data.get("vel"),
            "yaw": data.get("yaw", 0.0),
            "pitch": data.get("pitch", 0.0),
            "health": data.get("health", 16.0),
            "max_health": data.get("max_health", 16.0),
            "entity_id": data.get("id"),
            "uuid_val": data.get("uuid"),
        }
        if cls is Spider:
            kwargs["mob_type"] = data.get("mob_type") or data.get("type", "spider")
            kwargs["name"] = data.get("name", "Spider")
        spider = cls(**kwargs)
        spider.hurt_time = float(data.get("hurt_time", 0.0))
        spider.climbing = bool(data.get("climbing", False))
        spider.on_ceiling = bool(data.get("on_ceiling", False))
        spider.restore_instance(data)
        return spider


class DesertSpider(Spider):
    """Spider that lives in the desert. Same climb and hunt, sand-colored hide."""

    def __init__(
        self,
        pos=None,
        vel=None,
        yaw=0.0,
        pitch=0.0,
        health=16.0,
        max_health=16.0,
        entity_id=None,
        uuid_val=None,
    ):
        super().__init__(
            pos=pos,
            vel=vel,
            yaw=yaw,
            pitch=pitch,
            health=health,
            max_health=max_health,
            entity_id=entity_id,
            uuid_val=uuid_val,
            mob_type="desert_spider",
            name="Desert Spider",
        )


class Skeleton(Mob):
    """Hostile archer. Draws a bow and shoots at players out to about 14 blocks."""

    def __init__(
        self,
        pos=None,
        vel=None,
        yaw=0.0,
        pitch=0.0,
        health=20.0,
        max_health=20.0,
        entity_id=None,
        uuid_val=None,
        mob_type="skeleton",
        name="Skeleton",
    ):
        super().__init__(
            mob_type=mob_type,
            pos=pos,
            vel=vel,
            yaw=yaw,
            pitch=pitch,
            health=health,
            max_health=max_health,
            entity_id=entity_id,
            uuid_val=uuid_val,
        )
        self.name = name
        self.walk_speed = 1.1
        self.run_speed = 2.1
        self.radius = 0.35
        self.height = 1.95
        self.eye = 1.62
        self.attack_damage = 0.0
        self.attack_range = 16.0
        self.bow_pull = 0.0
        self.loot_table = f"entities/{mob_type}"

        from server.mobs import apply_mob_asset

        if not apply_mob_asset(self):
            from server.ai import GoalSelector, SkeletonShootGoal, WanderGoal

            self.goals = GoalSelector()
            self.goals.add_goal(1, SkeletonShootGoal(self))
            self.goals.add_goal(2, WanderGoal(self))

    def in_panic(self):
        return False

    def take_damage(self, amount, attacker=None, knockback_dir=None, world=None):
        res = super().take_damage(amount, attacker=attacker, knockback_dir=knockback_dir, world=world)
        self.panic_timer = 0.0
        if attacker is not None and self.goals is not None:
            for _, goal in self.goals.goals:
                if hasattr(goal, "target"):
                    goal.target = attacker
        return res

    def to_dict(self):
        data = super().to_dict()
        data["bow_pull"] = round(float(self.bow_pull), 3)
        return data

    @classmethod
    def from_dict(cls, data):
        skeleton = cls(
            pos=data.get("pos"),
            vel=data.get("vel"),
            yaw=data.get("yaw", 0.0),
            pitch=data.get("pitch", 0.0),
            health=data.get("health", 20.0),
            max_health=data.get("max_health", 20.0),
            entity_id=data.get("id"),
            uuid_val=data.get("uuid"),
        )
        skeleton.hurt_time = float(data.get("hurt_time", 0.0))
        skeleton.bow_pull = float(data.get("bow_pull", 0.0) or 0.0)
        skeleton.restore_instance(data)
        return skeleton


class DesertSkeleton(Skeleton):
    """Skeleton that haunts the desert. Same bow, sun-bleached bones."""

    def __init__(
        self,
        pos=None,
        vel=None,
        yaw=0.0,
        pitch=0.0,
        health=20.0,
        max_health=20.0,
        entity_id=None,
        uuid_val=None,
    ):
        super().__init__(
            pos=pos,
            vel=vel,
            yaw=yaw,
            pitch=pitch,
            health=health,
            max_health=max_health,
            entity_id=entity_id,
            uuid_val=uuid_val,
            mob_type="desert_skeleton",
            name="Desert Skeleton",
        )


class ArrowEntity:
    """A flying arrow. Bows set its speed; the arrow asset sets damage and effects."""

    def __init__(
        self,
        arrow_id,
        pos=None,
        vel=None,
        damage=1.0,
        power=1.0,
        gravity=12.0,
        effects=(),
        owner="",
        age=0.0,
        entity_id=None,
        recoverable=True,
        knockback=5.5,
        potion_id="",
        splash_radius=3.0,
    ):
        if entity_id is None:
            self.id = ItemEntity._next_id
            ItemEntity._next_id += 1
        else:
            self.id = int(entity_id)
            if self.id >= ItemEntity._next_id:
                ItemEntity._next_id = self.id + 1
        self.arrow_id = str(arrow_id)
        self.type = "arrow"
        self.pos = list(pos) if pos is not None else [0.0, 0.0, 0.0]
        self.vel = list(vel) if vel is not None else [0.0, 0.0, 0.0]
        self.damage = float(damage)
        self.power = max(0.0, min(1.0, float(power)))
        self.gravity = float(gravity)
        self.effects = tuple(dict(effect) for effect in (effects or ()))
        self.owner = str(owner or "")
        self.recoverable = bool(recoverable)
        self.knockback = float(knockback)
        self.potion_id = str(potion_id or "")
        self.splash_radius = max(0.5, float(splash_radius or 3.0))
        self.age = float(age)
        self.lifetime = 8.0
        self.alive = True
        self.is_remote = False
        self.target_pos = None
        self.target_vel = None
        self.ignored = set()
        self.count = 1
        self.despawn_timer = 999999.0
        self.radius = 0.12
        self.height = 0.12

    @property
    def is_projectile(self):
        return True

    def update(self, dt, world=None):
        if not self.alive:
            return
        dt = min(float(dt), 0.05)
        if self.is_remote:
            self._follow(dt)
            return
        self.age += dt
        if self.age > self.lifetime:
            self._drop(world)
            self.alive = False
            return
        speed = math.sqrt(self.vel[0] ** 2 + self.vel[1] ** 2 + self.vel[2] ** 2)
        steps = max(1, int(math.ceil(speed * dt / 0.25)))
        step_dt = dt / steps
        for _ in range(steps):
            if not self.alive:
                return
            self.vel[1] -= self.gravity * step_dt
            origin = (self.pos[0], self.pos[1], self.pos[2])
            nxt = (
                origin[0] + self.vel[0] * step_dt,
                origin[1] + self.vel[1] * step_dt,
                origin[2] + self.vel[2] * step_dt,
            )
            hit = self._hit(world, origin, nxt)
            if hit is None:
                self.pos[0], self.pos[1], self.pos[2] = nxt
                continue
            kind, target, point = hit
            self.pos[0], self.pos[1], self.pos[2] = point
            if kind == "block":
                self._burst_potion(world)
                self._drop(world)
                self.alive = False
            elif kind == "mob":
                self._strike_mob(target, world)
            else:
                self._strike_player(target, world)

    def _follow(self, dt):
        target = self.target_pos
        if not target:
            return
        blend = min(1.0, 12.0 * dt)
        self.pos[0] += (target[0] - self.pos[0]) * blend
        self.pos[1] += (target[1] - self.pos[1]) * blend
        self.pos[2] += (target[2] - self.pos[2]) * blend
        if self.target_vel is not None:
            self.vel = list(self.target_vel)

    def _hit(self, world, origin, nxt):
        dx = nxt[0] - origin[0]
        dy = nxt[1] - origin[1]
        dz = nxt[2] - origin[2]
        travel = math.sqrt(dx * dx + dy * dy + dz * dz)
        if travel < 1e-8:
            return None
        block_dist = travel
        block_point = nxt
        if world is not None and hasattr(world, "raycast"):
            hit = world.raycast(origin[0], origin[1], origin[2], dx, dy, dz, travel, solid_only=True)
            if hit is not None and hit.get("dist", travel) <= travel + 1e-4:
                block_dist = float(hit["dist"])
                block_point = (float(hit["hit_x"]), float(hit["hit_y"]), float(hit["hit_z"]))
        body = self._body_along(world, origin, dx, dy, dz, block_dist)
        if body is not None:
            return body
        if block_dist < travel - 1e-4:
            return ("block", None, block_point)
        return None

    def _body_along(self, world, origin, dx, dy, dz, limit):
        if world is None or limit <= 0:
            return None
        best = None
        best_t = limit
        for entity in getattr(world, "entities", ()):
            if entity is self or not getattr(entity, "is_mob", False) or not getattr(entity, "alive", True):
                continue
            if entity.id in self.ignored or str(getattr(entity, "uuid", "")) == self.owner:
                continue
            found = _segment_hits_body(origin, dx, dy, dz, limit, entity.pos, entity.radius, entity.height)
            if found is not None and found[0] < best_t:
                best_t, point = found
                best = ("mob", entity, point)
        for player in getattr(world, "players", {}).values():
            if not getattr(player, "uuid", "") or player.uuid == self.owner or player.uuid in self.ignored:
                continue
            if getattr(player, "dead", False):
                continue
            found = _segment_hits_body(
                origin,
                dx,
                dy,
                dz,
                limit,
                player.pos,
                getattr(player, "radius", 0.3),
                getattr(player, "height", 1.8),
            )
            if found is not None and found[0] < best_t:
                best_t, point = found
                best = ("player", player, point)
        return best

    def _strike_mob(self, mob, world):
        amount = self.damage * self.power
        knocked = (self.vel[0], self.vel[2])
        dealt = mob.take_damage(amount, knockback_dir=knocked, world=world)
        if not dealt:
            self.ignored.add(mob.id)
            return
        from server.ranged import apply_arrow_effects

        apply_arrow_effects(mob, self.effects, self.power, self.vel)
        self._burst_potion(world)
        self.alive = False

    def _strike_player(self, player, world):
        if getattr(player, "hurt_time", 0.0) > 0 or not getattr(player, "survival", False):
            self.ignored.add(player.uuid)
            return
        amount = self.damage * self.power
        dealt = player.take_damage(amount)
        if dealt <= 0:
            self.ignored.add(player.uuid)
            return
        if getattr(player, "dead", False):
            player.death_cause = self._death_cause(world)
        vx, vz = self.vel[0], self.vel[2]
        length = math.hypot(vx, vz) or 1.0
        knock = float(getattr(self, "knockback", 5.5) or 5.5)
        player.vel[0] = (vx / length) * knock
        player.vel[2] = (vz / length) * knock
        player.vel[1] = 3.5 if knock <= 6.0 else 4.2
        from server.ranged import apply_arrow_effects

        apply_arrow_effects(player, self.effects, self.power, self.vel)
        self._burst_potion(world)
        pending = getattr(world, "pending_hurts", None)
        if pending is not None:
            pending.append({"uuid": player.uuid, "vel": list(player.vel)})
        self.alive = False

    def _burst_potion(self, world):
        if not self.potion_id:
            return
        from server.potions import POTIONS, apply_splash

        potion = POTIONS.get(self.potion_id)
        if potion is None:
            return
        apply_splash(world, self.pos, potion)

    def _death_cause(self, world):
        name = ""
        for entity in getattr(world, "entities", ()):
            if str(getattr(entity, "uuid", "")) == self.owner:
                name = str(getattr(entity, "name", "") or "")
                break
        holy = self.arrow_id == "holy_orb"
        if not name:
            return "struck by a holy orb" if holy else "shot by an arrow"
        article = "an" if name[:1].lower() in "aeiou" else "a"
        if holy:
            return f"struck by {article} {name}"
        return f"shot by {article} {name}"

    def _drop(self, world):
        if not self.recoverable or world is None or not hasattr(world, "spawn_item"):
            return
        world.spawn_item(
            self.arrow_id,
            1,
            pos=[self.pos[0], self.pos[1], self.pos[2]],
            vel=[0.0, 1.5, 0.0],
            pickup_delay=0.35,
        )

    def to_dict(self):
        return {
            "type": "arrow",
            "id": self.id,
            "arrow": self.arrow_id,
            "pos": [round(v, 4) for v in self.pos],
            "vel": [round(v, 4) for v in self.vel],
            "damage": self.damage,
            "power": round(self.power, 4),
            "gravity": self.gravity,
            "effects": [dict(effect) for effect in self.effects],
            "owner": self.owner,
            "recoverable": self.recoverable,
            "knockback": self.knockback,
            "age": round(self.age, 3),
        }

    @classmethod
    def from_dict(cls, data):
        arrow = cls(
            data.get("arrow", "arrow"),
            pos=data.get("pos"),
            vel=data.get("vel"),
            damage=data.get("damage", 1),
            power=data.get("power", 1),
            gravity=data.get("gravity", 12),
            effects=data.get("effects") or (),
            owner=data.get("owner", ""),
            age=data.get("age", 0),
            entity_id=data.get("id"),
            recoverable=data.get("recoverable", True),
            knockback=data.get("knockback", 5.5),
        )
        return arrow


def _segment_hits_body(origin, dx, dy, dz, limit, feet, radius, height):
    """Closest point on the flight segment that meets a vertical body, or None."""
    if limit <= 0:
        return None
    length = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
    scale = limit / length
    ax, ay, az = origin
    bx = ax + dx * scale
    by = ay + dy * scale
    bz = az + dz * scale
    reach = max(0.2, float(radius))
    best_t = None
    best_point = None
    steps = max(2, int(limit / 0.15) + 1)
    for step in range(steps + 1):
        t = step / steps
        x = ax + (bx - ax) * t
        y = ay + (by - ay) * t
        z = az + (bz - az) * t
        if y < feet[1] - 0.05 or y > feet[1] + height + 0.05:
            continue
        if (x - feet[0]) ** 2 + (z - feet[2]) ** 2 <= reach * reach:
            if best_t is None or t < best_t:
                best_t = t * limit
                best_point = (x, y, z)
                break
    if best_point is None:
        return None
    return best_t, best_point


class AssetMob(Mob):
    """A mob whose stats, goals, and model come from assets/mobs."""

    def __init__(
        self,
        mob_type,
        pos=None,
        vel=None,
        yaw=0.0,
        pitch=0.0,
        health=None,
        max_health=None,
        entity_id=None,
        uuid_val=None,
    ):
        from server.mobs import MOBS, apply_mob_asset

        definition = MOBS[str(mob_type)]
        if health is None:
            health = definition.health
        if max_health is None:
            max_health = definition.health
        super().__init__(
            mob_type=str(mob_type),
            pos=pos,
            vel=vel,
            yaw=yaw,
            pitch=pitch,
            health=health,
            max_health=max_health,
            entity_id=entity_id,
            uuid_val=uuid_val,
        )
        self.name = definition.name
        apply_mob_asset(self)

    def take_damage(self, amount, attacker=None, knockback_dir=None, world=None):
        from server.silkin import silkin_ignores_hit

        if silkin_ignores_hit(self, attacker):
            return False
        res = super().take_damage(amount, attacker=attacker, knockback_dir=knockback_dir, world=world)
        self.panic_timer = 0.0
        if attacker is not None and self.goals is not None:
            for _, goal in self.goals.goals:
                if hasattr(goal, "target"):
                    goal.target = attacker
        return res

    def on_death(self, world=None, killer=None):
        prey = getattr(self, "prey", None)
        if prey is not None:
            prey.carried_by = None
            prey.bound_time = 0.0
            prey.bound_kind = ""
            self.prey = None
        super().on_death(world=world, killer=killer)

    @classmethod
    def from_dict(cls, data):
        mob_type_val = data.get("mob_type") or data.get("type", "mob")
        mob = cls(
            mob_type_val,
            pos=data.get("pos"),
            vel=data.get("vel"),
            yaw=data.get("yaw", 0.0),
            pitch=data.get("pitch", 0.0),
            health=data.get("health"),
            max_health=data.get("max_health"),
            entity_id=data.get("id"),
            uuid_val=data.get("uuid"),
        )
        mob.hurt_time = float(data.get("hurt_time", 0.0))
        mob.restore_breeding(data)
        return mob


def entity_from_dict(data):
    etype = data.get("type")
    if etype == "arrow":
        return ArrowEntity.from_dict(data)
    if etype == "falling_block" or "block" in data:
        return FallingBlockEntity.from_dict(data)
    elif etype == "pig" or data.get("mob_type") == "pig":
        return Pig.from_dict(data)
    elif etype == "cow" or data.get("mob_type") == "cow":
        return Cow.from_dict(data)
    elif etype == "sheep" or data.get("mob_type") == "sheep":
        return Sheep.from_dict(data)
    elif etype == "zombie" or data.get("mob_type") == "zombie":
        return Zombie.from_dict(data)
    elif etype == "desert_zombie" or data.get("mob_type") == "desert_zombie":
        return DesertZombie.from_dict(data)
    elif etype in ("spider", "arcane_arachnid") or data.get("mob_type") in ("spider", "arcane_arachnid"):
        return Spider.from_dict(data)
    elif etype == "desert_spider" or data.get("mob_type") == "desert_spider":
        return DesertSpider.from_dict(data)
    elif etype == "skeleton" or data.get("mob_type") == "skeleton":
        return Skeleton.from_dict(data)
    elif etype == "desert_skeleton" or data.get("mob_type") == "desert_skeleton":
        return DesertSkeleton.from_dict(data)
    from server.mobs import MOBS

    if etype in MOBS or data.get("mob_type") in MOBS:
        return AssetMob.from_dict(data)
    elif etype == "mob":
        return Mob.from_dict(data)
    return ItemEntity.from_dict(data)



