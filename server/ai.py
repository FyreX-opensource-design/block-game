import heapq
import math
import random


def is_position_hazardous(world, px: float, py: float, pz: float, max_fall: int = 4, already_in_water: bool = False, mob=None) -> bool:
    """Check if stepping to (px, py, pz) would result in a fall > max_fall blocks or entering fluid."""
    if world is None:
        return False
    from server.fluid import is_water

    bx = math.floor(px)
    by = math.floor(py)
    bz = math.floor(pz)

    blocks = getattr(world, "blocks_movement", world.is_solid)

    # For climbing mobs (e.g. spiders), navigating ceilings and scaling walls is permitted
    if mob is not None and getattr(mob, "can_climb", False):
        if not already_in_water and (is_water(world.get_block(bx, by, bz)) or is_water(world.get_block(bx, by + 1, bz))):
            return True
        from server.blocks import is_stalagmite
        if is_stalagmite(world.get_block(bx, by, bz)):
            return True
        if getattr(mob, "on_ceiling", False):
            # Ceiling crawl: safe as long as the ceiling above is solid
            check_ceil_y = math.floor(py + getattr(mob, "height", 0.9) + 0.3)
            return not blocks(bx, check_ceil_y, bz)
        # On walls or ground: climbing mobs do not avoid drop falls because they can climb walls
        return False

    # If the target cell itself is solid (a 1-block step up), check 1 block higher
    check_y = by
    if blocks(bx, by, bz):
        if blocks(bx, by + 1, bz):
            # 2-block high wall - blocked, not a fall/fluid hazard per se, but impassable
            return False
        check_y = by + 1

    # Check if the air/body space at check_y has fluid or sharp stalagmites
    if not already_in_water:
        if is_water(world.get_block(bx, check_y, bz)) or is_water(world.get_block(bx, check_y + 1, bz)):
            return True

    from server.blocks import is_stalagmite
    if is_stalagmite(world.get_block(bx, check_y, bz)):
        return True

    # Trace downward from check_y - 1 down to check_y - 1 - max_fall
    # A drop of 0 blocks means ground is at check_y - 1.
    # A drop of `d` blocks means ground is at check_y - 1 - d.
    # So drops of 0, 1, 2, ..., max_fall have ground at check_y - 1 - d for d in 0..max_fall.
    found_ground = False
    for drop in range(0, max_fall + 1):
        gy = check_y - 1 - drop
        blk = world.get_block(bx, gy, bz)
        if not already_in_water and is_water(blk):
            return True
        if is_stalagmite(blk):
            return True
        if blocks(bx, gy, bz):
            found_ground = True
            break

    if not found_ground:
        # No solid ground within max_fall blocks -> fall > max_fall blocks!
        return True

    return False


def is_direction_safe(mob, yaw: float, world=None, lookahead: float = 1.0, max_fall: int = 4) -> bool:
    """Return True if moving along `yaw` from mob's current position avoids fluids and falls > max_fall."""
    if getattr(mob, "can_fly", False):
        return True
    if world is None:
        world = getattr(mob, "world", None)
    if world is None:
        return True

    already_in_water = mob.in_water(world) if hasattr(mob, "in_water") else False
    fx = -math.sin(yaw)
    fz = -math.cos(yaw)
    py = mob.pos[1]

    # Check intermediate and lookahead points along the heading
    steps = [0.6, lookahead] if lookahead > 0.6 else [lookahead]
    for dist in steps:
        tx = mob.pos[0] + fx * dist
        tz = mob.pos[2] + fz * dist
        if is_position_hazardous(world, tx, py, tz, max_fall=max_fall, already_in_water=already_in_water, mob=mob):
            return False
    return True


def pick_safe_yaw(mob, preferred_yaw: float, world=None, lookahead: float = 1.2, max_fall: int = 4):
    """Try `preferred_yaw` first; if hazardous, sample alternative headings and return a safe one (or None)."""
    if world is None:
        world = getattr(mob, "world", None)
    if world is None or is_direction_safe(mob, preferred_yaw, world=world, lookahead=lookahead, max_fall=max_fall):
        return preferred_yaw

    # Try offsets fanning out from preferred_yaw
    offsets = [0.4, -0.4, 0.8, -0.8, 1.2, -1.2, 1.6, -1.6, 2.1, -2.1, 2.6, -2.6, math.pi]
    random.shuffle(offsets)
    # Sort slightly to prefer smaller turns when possible, with randomness
    for offset in offsets:
        cand = (preferred_yaw + offset + math.pi) % (2 * math.pi) - math.pi
        if is_direction_safe(mob, cand, world=world, lookahead=lookahead, max_fall=max_fall):
            return cand
    return None


def _path_collides(mob, world, x, feet, z, cache=None):
    """Block occupancy check used while planning. Cheaper than full collision boxes."""
    radius = float(getattr(mob, "radius", 0.4))
    height = float(getattr(mob, "height", 1.8))
    min_x = math.floor(x - radius)
    max_x = math.floor(x + radius - 1e-6)
    min_y = math.floor(feet)
    max_y = math.floor(feet + height - 1e-4)
    min_z = math.floor(z - radius)
    max_z = math.floor(z + radius - 1e-6)
    blocks = getattr(world, "blocks_movement", None)
    if blocks is None:
        return mob.collides_blocks(x, feet, z, world)
    solid = None if cache is None else cache.setdefault("_solid", {})
    for y in range(min_y, max_y + 1):
        for bz in range(min_z, max_z + 1):
            for bx in range(min_x, max_x + 1):
                key = (bx, y, bz)
                if solid is not None and key in solid:
                    blocked = solid[key]
                else:
                    blocked = blocks(bx, y, bz)
                    if solid is not None:
                        solid[key] = blocked
                if blocked:
                    return True
    return False


def _feet_supported(world, mob, x, z, feet):
    """True when a stand surface sits under the body at this foot height."""
    by = int(math.floor(float(feet) - 1e-3)) - 1
    radius = max(0.2, float(getattr(mob, "radius", 0.4)) * 0.55)
    for dx, dz in ((0.0, 0.0), (radius, 0.0), (-radius, 0.0), (0.0, radius), (0.0, -radius)):
        block = world.get_block(math.floor(x + dx), by, math.floor(z + dz))
        if _is_stand_surface(block):
            return True
    return False


def _stand_y(mob, world, x, z, near_y, cache=None):
    """Foot height this mob can occupy at (x, z), including a one-block step up."""
    if world is None or mob is None:
        return None
    key = None
    if cache is not None:
        key = (round(float(x) * 2.0), round(float(z) * 2.0), round(float(near_y) * 2.0))
        if key in cache:
            return cache[key]
    ground_cache = None
    if cache is not None:
        ground_cache = cache.setdefault("_ground", {})
    ground = _ground_under(world, x, z, near_y, ground_cache)
    stand = None
    for feet in (ground, ground + 1.0):
        rise = feet - float(near_y)
        if rise > 1.15 or rise < -3.05:
            continue
        if feet > ground + 0.01 and not _feet_supported(world, mob, x, z, feet):
            continue
        hazard_key = (round(float(x) * 2.0), round(float(z) * 2.0), round(float(feet) * 2.0))
        hazards = None if cache is None else cache.setdefault("_hazard", {})
        if hazards is not None and hazard_key in hazards:
            hazardous = hazards[hazard_key]
        else:
            hazardous = is_position_hazardous(world, x, feet, z, max_fall=4, mob=mob)
            if hazards is not None:
                hazards[hazard_key] = hazardous
        if hazardous:
            continue
        if _path_collides(mob, world, x, feet, z, cache):
            continue
        stand = feet
        break
    if cache is not None:
        cache[key] = stand
    return stand


def _body_fits(mob, world, x, z, near_y):
    """True when this mob can stand at (x, z) without hitting a solid."""
    return _stand_y(mob, world, x, z, near_y) is not None


def _walk_line_clear(mob, world, x0, z0, x1, z1, cache=None):
    dist = math.hypot(x1 - x0, z1 - z0)
    if dist <= 1e-4:
        return _stand_y(mob, world, x1, z1, mob.pos[1], cache) is not None
    steps = max(1, int(math.ceil(dist / 0.45)))
    y = float(mob.pos[1])
    for step in range(1, steps + 1):
        t = step / steps
        x = x0 + (x1 - x0) * t
        z = z0 + (z1 - z0) * t
        stand = _stand_y(mob, world, x, z, y, cache)
        if stand is None:
            return False
        y = stand
    return True


def plan_walk(mob, tx, tz, arrive=2.4, span=28):
    """Next point on a walk around solid obstacles, or the target when the line is open.

    The destination itself may sit inside a tree, so a path counts as done once a
    standing spot is within ``arrive`` blocks of it.
    """
    world = getattr(mob, "world", None)
    if world is None:
        return float(tx), float(tz)
    sx, sy, sz = float(mob.pos[0]), float(mob.pos[1]), float(mob.pos[2])
    if math.hypot(tx - sx, tz - sz) <= arrive:
        return float(tx), float(tz)
    cache = {}
    if _walk_line_clear(mob, world, sx, sz, float(tx), float(tz), cache):
        return float(tx), float(tz)

    step = 0.5
    start = (int(round(sx / step)), int(round(sz / step)))
    start_y = _stand_y(mob, world, start[0] * step, start[1] * step, sy, cache)
    if start_y is None:
        found = None
        for radius in range(1, 13):
            for dx in range(-radius, radius + 1):
                for dz in range(-radius, radius + 1):
                    node = (start[0] + dx, start[1] + dz)
                    stand = _stand_y(mob, world, node[0] * step, node[1] * step, sy, cache)
                    if stand is not None:
                        found = (node, stand)
                        break
                if found is not None:
                    break
            if found is not None:
                break
        if found is None:
            return sx, sz
        start, start_y = found

    goal_x, goal_z = float(tx), float(tz)
    best = start
    best_d = math.hypot(start[0] * step - goal_x, start[1] * step - goal_z)
    came = {start: None}
    cost = {start: 0.0}
    height = {start: start_y}
    heap = [(best_d, 0.0, start)]
    seen = 0
    limit = max(8.0, float(span))
    while heap and seen < 1400:
        _est, spent, node = heapq.heappop(heap)
        if spent > cost.get(node, spent) + 1e-6:
            continue
        seen += 1
        nx, nz = node[0] * step, node[1] * step
        dist = math.hypot(nx - goal_x, nz - goal_z)
        if dist < best_d:
            best_d = dist
            best = node
        if dist <= arrive:
            best = node
            break
        here_y = height.get(node, sy)
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            nxt = (node[0] + dx, node[1] + dz)
            wx, wz = nxt[0] * step, nxt[1] * step
            if abs(wx - sx) > limit or abs(wz - sz) > limit:
                continue
            stand = _stand_y(mob, world, wx, wz, here_y, cache)
            if stand is None:
                continue
            if dx and dz:
                if _stand_y(mob, world, nx + dx * step * 0.5, nz, here_y, cache) is None:
                    continue
                if _stand_y(mob, world, nx, nz + dz * step * 0.5, here_y, cache) is None:
                    continue
            new_cost = spent + (step * 1.414 if dx and dz else step)
            if new_cost + 1e-6 >= cost.get(nxt, 1e9):
                continue
            cost[nxt] = new_cost
            came[nxt] = node
            height[nxt] = stand
            heur = math.hypot(wx - goal_x, wz - goal_z)
            heapq.heappush(heap, (new_cost + heur, new_cost, nxt))

    start_d = math.hypot(sx - goal_x, sz - goal_z)
    if best == start and best_d >= start_d - 0.15:
        escape = None
        escape_d = start_d
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            wx, wz = (start[0] + dx) * step, (start[1] + dz) * step
            if _stand_y(mob, world, wx, wz, sy, cache) is None:
                continue
            dist = math.hypot(wx - goal_x, wz - goal_z)
            if dist + 0.05 < escape_d:
                escape_d = dist
                escape = (wx, wz)
        if escape is not None:
            return escape
        return sx, sz
    node = best
    path = [best]
    while True:
        prev = came.get(path[-1])
        if prev is None:
            break
        path.append(prev)
        if prev == start:
            break
    path.reverse()
    if math.hypot(start[0] * step - sx, start[1] * step - sz) > 0.45:
        return start[0] * step, start[1] * step
    look = path[1] if len(path) > 1 else path[0]
    for cand in path[1:]:
        cx, cz = cand[0] * step, cand[1] * step
        if math.hypot(cx - sx, cz - sz) > 2.4:
            break
        if _walk_line_clear(mob, world, sx, sz, cx, cz, cache):
            look = cand
        else:
            break
    return look[0] * step, look[1] * step


class Goal:
    def __init__(self, mob):
        self.mob = mob

    def can_start(self) -> bool:
        return False

    def can_continue(self) -> bool:
        return self.can_start()

    def start(self):
        pass

    def stop(self):
        pass

    def tick(self, dt: float):
        pass


class GoalSelector:
    def __init__(self):
        self.goals = []  # list of (priority, goal)
        self.active_goal = None

    def add_goal(self, priority: int, goal: Goal):
        self.goals.append((priority, goal))
        self.goals.sort(key=lambda item: item[0])

    def tick(self, dt: float):
        # 1. Check if active goal can continue
        if self.active_goal is not None:
            if not self.active_goal.can_continue():
                self.active_goal.stop()
                self.active_goal = None

        # 2. Check in priority order (lowest number = highest priority)
        best_goal = None
        for priority, goal in self.goals:
            if self.active_goal is not None:
                active_priority = next(p for p, g in self.goals if g is self.active_goal)
                if priority >= active_priority:
                    # Current active goal has higher or equal priority; don't preempt
                    break
            if goal.can_start():
                best_goal = goal
                break

        if best_goal is not None and best_goal is not self.active_goal:
            if self.active_goal is not None:
                self.active_goal.stop()
            self.active_goal = best_goal
            self.active_goal.start()

        if self.active_goal is not None:
            self.active_goal.tick(dt)


class PanicGoal(Goal):
    """Triggered when the mob takes damage. Causes the mob to flee rapidly."""

    def __init__(self, mob, speed_mult=2.2):
        super().__init__(mob)
        self.speed_mult = speed_mult
        self.repath_timer = 0.0
        self.target_yaw = 0.0

    def can_start(self) -> bool:
        return bool(self.mob.panic_timer > 0)

    def can_continue(self) -> bool:
        return bool(self.mob.panic_timer > 0)

    def start(self):
        self._pick_flee_direction()

    def stop(self):
        self.mob.desired_speed = 0.0

    def _pick_flee_direction(self):
        self.mob.desired_speed = getattr(self.mob, "run_speed", 2.8)
        if self.mob.panic_source is not None:
            sx, sy, sz = self.mob.panic_source
            dx = self.mob.pos[0] - sx
            dz = self.mob.pos[2] - sz
            if math.hypot(dx, dz) > 1e-4:
                base_angle = math.atan2(-dx, -dz)
            else:
                base_angle = random.uniform(-math.pi, math.pi)
            # Add random jitter to flee heading (-45 to +45 deg)
            preferred = base_angle + random.uniform(-0.75, 0.75)
        else:
            preferred = random.uniform(-math.pi, math.pi)

        safe_yaw = pick_safe_yaw(self.mob, preferred)
        if safe_yaw is not None:
            self.target_yaw = safe_yaw
        else:
            self.target_yaw = preferred
            self.mob.desired_speed = 0.0

        self.repath_timer = random.uniform(0.8, 1.4)

    def tick(self, dt: float):
        self.repath_timer -= dt
        if self.repath_timer <= 0 or not is_direction_safe(self.mob, self.target_yaw):
            self._pick_flee_direction()

        self.mob.target_yaw = self.target_yaw
        if is_direction_safe(self.mob, self.target_yaw):
            self.mob.desired_speed = getattr(self.mob, "run_speed", 2.8)
        else:
            self.mob.desired_speed = 0.0


class EatGrassGoal(Goal):
    """Goal for a sheared sheep to eat a 'grass' block (not 'muddy_grass'), turning it into 'dirt' and regrowing wool."""

    def __init__(self, mob):
        super().__init__(mob)
        self.eat_timer = 0.0
        self.eating = False

    def _find_edible_grass_under(self):
        world = getattr(self.mob, "world", None)
        if world is None:
            return None
        bx = math.floor(self.mob.pos[0])
        by = math.floor(self.mob.pos[1] - 0.1)
        bz = math.floor(self.mob.pos[2])
        # Only eat actual 'grass', explicitly NOT 'muddy_grass'
        if world.get_block(bx, by, bz) == "grass":
            return (bx, by, bz)
        return None

    def _find_nearby_grass(self, radius: int = 4):
        world = getattr(self.mob, "world", None)
        if world is None:
            return None
        bx = math.floor(self.mob.pos[0])
        by = math.floor(self.mob.pos[1] - 0.1)
        bz = math.floor(self.mob.pos[2])
        best = None
        best_dist = 999999.0
        for dy in (-1, 0, 1):
            for dz in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    tx, ty, tz = bx + dx, by + dy, bz + dz
                    if world.get_block(tx, ty, tz) == "grass":
                        # Must have non-solid air/plant above it so sheep can stand on it
                        above = world.get_block(tx, ty + 1, tz)
                        if not world.is_solid(tx, ty + 1, tz) and above not in ("water",):
                            d = dx * dx + dz * dz + abs(dy) * 2
                            if d < best_dist:
                                best_dist = d
                                best = (tx + 0.5, ty + 1.0, tz + 0.5)
        return best

    def can_start(self) -> bool:
        if getattr(self.mob, "panic_timer", 0.0) > 0:
            return False
        if not getattr(self.mob, "sheared", False):
            return False
        if getattr(self.mob, "regrow_cooldown", 0.0) > 0:
            return False
        if self._find_edible_grass_under() is not None:
            return True
        if self._find_nearby_grass() is not None:
            return True
        return False

    def can_continue(self) -> bool:
        if getattr(self.mob, "panic_timer", 0.0) > 0:
            return False
        if not getattr(self.mob, "sheared", False):
            return False
        if self.eating:
            return self.eat_timer > 0 and self._find_edible_grass_under() is not None
        return self.can_start()

    def start(self):
        if self._find_edible_grass_under() is not None:
            self.eating = True
            self.eat_timer = 0.8
            self.mob.desired_speed = 0.0
            self.mob.pitch = -0.8  # Head bowed down eating grass
        else:
            self.eating = False
            self.eat_timer = 0.0

    def stop(self):
        self.eating = False
        self.eat_timer = 0.0
        self.mob.desired_speed = 0.0
        self.mob.pitch = 0.0

    def tick(self, dt: float):
        world = getattr(self.mob, "world", None)
        if world is None:
            return

        under = self._find_edible_grass_under()
        if under is not None and not self.eating:
            self.eating = True
            self.eat_timer = 0.8
            self.mob.desired_speed = 0.0
            self.mob.pitch = -0.8

        if self.eating:
            self.mob.desired_speed = 0.0
            self.mob.pitch = -0.8
            self.eat_timer -= dt
            if self.eat_timer <= 0:
                if under is not None and world.get_block(*under) == "grass":
                    world.set_block(under[0], under[1], under[2], "dirt")
                    self.mob.sheared = False
                    self.mob.regrow_cooldown = 0.0
                self.eating = False
                self.mob.pitch = 0.0
            return

        # Walk toward nearby grass block
        target = self._find_nearby_grass()
        if target is None:
            self.mob.desired_speed = 0.0
            return
        dx = target[0] - self.mob.pos[0]
        dz = target[2] - self.mob.pos[2]
        if math.hypot(dx, dz) > 0.1:
            yaw = math.atan2(-dx, -dz)
            safe_yaw = pick_safe_yaw(self.mob, yaw, world=world)
            if safe_yaw is not None:
                self.mob.target_yaw = safe_yaw
                self.mob.desired_speed = getattr(self.mob, "walk_speed", 1.2)
            else:
                self.mob.desired_speed = 0.0


def _fly_space_clear(world, x, y, z, height, radius, origin_y=None):
    """True when the body can sit here, and the column from its current height is open."""
    if world is None:
        return True
    from server.fluid import is_fluid

    solid = getattr(world, "blocks_movement", None) or world.is_solid
    feet = y if origin_y is None else min(y, origin_y)
    head = (y if origin_y is None else max(y, origin_y)) + height
    min_y = math.floor(feet)
    max_y = math.floor(head - 1e-4)
    min_x = math.floor(x - radius)
    max_x = math.floor(x + radius - 1e-6)
    min_z = math.floor(z - radius)
    max_z = math.floor(z + radius - 1e-6)
    for by in range(min_y, max_y + 1):
        for bz in range(min_z, max_z + 1):
            for bx in range(min_x, max_x + 1):
                if solid(bx, by, bz):
                    return False
                if is_fluid(world.get_block(bx, by, bz)):
                    return False
    return True


def pick_fly_altitude(mob, world):
    """A new cruise height above the ground, higher or lower than where the mob is now."""
    preferred = float(getattr(mob, "fly_height", 1.6))
    if world is None:
        floor = mob.pos[1] - preferred
    else:
        floor = mob._hover_floor(world)
        # No ground within the scan: wander around the current height instead of climbing away.
        if floor >= mob.pos[1] - 0.05:
            floor = mob.pos[1] - preferred
    low = max(1.0, preferred * 0.5)
    high = max(low + 4.0, preferred * 4.0)
    height = float(getattr(mob, "height", 1.0))
    radius = float(getattr(mob, "radius", 0.4))
    x, z = mob.pos[0], mob.pos[2]
    current = float(mob.pos[1])
    spare = None
    for _ in range(8):
        y = floor + random.uniform(low, high)
        if not _fly_space_clear(world, x, y, z, height, radius, current):
            continue
        if abs(y - current) >= 1.25:
            return y
        spare = y
    if spare is not None:
        return spare
    fallback = floor + low
    if _fly_space_clear(world, x, fallback, z, height, radius, current):
        return fallback
    return current


class WanderGoal(Goal):
    """Idle wandering: pauses for random intervals, then walks in a random direction.

    Flying mobs also pick a new altitude each time they pause or set off, so they
    climb and descend instead of holding one height above the ground.
    """

    def __init__(self, mob):
        super().__init__(mob)
        self.state = "idle"  # "idle" or "walk"
        self.timer = random.uniform(1.0, 3.0)
        self.target_yaw = getattr(mob, "yaw", 0.0)
        self.stuck_timer = 0.0
        self._cruise_y = None

    def _flying(self):
        return getattr(self.mob, "can_fly", False)

    def _new_cruise(self):
        if not self._flying():
            return
        self._cruise_y = pick_fly_altitude(self.mob, getattr(self.mob, "world", None))
        self.mob.fly_target_y = self._cruise_y

    def _hold_cruise(self):
        if not self._flying():
            return
        if self._cruise_y is None:
            self._new_cruise()
            return
        self.mob.fly_target_y = self._cruise_y

    def can_start(self) -> bool:
        return getattr(self.mob, "panic_timer", 0.0) <= 0

    def can_continue(self) -> bool:
        return getattr(self.mob, "panic_timer", 0.0) <= 0

    def start(self):
        self.state = "idle"
        self.timer = random.uniform(1.5, 4.0)
        self.mob.desired_speed = 0.0
        self._cruise_y = None
        self._new_cruise()

    def stop(self):
        self.mob.desired_speed = 0.0

    def tick(self, dt: float):
        self.timer -= dt
        self._hold_cruise()

        if self.state == "idle":
            self.mob.desired_speed = 0.0
            if self.timer <= 0:
                # Switch to walking
                turn = random.uniform(-1.8, 1.8)
                preferred_yaw = (self.mob.yaw + turn + math.pi) % (2 * math.pi) - math.pi
                safe_yaw = pick_safe_yaw(self.mob, preferred_yaw)
                if safe_yaw is not None:
                    self.state = "walk"
                    self.timer = random.uniform(2.0, 4.5)
                    self.mob.desired_speed = getattr(self.mob, "walk_speed", 1.2)
                    self.target_yaw = safe_yaw
                    self.mob.target_yaw = self.target_yaw
                    self.stuck_timer = 0.0
                    self._new_cruise()
                else:
                    self.timer = random.uniform(1.0, 2.5)

        elif self.state == "walk":
            if not is_direction_safe(self.mob, self.target_yaw):
                safe_yaw = pick_safe_yaw(self.mob, self.target_yaw)
                if safe_yaw is not None:
                    self.target_yaw = safe_yaw
                    self.mob.target_yaw = self.target_yaw
                else:
                    self.state = "idle"
                    self.timer = random.uniform(1.5, 3.5)
                    self.mob.desired_speed = 0.0
                    self._new_cruise()
                    return

            self.mob.desired_speed = getattr(self.mob, "walk_speed", 1.2)
            self.mob.target_yaw = self.target_yaw

            # Check if stuck against a wall
            hspeed = math.hypot(self.mob.vel[0], self.mob.vel[2])
            if hspeed < 0.1 and self.mob.desired_speed > 0:
                self.stuck_timer += dt
                if self.stuck_timer > 0.6:
                    # Switch to idle early to pick new direction next time
                    self.state = "idle"
                    self.timer = random.uniform(1.5, 3.5)
                    self.mob.desired_speed = 0.0
                    self._new_cruise()
            else:
                self.stuck_timer = max(0.0, self.stuck_timer - dt)

            if self.timer <= 0:
                self.state = "idle"
                self.timer = random.uniform(2.0, 5.0)
                self.mob.desired_speed = 0.0
                self._new_cruise()


def _try_arcane_venom(mob, target):
    """Venom wrap only after an attacked arcane arachnid lands a melee hit."""
    if getattr(mob, "mob_type", "") != "arcane_arachnid":
        return
    if target is None or getattr(mob, "aggro", None) is not target:
        return
    if not hasattr(target, "bind"):
        return
    if getattr(target, "bound_kind", "") == "silk":
        return
    target.bind(3.2, "venom")
    _sync_bound_player(getattr(mob, "world", None), target)


class RetaliateGoal(Goal):
    """Stays calm until something hits it, then chases that attacker."""

    def __init__(self, mob, target_range=12.0, reach=1.4, damage=2.0, cooldown=1.0):
        super().__init__(mob)
        self.attack = None
        self.target_range = float(target_range)
        self.reach = float(reach)
        self.damage = float(damage)
        self.cooldown = float(cooldown)

    def _attacker(self):
        target = getattr(self.mob, "aggro", None)
        if target is None or not getattr(target, "alive", True) or getattr(target, "dead", False):
            return None
        if not getattr(target, "survival", True):
            return None
        mx, my, mz = self.mob.pos
        px, py, pz = target.pos
        if (px - mx) ** 2 + (py - my) ** 2 + (pz - mz) ** 2 > self.target_range ** 2:
            return None
        return target

    def can_start(self) -> bool:
        return self._attacker() is not None

    def can_continue(self) -> bool:
        return self._attacker() is not None

    def start(self):
        if self.attack is None:
            self.attack = ZombieAttackGoal(
                self.mob, target_range=self.target_range, reach=self.reach, damage=self.damage, cooldown=self.cooldown
            )
        self.attack.target = self._attacker()
        self.attack.start()

    def stop(self):
        if self.attack is not None:
            self.attack.stop()

    def tick(self, dt: float):
        target = self._attacker()
        if target is None:
            self.mob.desired_speed = 0.0
            return
        self.attack.target = target
        self.mob.fly_target_y = target.pos[1] + 0.3
        self.attack.tick(dt)


class ZombieAttackGoal(Goal):
    """Hostile attack goal for Zombie:

    - Detects closest alive survival player within target_range (16 blocks).
    - Chases the player at mob.run_speed.
    - Attacks when within melee reach (e.g. 1.5 blocks), applying damage, knockback, and hurt_time.
    """

    def __init__(self, mob, target_range=16.0, reach=1.5, damage=3.0, cooldown=1.0):
        super().__init__(mob)
        self.target_range = float(target_range)
        self.reach = float(reach)
        self.damage = float(damage)
        self.cooldown = float(cooldown)
        self.attack_timer = 0.0
        self.target = None
        self.repath_timer = 0.0

    def _get_target_candidates(self):
        world = getattr(self.mob, "world", None)
        if world is None:
            return []
        players = []
        if hasattr(world, "players") and world.players:
            players.extend(world.players.values())
        single = getattr(world, "_singleplayer_player", None)
        if single is not None and single not in players:
            players.append(single)
        return players

    def _find_closest_player(self):
        candidates = self._get_target_candidates()
        best_p = None
        best_dist_sq = self.target_range * self.target_range
        mx, my, mz = self.mob.pos
        for p in candidates:
            if not getattr(p, "alive", True) or getattr(p, "dead", False):
                continue
            if not getattr(p, "survival", True):
                continue
            from server.silkin import player_hidden_from_hostiles

            if player_hidden_from_hostiles(p):
                continue
            px, py, pz = p.pos
            dx = px - mx
            dy = py - my
            dz = pz - mz
            dist_sq = dx * dx + dy * dy + dz * dz
            if dist_sq <= best_dist_sq:
                best_dist_sq = dist_sq
                best_p = p
        return best_p

    def can_start(self) -> bool:
        self.target = self._find_closest_player()
        return self.target is not None

    def can_continue(self) -> bool:
        if self.target is None:
            return False
        from server.silkin import player_hidden_from_hostiles

        if player_hidden_from_hostiles(self.target):
            return False
        if not getattr(self.target, "alive", True) or getattr(self.target, "dead", False):
            return False
        if not getattr(self.target, "survival", True):
            return False
        mx, my, mz = self.mob.pos
        px, py, pz = self.target.pos
        dist_sq = (px - mx) ** 2 + (py - my) ** 2 + (pz - mz) ** 2
        return dist_sq <= (self.target_range * self.target_range)

    def start(self):
        self.repath_timer = 0.0

    def stop(self):
        self.target = None
        self.mob.desired_speed = 0.0

    def tick(self, dt: float):
        if self.attack_timer > 0:
            self.attack_timer = max(0.0, self.attack_timer - dt)

        # Re-evaluate target or track current target
        if self.target is not None and not getattr(self.target, "survival", True):
            self.target = None
        if self.target is None or not getattr(self.target, "alive", True):
            self.target = self._find_closest_player()
            if self.target is None:
                self.mob.desired_speed = 0.0
                return

        mx, my, mz = self.mob.pos
        px, py, pz = self.target.pos
        dx = px - mx
        dy = py - my
        dz = pz - mz
        dist_xz = math.hypot(dx, dz)
        dist_3d = math.sqrt(dx * dx + dy * dy + dz * dz)

        # Chase towards player
        self.repath_timer -= dt
        if self.repath_timer <= 0:
            self.repath_timer = 0.1
            if dist_xz > 0.05:
                desired_yaw = math.atan2(-dx, -dz)
                world = getattr(self.mob, "world", None)
                safe_yaw = pick_safe_yaw(self.mob, desired_yaw, world=world)
                if safe_yaw is not None:
                    self.mob.target_yaw = safe_yaw
                    self.mob.desired_speed = getattr(self.mob, "run_speed", 2.4)
                else:
                    self.mob.target_yaw = desired_yaw
                    self.mob.desired_speed = 0.0

        # Attack if in melee range
        if dist_3d <= self.reach or (dist_xz <= self.reach and abs(dy) <= 2.0):
            if self.attack_timer <= 0:
                self.attack_timer = self.cooldown
                self._execute_attack(self.target)

    def _execute_attack(self, target):
        target.take_damage(self.damage)
        if getattr(target, "dead", False):
            target.death_cause = f"slain by a {getattr(self.mob, 'name', 'Zombie')}"
        mx, my, mz = self.mob.pos
        px, py, pz = target.pos
        dx = px - mx
        dz = pz - mz
        klen = math.hypot(dx, dz) or 1.0
        kdx = dx / klen
        kdz = dz / klen
        kb_speed = 4.5
        new_vel = [kdx * kb_speed, 3.2, kdz * kb_speed]

        if hasattr(target, "vel"):
            target.vel = list(new_vel)
        target.hurt_time = 0.4

        # Multiplayer sync if running on server
        world = getattr(self.mob, "world", None)
        server = getattr(world, "server", None)
        if server is not None:
            target_uuid = getattr(target, "uuid", None)
            target_client = server.clients.get(target_uuid)
            if target_client is not None:
                target_client.vel = list(new_vel)
                target_client.send({
                    "type": "player_knockback",
                    "vel": new_vel,
                })
                server._send_player_health(target_client, target)
                server.broadcast({
                    "type": "player_hurt",
                    "uuid": target_uuid,
                    "hurt_time": target.hurt_time,
                })
                if getattr(target, "dead", False):
                    server._respawn_client_player(target_client, target, cause="slain by Zombie")
        _try_arcane_venom(self.mob, target)


class SkeletonShootGoal(ZombieAttackGoal):
    """Keep a bow on the player: close to bow range, then draw and loose an arrow."""

    def __init__(self, mob, target_range=16.0, preferred=14.0, bow_id="wood_bow", arrow_id="arrow"):
        super().__init__(mob, target_range=target_range, reach=preferred, damage=0.0, cooldown=1.6)
        self.preferred = float(preferred)
        self.bow_id = bow_id
        self.arrow_id = arrow_id
        self.draw = 0.0
        self.reload = 0.0

    def stop(self):
        super().stop()
        self.draw = 0.0
        self.mob.bow_pull = 0.0

    def tick(self, dt: float):
        if self.target is None or not getattr(self.target, "alive", True) or getattr(self.target, "dead", False):
            self.target = self._find_closest_player()
            if self.target is None:
                self.mob.desired_speed = 0.0
                self.mob.bow_pull = 0.0
                self.draw = 0.0
                return

        from server.ranged import ARROWS, BOWS, aim_direction, fire_arrow, shot_origin

        bow = BOWS.get(self.bow_id)
        arrow = ARROWS.get(self.arrow_id)
        mx, my, mz = self.mob.pos
        px, py, pz = self.target.pos
        eye = float(getattr(self.target, "eye", 1.62) or 1.62)
        aim_y = py + eye * 0.85
        origin_y = my + float(getattr(self.mob, "eye", 1.62) or 1.62)
        dx = px - mx
        dy = aim_y - origin_y
        dz = pz - mz
        dist_xz = math.hypot(dx, dz)
        if dist_xz > 0.05:
            self.mob.target_yaw = math.atan2(-dx, -dz)
        self.mob.pitch = max(-1.2, min(1.2, math.atan2(dy, max(dist_xz, 0.05))))
        self.mob.target_pitch = self.mob.pitch

        blocked = False
        world = getattr(self.mob, "world", None)
        if world is not None and dist_xz > 1.0 and hasattr(world, "raycast"):
            hit = world.raycast(mx, origin_y, mz, dx, dy, dz, dist_xz, solid_only=True)
            if hit is not None and float(hit.get("dist", dist_xz)) < dist_xz - 0.4:
                blocked = True

        if self.reload > 0.0:
            self.reload = max(0.0, self.reload - dt)

        if dist_xz > self.preferred or blocked or bow is None or arrow is None:
            self.mob.desired_speed = getattr(self.mob, "run_speed", 2.1)
            self.draw = 0.0
            self.mob.bow_pull = 0.0
            return

        self.mob.desired_speed = 0.0
        if self.reload > 0.0:
            self.draw = 0.0
            self.mob.bow_pull = 0.0
            return
        draw_time = bow.draw_time if bow.draw_time else 0.9
        self.draw += dt
        self.mob.bow_pull = min(1.0, self.draw / draw_time)
        if self.draw < draw_time:
            return
        self.draw = 0.0
        self.mob.bow_pull = 0.0
        if world is None:
            return
        direction = aim_direction(bow, 1.0, (dx, dy, dz))
        origin = shot_origin(self.mob.pos, getattr(self.mob, "eye", 1.62), direction)
        fire_arrow(
            world, bow, arrow, origin, direction, 1.0, owner=str(self.mob.uuid), recoverable=False
        )
        self.reload = random.uniform(1.25, 2.0)


class SpiderAttackGoal(Goal):
    """Hostile attack goal for Spider:
    - Only targets the player in low skylight (<= 10) and low infrared light (<= 10).
    - If either skylight or infrared light is > 10, the spider does not target the player.
    - Chases the player at mob.run_speed, climbing walls and ceilings to pursue.
    - Attacks when within melee reach, applying damage, knockback, and hurt_time.
    """

    def __init__(self, mob, target_range=16.0, reach=1.8, damage=2.5, cooldown=1.0):
        super().__init__(mob)
        self.target_range = float(target_range)
        self.reach = float(reach)
        self.damage = float(damage)
        self.cooldown = float(cooldown)
        self.attack_timer = 0.0
        self.target = None
        self.repath_timer = 0.0

    def _get_target_candidates(self):
        world = getattr(self.mob, "world", None)
        if world is None:
            return []
        players = []
        if hasattr(world, "players") and world.players:
            players.extend(world.players.values())
        single = getattr(world, "_singleplayer_player", None)
        if single is not None and single not in players:
            players.append(single)
        return players

    def _find_closest_player(self):
        if hasattr(self.mob, "can_target_player") and not self.mob.can_target_player():
            return None
        candidates = self._get_target_candidates()
        best_p = None
        best_dist_sq = self.target_range * self.target_range
        mx, my, mz = self.mob.pos
        for p in candidates:
            if not getattr(p, "alive", True) or getattr(p, "dead", False):
                continue
            if not getattr(p, "survival", True):
                continue
            from server.silkin import player_hidden_from_hostiles

            if player_hidden_from_hostiles(p):
                continue
            if hasattr(self.mob, "can_target_player") and not self.mob.can_target_player(player=p):
                continue
            px, py, pz = p.pos
            dx = px - mx
            dy = py - my
            dz = pz - mz
            dist_sq = dx * dx + dy * dy + dz * dz
            if dist_sq <= best_dist_sq:
                best_dist_sq = dist_sq
                best_p = p
        return best_p

    def can_start(self) -> bool:
        if hasattr(self.mob, "can_target_player") and not self.mob.can_target_player():
            return False
        self.target = self._find_closest_player()
        return self.target is not None

    def can_continue(self) -> bool:
        if self.target is None:
            return False
        from server.silkin import player_hidden_from_hostiles

        if player_hidden_from_hostiles(self.target):
            return False
        if hasattr(self.mob, "can_target_player") and not self.mob.can_target_player(player=self.target):
            return False
        if not getattr(self.target, "alive", True) or getattr(self.target, "dead", False):
            return False
        if not getattr(self.target, "survival", True):
            return False
        mx, my, mz = self.mob.pos
        px, py, pz = self.target.pos
        dist_sq = (px - mx) ** 2 + (py - my) ** 2 + (pz - mz) ** 2
        return dist_sq <= (self.target_range * self.target_range)

    def start(self):
        self.repath_timer = 0.0

    def stop(self):
        self.target = None
        self.mob.desired_speed = 0.0

    def tick(self, dt: float):
        if self.attack_timer > 0:
            self.attack_timer = max(0.0, self.attack_timer - dt)

        if self.target is None or not getattr(self.target, "alive", True):
            self.target = self._find_closest_player()
            if self.target is None:
                self.mob.desired_speed = 0.0
                return

        if hasattr(self.mob, "can_target_player") and not self.mob.can_target_player(player=self.target):
            self.stop()
            return

        mx, my, mz = self.mob.pos
        px, py, pz = self.target.pos
        dx = px - mx
        dy = py - my
        dz = pz - mz
        dist_xz = math.hypot(dx, dz)
        dist_3d = math.sqrt(dx * dx + dy * dy + dz * dz)

        # Repath towards target
        self.repath_timer -= dt
        if self.repath_timer <= 0:
            self.repath_timer = 0.1
            if dist_xz > 0.05:
                desired_yaw = math.atan2(-dx, -dz)
                self.mob.target_yaw = desired_yaw
                self.mob.desired_speed = getattr(self.mob, "run_speed", 3.0)

        # If on ceiling and target is below, can descend/drop
        if getattr(self.mob, "on_ceiling", False) and dy < -2.0 and dist_xz < 2.0:
            self.mob.on_ceiling = False
            self.mob.vel[1] = -2.0

        # Melee attack
        if dist_3d <= self.reach or (dist_xz <= self.reach and abs(dy) <= 2.0):
            if self.attack_timer <= 0:
                self.attack_timer = self.cooldown
                self._execute_attack(self.target)

    def _execute_attack(self, target):
        target.take_damage(self.damage)
        if getattr(target, "dead", False):
            target.death_cause = f"slain by a {getattr(self.mob, 'name', 'Spider')}"
        mx, my, mz = self.mob.pos
        px, py, pz = target.pos
        dx = px - mx
        dz = pz - mz
        klen = math.hypot(dx, dz) or 1.0
        kdx = dx / klen
        kdz = dz / klen
        kb_speed = 4.0
        new_vel = [kdx * kb_speed, 2.5, kdz * kb_speed]

        if hasattr(target, "vel"):
            target.vel = list(new_vel)
        target.hurt_time = 0.4

        # Multiplayer sync if running on server
        world = getattr(self.mob, "world", None)
        server = getattr(world, "server", None)
        if server is not None:
            target_uuid = getattr(target, "uuid", None)
            target_client = server.clients.get(target_uuid)
            if target_client is not None:
                target_client.vel = list(new_vel)
                target_client.send({
                    "type": "player_knockback",
                    "vel": new_vel,
                })
                server._send_player_health(target_client, target)
                server.broadcast({
                    "type": "player_hurt",
                    "uuid": target_uuid,
                    "hurt_time": target.hurt_time,
                })
                if getattr(target, "dead", False):
                    server._respawn_client_player(target_client, target, cause="slain by Spider")


class BreedGoal(Goal):
    """Walk toward another animal of the same kind that has been fed, then have young."""

    def __init__(self, mob, mate_range=8.0, meet_distance=1.3):
        super().__init__(mob)
        self.mate_range = float(mate_range)
        self.meet_distance = float(meet_distance)
        self.mate = None

    def _mate(self):
        mob = self.mob
        world = getattr(mob, "world", None)
        if world is None or mob.love_time <= 0.0 or mob.is_baby:
            return None
        best = None
        best_dist = self.mate_range
        mx, my, mz = mob.pos
        for entity in world.entities:
            if entity is mob or not getattr(entity, "is_mob", False):
                continue
            if not getattr(entity, "alive", True) or entity.mob_type != mob.mob_type:
                continue
            if getattr(entity, "love_time", 0.0) <= 0.0 or getattr(entity, "is_baby", False):
                continue
            dist = math.sqrt((entity.pos[0] - mx) ** 2 + (entity.pos[1] - my) ** 2 + (entity.pos[2] - mz) ** 2)
            if dist < best_dist:
                best = entity
                best_dist = dist
        return best

    def can_start(self):
        self.mate = self._mate()
        return self.mate is not None

    def can_continue(self):
        if self.mob.love_time <= 0.0 or self.mob.is_baby:
            return False
        mate = self.mate
        if mate is None or not getattr(mate, "alive", False) or getattr(mate, "love_time", 0.0) <= 0.0:
            self.mate = self._mate()
        return self.mate is not None

    def stop(self):
        self.mob.desired_speed = 0.0
        self.mate = None

    def tick(self, dt):
        mate = self.mate
        if mate is None:
            self.mob.desired_speed = 0.0
            return
        dx = mate.pos[0] - self.mob.pos[0]
        dy = mate.pos[1] - self.mob.pos[1]
        dz = mate.pos[2] - self.mob.pos[2]
        dist = math.hypot(dx, dz)
        if dist <= self.meet_distance and abs(dy) < 1.25:
            if self.mob.id <= mate.id:
                give_birth(self.mob, mate)
            self.mob.desired_speed = 0.0
            return
        self.mob.target_yaw = math.atan2(-dx, -dz)
        self.mob.desired_speed = self.mob.walk_speed


class TemptGoal(Goal):
    """Walk toward a player holding this animal's breeding food, and stop short of them."""

    def __init__(self, mob, follow_range=10.0, stop_distance=2.5):
        super().__init__(mob)
        self.follow_range = float(follow_range)
        self.stop_distance = float(stop_distance)
        self.player = None

    def _players(self):
        world = getattr(self.mob, "world", None)
        if world is None:
            return []
        found = []
        players = getattr(world, "players", None)
        if isinstance(players, dict):
            found.extend(players.values())
        single = getattr(world, "_singleplayer_player", None)
        if single is not None and all(single is not other for other in found):
            found.append(single)
        return found

    def _holder(self):
        mob = self.mob
        if not getattr(mob, "breed_food", ()) or not hasattr(mob, "accepts_food"):
            return None
        best = None
        best_dist = self.follow_range
        mx, my, mz = mob.pos
        for player in self._players():
            if getattr(player, "dead", False) or not getattr(player, "pos", None):
                continue
            held = getattr(player, "held_item", "") or ""
            if not mob.accepts_food(held):
                continue
            dx = player.pos[0] - mx
            dy = player.pos[1] - my
            dz = player.pos[2] - mz
            if abs(dy) > 4.0:
                continue
            dist = math.hypot(dx, dz)
            if dist <= best_dist:
                best = player
                best_dist = dist
        return best

    def can_start(self) -> bool:
        self.player = self._holder()
        return self.player is not None

    def tick(self, dt: float):
        player = self.player
        mob = self.mob
        if player is None:
            mob.desired_speed = 0.0
            return
        dx = player.pos[0] - mob.pos[0]
        dz = player.pos[2] - mob.pos[2]
        dist = math.hypot(dx, dz)
        face = math.atan2(-dx, -dz) if dist > 1e-4 else mob.yaw
        if dist <= self.stop_distance:
            mob.target_yaw = face
            mob.desired_speed = 0.0
            return
        safe = pick_safe_yaw(mob, face, lookahead=1.2)
        if safe is None:
            mob.desired_speed = 0.0
            return
        mob.target_yaw = safe
        mob.desired_speed = mob.walk_speed


_PEN_TALL = None
_PEN_FLUID = None


def _pen_block_sets():
    """Block ids a mob cannot stand on, and ids that count as fluid. Built once."""
    global _PEN_TALL, _PEN_FLUID
    if _PEN_TALL is not None:
        return _PEN_TALL, _PEN_FLUID
    from server.blocks import BLOCKS, is_fence, is_fence_gate, is_wall, is_waterlogged_slab, is_waterlogged_vertical_slab
    from server.fluid import FLUID_LEVELS

    tall = set()
    fluid = set(FLUID_LEVELS)
    for block_id, block in BLOCKS.items():
        if is_fence(block) or is_wall(block) or is_fence_gate(block):
            tall.add(block_id)
        props = getattr(block, "properties", None) or {}
        if props.get("fluid") or is_waterlogged_slab(block_id) or is_waterlogged_vertical_slab(block_id):
            fluid.add(block_id)
    _PEN_TALL = tall
    _PEN_FLUID = fluid
    return tall, fluid


def is_penned(world, mob, limit=16.0):
    """True when no walkable path from the mob reaches more than `limit` blocks away.

    A missing chunk counts as open ground, so an animal at the edge of the loaded
    world is not treated as fenced in. An animal that is not standing on loaded
    ground is not penned either. Open ground bails out after a straight walk, so
    a distant herd does not flood-fill on the frame it is checked.
    """
    from collections import deque

    from server.blocks import AIR, BLOCKS

    tall, fluid = _pen_block_sets()
    get_block = world.get_block
    blocks = BLOCKS
    chunk_key = world.chunk_key
    chunks = world.chunks
    limit_sq = float(limit) * float(limit)
    span = max(1, math.ceil(float(getattr(mob, "height", 0.9)) - 1e-3))

    def loaded(x, y, z):
        return chunk_key(x, y, z) in chunks

    def standable(x, y, z):
        ground_id = get_block(x, y - 1, z)
        ground = blocks.get(ground_id)
        if ground is None or not ground.solid or ground_id in tall or ground_id in fluid:
            return False
        for dy in range(span):
            block_id = get_block(x, y + dy, z)
            if block_id == AIR:
                continue
            if block_id in fluid:
                return False
            block = blocks.get(block_id)
            if block is not None and block.solid:
                return False
        return True

    def farther(x, z):
        return (x - sx) * (x - sx) + (z - sz) * (z - sz) > limit_sq

    sx = math.floor(mob.pos[0])
    sy = math.floor(mob.pos[1] + 1e-3)
    sz = math.floor(mob.pos[2])
    if not loaded(sx, sy, sz):
        return False
    if not standable(sx, sy, sz):
        if loaded(sx, sy - 1, sz) and standable(sx, sy - 1, sz):
            sy -= 1
        else:
            return False

    # A clear line in any cardinal direction means the animal is not shut in.
    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        x, y, z = sx, sy, sz
        for _ in range(int(limit) + 2):
            nx, nz = x + dx, z + dz
            if not loaded(nx, y, nz):
                return False
            nxt = None
            for ny in (y, y + 1, y - 1, y - 2, y - 3, y - 4):
                if ny < 1:
                    continue
                if standable(nx, ny, nz):
                    nxt = ny
                    break
            if nxt is None:
                break
            x, y, z = nx, nxt, nz
            if farther(x, z):
                return False

    start = (sx, sy, sz)
    seen = {start}
    queue = deque([start])
    while queue:
        x, y, z = queue.popleft()
        if farther(x, z):
            return False
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, nz = x + dx, z + dz
            if not loaded(nx, y, nz):
                return False
            for ny in (y, y + 1, y - 1, y - 2, y - 3, y - 4):
                if ny < 1 or (nx, ny, nz) in seen:
                    continue
                if not standable(nx, ny, nz):
                    continue
                if farther(nx, nz):
                    return False
                seen.add((nx, ny, nz))
                queue.append((nx, ny, nz))
                break
        if len(seen) > 2048:
            return False
    return True


def give_birth(parent, mate):
    """Clear love mode, start the breeding cooldown, and spawn the young."""
    parent.love_time = 0.0
    mate.love_time = 0.0
    parent.age = float(parent.breed_cooldown)
    mate.age = float(mate.breed_cooldown)
    world = getattr(parent, "world", None)
    if world is None:
        return []
    lo, hi = parent.baby_count
    count = random.randint(int(lo), int(hi))
    babies = []
    for _ in range(count):
        angle = random.random() * math.tau
        pos = [
            (parent.pos[0] + mate.pos[0]) * 0.5 + math.cos(angle) * 0.35,
            parent.pos[1],
            (parent.pos[2] + mate.pos[2]) * 0.5 + math.sin(angle) * 0.35,
        ]

        def paint(mob, parent=parent, mate=mate):
            if hasattr(parent, "color") and hasattr(mob, "color"):
                source = parent if random.random() < 0.5 else mate
                mob.color = getattr(source, "color", mob.color)
                mob.sheared = False

        babies.append(
            world.spawn_mob(
                parent.mob_type,
                pos=pos,
                yaw=random.uniform(-math.pi, math.pi),
                baby=True,
                after_init=paint,
            )
        )
    return babies


def _sync_bound_player(world, player):
    server = getattr(world, "server", None) if world is not None else None
    if server is None or player is None:
        return
    target_uuid = getattr(player, "uuid", None)
    target_client = server.clients.get(target_uuid)
    if target_client is None:
        return
    target_client.pos = list(player.pos)
    target_client.vel = list(getattr(player, "vel", [0.0, 0.0, 0.0]))
    target_client.send({"type": "teleport", "pos": list(player.pos), "vel": list(target_client.vel)})
    server._send_player_health(target_client, player)
    if hasattr(server, "broadcast_player_state"):
        server.broadcast_player_state(target_uuid)


def near_island_edge(world, x, z, margin=3):
    if world is None or str(getattr(world, "dimension", "overworld")) != "skylands":
        return False
    import numpy as np
    from server.skylands import island_fields

    seed = getattr(world, "seed", 0)
    ix = int(math.floor(x))
    iz = int(math.floor(z))
    reach = max(1, int(margin))
    xs = np.arange(ix - reach, ix + reach + 1, dtype=np.float64)
    zs = np.arange(iz - reach, iz + reach + 1, dtype=np.float64)
    xx, zz = np.meshgrid(xs, zs, indexing="xy")
    present, top, _thickness = island_fields(xx, zz, seed)
    void = (~present) | (top <= 0)
    dx = np.arange(-reach, reach + 1)
    dz = np.arange(-reach, reach + 1)
    dxx, dzz = np.meshgrid(dx, dz, indexing="xy")
    disk = (dxx * dxx + dzz * dzz) <= reach * reach
    return bool(np.any(void[disk]))


_LOG_INDICES = None


def _log_block_indices():
    global _LOG_INDICES
    if _LOG_INDICES is None:
        from server.blocks import BY_INDEX

        ids = set()
        for index, block in enumerate(BY_INDEX):
            if block is not None and str(getattr(block, "id", "")).endswith("_log"):
                ids.add(index)
        _LOG_INDICES = ids
    return _LOG_INDICES


def _is_passable(block_id):
    if not block_id or block_id == "air":
        return True
    from server.blocks import BLOCKS
    from server.fluid import get_fluid_type

    if get_fluid_type(block_id):
        return True
    info = BLOCKS.get(block_id)
    if info is None:
        return True
    if (getattr(info, "properties", None) or {}).get("leaf"):
        return False
    return not bool(getattr(info, "solid", False))


def _nearby_log(world, pos, radius=12):
    """Closest loaded trunk base and an air perch beside it."""
    if world is None:
        return None
    import numpy as np
    from server.blocks import CHUNK_SIZE

    bx = int(math.floor(pos[0]))
    by = int(math.floor(pos[1]))
    bz = int(math.floor(pos[2]))
    log_ids = _log_block_indices()
    if not log_ids:
        return None
    best = None
    best_d = radius * radius + 1
    chunks = getattr(world, "chunks", None) or {}
    log_list = list(log_ids)
    min_cx = (bx - radius) // CHUNK_SIZE
    max_cx = (bx + radius) // CHUNK_SIZE
    min_cz = (bz - radius) // CHUNK_SIZE
    max_cz = (bz + radius) // CHUNK_SIZE
    min_cy = (by - 2) // CHUNK_SIZE
    max_cy = (by + 8) // CHUNK_SIZE
    for cx in range(min_cx, max_cx + 1):
        for cy in range(min_cy, max_cy + 1):
            for cz in range(min_cz, max_cz + 1):
                chunk = chunks.get((cx, cy, cz))
                if chunk is None:
                    continue
                origin_x = cx * CHUNK_SIZE
                origin_y = cy * CHUNK_SIZE
                origin_z = cz * CHUNK_SIZE
                mask = np.isin(chunk.data, log_list)
                if not mask.any():
                    continue
                ys, zs, xs = np.nonzero(mask)
                for ly, lz, lx in zip(ys.tolist(), zs.tolist(), xs.tolist()):
                    wx = origin_x + int(lx)
                    wy = origin_y + int(ly)
                    wz = origin_z + int(lz)
                    dx = wx - bx
                    dz = wz - bz
                    dist = dx * dx + dz * dz
                    if dist >= best_d:
                        continue
                    below = world.get_block(wx, wy - 1, wz)
                    if isinstance(below, str) and below.endswith("_log"):
                        continue
                    perch = _perch_beside(world, wx, wy, wz)
                    if perch is None:
                        continue
                    best_d = dist
                    best = perch
    return best


def _perch_beside(world, lx, ly, lz):
    """Stand on the ground beside a trunk, not up in the leaves."""
    y = ly
    for _ in range(32):
        below = world.get_block(lx, y - 1, lz)
        if not isinstance(below, str) or not below.endswith("_log"):
            break
        y -= 1
    for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        px, pz = lx + dx, lz + dz
        ground = _ground_under(world, px + 0.5, pz + 0.5, y + 1)
        gy = int(math.floor(ground))
        if _is_passable(world.get_block(px, gy, pz)) and _is_passable(world.get_block(px, gy + 1, pz)):
            return {
                "log": (lx + 0.5, float(y), lz + 0.5),
                "pos": (px + 0.5, float(gy), pz + 0.5),
            }
    return {
        "log": (lx + 0.5, float(y), lz + 0.5),
        "pos": (lx + 1.5, float(y), lz + 0.5),
    }


def _is_stand_surface(block_id):
    if not block_id or block_id == "air":
        return False
    from server.blocks import BLOCKS

    info = BLOCKS.get(block_id)
    if info is None or not bool(getattr(info, "solid", False)):
        return False
    props = getattr(info, "properties", None) or {}
    if props.get("leaf"):
        return False
    return True


def _ground_under(world, x, z, near_y, cache=None):
    if world is None:
        return float(near_y)
    ix = int(math.floor(x))
    iz = int(math.floor(z))
    start = int(math.floor(near_y)) + 2
    key = (ix, iz, start)
    if cache is not None and key in cache:
        return cache[key]
    ground = float(near_y)
    for y in range(start, max(1, start - 24), -1):
        block = world.get_block(ix, y, iz)
        if _is_stand_surface(block):
            ground = float(y + 1)
            break
    if cache is not None:
        cache[key] = ground
    return ground


class OrbShootGoal(ZombieAttackGoal):
    """Cloud spirits keep their distance and fire holy orbs that knock the player back."""

    def __init__(self, mob, target_range=18.0, preferred=10.0, orb_id="holy_orb", damage=3.0, knockback=9.5, speed=13.0):
        super().__init__(mob, target_range=target_range, reach=preferred, damage=damage, cooldown=1.8)
        self.preferred = float(preferred)
        self.orb_id = orb_id
        self.knockback = float(knockback)
        self.speed = float(speed)
        self.reload = 0.0

    def tick(self, dt: float):
        if self.reload > 0.0:
            self.reload = max(0.0, self.reload - dt)
        if self.target is None or not getattr(self.target, "alive", True) or getattr(self.target, "dead", False):
            self.target = self._find_closest_player()
            if self.target is None:
                self.mob.desired_speed = 0.0
                return

        mx, my, mz = self.mob.pos
        px, py, pz = self.target.pos
        eye = float(getattr(self.target, "eye", 1.62) or 1.62)
        aim_y = py + eye * 0.7
        origin_y = my + float(getattr(self.mob, "eye", 0.85) or 0.85)
        dx = px - mx
        dy = aim_y - origin_y
        dz = pz - mz
        dist_xz = math.hypot(dx, dz)
        if dist_xz > 0.05:
            self.mob.target_yaw = math.atan2(-dx, -dz)
        self.mob.pitch = max(-1.2, min(1.2, math.atan2(dy, max(dist_xz, 0.05))))
        self.mob.target_pitch = self.mob.pitch
        self.mob.fly_target_y = max(my, py + 1.2)

        blocked = False
        world = getattr(self.mob, "world", None)
        if world is not None and dist_xz > 1.0 and hasattr(world, "raycast"):
            hit = world.raycast(mx, origin_y, mz, dx, dy, dz, dist_xz, solid_only=True)
            if hit is not None and float(hit.get("dist", dist_xz)) < dist_xz - 0.4:
                blocked = True

        if dist_xz > self.preferred or blocked:
            self.mob.desired_speed = getattr(self.mob, "run_speed", 2.6)
            return

        self.mob.desired_speed = 0.0
        if self.reload > 0.0 or world is None:
            return
        length = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
        direction = (dx / length, dy / length, dz / length)
        origin = [mx + direction[0] * 0.6, origin_y, mz + direction[2] * 0.6]
        vel = [direction[0] * self.speed, direction[1] * self.speed, direction[2] * self.speed]
        world.spawn_arrow(
            self.orb_id,
            pos=origin,
            vel=vel,
            damage=self.damage,
            power=1.0,
            gravity=0.0,
            owner=str(getattr(self.mob, "uuid", "") or ""),
            recoverable=False,
            knockback=self.knockback,
        )
        self.reload = random.uniform(1.4, 2.2)


class CatchGoal(Goal):
    """Arcane arachnids catch well-fed players, wrap them in silk, feed in a tree, then release them."""

    HUNT_HUNGER = 12.0
    RELEASE_HUNGER = 6.0
    FEED_RATE = 1.6
    EDGE_MARGIN = 3

    def __init__(self, mob, target_range=16.0, reach=1.8, damage=2.0):
        super().__init__(mob)
        self.target_range = float(target_range)
        self.reach = float(reach)
        self.damage = float(damage)
        self.target = None
        self.phase = "chase"
        self.tree = None
        self.repath_timer = 0.0
        self.feed_timer = 0.0
        self.carry_time = 0.0

    def _get_target_candidates(self):
        world = getattr(self.mob, "world", None)
        if world is None:
            return []
        players = []
        if hasattr(world, "players") and world.players:
            players.extend(world.players.values())
        single = getattr(world, "_singleplayer_player", None)
        if single is not None and single not in players:
            players.append(single)
        return players

    def _huntable(self, player):
        if player is None:
            return False
        if not getattr(player, "alive", True) or getattr(player, "dead", False):
            return False
        if not getattr(player, "survival", True):
            return False
        if getattr(player, "carried_by", None) not in (None, self.mob):
            return False
        from server.silkin import player_hidden_from_hostiles

        if player_hidden_from_hostiles(player):
            return False
        if float(getattr(player, "hunger", 20.0) or 0.0) < self.HUNT_HUNGER:
            return False
        world = getattr(self.mob, "world", None)
        if near_island_edge(world, player.pos[0], player.pos[2], self.EDGE_MARGIN):
            return False
        if near_island_edge(world, self.mob.pos[0], self.mob.pos[2], self.EDGE_MARGIN):
            return False
        return True

    def _find_closest_player(self):
        best_p = None
        best_dist_sq = self.target_range * self.target_range
        mx, my, mz = self.mob.pos
        for player in self._get_target_candidates():
            if not self._huntable(player):
                continue
            px, py, pz = player.pos
            dist_sq = (px - mx) ** 2 + (py - my) ** 2 + (pz - mz) ** 2
            if dist_sq <= best_dist_sq:
                best_dist_sq = dist_sq
                best_p = player
        return best_p

    def can_start(self) -> bool:
        if getattr(self.mob, "prey", None) is not None:
            self.target = self.mob.prey
            return True
        self.target = self._find_closest_player()
        return self.target is not None

    def can_continue(self) -> bool:
        if self.phase != "chase":
            return self.target is not None and getattr(self.target, "alive", True) and not getattr(self.target, "dead", False)
        if self.target is None or not getattr(self.target, "alive", True) or getattr(self.target, "dead", False):
            return False
        if float(getattr(self.target, "hunger", 20.0) or 0.0) < self.HUNT_HUNGER:
            return False
        mx, my, mz = self.mob.pos
        px, py, pz = self.target.pos
        return (px - mx) ** 2 + (py - my) ** 2 + (pz - mz) ** 2 <= (self.target_range * self.target_range)

    def start(self):
        self.repath_timer = 0.0
        self._stay_on_ground()
        if getattr(self.mob, "prey", None) is not None:
            self.target = self.mob.prey
            self.phase = "carry"
        else:
            self.phase = "chase"

    def stop(self):
        if self.phase == "chase":
            self.target = None
        if getattr(self.mob, "prey", None) is None:
            self._allow_climb()
        self.mob.desired_speed = 0.0

    def _stay_on_ground(self):
        self.mob.can_climb = False
        self.mob.climbing = False
        self.mob.on_ceiling = False
        if abs(self.mob.vel[1]) > 0.1:
            self.mob.vel[1] = 0.0

    def _allow_climb(self):
        self.mob.can_climb = True

    def _chase_toward(self, tx, ty, tz, dt):
        mx, my, mz = self.mob.pos
        dx = tx - mx
        dz = tz - mz
        dist_xz = math.hypot(dx, dz)
        self.repath_timer -= dt
        if self.repath_timer <= 0.0:
            self.repath_timer = 0.15
            if dist_xz > 0.05:
                self.mob.target_yaw = math.atan2(-dx, -dz)
                self.mob.desired_speed = getattr(self.mob, "run_speed", 3.1)
        return dist_xz

    def _carry_toward(self, tx, ty, tz, dt):
        self._chase_toward(tx, ty, tz, dt)

    def _wrap(self, player):
        world = getattr(self.mob, "world", None)
        player.take_damage(self.damage)
        if getattr(player, "dead", False):
            player.death_cause = f"slain by a {getattr(self.mob, 'name', 'Arcane Arachnid')}"
            return False
        player.bind(24.0, "silk")
        player.carried_by = self.mob
        self.mob.prey = player
        self.phase = "carry"
        self.carry_time = 0.0
        self._stay_on_ground()
        if world is not None:
            ground = _ground_under(world, self.mob.pos[0], self.mob.pos[2], self.mob.pos[1])
            self.mob.pos[1] = ground
            self.mob.vel[1] = 0.0
        self.tree = _nearby_log(world, self.mob.pos)
        _sync_bound_player(world, player)
        return True

    def _release(self, player):
        world = getattr(self.mob, "world", None)
        ground = _ground_under(world, self.mob.pos[0], self.mob.pos[2], self.mob.pos[1])
        player.carried_by = None
        player.bound_time = 0.0
        player.bound_kind = ""
        player.pos = [self.mob.pos[0], ground, self.mob.pos[2]]
        player.vel = [0.0, 0.0, 0.0]
        self.mob.prey = None
        self.phase = "chase"
        self.target = None
        self._allow_climb()
        if world is not None and hasattr(world, "spawn_item"):
            world.spawn_item(
                "magenta_silk",
                random.randint(1, 2),
                pos=[player.pos[0], player.pos[1] + 0.3, player.pos[2]],
            )
        _sync_bound_player(world, player)

    def tick(self, dt: float):
        world = getattr(self.mob, "world", None)
        if self.phase == "chase":
            if self.target is None or not getattr(self.target, "alive", True) or getattr(self.target, "dead", False):
                self.target = self._find_closest_player()
                if self.target is None:
                    self.mob.desired_speed = 0.0
                    return
            if float(getattr(self.target, "hunger", 20.0) or 0.0) < self.HUNT_HUNGER:
                self.target = self._find_closest_player()
                if self.target is None:
                    self.mob.desired_speed = 0.0
                    return
            px, py, pz = self.target.pos
            dist_xz = self._chase_toward(px, py, pz, dt)
            mx, my, mz = self.mob.pos
            dist_3d = math.sqrt((px - mx) ** 2 + (py - my) ** 2 + (pz - mz) ** 2)
            if dist_3d <= self.reach or (dist_xz <= self.reach and abs(py - my) <= 2.0):
                if not near_island_edge(world, px, pz, self.EDGE_MARGIN) and not near_island_edge(
                    world, mx, mz, self.EDGE_MARGIN
                ):
                    self._wrap(self.target)
            return

        player = self.target or getattr(self.mob, "prey", None)
        if player is None or getattr(player, "dead", False):
            self.mob.prey = None
            self.phase = "chase"
            self.mob.desired_speed = 0.0
            self._allow_climb()
            return
        player.carried_by = self.mob
        player.bind(8.0, "silk")
        player.pos = [self.mob.pos[0], self.mob.pos[1] + 0.35, self.mob.pos[2]]
        player.vel = [0.0, 0.0, 0.0]

        if self.phase == "carry":
            if self.tree is None:
                self.tree = _nearby_log(world, self.mob.pos) if world is not None else None
            if self.tree is None:
                self.phase = "feed"
                self.feed_timer = 0.0
                self.mob.desired_speed = 0.0
                return
            perch = self.tree["pos"]
            self.carry_time += dt
            self._carry_toward(perch[0], perch[1], perch[2], dt)
            player.pos = [self.mob.pos[0], self.mob.pos[1] + 0.35, self.mob.pos[2]]
            dist_xz = math.hypot(perch[0] - self.mob.pos[0], perch[2] - self.mob.pos[2])
            if dist_xz <= 1.4 or self.carry_time > 5.0:
                self.phase = "feed"
                self.feed_timer = 0.0
                self.mob.desired_speed = 0.0
            return

        if self.phase == "feed":
            self.mob.desired_speed = 0.0
            hunger = float(getattr(player, "hunger", 0.0) or 0.0)
            if hunger > self.RELEASE_HUNGER:
                player.set_hunger(hunger - self.FEED_RATE * dt)
                _sync_bound_player(world, player)
                return
            self.phase = "release"
            self._release(player)


class SilkinCrushGoal(RetaliateGoal):
    """A hit Silkin constricts. Easy to crush a person who picked the fight."""

    def __init__(self, mob, target_range=12.0, reach=2.2, damage=10.0, cooldown=1.1):
        super().__init__(mob, target_range=target_range, reach=reach, damage=damage, cooldown=cooldown)

    def can_start(self) -> bool:
        if getattr(self.mob, "prey", None) is not None:
            return False
        return super().can_start()

    def can_continue(self) -> bool:
        if getattr(self.mob, "prey", None) is not None:
            return False
        return super().can_continue()

    def tick(self, dt: float):
        from server.silkin import set_hearts

        target = self._attacker()
        if target is None:
            self.mob.desired_speed = 0.0
            return
        if hasattr(target, "uuid"):
            set_hearts(self.mob, target, 0)
        super().tick(dt)
        if target is None or not getattr(target, "alive", True) or getattr(target, "dead", False):
            return
        mx, my, mz = self.mob.pos
        px, py, pz = target.pos
        dist = math.sqrt((px - mx) ** 2 + (py - my) ** 2 + (pz - mz) ** 2)
        if dist <= self.reach + 0.4 and hasattr(target, "bind"):
            target.bind(4.0, "constrict")
            _sync_bound_player(getattr(self.mob, "world", None), target)


class SilkinHuntGoal(Goal):
    """Wrap prey in silk, stash it in a forest nest, swallow to feed on Arcana, then release the player."""

    FULL_APPETITE = 6.0
    UNDEAD_APPETITE = 14.0
    FEED_MIN = 120.0
    FEED_MAX = 300.0
    WRAP_DAMAGE = 2.0

    def __init__(self, mob, target_range=18.0, reach=2.0, damage=2.0):
        super().__init__(mob)
        self.target_range = float(target_range)
        self.reach = float(reach)
        self.damage = float(damage)
        self.target = None
        self.phase = "chase"
        self.repath_timer = 0.0
        self.feed_timer = 0.0
        self.feed_duration = None
        self.carry_time = 0.0
        self.stash_pos = None
        self.feed_turn = 0.0
        self.feed_yaw = 0.0
        self.feed_state = "idle"
        self.feed_stuck = 0.0
        self.wrap_time = 0.0
        self.walk_tx = None
        self.walk_tz = None

    def _players(self):
        world = getattr(self.mob, "world", None)
        if world is None:
            return []
        players = []
        if hasattr(world, "players") and world.players:
            players.extend(world.players.values())
        single = getattr(world, "_singleplayer_player", None)
        if single is not None and single not in players:
            players.append(single)
        return players

    def _hungry(self):
        return float(getattr(self.mob, "appetite", 16.0) or 0.0) >= self.FULL_APPETITE

    def _pick_target(self):
        from server.silkin import silkin_should_hunt_player, silkin_should_hunt_undead

        world = getattr(self.mob, "world", None)
        if world is None:
            return None
        mx, my, mz = self.mob.pos
        reach_sq = self.target_range * self.target_range
        nest = getattr(self.mob, "nest_pos", None)
        ready_stash = None
        ready_stash_d = reach_sq
        fresh_undead = None
        fresh_undead_d = reach_sq
        for entity in getattr(world, "entities", ()) or ():
            if entity is self.mob:
                continue
            stashed = (
                str(getattr(entity, "bound_kind", "") or "") == "silkin_silk"
                and getattr(entity, "carried_by", None) is None
                and nest is not None
            )
            px, py, pz = entity.pos
            if stashed:
                if float(getattr(self.mob, "stash_rest", 0.0) or 0.0) > 0.0:
                    continue
                if (px - nest[0]) ** 2 + (pz - nest[2]) ** 2 > 36.0:
                    continue
                dist_sq = (px - mx) ** 2 + (py - my) ** 2 + (pz - mz) ** 2
                if dist_sq <= ready_stash_d:
                    ready_stash_d = dist_sq
                    ready_stash = entity
                continue
            if not silkin_should_hunt_undead(self.mob, entity):
                continue
            dist_sq = (px - mx) ** 2 + (py - my) ** 2 + (pz - mz) ** 2
            if dist_sq <= fresh_undead_d:
                fresh_undead_d = dist_sq
                fresh_undead = entity
        best_player = None
        best_player_d = reach_sq
        for player in self._players():
            if not silkin_should_hunt_player(self.mob, player):
                continue
            px, py, pz = player.pos
            dist_sq = (px - mx) ** 2 + (py - my) ** 2 + (pz - mz) ** 2
            if dist_sq <= best_player_d:
                best_player_d = dist_sq
                best_player = player
        if best_player is not None:
            return best_player
        if ready_stash is not None:
            return ready_stash
        return fresh_undead

    def can_start(self) -> bool:
        if getattr(self.mob, "prey", None) is not None:
            self.target = self.mob.prey
            return True
        if not self._hungry():
            return False
        self.target = self._pick_target()
        return self.target is not None

    def can_continue(self) -> bool:
        if self.phase != "chase":
            prey = self.target or getattr(self.mob, "prey", None)
            return prey is not None and getattr(prey, "alive", True) and not getattr(prey, "dead", False)
        if not self._hungry():
            return False
        prey = self.target
        if prey is None or not getattr(prey, "alive", True) or getattr(prey, "dead", False):
            return False
        from server.silkin import silkin_should_hunt_player

        if prey in self._players() and not silkin_should_hunt_player(self.mob, prey):
            return False
        mx, my, mz = self.mob.pos
        px, py, pz = prey.pos
        return (px - mx) ** 2 + (py - my) ** 2 + (pz - mz) ** 2 <= (self.target_range * self.target_range)

    def start(self):
        self.repath_timer = 0.0
        if getattr(self.mob, "prey", None) is not None:
            self.target = self.mob.prey
            kind = str(getattr(self.target, "bound_kind", "") or "")
            self.phase = "carry" if kind != "swallowed" else "feed"
        else:
            self.phase = "chase"

    def stop(self):
        if self.phase == "chase":
            self.target = None
        self.mob.desired_speed = 0.0

    def _chase_toward(self, tx, tz, dt, speed=None):
        mx, _my, mz = self.mob.pos
        dx = tx - mx
        dz = tz - mz
        dist_xz = math.hypot(dx, dz)
        self.repath_timer -= dt
        if self.repath_timer <= 0.0:
            self.repath_timer = 0.35
            if dist_xz > 0.05:
                world = getattr(self.mob, "world", None)
                keep = (
                    self.walk_tx is not None
                    and world is not None
                    and math.hypot(self.walk_tx - mx, self.walk_tz - mz) > 0.55
                    and _walk_line_clear(self.mob, world, mx, mz, self.walk_tx, self.walk_tz)
                )
                if keep:
                    wx, wz = self.walk_tx, self.walk_tz
                else:
                    wx, wz = plan_walk(self.mob, tx, tz, arrive=2.4)
                    self.walk_tx, self.walk_tz = wx, wz
                    if math.hypot(wx - mx, wz - mz) < 0.2:
                        self.repath_timer = 0.8
                step_x = wx - mx
                step_z = wz - mz
                if math.hypot(step_x, step_z) < 0.2:
                    world = getattr(self.mob, "world", None)
                    if world is not None and not _walk_line_clear(self.mob, world, mx, mz, tx, tz):
                        self.mob.desired_speed = 0.0
                        return dist_xz
                    step_x, step_z = dx, dz
                desired = math.atan2(-step_x, -step_z)
                safe = pick_safe_yaw(self.mob, desired)
                self.mob.target_yaw = desired if safe is None else safe
                self.mob.desired_speed = (
                    float(speed)
                    if speed is not None
                    else getattr(self.mob, "run_speed", 3.4)
                )
        return dist_xz

    def _ensure_nest(self):
        from server.silkin import claim_nest

        if claim_nest(self.mob):
            return self.mob.nest_pos
        return [self.mob.pos[0], self.mob.pos[1], self.mob.pos[2]]

    def _stash_destination(self):
        """Nest silk for a stashed meal. A cocoon is only a landmark while carrying."""
        nest = self._ensure_nest()
        return [float(nest[0]), float(nest[1]), float(nest[2])]

    def _attach_prey(self, prey, kind, duration=None):
        from server.silkin import prey_hold_pos

        prey.carried_by = self.mob
        self.mob.prey = prey
        if duration is None:
            duration = 24.0 if kind in ("silk", "silkin_silk") else 8.0
        if hasattr(prey, "bound_time"):
            prey.bound_kind = kind
            prey.bound_time = float(duration)
        elif hasattr(prey, "bind"):
            prey.bind(float(duration), kind)
        prey.pos = prey_hold_pos(self.mob, kind)
        if hasattr(prey, "vel"):
            prey.vel = [0.0, 0.0, 0.0]
        _sync_bound_player(getattr(self.mob, "world", None), prey)

    def _wrap(self, prey):
        from server.silkin import leave_cocoon, mark_cocoon_meal, player_in_cocoon

        slept = player_in_cocoon(prey)
        if slept:
            mark_cocoon_meal(prey, getattr(self.mob, "world", None))
            leave_cocoon(prey, grace=False)
            prey._cocoon_fed = True
            prey._cocoon_meal = True
        if slept:
            self._attach_prey(prey, "silkin_silk", 24.0)
            self.phase = "carry"
            self.carry_time = 0.0
            self.wrap_time = 0.0
            self._ensure_nest()
            return True
        if hasattr(prey, "take_damage"):
            try:
                prey.take_damage(self.damage)
            except TypeError:
                prey.take_damage(self.damage, world=getattr(self.mob, "world", None))
        if getattr(prey, "dead", False) or not getattr(prey, "alive", True):
            if hasattr(prey, "death_cause"):
                prey.death_cause = f"slain by a {getattr(self.mob, 'name', 'Silkin')}"
            return False
        self._attach_prey(prey, "silkin_silk", 24.0)
        self.phase = "carry"
        self.carry_time = 0.0
        self.wrap_time = 0.0
        self._ensure_nest()
        return True

    def _swallow(self, prey, phase="feed"):
        if self.feed_duration is None:
            self.feed_duration = random.uniform(self.FEED_MIN, self.FEED_MAX)
        self._attach_prey(prey, "swallowed", float(self.feed_duration))
        self.phase = phase
        self.feed_timer = 0.0
        if phase == "feed":
            self.mob.desired_speed = 0.0

    def _release(self, prey, kill=False):
        world = getattr(self.mob, "world", None)
        prey.carried_by = None
        prey.bound_time = 0.0
        prey.bound_kind = ""
        ground = _ground_under(world, self.mob.pos[0], self.mob.pos[2], self.mob.pos[1])
        prey.pos = [self.mob.pos[0], ground, self.mob.pos[2]]
        if hasattr(prey, "vel"):
            prey.vel = [0.0, 0.0, 0.0]
        self.mob.prey = None
        self.phase = "chase"
        self.target = None
        self.feed_duration = None
        cocoon_meal = bool(getattr(prey, "_cocoon_meal", False))
        if not kill and cocoon_meal:
            from server.silkin import return_cocoon_meal

            return_cocoon_meal(prey, world, self.mob)
        if not kill and (prey in self._players() or getattr(prey, "survival", False)):
            from server.silkin import note_player_feed

            note_player_feed(self.mob, prey)
        if not kill and world is not None and hasattr(world, "spawn_item"):
            world.spawn_item(
                "silkin_silk",
                random.randint(2, 4),
                pos=[prey.pos[0], prey.pos[1] + 0.3, prey.pos[2]],
            )
        if kill and hasattr(prey, "take_damage"):
            prey.hurt_time = 0.0
            amount = float(getattr(prey, "health", 20.0) or 20.0) + 1.0
            try:
                prey.take_damage(amount)
            except TypeError:
                prey.take_damage(amount, world=world)
            if hasattr(prey, "death_cause"):
                prey.death_cause = f"swallowed by a {getattr(self.mob, 'name', 'Silkin')}"
            if getattr(prey, "alive", True) and not getattr(prey, "dead", False):
                prey.health = 0.0
                if hasattr(prey, "alive"):
                    prey.alive = False
                if hasattr(prey, "dead"):
                    prey.dead = True
                if hasattr(prey, "on_death"):
                    prey.on_death(world=world, killer=self.mob)
        _sync_bound_player(world, prey)

    def tick(self, dt: float):
        from server.arcana import drain_arcana, is_undead
        from server.silkin import silkin_should_hunt_player, silkin_should_hunt_undead

        world = getattr(self.mob, "world", None)
        held = self.target or getattr(self.mob, "prey", None)
        if held in self._players():
            from server.silkin import cocoon_rest_time, cocoon_rest_wanted, is_trusted_to, player_in_cocoon

            cocoon_meal = bool(getattr(held, "_cocoon_fed", False)) and (
                getattr(held, "carried_by", None) is self.mob
                or str(getattr(held, "bound_kind", "") or "") in ("silkin_silk", "swallowed")
            )
            resting = (
                (player_in_cocoon(held) and not silkin_should_hunt_player(self.mob, held))
                or float(getattr(held, "_cocoon_leave_grace", 0.0) or 0.0) > 0.0
                or cocoon_rest_wanted(self.mob, held, world)
                or (is_trusted_to(self.mob, held) and cocoon_rest_time(held, world) and not player_in_cocoon(held))
            )
            if resting and not cocoon_meal:
                held.carried_by = None
                if str(getattr(held, "bound_kind", "") or "") in ("silkin_silk", "silk", "swallowed"):
                    held.bound_kind = ""
                    held.bound_time = 0.0
                self.mob.prey = None
                self.target = None
                self.phase = "chase"
                self.mob.desired_speed = 0.0
                return
        if self.phase == "chase":
            prey = self.target
            if prey is None or not getattr(prey, "alive", True) or getattr(prey, "dead", False):
                self.target = self._pick_target()
                prey = self.target
            if prey is None:
                self.mob.desired_speed = 0.0
                return
            preferred = self._pick_target()
            if preferred is not None and preferred is not prey:
                prey_is_player = prey in self._players()
                preferred_is_player = preferred in self._players()
                if preferred_is_player and not prey_is_player:
                    self.target = preferred
                    prey = preferred
            if not silkin_should_hunt_player(self.mob, prey) and not silkin_should_hunt_undead(self.mob, prey):
                self.target = self._pick_target()
                if self.target is None:
                    self.mob.desired_speed = 0.0
                    return
                prey = self.target
            px, py, pz = prey.pos
            dist_xz = self._chase_toward(px, pz, dt)
            mx, my, mz = self.mob.pos
            dist_3d = math.sqrt((px - mx) ** 2 + (py - my) ** 2 + (pz - mz) ** 2)
            if str(getattr(prey, "bound_kind", "") or "") == "silkin_silk":
                if dist_3d > self.reach and not (dist_xz <= self.reach and abs(py - my) <= 2.2):
                    return
                nest = getattr(self.mob, "nest_pos", None)
                ready = (
                    is_undead(prey)
                    and getattr(prey, "carried_by", None) is None
                    and nest is not None
                    and float(getattr(self.mob, "stash_rest", 0.0) or 0.0) <= 0.0
                    and (prey.pos[0] - nest[0]) ** 2 + (prey.pos[2] - nest[2]) ** 2 <= 36.0
                )
                self._attach_prey(prey, "silkin_silk", 24.0)
                if ready:
                    self._swallow(prey, phase="feed")
                    return
                self.phase = "carry"
                self.carry_time = 0.0
                self.wrap_time = 0.0
                return
            if dist_3d <= self.reach or (dist_xz <= self.reach and abs(py - my) <= 2.2):
                self._wrap(prey)
            return

        prey = self.target or getattr(self.mob, "prey", None)
        if prey is None or getattr(prey, "dead", False) or not getattr(prey, "alive", True):
            self.mob.prey = None
            self.phase = "chase"
            self.mob.desired_speed = 0.0
            return
        from server.silkin import prey_hold_pos

        swallowed = str(getattr(prey, "bound_kind", "") or "") == "swallowed" or self.phase in ("feed", "swallow")
        prey.carried_by = self.mob
        kind = "swallowed" if swallowed else "silkin_silk"
        prey.pos = prey_hold_pos(self.mob, kind)
        if hasattr(prey, "vel"):
            prey.vel = [0.0, 0.0, 0.0]

        if self.phase == "carry":
            dest = self._stash_destination()
            self.stash_pos = dest
            self.carry_time += dt
            if hasattr(prey, "bound_kind"):
                prey.bound_kind = "silkin_silk"
                prey.bound_time = max(float(getattr(prey, "bound_time", 0.0) or 0.0), 8.0)
            dist_xz = math.hypot(dest[0] - self.mob.pos[0], dest[2] - self.mob.pos[2])
            arrived = dist_xz <= 3.0
            if not arrived:
                dist_xz = self._chase_toward(dest[0], dest[2], dt)
                arrived = dist_xz <= 3.0
            else:
                self.mob.desired_speed = 0.0
                self.wrap_time += dt
            if is_undead(prey):
                if arrived or self.carry_time > 8.0:
                    self.phase = "stash"
                return
            # Keep the silk wrap visible until the nest, then swallow and feed.
            if (arrived and self.wrap_time >= 2.0) or self.carry_time > 18.0:
                self._swallow(prey, phase="feed")
            return

        if self.phase == "stash":
            dest = self.stash_pos or self._stash_destination()
            self.stash_pos = dest
            prey.carried_by = None
            wrap_for = 180.0
            if hasattr(prey, "bound_time"):
                prey.bound_kind = "silkin_silk"
                prey.bound_time = wrap_for
            elif hasattr(prey, "bind"):
                prey.bind(wrap_for, "silkin_silk")
            prey.pos = [dest[0], dest[1], dest[2]]
            self.mob.desired_speed = 0.0
            _sync_bound_player(world, prey)
            self.mob.prey = None
            self.mob.stashed = prey
            self.mob.stash_rest = 24.0
            self.phase = "chase"
            self.target = None
            return

        if self.phase == "swallow":
            self._swallow(prey, phase="carry")
            return

        if self.phase == "feed":
            dest = self.stash_pos or self._stash_destination()
            self.stash_pos = dest
            mx, _my, mz = self.mob.pos
            if math.hypot(dest[0] - mx, dest[2] - mz) > 6.5:
                self._chase_toward(
                    dest[0],
                    dest[2],
                    dt,
                    speed=getattr(self.mob, "walk_speed", 1.6),
                )
            else:
                self._wander_with_meal(dt, dest)
            duration = float(self.feed_duration or self.FEED_MIN)
            self.feed_timer += dt
            remaining = max(0.0, duration - self.feed_timer)
            if hasattr(prey, "bound_time"):
                prey.bound_kind = "swallowed"
                prey.bound_time = max(0.05, remaining)
            have = float(getattr(prey, "arcana", 0.0) or 0.0)
            take = have * min(1.0, dt / remaining) if remaining > 0 else have
            drained = drain_arcana(prey, take)
            self.mob.appetite = max(0.0, float(getattr(self.mob, "appetite", 16.0) or 0.0) - drained * 0.25)
            stored = float(getattr(self.mob, "fed_arcana", 0.0) or 0.0)
            self.mob.fed_arcana = stored + drained
            _sync_bound_player(world, prey)
            if self.feed_timer >= duration or have <= 0.05:
                if not is_undead(prey):
                    from server.silkin import apply_feed_aftereffects, reward_willing_feed

                    apply_feed_aftereffects(prey)
                    reward_willing_feed(self.mob, prey)
                self._release(prey, kill=is_undead(prey))
            return

    def _wander_with_meal(self, dt, dest=None):
        """Walk at the usual pace while feeding, and stay inside the nest ground."""
        walk = getattr(self.mob, "walk_speed", 1.6)
        self.feed_turn -= dt
        hspeed = math.hypot(self.mob.vel[0], self.mob.vel[2])
        if self.feed_state == "walk" and self.mob.desired_speed > 0.0 and hspeed < 0.1:
            self.feed_stuck += dt
        else:
            self.feed_stuck = 0.0

        def home_yaw():
            if dest is None:
                return None
            return math.atan2(-(dest[0] - self.mob.pos[0]), -(dest[2] - self.mob.pos[2]))

        def leaving_nest(yaw):
            if dest is None:
                return False
            look = 1.6
            nx = self.mob.pos[0] - math.sin(yaw) * look
            nz = self.mob.pos[2] - math.cos(yaw) * look
            return math.hypot(dest[0] - nx, dest[2] - nz) > 5.4

        if self.feed_state != "walk":
            self.mob.desired_speed = 0.0
            if self.feed_turn <= 0.0:
                turn = random.uniform(-1.2, 1.2)
                preferred = (self.mob.yaw + turn + math.pi) % (2 * math.pi) - math.pi
                if leaving_nest(preferred):
                    preferred = home_yaw() if home_yaw() is not None else preferred
                safe = pick_safe_yaw(self.mob, preferred)
                if safe is None or leaving_nest(safe):
                    inward = home_yaw()
                    safe = pick_safe_yaw(self.mob, inward) if inward is not None else None
                if safe is None:
                    self.feed_turn = random.uniform(1.2, 2.4)
                    return
                self.feed_state = "walk"
                self.feed_yaw = safe
                self.feed_turn = random.uniform(2.4, 4.2)
                self.mob.target_yaw = self.feed_yaw
                self.mob.desired_speed = walk
            return

        if leaving_nest(self.feed_yaw) or self.feed_stuck > 0.6 or not is_direction_safe(self.mob, self.feed_yaw):
            preferred = home_yaw() if leaving_nest(self.feed_yaw) and home_yaw() is not None else self.feed_yaw
            safe = pick_safe_yaw(self.mob, preferred)
            if safe is None or leaving_nest(safe):
                self.feed_state = "idle"
                self.feed_turn = random.uniform(1.4, 2.8)
                self.mob.desired_speed = 0.0
                return
            self.feed_yaw = safe
            self.feed_stuck = 0.0

        self.mob.target_yaw = self.feed_yaw
        self.mob.desired_speed = walk
        if self.feed_turn <= 0.0:
            self.feed_state = "idle"
            self.feed_turn = random.uniform(1.6, 3.2)
            self.mob.desired_speed = 0.0


class SilkinNestGoal(Goal):
    """Build the silk nest, keep it, and spin a cocoon for a trusted player."""

    HOME_RANGE = 10.0

    def __init__(self, mob):
        super().__init__(mob)
        self.repath_timer = 0.0
        self.work = 0.0
        self.walk_tx = None
        self.walk_tz = None
        self.roam_timer = 0.0
        self.roam_tx = None
        self.roam_tz = None

    def _walk_toward(self, tx, tz, speed):
        mx, _my, mz = self.mob.pos
        world = getattr(self.mob, "world", None)
        keep = (
            self.walk_tx is not None
            and world is not None
            and math.hypot(self.walk_tx - mx, self.walk_tz - mz) > 0.55
            and _walk_line_clear(self.mob, world, mx, mz, self.walk_tx, self.walk_tz)
        )
        if keep:
            wx, wz = self.walk_tx, self.walk_tz
        else:
            wx, wz = plan_walk(self.mob, tx, tz, arrive=2.0)
            self.walk_tx, self.walk_tz = wx, wz
        step_x = wx - mx
        step_z = wz - mz
        if math.hypot(step_x, step_z) < 0.2:
            world = getattr(self.mob, "world", None)
            if world is not None and not _walk_line_clear(self.mob, world, mx, mz, tx, tz):
                self.mob.desired_speed = 0.0
                return
            step_x = tx - mx
            step_z = tz - mz
        desired = math.atan2(-step_x, -step_z)
        safe = pick_safe_yaw(self.mob, desired)
        self.mob.target_yaw = desired if safe is None else safe
        self.mob.desired_speed = speed

    def _needs_nest_work(self) -> bool:
        from server.silkin import claim_nest, find_cocoon_near, is_silkin

        if not is_silkin(self.mob) or getattr(self.mob, "prey", None) is not None:
            return False
        world = getattr(self.mob, "world", None)
        if world is None:
            return False
        claim_nest(self.mob, world)
        nest = getattr(self.mob, "nest_pos", None)
        if nest is None:
            return False
        player = self._trusted_player()
        if player is not None and find_cocoon_near(world, nest) is None:
            return True
        from server.silkin import cocoon_rest_wanted, player_in_cocoon

        if player is not None and (player_in_cocoon(player) or cocoon_rest_wanted(self.mob, player, world)):
            return True
        mx, _my, mz = self.mob.pos
        return math.hypot(float(nest[0]) - mx, float(nest[2]) - mz) > self.HOME_RANGE

    def can_start(self) -> bool:
        return self._needs_nest_work()

    def can_continue(self) -> bool:
        return self._needs_nest_work()

    def start(self):
        self.work = 0.0
        self.roam_timer = 0.0
        self.roam_tx = None
        self.roam_tz = None

    def stop(self):
        self.mob.desired_speed = 0.0

    def _trusted_player(self):
        from server.silkin import is_trusted_to

        world = getattr(self.mob, "world", None)
        if world is None:
            return None
        players = list(getattr(world, "players", {}).values())
        single = getattr(world, "_singleplayer_player", None)
        if single is not None and single not in players:
            players.append(single)
        best = None
        best_d = 18.0 * 18.0
        for player in players:
            if not is_trusted_to(self.mob, player):
                continue
            dx = player.pos[0] - self.mob.pos[0]
            dz = player.pos[2] - self.mob.pos[2]
            dist_sq = dx * dx + dz * dz
            if dist_sq <= best_d:
                best_d = dist_sq
                best = player
        return best

    def tick(self, dt: float):
        from server.silkin import claim_nest, find_cocoon_near, spin_cocoon

        world = getattr(self.mob, "world", None)
        claim_nest(self.mob, world)
        nest = getattr(self.mob, "nest_pos", None)
        if nest is None or world is None:
            self.mob.desired_speed = 0.0
            return
        player = self._trusted_player()
        if player is not None and find_cocoon_near(world, nest) is None:
            dx = nest[0] - self.mob.pos[0]
            dz = nest[2] - self.mob.pos[2]
            dist = math.hypot(dx, dz)
            self.repath_timer -= dt
            if dist > 2.0:
                if self.repath_timer <= 0.0:
                    self.repath_timer = 0.55
                    self._walk_toward(nest[0], nest[2], getattr(self.mob, "walk_speed", 1.6))
                return
            self.work += dt
            self.mob.desired_speed = 0.0
            if self.work >= 2.0:
                spin_cocoon(self.mob, world, player)
                self.work = 0.0
            return
        from server.silkin import cocoon_rest_wanted, player_cocoon_wrapped, player_in_cocoon

        cocoon = find_cocoon_near(world, nest)
        if player is not None and player_in_cocoon(player) and cocoon is not None:
            if getattr(player, "_cocoon_leave_request", False):
                self._release_resting_player(player, world, cocoon, dt)
                return
            if not player_cocoon_wrapped(player):
                self._wrap_resting_player(player, world, cocoon, dt, player_cocoon_wrapped)
                return
            self._roam_nest(nest, dt)
            return
        if player is not None and cocoon is not None and cocoon_rest_wanted(self.mob, player, world):
            self.work = 0.0
            dest_x = float(cocoon[0]) + 0.5
            dest_z = float(cocoon[2]) + 0.5
            dist = math.hypot(dest_x - self.mob.pos[0], dest_z - self.mob.pos[2])
            if dist > 2.4:
                self.repath_timer -= dt
                if self.repath_timer <= 0.0:
                    self.repath_timer = 0.55
                    self._walk_toward(dest_x, dest_z, getattr(self.mob, "walk_speed", 1.6))
            else:
                self.mob.desired_speed = 0.0
            return
        mx, _my, mz = self.mob.pos
        dist = math.hypot(nest[0] - mx, nest[2] - mz)
        if dist > self.HOME_RANGE:
            self.repath_timer -= dt
            if self.repath_timer <= 0.0:
                self.repath_timer = 0.55
                self._walk_toward(nest[0], nest[2], getattr(self.mob, "walk_speed", 1.6))
        else:
            self.mob.desired_speed = 0.0

    def _roam_nest(self, nest, dt):
        """After wrapping, tend the nest instead of standing on the sleeper."""
        self.roam_timer -= dt
        mx, _my, mz = self.mob.pos
        arrived = (
            self.roam_tx is not None
            and math.hypot(self.roam_tx - mx, self.roam_tz - mz) < 0.7
        )
        if self.roam_tx is None or arrived or self.roam_timer <= 0.0:
            if arrived or (self.roam_tx is None and self.roam_timer <= 0.0):
                if random.random() < 0.45:
                    self.roam_tx = None
                    self.roam_tz = None
                    self.roam_timer = random.uniform(1.2, 2.8)
                    self.mob.desired_speed = 0.0
                    return
            angle = random.uniform(0.0, math.tau)
            radius = random.uniform(3.0, 7.0)
            self.roam_tx = float(nest[0]) + math.cos(angle) * radius
            self.roam_tz = float(nest[2]) + math.sin(angle) * radius
            self.roam_timer = random.uniform(3.5, 6.5)
            self.repath_timer = 0.0
        self.repath_timer -= dt
        if self.repath_timer <= 0.0:
            self.repath_timer = 0.55
            self._walk_toward(self.roam_tx, self.roam_tz, getattr(self.mob, "walk_speed", 1.6))

    def _release_resting_player(self, player, world, cocoon, dt):
        from server.silkin import release_cocoon_request

        dest_x = float(cocoon[0]) + 0.5
        dest_z = float(cocoon[2]) + 0.5
        dist = math.hypot(dest_x - self.mob.pos[0], dest_z - self.mob.pos[2])
        if dist > 2.4:
            self.repath_timer -= dt
            if self.repath_timer <= 0.0:
                self.repath_timer = 0.45
                self._walk_toward(dest_x, dest_z, getattr(self.mob, "walk_speed", 1.6))
            return
        self.mob.desired_speed = 0.0
        release_cocoon_request(player, world)

    def _wrap_resting_player(self, player, world, cocoon, dt, player_cocoon_wrapped):
        from server.silkin import finish_cocoon, wrap_cocoon_rest

        dest_x = float(cocoon[0]) + 0.5
        dest_z = float(cocoon[2]) + 0.5
        dist = math.hypot(dest_x - self.mob.pos[0], dest_z - self.mob.pos[2])
        if dist > 2.4:
            self.work = 0.0
            self.repath_timer -= dt
            if self.repath_timer <= 0.0:
                self.repath_timer = 0.45
                self._walk_toward(dest_x, dest_z, getattr(self.mob, "walk_speed", 1.6))
            return
        self.mob.desired_speed = 0.0
        if player_cocoon_wrapped(player):
            self.work = 0.0
            return
        self.work += dt
        if self.work >= 2.0:
            finish_cocoon(world, cocoon)
            wrap_cocoon_rest(player)
            self.work = 0.0



