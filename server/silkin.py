"""Silkin chat, hearts, and hunt helpers.

Hearts are MCA-style relation points (0–10) stored on the Silkin per player UUID.
Right-click starts a talk; nearby chat lines get a reply. Friendly Silkin mention
that undead Arcana tastes dark.
"""

import math
import random

from server.arcana import is_undead

SILKIN_TYPE = "silkin"
SILKIN_COLOR = (232, 176, 220, 255)
SILKIN_SILK = "silkin_silk"
TALK_RANGE = 6.0
FRIENDLY_HEARTS = 6
TRUST_HEARTS = 4
DARK_TASTE_HEARTS = 5
MAX_HEARTS = 10
SILK_BLOCK = "silkin_silk"
COCOON_BLOCK = "silkin_cocoon"
COCOON_BED = "cocoon_bed"
# A full Arcana meter returns over half a day. 24000 ticks, 20 ticks a second.
HALF_DAY_SECONDS = 600.0
FEEDING_BLESSING = 2
PLAYER_FEED_REST = 240.0
HUNT_APPETITE = 6.0
COCOON_HEAL_RATE = 20.0 / 180.0
COCOON_FED_HEAL_RATE = 20.0 / 140.0
COCOON_FEED_REST = 18.0

_GREETINGS = {
    0: "The Silkin tastes the air around you, spinneret twitching.",
    2: "The Silkin lowers its cluster of eyes. It is listening.",
    5: "The Silkin coils loosely, close enough to talk.",
    8: "The Silkin rests its chin near your shoulder, warm and heavy.",
}

_IDLE_REPLIES = (
    "It watches you with too many eyes, waiting.",
    "Silk rasps softly against the leaves.",
    "The Silkin tastes your Arcana on the air and does not strike.",
)

_CHATTY_REPLIES = (
    "It settles closer and talks about the trees it knows, one scent at a time.",
    "The Silkin asks whether the woods felt quiet today, and waits for the answer.",
    "It tells you which undead it left wrapped at the nest, and which it already ate.",
    "Warm breath stirs your hair. It says your Arcana is familiar now.",
)

_DARK_LINES = (
    "Zombies and skeletons carry Arcana too, but it tastes dark. Yours does not.",
    "The undead's Arcana is dark. Filling, but it sits wrong. I would rather feed on you and let you walk.",
    "Dark Arcana keeps me alive. Living Arcana is sweeter, and I can return it.",
)

_COMPANY_LINES = (
    "It settles close. Nest company is pleasant, especially when you stash yourself in the cocoon.",
    "The Silkin tastes the quiet. It enjoys company, and more so when you lie down willingly.",
    "Warm silk shifts. It likes having you here, most of all when you choose the bed yourself.",
)


def is_silkin(mob):
    return str(getattr(mob, "mob_type", "") or "") == SILKIN_TYPE


def has_claimed_nest(mob):
    nest = getattr(mob, "nest_pos", None)
    return is_silkin(mob) and bool(nest)


def claim_nest(mob, world=None):
    """Bind a Silkin to a nearby tree and spin a silk nest there."""
    if has_claimed_nest(mob):
        world = world if world is not None else getattr(mob, "world", None)
        if world is not None:
            build_nest(mob, world)
            wait = float(getattr(mob, "_cocoon_upgrade_wait", 0.0) or 0.0)
            if wait <= 0.0 and not getattr(mob, "_cocoon_bed_ready", False):
                mob._cocoon_upgrade_wait = 2.0
                found = find_cocoon_near(world, mob.nest_pos)
                if found is not None:
                    foot = ensure_cocoon_bed(world, found)
                    from server.blocks import cocoon_partner_pos, get_cocoon_info

                    info = get_cocoon_info(world.get_block(*foot)) if foot is not None else None
                    if info is not None:
                        partner = get_cocoon_info(world.get_block(*cocoon_partner_pos(foot[0], foot[1], foot[2], info)))
                        if partner is not None and partner["half"] != info["half"]:
                            mob._cocoon_bed_ready = True
        return True
    if not is_silkin(mob):
        return False
    world = world if world is not None else getattr(mob, "world", None)
    from server.ai import _nearby_log

    tree = _nearby_log(world, mob.pos) if world is not None else None
    if tree is None:
        return False
    mob.nest_pos = list(tree["pos"])
    if world is not None:
        build_nest(mob, world)
    return True


def _ground_y(world, x, z, near_y):
    from server.ai import _ground_under

    return int(math.floor(_ground_under(world, float(x) + 0.5, float(z) + 0.5, float(near_y))))


def build_nest(mob, world):
    """Lay a silk nest on the ground around the claimed tree."""
    nest = getattr(mob, "nest_pos", None)
    if world is None or not nest:
        return False
    nx, nz = int(math.floor(nest[0])), int(math.floor(nest[2]))
    placed = 0
    for dx in range(-1, 2):
        for dz in range(-1, 2):
            x, z = nx + dx, nz + dz
            stand = _ground_y(world, x, z, nest[1])
            floor = stand - 1
            current = world.get_block(x, floor, z)
            if current in (None, "", "air") or str(current).endswith("_log"):
                continue
            world.set_block(x, floor, z, SILK_BLOCK)
            placed += 1
            above = world.get_block(x, stand, z)
            if above not in (None, "", "air") and not str(above).endswith("_log"):
                from server.blocks import BLOCKS, is_cocoon_bed

                if is_cocoon_bed(above):
                    continue
                info = BLOCKS.get(above)
                if info is None or not getattr(info, "solid", False):
                    world.set_block(x, stand, z, "air")
    return placed > 0


def is_cocoon_block(block_id):
    from server.blocks import is_cocoon_bed

    return is_cocoon_bed(block_id)


def find_cocoon_near(world, pos, radius=10):
    if world is None or pos is None:
        return None
    bx, by, bz = int(math.floor(pos[0])), int(math.floor(pos[1])), int(math.floor(pos[2]))
    for dy in range(-6, 7):
        for dx in range(-radius, radius + 1):
            for dz in range(-radius, radius + 1):
                if is_cocoon_block(world.get_block(bx + dx, by + dy, bz + dz)):
                    return (bx + dx, by + dy, bz + dz)
    return None


def _cocoon_cell_free(world, x, y, z):
    current = world.get_block(x, y, z)
    above = world.get_block(x, y + 1, z)
    return current in (None, "", "air", SILK_BLOCK) and above in (None, "", "air")


def place_cocoon_bed(world, x, y, z, facing="south"):
    """Place a two-block cocoon bed. Returns the foot position, or None."""
    from server.blocks import BED_STEP, get_cocoon_block

    if world is None:
        return None
    facing = facing if facing in BED_STEP else "south"
    dx, dz = BED_STEP[facing]
    hx, hz = int(x) + dx, int(z) + dz
    if not _cocoon_cell_free(world, int(x), int(y), int(z)):
        return None
    if not _cocoon_cell_free(world, hx, int(y), hz):
        return None
    world.set_block(int(x), int(y), int(z), get_cocoon_block("foot", facing))
    world.set_block(hx, int(y), hz, get_cocoon_block("head", facing))
    return (int(x), int(y), int(z))


def ensure_cocoon_bed(world, pos):
    """Turn a lone cocoon block into a two-block bed when the neighboring cell is free."""
    from server.blocks import BED_STEP, cocoon_partner_pos, get_cocoon_block, get_cocoon_info

    if world is None or pos is None:
        return pos
    x, y, z = (int(v) for v in pos[:3])
    info = get_cocoon_info(world.get_block(x, y, z))
    if info is None:
        return pos
    px, py, pz = cocoon_partner_pos(x, y, z, info)
    partner = get_cocoon_info(world.get_block(px, py, pz))
    if partner is not None and partner["half"] != info["half"] and partner["facing"] == info["facing"]:
        if info["half"] == "foot":
            return (x, y, z)
        return (px, py, pz)
    # Prefer keeping this block as the foot and growing a head beside it.
    order = [info["facing"], "south", "north", "east", "west"]
    seen = set()
    for facing in order:
        if facing in seen:
            continue
        seen.add(facing)
        dx, dz = BED_STEP[facing]
        if info["half"] == "head":
            foot = (x - dx, y, z - dz)
            head = (x, y, z)
        else:
            foot = (x, y, z)
            head = (x + dx, y, z + dz)
        fx, fy, fz = foot
        hx, hy, hz = head
        head_block = world.get_block(hx, hy, hz)
        foot_block = world.get_block(fx, fy, fz)
        head_free = head_block in (None, "", "air", SILK_BLOCK) or (hx, hy, hz) == (x, y, z)
        foot_free = foot_block in (None, "", "air", SILK_BLOCK) or (fx, fy, fz) == (x, y, z)
        if not head_free or not foot_free:
            continue
        if world.get_block(hx, hy + 1, hz) not in (None, "", "air") and (hx, hy, hz) != (x, y, z):
            continue
        world.set_block(fx, fy, fz, get_cocoon_block("foot", facing))
        world.set_block(hx, hy, hz, get_cocoon_block("head", facing))
        return (fx, fy, fz)
    return (x, y, z)


def _cocoon_offsets():
    spots = []
    for radius in range(2, 6):
        for dx in range(-radius, radius + 1):
            for dz in range(-radius, radius + 1):
                if max(abs(dx), abs(dz)) != radius:
                    continue
                spots.append((dx, dz))
    return spots


def spin_cocoon(mob, world, player=None):
    """Spin a cocoon bed beside the nest for a trusted player."""
    nest = getattr(mob, "nest_pos", None) or getattr(mob, "pos", None)
    if world is None or nest is None:
        return None
    existing = find_cocoon_near(world, nest)
    if existing is not None:
        existing = ensure_cocoon_bed(world, existing)
        finish_cocoon(world, existing)
        return existing
    nx, nz = int(math.floor(nest[0])), int(math.floor(nest[2]))
    toward = None
    for dx, dz in _cocoon_offsets():
        x, z = nx + dx, nz + dz
        stand = _ground_y(world, x, z, nest[1])
        # Head points back toward the nest so the bed lies along the approach.
        if abs(dx) >= abs(dz):
            facing = "west" if dx > 0 else "east"
        else:
            facing = "north" if dz > 0 else "south"
        placed = place_cocoon_bed(world, x, stand, z, facing)
        if placed is not None:
            finish_cocoon(world, placed)
            return placed
    return None


def finish_cocoon(world, pos):
    """Wrap extra silk around a cocoon. Safe to call while someone is inside."""
    if world is None or pos is None:
        return
    from server.blocks import cocoon_partner_pos, get_cocoon_info

    cells = []
    x, y, z = (int(v) for v in pos[:3])
    cells.append((x, y, z))
    info = get_cocoon_info(world.get_block(x, y, z))
    if info is not None:
        cells.append(cocoon_partner_pos(x, y, z, info))
    occupied = set(cells)
    for cx, cy, cz in cells:
        for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, nz = cx + dx, cz + dz
            if (nx, cy, nz) in occupied:
                continue
            current = world.get_block(nx, cy, nz)
            if current in (None, "", "air"):
                world.set_block(nx, cy, nz, SILK_BLOCK)


def player_in_cocoon(player):
    return str(getattr(player, "bound_kind", "") or "") == COCOON_BED


def player_hidden_from_hostiles(player):
    """Swallowed, wrapped, carried, or cocooned players are out of a hostile's sight."""
    if player is None:
        return False
    if player_in_cocoon(player):
        return True
    if getattr(player, "carried_by", None) is not None:
        return True
    kind = str(getattr(player, "bound_kind", "") or "")
    return kind in ("swallowed", "silkin_silk", "silk", COCOON_BED)


def enter_cocoon(player, world, x, y, z):
    """Lie in a cocoon bed. This is the player's spawn, the same way a bed is."""
    if player is None:
        return False
    from server.blocks import BED_HEIGHT, cocoon_partner_pos, get_cocoon_info

    x, y, z = int(x), int(y), int(z)
    info = get_cocoon_info(world.get_block(x, y, z) if world is not None else None)
    lie_x = float(x) + 0.5
    lie_z = float(z) + 0.5
    if info is not None and world is not None:
        px, _py, pz = cocoon_partner_pos(x, y, z, info)
        partner = get_cocoon_info(world.get_block(px, y, pz))
        if partner is not None and partner["half"] != info["half"]:
            lie_x = (float(x) + float(px)) * 0.5 + 0.5
            lie_z = (float(z) + float(pz)) * 0.5 + 0.5
    player.set_spawn_point(lie_x, float(y) + 1.0, lie_z)
    player.pos = [lie_x, float(y) + BED_HEIGHT, lie_z]
    player.vel = [0.0, 0.0, 0.0]
    if info is not None:
        facing = info["facing"]
        player.yaw = {"south": math.pi, "north": 0.0, "east": -math.pi / 2.0, "west": math.pi / 2.0}.get(facing, player.yaw)
    player.pitch = 0.0
    player._cocoon_yaw = float(player.yaw)
    player.carried_by = None
    player.bind(9999.0, COCOON_BED)
    player.eye = 0.42
    player.cocoon_pos = [x, y, z]
    player._cocoon_rest = 0.0
    player._cocoon_fed = False
    player._cocoon_roll = False
    player._cocoon_wrapped = False
    player._cocoon_held = not cocoon_can_leave(player, world)
    player._cocoon_leave_request = False
    player._cocoon_feed_ok = False
    player._cocoon_meal = False
    return True


def hold_cocoon_pose(player):
    """Keep a cocooned player lying along the bed, without turning."""
    if player is None or not player_in_cocoon(player):
        return
    player.yaw = float(getattr(player, "_cocoon_yaw", player.yaw) or 0.0)
    player.pitch = 0.0
    player.eye = 0.42


def wrap_cocoon_rest(player):
    """Finish the silk over a player who is already lying in the cocoon."""
    if player is None or not player_in_cocoon(player):
        return False
    player._cocoon_wrapped = True
    # A hungry nest Silkin may later decide to feed. Not every rest.
    player._cocoon_feed_ok = random.random() < 0.55
    return True


def player_cocoon_wrapped(player):
    return player_in_cocoon(player) and bool(getattr(player, "_cocoon_wrapped", False))


def cocoon_night(world):
    if world is None:
        return False
    day_time = float(getattr(world, "day_time", 1000.0) or 0.0) % 24000.0
    return day_time >= 11500.0 or day_time < 500.0


def cocoon_hunger_ready(player):
    hunger = float(getattr(player, "hunger", 0.0) or 0.0)
    cap = float(getattr(player, "max_hunger", 20.0) or 20.0)
    return hunger > cap * 0.5


def cocoon_health_ready(player):
    health = float(getattr(player, "health", 0.0) or 0.0)
    if hasattr(player, "health_cap"):
        cap = float(player.health_cap())
    else:
        cap = float(getattr(player, "max_health", 20.0) or 20.0)
    return health + 1e-4 >= cap


def cocoon_can_leave(player, world=None):
    """Stay in for a heal while fed, and through the night until daylight."""
    if player is None or not player_in_cocoon(player):
        return True
    world = world if world is not None else getattr(player, "world", None)
    if cocoon_hunger_ready(player) and not cocoon_health_ready(player):
        return False
    if cocoon_night(world):
        return False
    return True


def cocoon_leave_hint(player, world=None):
    world = world if world is not None else getattr(player, "world", None)
    if cocoon_hunger_ready(player) and not cocoon_health_ready(player):
        return "The cocoon holds you until you are healed."
    if cocoon_night(world):
        return "The cocoon holds you until daylight."
    if getattr(player, "_cocoon_leave_request", False):
        return "The Silkin comes to let you out."
    return ""


def _nest_silkin_near(player, world=None):
    world = world if world is not None else getattr(player, "world", None)
    if world is None or player is None:
        return None
    best = None
    best_d = 16.0 * 16.0
    for entity in list(getattr(world, "entities", ()) or ()):
        if not is_silkin(entity) or not getattr(entity, "alive", True):
            continue
        if getattr(entity, "dead", False):
            continue
        if not is_trusted_to(entity, player):
            continue
        dx = entity.pos[0] - player.pos[0]
        dz = entity.pos[2] - player.pos[2]
        dist = dx * dx + dz * dz
        if dist <= best_d:
            best_d = dist
            best = entity
    return best


def try_leave_cocoon(player, world=None):
    """Jump asks the nest Silkin to let the player out. The cocoon stays shut until then."""
    if player is None or not player_in_cocoon(player):
        return False
    if not cocoon_can_leave(player, world):
        return False
    player._cocoon_leave_request = True
    if _nest_silkin_near(player, world) is None:
        return leave_cocoon(player)
    return False


def release_cocoon_request(player, world=None):
    if player is None or not getattr(player, "_cocoon_leave_request", False):
        return False
    if not cocoon_can_leave(player, world):
        player._cocoon_leave_request = False
        return False
    return leave_cocoon(player)


def leave_cocoon(player, grace=True):
    if player is None or not player_in_cocoon(player):
        return False
    player.bound_time = 0.0
    player.bound_kind = ""
    player.carried_by = None
    pos = getattr(player, "cocoon_pos", None)
    if pos:
        from server.blocks import BED_HEIGHT

        player.pos = [float(pos[0]) + 0.5, float(pos[1]) + BED_HEIGHT, float(pos[2]) + 0.5]
    player.cocoon_pos = None
    player.eye = 1.62
    player._cocoon_leave_grace = 24.0 if grace else 0.0
    player._cocoon_wrapped = False
    player._cocoon_held = False
    player._cocoon_leave_request = False
    player._cocoon_feed_ok = False
    return True


def mark_cocoon_meal(player, world=None):
    """Remember the bed a Silkin is about to swallow whole."""
    if player is None:
        return False
    world = world if world is not None else getattr(player, "world", None)
    pos = getattr(player, "cocoon_pos", None)
    player._cocoon_meal = True
    player._cocoon_return_pos = [int(pos[0]), int(pos[1]), int(pos[2])] if pos else None
    player._cocoon_meal_night = cocoon_night(world)
    player._cocoon_meal_healing = not cocoon_health_ready(player)
    player._cocoon_willing = (not player._cocoon_meal_night) and cocoon_health_ready(player)
    player._cocoon_fed = True
    return True


def note_cocoon_company(mob, player):
    """A daytime cocoon feed, freely offered, is company the Silkin talks about."""
    if not is_silkin(mob) or player is None:
        return
    uuid_str = str(getattr(player, "uuid", "") or "")
    if not uuid_str:
        return
    company = getattr(mob, "cocoon_company", None)
    if not isinstance(company, dict):
        company = {}
        mob.cocoon_company = company
    company[uuid_str] = True


def enjoys_cocoon_company(mob, player):
    company = getattr(mob, "cocoon_company", None) or {}
    uuid_str = str(getattr(player, "uuid", "") or "")
    return bool(uuid_str and company.get(uuid_str))


def return_cocoon_meal(player, world=None, silkin=None):
    """Expel a fed player still in the swallowed cocoon, back onto the nest bed."""
    if player is None or not getattr(player, "_cocoon_meal", False):
        return False
    world = world if world is not None else getattr(player, "world", None)
    pos = getattr(player, "_cocoon_return_pos", None)
    if pos is None and world is not None:
        nest = getattr(silkin, "nest_pos", None) if silkin is not None else None
        pos = find_cocoon_near(world, nest or player.pos)
    if world is None or pos is None:
        player._cocoon_meal = False
        return False
    willing = bool(getattr(player, "_cocoon_willing", False))
    fed = True
    if not enter_cocoon(player, world, int(pos[0]), int(pos[1]), int(pos[2])):
        player._cocoon_meal = False
        return False
    player._cocoon_fed = fed
    player._cocoon_wrapped = True
    player._cocoon_feed_ok = False
    player._cocoon_leave_request = False
    player._cocoon_held = not cocoon_can_leave(player, world)
    if willing:
        note_cocoon_company(silkin, player)
    player._cocoon_willing = False
    player._cocoon_meal_night = False
    player._cocoon_meal_healing = False
    player._cocoon_return_pos = None
    return True


def regen_arcana(creature, dt):
    if creature is None:
        return
    max_arcana = getattr(creature, "max_arcana", None)
    if max_arcana is None:
        return
    cap = float(max_arcana)
    have = float(getattr(creature, "arcana", 0.0) or 0.0)
    rate = cap / HALF_DAY_SECONDS if cap > 0.0 else 0.0
    creature.arcana = min(cap, have + rate * max(0.0, float(dt)))


def arcana_meter_full(creature):
    """A Silkin waits until living Arcana has filled back up before swallowing."""
    if creature is None:
        return False
    cap = getattr(creature, "max_arcana", None)
    have = float(getattr(creature, "arcana", 0.0) or 0.0)
    if cap is None:
        return have > 1.0
    return have + 1.0e-3 >= float(cap)


def threat_nearby(world, player, radius=16.0):
    """True when a hostile besides a Silkin is close enough to be a reason to flee."""
    if world is None or player is None:
        return False
    px, py, pz = player.pos
    limit = float(radius) * float(radius)
    for entity in getattr(world, "entities", ()) or ():
        if entity is player or not getattr(entity, "alive", True) or getattr(entity, "dead", False):
            continue
        if is_silkin(entity) or not getattr(entity, "is_mob", False):
            continue
        kind = str(getattr(entity, "mob_type", "") or "")
        if kind in ("pig", "cow", "sheep", "chicken"):
            continue
        dx = entity.pos[0] - px
        dy = entity.pos[1] - py
        dz = entity.pos[2] - pz
        if dx * dx + dy * dy + dz * dz <= limit:
            return True
    return False


def reward_willing_feed(silkin, player):
    """A feed the player stays for, with no other threat nearby, builds trust."""
    if not is_silkin(silkin) or player is None:
        return hearts_for(silkin, player)
    world = getattr(player, "world", None) or getattr(silkin, "world", None)
    if threat_nearby(world, player):
        return hearts_for(silkin, player)
    return add_hearts(silkin, player, 2)


def apply_feed_aftereffects(player):
    """Weak and slow at first. Repeated feeding with a full belly heals faster."""
    if player is None or getattr(player, "effects", None) is None:
        return
    player.effects.add("weakness", duration=18.0, amplifier=0, source="silkin")
    player.effects.add("slowness", duration=18.0, amplifier=0, source="silkin")
    feedings = int(getattr(player, "silkin_feedings", 0) or 0) + 1
    player.silkin_feedings = feedings
    hunger = float(getattr(player, "hunger", 0.0) or 0.0)
    if feedings >= FEEDING_BLESSING and hunger > 15.0:
        player.effects.add("health_boost", duration=90.0, amplifier=0, source="silkin")
        player.effects.add("regeneration", duration=40.0, amplifier=0, source="silkin")


def tick_cocoon_rest(player, dt):
    """Rest in the cocoon heals. Hostiles skip a cocooned player."""
    if player is None:
        return
    step = max(0.0, float(dt))
    if not player_in_cocoon(player):
        grace = float(getattr(player, "_cocoon_leave_grace", 0.0) or 0.0)
        if grace > 0.0:
            player._cocoon_leave_grace = max(0.0, grace - step)
        return
    player._cocoon_rest = float(getattr(player, "_cocoon_rest", 0.0) or 0.0) + step
    player.bound_time = max(float(getattr(player, "bound_time", 0.0) or 0.0), 30.0)
    if hasattr(player, "set_health"):
        rate = COCOON_FED_HEAL_RATE if getattr(player, "_cocoon_fed", False) else COCOON_HEAL_RATE
        player.set_health(float(getattr(player, "health", 0.0) or 0.0) + rate * step)
    world = getattr(player, "world", None)
    held = (cocoon_hunger_ready(player) and not cocoon_health_ready(player)) or cocoon_night(world)
    if held:
        player._cocoon_held = True


def _sleep_players(world):
    players = []
    if world is None:
        return players
    seen = set()
    for player in list(getattr(world, "players", {}).values()):
        if player is None or id(player) in seen:
            continue
        seen.add(id(player))
        players.append(player)
    single = getattr(world, "_singleplayer_player", None)
    if single is not None and id(single) not in seen:
        players.append(single)
    return [
        player
        for player in players
        if getattr(player, "alive", True) and not getattr(player, "dead", False) and getattr(player, "survival", True)
    ]


def tick_cocoon_sleep(world):
    """Skip the night when enough cocooned players have voted to sleep."""
    if world is None or not cocoon_night(world):
        return None
    if not bool(getattr(world, "night_skip", True)):
        return None
    players = _sleep_players(world)
    if not players:
        return None
    sleeping = [player for player in players if player_in_cocoon(player)]
    need = float(getattr(world, "sleep_vote", 1.0) or 1.0)
    need = max(0.0, min(1.0, need))
    if len(sleeping) < max(1, int(math.ceil(len(players) * need - 1e-6))):
        if len(players) > 1 and sleeping:
            return f"Sleeping: {len(sleeping)}/{len(players)}"
        return None
    world.day_time = 1000.0
    for player in sleeping:
        player._cocoon_held = not cocoon_can_leave(player, world)
    return "The night passes."


def cocoon_feed_ready(mob, player):
    """A very hungry Silkin may take a wrapped sleeper and feed."""
    if not player_cocoon_wrapped(player):
        return False
    if getattr(player, "_cocoon_leave_request", False):
        return False
    if not getattr(player, "_cocoon_feed_ok", False):
        return False
    if float(getattr(player, "_cocoon_rest", 0.0) or 0.0) < COCOON_FEED_REST:
        return False
    if not arcana_meter_full(player):
        return False
    return float(getattr(mob, "appetite", 0.0) or 0.0) >= 14.0


def prey_hold_pos(carrier, kind=""):
    """World position for wrapped or swallowed prey on a Silkin."""
    mx, my, mz = carrier.pos
    if not is_silkin(carrier):
        return [mx, my + 0.35, mz]
    yaw = float(getattr(carrier, "yaw", 0.0) or 0.0)
    fx = -math.sin(yaw)
    fz = -math.cos(yaw)
    if str(kind or "") == "swallowed":
        return [mx - fx * 1.4, my + 0.55, mz - fz * 1.4]
    return [mx + fx * 0.35, my + 1.25, mz + fz * 0.35]


def hearts_for(mob, player):
    relations = getattr(mob, "relations", None) or {}
    uuid_str = str(getattr(player, "uuid", "") or "")
    try:
        return max(0, min(MAX_HEARTS, int(relations.get(uuid_str, 0))))
    except (TypeError, ValueError):
        return 0


def set_hearts(mob, player, value):
    if getattr(mob, "relations", None) is None:
        mob.relations = {}
    uuid_str = str(getattr(player, "uuid", "") or "")
    if not uuid_str:
        return 0
    hearts = max(0, min(MAX_HEARTS, int(value)))
    mob.relations[uuid_str] = hearts
    return hearts


def add_hearts(mob, player, amount=1):
    return set_hearts(mob, player, hearts_for(mob, player) + int(amount))


def is_friendly_to(mob, player):
    return hearts_for(mob, player) >= FRIENDLY_HEARTS


def is_trusted_to(mob, player):
    return hearts_for(mob, player) >= TRUST_HEARTS


def player_feed_resting(mob):
    return float(getattr(mob, "player_feed_rest", 0.0) or 0.0) > 0.0


def note_player_feed(mob, player=None):
    """After a living feed, leave that meal alone long enough to recover."""
    if not is_silkin(mob):
        return
    mob.player_feed_rest = PLAYER_FEED_REST
    appetite = float(getattr(mob, "appetite", 16.0) or 0.0)
    mob.appetite = min(appetite, HUNT_APPETITE - 0.5)


def cocoon_rest_time(player, world=None):
    """Nightfall, night, or low health: a trusted player should be resting."""
    if player is None:
        return False
    health = float(getattr(player, "health", 20.0) or 0.0)
    cap = float(getattr(player, "max_health", 20.0) or 20.0)
    if health <= max(8.0, cap * 0.5):
        return True
    world = world if world is not None else getattr(player, "world", None)
    if world is None:
        return False
    day_time = float(getattr(world, "day_time", 1000.0) or 0.0) % 24000.0
    return day_time >= 11500.0 or day_time < 500.0


def cocoon_rest_wanted(mob, player, world=None):
    """Trusted players are waited on at dusk, through the night, or when hurt."""
    if not is_silkin(mob) or player is None or not is_trusted_to(mob, player):
        return False
    if player_in_cocoon(player) or getattr(player, "carried_by", None) not in (None, mob):
        return False
    if float(getattr(player, "_cocoon_leave_grace", 0.0) or 0.0) > 0.0:
        return False
    if not getattr(player, "alive", True) or getattr(player, "dead", False):
        return False
    world = world if world is not None else getattr(mob, "world", None) or getattr(player, "world", None)
    nest = getattr(mob, "nest_pos", None)
    if world is None or nest is None or find_cocoon_near(world, nest) is None:
        return False
    dx = player.pos[0] - float(nest[0])
    dz = player.pos[2] - float(nest[2])
    if dx * dx + dz * dz > 24.0 * 24.0:
        return False
    return cocoon_rest_time(player, world)


def nest_needs_cocoon(mob, player, world=None):
    """A trusted player still waiting on a nest cocoon is nest work, not prey."""
    if not is_silkin(mob) or player is None or not is_trusted_to(mob, player):
        return False
    world = world if world is not None else getattr(mob, "world", None)
    nest = getattr(mob, "nest_pos", None) or getattr(mob, "pos", None)
    if world is None or nest is None:
        return True
    return find_cocoon_near(world, nest) is None


def silkin_ignores_hit(mob, attacker):
    """At four hearts a stray swing does not count as a fight."""
    if not is_silkin(mob) or attacker is None:
        return False
    if not hasattr(attacker, "uuid"):
        return False
    return is_trusted_to(mob, attacker)


def _heart_bar(hearts):
    filled = max(0, min(MAX_HEARTS, int(hearts)))
    return f"Hearts {filled}/{MAX_HEARTS}"


def _greeting(hearts, company=False):
    line = _GREETINGS[0]
    for threshold in sorted(_GREETINGS):
        if hearts >= threshold:
            line = _GREETINGS[threshold]
    if company:
        line = f"{line} {_COMPANY_LINES[hearts % len(_COMPANY_LINES)]}"
    return f"{line} {_heart_bar(hearts)}"


def _option_key(text):
    lowered = str(text or "").strip().lower()
    labels = {
        "hello.": "hello",
        "hello": "hello",
        "what do you eat?": "eat",
        "tell me about your nest.": "nest",
        "may i stay a while?": "stay",
        "are we friends?": "friend",
    }
    return labels.get(lowered)


def _option_reply(key, hearts, company=False):
    if key == "hello":
        if hearts >= TRUST_HEARTS:
            line = "It dips its head. You can speak, and it will listen."
        elif hearts >= FRIENDLY_HEARTS:
            line = "It rumbles a greeting. You are not prey today."
        else:
            line = "It does not know you yet. Stay still."
        if company:
            line = f"{line} {_COMPANY_LINES[hearts % len(_COMPANY_LINES)]}"
        return line
    if key == "eat":
        if hearts >= TRUST_HEARTS:
            return _DARK_LINES[hearts % len(_DARK_LINES)]
        return "It flicks a tongue. Later, perhaps, it will speak of what it eats."
    if key == "nest":
        if hearts >= TRUST_HEARTS:
            line = "It rasps softly. There is a cocoon if you want a place to sleep. The nest is yours to rest in."
        else:
            line = "The nest is silk and shade. It is not ready to share it yet."
        if company:
            line = f"{line} {_COMPANY_LINES[hearts % len(_COMPANY_LINES)]}"
        return line
    if key == "stay":
        if hearts >= FRIENDLY_HEARTS:
            line = "It coils beside you. Stay as long as the nest feels quiet."
        else:
            line = "It watches, unsure whether you mean to linger."
        if company:
            line = f"{line} It still likes the company."
        return line
    if key == "friend":
        if hearts >= FRIENDLY_HEARTS:
            return "Its eyes soften. Yes. You are a friend of this nest."
        if hearts >= TRUST_HEARTS:
            return "It hesitates, then leans closer. Trust is growing, not finished."
        return "Friendship is early. It is still deciding what you are."
    return ""


def _reply_to_text(text, hearts, company=False):
    option = _option_key(text)
    if option:
        return _option_reply(option, hearts, company)
    lowered = str(text or "").strip().lower()
    dark = hearts >= DARK_TASTE_HEARTS
    if company and any(word in lowered for word in ("company", "stash")):
        return _COMPANY_LINES[hearts % len(_COMPANY_LINES)]
    if any(word in lowered for word in ("zombie", "skeleton", "undead", "arcana", "dark", "feed", "eat")):
        return _option_reply("eat", hearts, company)
    if any(word in lowered for word in ("nest", "cocoon", "bed", "sleep")):
        return _option_reply("nest", hearts, company)
    if any(word in lowered for word in ("stay", "linger")):
        return _option_reply("stay", hearts, company)
    if any(word in lowered for word in ("friend",)):
        return _option_reply("friend", hearts, company)
    if any(word in lowered for word in ("hello", "hi", "hey")):
        return _option_reply("hello", hearts, company)
    if company and hearts >= TRUST_HEARTS:
        return _COMPANY_LINES[hearts % len(_COMPANY_LINES)]
    if hearts >= TRUST_HEARTS:
        return _CHATTY_REPLIES[hearts % len(_CHATTY_REPLIES)]
    if dark:
        return _DARK_LINES[0]
    return _IDLE_REPLIES[hearts % len(_IDLE_REPLIES)]


def talk_options(hearts):
    """MCA-style replies the player can pick while talking."""
    hearts = int(hearts)
    options = [
        ("hello", "Hello."),
        ("eat", "What do you eat?"),
    ]
    if hearts >= TRUST_HEARTS:
        options.append(("nest", "Tell me about your nest."))
    if hearts >= FRIENDLY_HEARTS:
        options.append(("stay", "May I stay a while?"))
        options.append(("friend", "Are we friends?"))
    options.append(("bye", "Goodbye."))
    return options


def talk_state(mob, player, text):
    return {
        "uuid": str(getattr(mob, "uuid", "") or ""),
        "name": str(getattr(mob, "name", "") or "Silkin"),
        "hearts": hearts_for(mob, player),
        "text": str(text or ""),
        "options": [{"id": key, "label": label} for key, label in talk_options(hearts_for(mob, player))],
    }


def begin_talk(mob, player):
    """Right-click greeting. Returns the chat line."""
    if not is_silkin(mob) or player is None:
        return ""
    player.talking_to = str(getattr(mob, "uuid", "") or "")
    hearts = hearts_for(mob, player)
    if hearts <= 0:
        add_hearts(mob, player, 1)
        hearts = hearts_for(mob, player)
    return _greeting(hearts, enjoys_cocoon_company(mob, player))


def chat_with(mob, player, text):
    """Continue a conversation. Hearts come from willing feeds, not each line."""
    if not is_silkin(mob) or player is None:
        return ""
    player.talking_to = str(getattr(mob, "uuid", "") or "")
    return _reply_to_text(text, hearts_for(mob, player), enjoys_cocoon_company(mob, player))


def nearby_talk_target(world, player, reach=TALK_RANGE):
    talking = str(getattr(player, "talking_to", "") or "")
    if not talking or player is None or world is None:
        return None
    px, py, pz = player.pos
    reach_sq = float(reach) * float(reach)
    for entity in getattr(world, "entities", ()) or ():
        if not is_silkin(entity) or not getattr(entity, "alive", True):
            continue
        if str(getattr(entity, "uuid", "") or "") != talking:
            continue
        dx = entity.pos[0] - px
        dy = entity.pos[1] - py
        dz = entity.pos[2] - pz
        if dx * dx + dy * dy + dz * dz <= reach_sq:
            return entity
    return None


def try_chat(world, player, text):
    """Route a player chat line to a nearby Silkin they are talking to."""
    if not text or str(text).startswith("/"):
        return None
    target = nearby_talk_target(world, player)
    if target is None:
        return None
    return chat_with(target, player, text)


def silkin_should_hunt_player(mob, player):
    if player is None or not getattr(player, "survival", True):
        return False
    if not getattr(player, "alive", True) or getattr(player, "dead", False):
        return False
    if getattr(player, "carried_by", None) is mob and getattr(player, "_cocoon_fed", False):
        return float(getattr(player, "arcana", 0.0) or 0.0) > 1.0
    if player_in_cocoon(player):
        return cocoon_feed_ready(mob, player) and not player_feed_resting(mob)
    if is_friendly_to(mob, player):
        return False
    if player_feed_resting(mob):
        return False
    if nest_needs_cocoon(mob, player):
        return False
    if float(getattr(player, "_cocoon_leave_grace", 0.0) or 0.0) > 0.0:
        return False
    if is_trusted_to(mob, player) and cocoon_rest_time(player, getattr(mob, "world", None) or getattr(player, "world", None)):
        return False
    if cocoon_rest_wanted(mob, player):
        return False
    if not arcana_meter_full(player):
        return False
    carrier = getattr(player, "carried_by", None)
    return carrier in (None, mob)


def silkin_should_hunt_undead(mob, prey):
    if prey is None or not is_undead(prey) or not getattr(prey, "alive", True):
        return False
    appetite = float(getattr(mob, "appetite", 16.0) or 0.0)
    if appetite < 14.0:
        return False
    if float(getattr(prey, "arcana", 0.0) or 0.0) <= 1.0:
        return False
    carrier = getattr(prey, "carried_by", None)
    return carrier in (None, mob)


# Naga-style trail: remember where the rump has been, lay each link on that
# path, and keep the links within their own length so the tail never splits.
RUMP_Z = 40.0 / 16.0
RUMP_Y = 0.02
_TAIL_STEP = 0.2


def rump_world(pos, yaw):
    """World point at the back of the belly, where the tail leaves the body."""
    return (
        float(pos[0]) + math.sin(yaw) * RUMP_Z,
        float(pos[1]) + RUMP_Y,
        float(pos[2]) + math.cos(yaw) * RUMP_Z,
    )


def tail_reaches(mob=None):
    from server.mobs import MOBS

    spec = MOBS.get("silkin")
    if spec is None:
        return ()
    return tuple(
        max(0.2, abs(float(part["box"][5]) - float(part["box"][2])) / 16.0)
        for part in spec.model.parts
        if (part.get("pose") or "still") == "wave"
    )


def update_tail(mob, world=None):
    """Record the rump path. A long teleport starts a new trail."""
    if not is_silkin(mob) or not getattr(mob, "pos", None):
        return
    yaw = float(getattr(mob, "yaw", 0.0) or 0.0)
    rx, ry, rz = rump_world(mob.pos, yaw)
    points = getattr(mob, "_tail_points", None)
    if not points:
        mob._tail_points = _seed_tail(rx, ry, rz, yaw, tail_reaches(mob))
        return
    head = points[0]
    dx = rx - head[0]
    dy = ry - head[1]
    dz = rz - head[2]
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dist > 6.0:
        mob._tail_points = _seed_tail(rx, ry, rz, yaw, tail_reaches(mob))
        return
    if dist >= 0.04:
        points.insert(0, (rx, ry, rz))
        _trim_tail(points, tail_reaches(mob))
    elif dist > 1.0e-4:
        points[0] = (rx, ry, rz)


def tail_joints(mob, time=0.0, speed=0.0, ground_at=None, swimming=False):
    """World points for each tail link, after slither and ground settle."""
    yaw = float(getattr(mob, "yaw", 0.0) or 0.0) if mob is not None else 0.0
    pos = getattr(mob, "pos", None) if mob is not None else None
    if pos is None:
        pos = [0.0, 0.0, 0.0]
    reaches = tail_reaches(mob)
    if not reaches:
        return []
    if mob is not None:
        update_tail(mob)
        points = list(getattr(mob, "_tail_points", ()) or ())
    else:
        points = []
    if not points:
        rx, ry, rz = rump_world(pos, yaw)
        points = _seed_tail(rx, ry, rz, yaw, reaches)
    joints = _fill_tail(points, reaches)
    rx, ry, rz = rump_world(pos, yaw)
    joints[0] = [rx, ry, rz]
    _snap_tail(joints, reaches, ground_at)
    _slither_tail(joints, reaches, time, speed, swimming)
    joints[0] = [rx, ry, rz]
    _keep_tail_together(joints, reaches)
    return joints


def default_tail_joints(position, yaw, time=0.0, speed=0.0, ground_at=None, reaches=None, swimming=False):
    """Straight seeded path used when posing without a living mob."""
    reaches = tuple(reaches) if reaches else tail_reaches()
    if not reaches:
        return []
    rx, ry, rz = rump_world(position, yaw)
    points = _seed_tail(rx, ry, rz, yaw, reaches)
    joints = _fill_tail(points, reaches)
    joints[0] = [rx, ry, rz]
    _snap_tail(joints, reaches, ground_at)
    _slither_tail(joints, reaches, time, speed, swimming)
    joints[0] = [rx, ry, rz]
    _keep_tail_together(joints, reaches)
    return joints


def _seed_tail(x, y, z, yaw, reaches):
    step_x = math.sin(yaw) * _TAIL_STEP
    step_z = math.cos(yaw) * _TAIL_STEP
    points = [(x, y, z)]
    n = 8 + int(sum(reaches) / _TAIL_STEP) + 4
    for _ in range(n):
        x += step_x
        z += step_z
        points.append((x, y, z))
    return points


def _trim_tail(points, reaches):
    keep = 0.5 + sum(reaches)
    walked = 0.0
    for i in range(1, len(points)):
        walked += math.dist(points[i - 1], points[i])
        if walked > keep:
            del points[i + 1 :]
            return


def _fill_tail(points, reaches):
    ax, ay, az = points[0]
    joints = [[ax, ay, az]]
    cursor = 0
    for reach in reaches:
        dist = float(reach)
        while dist > 0.0 and cursor < len(points) - 1:
            nxt = points[cursor + 1]
            span_x = nxt[0] - ax
            span_y = nxt[1] - ay
            span_z = nxt[2] - az
            span = math.sqrt(span_x * span_x + span_y * span_y + span_z * span_z)
            if span < 1.0e-5:
                cursor += 1
                ax, ay, az = nxt
                continue
            if span >= dist:
                t = dist / span
                ax += span_x * t
                ay += span_y * t
                az += span_z * t
                dist = 0.0
            else:
                dist -= span
                cursor += 1
                ax, ay, az = nxt
        joints.append([ax, ay, az])
    return joints


def _snap_tail(joints, reaches, ground_at):
    if ground_at is None:
        return
    for i in range(1, len(joints)):
        reach = reaches[min(i - 1, len(reaches) - 1)]
        try:
            floor = float(ground_at(joints[i][0], joints[i][2]))
        except (TypeError, ValueError):
            continue
        lowest = joints[i - 1][1] - reach
        if floor >= lowest - 0.02:
            if joints[i][1] < floor or joints[i][1] > floor + 0.08:
                joints[i][1] = floor
        elif joints[i][1] > lowest:
            joints[i][1] = lowest
        _hang_from_previous(joints, i, reach)


def _slither_tail(joints, reaches, time, speed, swimming):
    amplitude = 0.22 if swimming else 0.1
    wave_speed = 0.55 if swimming else 0.32
    wavelength = 2.6 if swimming else 2.2
    walk = min(1.0, max(0.0, float(speed) * 1.4))
    amplitude *= 0.7 + 0.6 * walk
    # tickCount * 0.32 in the naga layer; we are in seconds (20 ticks).
    phase_t = float(time) * 20.0 * wave_speed
    along = 0.0
    for i in range(1, len(joints)):
        dx = joints[i][0] - joints[i - 1][0]
        dz = joints[i][2] - joints[i - 1][2]
        horiz = math.hypot(dx, dz)
        along += horiz
        if horiz < 1.0e-4:
            continue
        side_x = -dz / horiz
        side_z = dx / horiz
        fade = min(1.0, i / 5.0)
        wave = math.sin(phase_t - along * wavelength) * amplitude * fade
        joints[i][0] += side_x * wave
        joints[i][2] += side_z * wave
        _hang_from_previous(joints, i, reaches[min(i - 1, len(reaches) - 1)])


def _keep_tail_together(joints, reaches):
    for i in range(1, len(joints)):
        _hang_from_previous(joints, i, reaches[min(i - 1, len(reaches) - 1)])


def _hang_from_previous(joints, i, reach):
    dx = joints[i][0] - joints[i - 1][0]
    dy = joints[i][1] - joints[i - 1][1]
    dz = joints[i][2] - joints[i - 1][2]
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dist <= reach or dist < 1.0e-6:
        return
    scale = reach / dist
    joints[i][0] = joints[i - 1][0] + dx * scale
    joints[i][1] = joints[i - 1][1] + dy * scale
    joints[i][2] = joints[i - 1][2] + dz * scale
