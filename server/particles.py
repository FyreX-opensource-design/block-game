"""Short-lived world particles.

Hearts rise off livestock that are ready to breed, a small burst marks a
birth, and potion or bind effects drip colored specks off players and mobs.
The simulation is independent of the renderer: positions, velocity, and
lifetime live here, and the client draws whatever is still alive.
"""

import random


HEART_INTERVAL = 0.28
BIRTH_HEARTS = 7
EFFECT_INTERVAL = 0.20
BIND_INTERVAL = 0.12
HEART_COLOR = (237, 41, 71)
BIND_COLORS = {
    "silk": (196, 48, 168),
    "silkin_silk": (214, 196, 140),
    "swallowed": (92, 28, 42),
    "venom": (86, 168, 42),
}


class Particle:
    def __init__(self, kind, x, y, z, vx, vy, vz, life, size, color=None):
        self.kind = kind
        self.x = float(x)
        self.y = float(y)
        self.z = float(z)
        self.vx = float(vx)
        self.vy = float(vy)
        self.vz = float(vz)
        self.age = 0.0
        self.life = float(life)
        self.size = float(size)
        self.color = tuple(int(c) for c in (color or HEART_COLOR)[:3])

    @property
    def pos(self):
        return (self.x, self.y, self.z)


class ParticleSystem:
    def __init__(self):
        self.particles = []
        self._love_acc = {}
        self._effect_acc = {}
        self._seen = set()

    def spawn(self, kind, pos, count=1, spread=0.12, life=1.15, size=0.32, color=None, rise=0.85):
        if color is None:
            color = HEART_COLOR if kind == "heart" else (220, 220, 220)
        for _ in range(max(1, int(count))):
            self.particles.append(
                Particle(
                    kind,
                    float(pos[0]) + random.uniform(-spread, spread),
                    float(pos[1]) + random.uniform(0.0, spread),
                    float(pos[2]) + random.uniform(-spread, spread),
                    random.uniform(-0.22, 0.22),
                    float(rise),
                    random.uniform(-0.22, 0.22),
                    life,
                    size,
                    color,
                )
            )

    def update(self, dt):
        dt = max(0.0, float(dt))
        alive = []
        for particle in self.particles:
            particle.age += dt
            if particle.age >= particle.life:
                continue
            particle.x += particle.vx * dt
            particle.y += particle.vy * dt
            particle.z += particle.vz * dt
            alive.append(particle)
        self.particles = alive

    def emit_mob_effects(self, entities, dt):
        """Hearts while an adult is in love, a burst for a newborn, and status specks."""
        dt = max(0.0, float(dt))
        alive_ids = set()
        for entity in entities:
            if entity is None:
                continue
            is_mob = bool(getattr(entity, "is_mob", False))
            if not is_mob and getattr(entity, "effects", None) is None:
                continue
            if not getattr(entity, "alive", True) or getattr(entity, "dead", False):
                continue
            eid = getattr(entity, "id", None) or getattr(entity, "uuid", None) or id(entity)
            alive_ids.add(eid)
            if is_mob:
                self._emit_love(entity, eid, dt)
            self._emit_status(entity, eid, dt)
        self._seen.intersection_update(alive_ids)
        for store in (self._love_acc, self._effect_acc):
            for key in list(store):
                host = key[0] if isinstance(key, tuple) else key
                if host not in alive_ids:
                    del store[key]

    def _emit_love(self, entity, eid, dt):
        if getattr(entity, "love_time", 0.0) > 0.0 and not getattr(entity, "is_baby", False):
            acc = self._love_acc.get(eid, 0.0) + dt
            while acc >= HEART_INTERVAL:
                acc -= HEART_INTERVAL
                self.spawn(
                    "heart",
                    (entity.pos[0], entity.pos[1] + entity.height + 0.25, entity.pos[2]),
                    count=1,
                    spread=0.12,
                )
            self._love_acc[eid] = acc
        else:
            self._love_acc.pop(eid, None)
        if eid not in self._seen:
            grow = float(getattr(entity, "grow_time", 0.0) or 0.0)
            if getattr(entity, "is_baby", False) and grow > 0.0 and entity.age <= -(grow - 2.0):
                self.spawn(
                    "heart",
                    (entity.pos[0], entity.pos[1] + entity.height + 0.2, entity.pos[2]),
                    count=BIRTH_HEARTS,
                    spread=0.28,
                )
            self._seen.add(eid)

    def _emit_status(self, entity, eid, dt):
        from server.effects import EFFECTS

        pos = getattr(entity, "pos", None)
        if pos is None:
            return
        height = float(getattr(entity, "height", 1.6) or 1.6)
        radius = float(getattr(entity, "radius", 0.3) or 0.3)
        effects = getattr(entity, "effects", None)
        if effects is not None:
            for inst in effects:
                spec = EFFECTS.get(inst.id)
                color = spec.color if spec is not None else (180, 180, 180)
                key = (eid, inst.id)
                acc = self._effect_acc.get(key, 0.0) + dt
                interval = max(0.08, EFFECT_INTERVAL / (1.0 + 0.35 * int(getattr(inst, "amplifier", 0) or 0)))
                while acc >= interval:
                    acc -= interval
                    self.spawn(
                        "spark",
                        (
                            pos[0] + random.uniform(-radius, radius),
                            pos[1] + random.uniform(0.2, height),
                            pos[2] + random.uniform(-radius, radius),
                        ),
                        count=1,
                        spread=0.05,
                        life=0.7,
                        size=0.14,
                        color=color,
                        rise=random.uniform(0.15, 0.55),
                    )
                self._effect_acc[key] = acc
        bound = str(getattr(entity, "bound_kind", "") or "")
        if bound:
            key = (eid, f"bind:{bound}")
            acc = self._effect_acc.get(key, 0.0) + dt
            while acc >= BIND_INTERVAL:
                acc -= BIND_INTERVAL
                self.spawn(
                    "silk" if bound == "silk" else "spark",
                    (
                        pos[0] + random.uniform(-radius * 1.2, radius * 1.2),
                        pos[1] + random.uniform(0.1, height),
                        pos[2] + random.uniform(-radius * 1.2, radius * 1.2),
                    ),
                    count=2,
                    spread=0.08,
                    life=0.85,
                    size=0.16 if bound == "silk" else 0.12,
                    color=BIND_COLORS.get(bound, (200, 200, 200)),
                    rise=random.uniform(0.05, 0.35),
                )
            self._effect_acc[key] = acc
