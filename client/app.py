import argparse
import math
import random
import sys
import tempfile
import threading
import time

import pyglet

pyglet.options["shadow_window"] = False

import moderngl
import numpy as np
from pyglet.gl import Config, glBindVertexArray, glGetError
from pyglet.window import NoSuchConfigException, key, mouse

from client.chat import ChatState
from client.geom import look_at, perspective
from client.inventory import CreativeInventory
from client.menu import LabelSpec, MenuState
from client.network import NetworkClient, decode_chunk, decode_skin
from client.player_render import (
    VIEW_DISTANCE,
    VIEW_FIRST,
    VIEW_THIRD_BACK,
    VIEW_THIRD_FRONT,
    selected_item_id,
)
from client.render import SKY, Renderer, chunk_origin
from client.texture import build_atlas, build_item_atlas
from server.commands import CommandContext, CommandHandler
from server.damage import DEFAULT_MAX_HEALTH
from server.items import ITEMS
from server.servers import load_servers, parse_address, save_servers
from server.blocks import (
    AIR,
    BLOCKS,
    CHUNK_SIZE,
    HOTBAR_SLOTS,
    LOAD_RADIUS,
    SECTION_COUNT,
    VERTICAL_RADIUS,
    WORLD_HEIGHT,
    placement_block,
)
from server.stacks import (
    CRAFT_SLOTS,
    INVENTORY_SLOTS,
    add_to_inventory,
    empty_slots,
    empty_stack,
    make_stack,
    normalize_slots,
    normalize_stack,
    pack_stack,
    stack_count,
    stack_damage,
    stack_id,
)
from server.entity import ArrowEntity, FallingBlockEntity, ItemEntity, entity_from_dict, Mob, Pig, Sheep
from server.loot import calculate_break_time, get_block_drops
from server.mesh import build_chunk_mesh
from server.player import Player, look_direction
from server.profile import load_profile, load_skin_rgba, save_profile
from server.storage import WorldCatalog, display_path
from server.world import World
from client.settings import get_local_ips, load_settings, save_settings
from client.web_ui import WebCompanion


class LabelPool:
    def __init__(self):
        self.labels = []

    def draw(self, specs):
        while len(self.labels) < len(specs):
            self.labels.append(pyglet.text.Label(""))
        for label, spec in zip(self.labels, specs):
            label.text = spec.text
            label.x = spec.x
            label.y = spec.y
            label.font_size = spec.size
            label.anchor_x = spec.anchor_x
            label.anchor_y = spec.anchor_y
            label.weight = "bold" if getattr(spec, "bold", False) else "normal"
            label.italic = bool(getattr(spec, "italic", False))
            color = spec.color
            if color and any(isinstance(v, float) for v in color):
                color = tuple(int(v * 255 if v <= 1.0 else v) for v in color)
            else:
                color = tuple(int(v) for v in color) if color else (244, 240, 230, 255)
            label.color = color
            label.draw()


class Game(pyglet.window.Window):
    def __init__(
        self,
        smoke=False,
        saves_dir=None,
        profile_dir=None,
        username=None,
        player_uuid=None,
        title=None,
        width=1280,
        height=720,
        window_pos=None,
        connect=None,
        _perf_ticks=0,
    ):
        self._smoke = smoke
        self._perf_ticks = _perf_ticks
        caption = title or ("Block Game" if not username else f"Block Game - {username}")
        display = dict(
            width=width,
            height=height,
            caption=caption,
            resizable=True,
            vsync=not smoke,
            visible=True,
        )
        config = Config(
            major_version=3,
            minor_version=3,
            forward_compatible=True,
            depth_size=24,
            double_buffer=True,
        )
        try:
            super().__init__(config=config, **display)
        except NoSuchConfigException:
            super().__init__(**display)
        self.set_minimum_size(min(width, 480), min(height, 360))
        if window_pos is not None:
            try:
                self.set_location(int(window_pos[0]), int(window_pos[1]))
            except Exception:
                pass

        self.ctx = moderngl.create_context()
        self.ctx.viewport = (0, 0, *self.get_framebuffer_size())
        atlas, size = build_atlas()
        item_atlas, item_size = build_item_atlas()
        self.catalog = WorldCatalog(saves_dir)
        self.profile_dir = profile_dir
        self.profile = load_profile(profile_dir)
        self._custom_title = bool(title)
        if player_uuid:
            self.profile["uuid"] = str(player_uuid)
        if username:
            self.profile["username"] = str(username)
        elif "username" not in self.profile:
            self.profile["username"] = "Player"
        self.settings = load_settings(profile_dir)
        self.menu = MenuState()
        self.menu.username = self.profile.get("username", "Player")
        self.lock = threading.RLock()
        from pathlib import Path

        from server.perf import FrameProfiler

        log_dir = Path(self.profile_dir) if self.profile_dir else Path(".")
        self.perf = FrameProfiler(log_path=log_dir / "perf.log")
        self._perf_labels = LabelPool()
        default_rate = float(self.settings.get("anim_frame_rate", 0.4))
        # Each animated block defines its own frame_rate in JSON; fall back to default.
        fire_block = BLOCKS.get("fire")
        frame_rate = float(fire_block.anim_frame_rate) if getattr(fire_block, "anim_frame_rate", None) is not None else default_rate
        blue_block = BLOCKS.get("blue_fire")
        blue_frame_rate = float(blue_block.anim_frame_rate) if getattr(blue_block, "anim_frame_rate", None) is not None else default_rate
        oak_block = BLOCKS.get("golden_oak_log")
        golden_oak_frame_rate = float(oak_block.anim_frame_rate) if getattr(oak_block, "anim_frame_rate", None) is not None else default_rate
        self.renderer = Renderer(self.ctx, atlas, size, item_atlas, item_size, frame_rate=frame_rate, blue_frame_rate=blue_frame_rate, golden_oak_log_frame_rate=golden_oak_frame_rate, profiler=self.perf)
        self.menu.web_ui_enabled = self.settings.get("web_ui_enabled", False)
        self.menu.web_ui_port = self.settings.get("web_ui_port", 5000)
        self.menu.arrow_key_camera = self.settings.get("arrow_key_camera", False)
        self.arrow_key_camera = self.menu.arrow_key_camera
        self.web_companion = None
        if self.settings.get("web_ui_enabled", False):
            self._start_web_companion()
        from client.sound import SoundManager

        self.sound_manager = SoundManager()
        self._walk_sound_distance = 0.0
        self.inventory = CreativeInventory()
        from client.book import BookView

        self.book_view = BookView()
        self.hotbar = empty_slots(HOTBAR_SLOTS)
        self.storage = empty_slots(INVENTORY_SLOTS)
        self.craft = empty_slots(CRAFT_SLOTS)
        self.menu.saves_hint = display_path(self.catalog.root)
        self.labels = LabelPool()
        self.status_label = pyglet.text.Label(
            "",
            font_size=22,
            anchor_x="center",
            anchor_y="center",
            color=(244, 240, 230, 255),
        )
        self.readout = pyglet.text.Label(
            "",
            x=16,
            y=self.height - 16,
            width=360,
            multiline=True,
            font_size=15,
            anchor_y="top",
            color=(255, 255, 255, 255),
        )
        self.pit_label = pyglet.text.Label(
            "",
            font_size=18,
            anchor_x="center",
            anchor_y="bottom",
            width=480,
            multiline=True,
            align="center",
            color=(255, 244, 214, 255),
        )
        self.world = None
        self.player = None
        self.info = None
        self.mode = "title"
        self.keys = set()
        self.selected = 0
        self.ready = False
        self.target = None
        self.eye = (0.0, 20.0, 0.0)
        self.camera = self.eye
        self.forward = look_direction(0.0, 0.0)
        self.view_mode = VIEW_FIRST
        self._play_time = 0.0
        from server.particles import ParticleSystem

        self.particles = ParticleSystem()
        self._mouse = (self.width / 2, self.height / 2)
        self._center = (0, 0, 0)
        self._gen_left = None
        self._mesh_queue = []
        self._generated = 0
        self._meshed = 0
        self._total = (LOAD_RADIUS * 2 + 1) ** 2 * (VERTICAL_RADIUS * 2 + 1)
        self._status = ""
        self._pending_net_events = []
        self._fresh_spawn = False
        self._autosave = 0.0
        self._text_ok = True
        self.network_client = None
        self.weather_port = None
        self.weather_proc = None
        self.spawn_weather = False
        self.weather_enabled = False
        self.weather_bind_port = 0
        self.other_players = {}
        self._net_timer = 0.0
        self._closing = False
        self.chat = ChatState()
        from client.talk import TalkState

        self.talk = TalkState()
        self.command_handler = CommandHandler()
        self.vision_mode = 0
        self._ignore_next_char = None
        self._chat_labels = []
        self._talk_labels = []
        self._nametag_labels = []
        self._effect_hud_labels = []
        self._arcana_hud_labels = []
        self._gamemode = "survival"
        self._mouse_held_left = False
        self._bow_drawing = False
        self._bow_draw = 0.0
        self._attack_cooldown = 0.0
        self._breaking_block = None
        self._breaking_target_block = None
        self._break_time = 0.0
        self._break_required = 0.0
        self._break_progress = 0.0
        pyglet.clock.schedule_interval(self.tick, 1 / 60)
        if connect:
            self._open_server(connect)

    @property
    def gamemode(self):
        if getattr(self, "player", None) is not None and getattr(self.player, "gamemode", None):
            return str(self.player.gamemode).lower()
        return getattr(self, "_gamemode", "survival")

    @gamemode.setter
    def gamemode(self, value):
        self._gamemode = str(value or "survival").lower()
        if getattr(self, "player", None) is not None:
            self.player.gamemode = self._gamemode
        if getattr(self, "info", None) is not None:
            self.info.gamemode = self._gamemode

    def tick(self, dt):
        perf = getattr(self, "perf", None)
        if perf is not None:
            perf.begin("tick")
        try:
            self._tick(dt)
        finally:
            if perf is not None:
                perf.end("tick")

    def _tick(self, dt):
        perf = getattr(self, "perf", None)
        if self.network_client is not None:
            self._network_tick(dt)
            if self.player is not None and self.player.hurt_time > 0:
                self.player.hurt_time = max(0.0, self.player.hurt_time - min(dt, 0.05))
        self._play_time += min(dt, 0.05)
        if self._attack_cooldown > 0.0:
            self._attack_cooldown = max(0.0, self._attack_cooldown - min(dt, 0.05))
        now = time.monotonic()
        for other in self.other_players.values():
            if hasattr(other, "_move_speed"):
                if now - getattr(other, "_last_move_time", 0) > 0.1:
                    other._move_speed = 0.0
                    other.vel = [0.0, 0.0, 0.0]
            carrier = getattr(other, "carried_by", None)
            if carrier is not None and getattr(carrier, "alive", True):
                from server.silkin import prey_hold_pos

                other.pos = prey_hold_pos(carrier, getattr(other, "bound_kind", ""))
        if self.mode == "loading":
            if self.network_client is None:
                if perf is not None:
                    with perf.span("world_gen"):
                        self._bootstrap_step()
                else:
                    self._bootstrap_step()
            elif self.world is not None:
                self._upload_multiplayer_dirty(limit=8, budget=0.012)
                self._finish_multiplayer_load()
            return
        if self.mode not in ("play", "inventory", "book") or not self.ready:
            return
        if self.mode == "play":
            self._apply_input()
            self._apply_arrow_look(min(dt, 0.05))
            prev_pos = list(self.player.pos)
            from server.silkin import player_in_cocoon

            was_cocoon = player_in_cocoon(self.player)
            tried_leave = was_cocoon and (self.player.input.jump or self.player.input.sneak)
            if perf is not None:
                with perf.span("travel"):
                    self.player.update(min(dt, 0.05))
                    if self.network_client is None:
                        self._cross_local_dimension()
            else:
                self.player.update(min(dt, 0.05))
                if self.network_client is None:
                    self._cross_local_dimension()
            if tried_leave and player_in_cocoon(self.player):
                from server.silkin import cocoon_leave_hint

                hint = cocoon_leave_hint(self.player, self.world)
                if hint and hint != getattr(self, "_cocoon_hint", None):
                    self._cocoon_hint = hint
                    self.chat.add_message(hint, sender="")
            elif not player_in_cocoon(self.player):
                self._cocoon_hint = None
            if self.network_client is not None and was_cocoon and not player_in_cocoon(self.player):
                self.network_client.send_leave_cocoon()
            self._update_walk_sound(prev_pos)
            if self.network_client is None:
                self._update_local_health(min(dt, 0.05))
        if self.network_client is None:
            self._stream()
            self._autosave += dt
            if self._autosave >= 8:
                self._autosave = 0
                self._persist_world()

        if self.world is not None:
            pos = self.player.pos if self.player is not None else None
            t_mesh_start = time.perf_counter()
            max_chunks = 4 if self.mode == "play" else 8
            if perf is not None:
                with perf.span("mesh"):
                    dirty_batch = self.world.take_dirty(max_chunks, player_pos=pos)
                    for idx, key in enumerate(dirty_batch):
                        if key in self.world.chunks:
                            self._upload(key)
                        if self.mode == "play" and (time.perf_counter() - t_mesh_start) >= 0.008:
                            for unproc in dirty_batch[idx + 1:]:
                                self.world.dirty.add(unproc)
                            break
            else:
                dirty_batch = self.world.take_dirty(max_chunks, player_pos=pos)
                for idx, key in enumerate(dirty_batch):
                    if key in self.world.chunks:
                        self._upload(key)
                    if self.mode == "play" and (time.perf_counter() - t_mesh_start) >= 0.008:
                        for unproc in dirty_batch[idx + 1:]:
                            self.world.dirty.add(unproc)
                        break

        if self.world is not None:
            if self.player is not None and self.network_client is None and self.mode == "play":
                self.player.held_item = selected_item_id(self.hotbar, self.selected)
            if self.network_client is None:
                overworld = getattr(self, "overworld", None) or self.world
                overworld.advance_time(min(dt, 0.05))
                from server.silkin import tick_cocoon_sleep

                sleep_note = tick_cocoon_sleep(overworld)
                if sleep_note and sleep_note != getattr(overworld, "_sleep_note", None):
                    overworld._sleep_note = sleep_note
                    self.chat.add_message(sleep_note, sender="")
                elif sleep_note is None:
                    overworld._sleep_note = None
                sky = getattr(self, "skylands", None)
                if sky is not None:
                    sky.day_time = overworld.day_time
                if self.world is not overworld:
                    self.world.day_time = overworld.day_time
                if self.weather_port is not None:
                    self.weather_port.poll(min(dt, 0.05))
            if perf is not None:
                with perf.span("entity_update"):
                    self.world.update_entities(min(dt, 0.05))
            else:
                self.world.update_entities(min(dt, 0.05))
            if getattr(self, "particles", None) is not None:
                step = min(dt, 0.05)
                hosts = list(getattr(self.world, "entities", None) or [])
                if self.player is not None:
                    hosts.append(self.player)
                hosts.extend(getattr(self, "other_players", {}).values())
                self.particles.emit_mob_effects(hosts, step)
                self.particles.update(step)
            if (
                self.network_client is None
                and self.mode == "play"
                and self.player is not None
                and self.player.dead
                and self.gamemode == "survival"
            ):
                # The killing hit lands in the entity step, after the health tick.
                self._handle_local_death([])
            if self.network_client is None and getattr(self.world, "pending_hurts", None) is not None:
                self.world.pending_hurts.clear()
            self._update_bow_draw(min(dt, 0.05))
            if self.network_client is None:
                self._update_fluids(min(dt, 0.05))
                self.world.update_leaves(min(dt, 0.05))
                step = min(dt, 0.05)
                self._defer_block_meshes(lambda: self.world.update_transformations(step))
                self._defer_block_meshes(lambda: self.world.update_snow(step))
                self.world.update_saplings(min(dt, 0.05))
                self.world.update_crops(min(dt, 0.05))
                self.world.update_lichen(min(dt, 0.05))
                self.world.update_furnaces(min(dt, 0.05))
                if hasattr(self.world, "update_brewing"):
                    self.world.update_brewing(min(dt, 0.05))
            self._update_item_pickups(min(dt, 0.05))

        if self.gamemode == "survival" and self.mode == "play":
            if self._mouse_held_left:
                self._aim()
                if self.target is None:
                    self._reset_breaking()
                else:
                    target_key = (self.target["x"], self.target["y"], self.target["z"], self.target.get("slab_half"))
                    if self._breaking_block != target_key:
                        self._start_breaking(self.target)
                    else:
                        self._break_time += dt
                        self._break_progress = min(1.0, self._break_time / max(0.001, self._break_required))
                        if self._break_time >= self._break_required:
                            self._break_block()
                            self._reset_breaking()
            else:
                self._reset_breaking()

    def _update_item_pickups(self, dt):
        """Pull nearby items toward the player and collect them.

        In multiplayer the server owns pickups: it removes the entity and sends
        ``give_item``. The client still animates the pull, but must not add the
        item to its own inventory as well, or drops that land at the player's
        feet get counted twice (both sides pick up in the same tick).
        """
        if self.world is None or self.player is None or self.mode != "play":
            return
        px = self.player.pos[0]
        py = self.player.pos[1] + 0.8
        pz = self.player.pos[2]
        for entity in list(self.world.entities):
            if not isinstance(entity, ItemEntity):
                continue
            if entity.pickup_delay > 0 or entity.count <= 0:
                continue
            dx = entity.pos[0] - px
            dy = entity.pos[1] - py
            dz = entity.pos[2] - pz
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist < 2.5:
                pull = (2.5 - dist) * 4.0 * min(dt, 0.05)
                entity.vel[0] -= dx * pull
                entity.vel[2] -= dz * pull
            if dist <= 1.6:
                if self.network_client is not None:
                    continue
                leftover = add_to_inventory([self.hotbar, self.storage], entity.item, entity.count, damage=getattr(entity, "damage", 0))
                picked = entity.count - leftover
                if picked > 0:
                    entity.count = leftover
                    if entity.count <= 0:
                        self.world.remove_entity(entity.id)

    def _get_block_under_player(self):
        if not getattr(self, "player", None) or self.world is None:
            return None
        px, py, pz = self.player.pos
        bx = math.floor(px)
        by = math.floor(py - 0.08)
        bz = math.floor(pz)
        sub = self.world.get_sub_cell(bx, by, bz)
        if sub is not None:
            ox = 1 if (px - bx) >= 0.5 else 0
            oz = 1 if (pz - bz) >= 0.5 else 0
            mat = sub.get_octant(ox, 1, oz) or sub.get_octant(ox, 0, oz)
            if mat:
                return mat

        block_id = self.world.get_block(bx, by, bz)
        if block_id and block_id != AIR:
            return block_id

        by_current = math.floor(py)
        block_id_curr = self.world.get_block(bx, by_current, bz)
        if block_id_curr and block_id_curr != AIR:
            return block_id_curr

        return None

    def _update_walk_sound(self, prev_pos):
        if not getattr(self, "player", None) or not getattr(self.player, "on_ground", False):
            return
        if hasattr(self.player, "in_water") and self.player.in_water():
            return
        dx = self.player.pos[0] - prev_pos[0]
        dz = self.player.pos[2] - prev_pos[2]
        dist = math.hypot(dx, dz)
        if dist <= 0:
            return

        self._walk_sound_distance += dist
        is_sprint = getattr(self.player.input, "sprint", False) if hasattr(self.player, "input") else False
        step_threshold = 1.8 if is_sprint else 2.2
        if self._walk_sound_distance >= step_threshold:
            self._walk_sound_distance = 0.0
            block_under = self._get_block_under_player()
            if block_under and block_under != AIR:
                self.sound_manager.play_walk_sound(block_under)

    def _update_local_health(self, dt):
        if self.player is None or self.gamemode != "survival":
            return
        events = self.player.update_health(dt)
        # A mob or arrow can empty health outside this step. That still kills.
        if self.player.dead:
            self._handle_local_death(events)

    def _handle_local_death(self, events):
        cause = ""
        for event in events:
            if event.fatal and event.message:
                cause = event.message
        if not cause:
            cause = str(getattr(self.player, "death_cause", "") or "")
        had_spawn = self.player.get_spawn_point() is not None
        dest_world = self.world
        overworld = getattr(self, "overworld", None)
        if (
            getattr(self.world, "dimension", "overworld") == "skylands"
            and overworld is not None
            and getattr(overworld, "dimension", "overworld") == "overworld"
            and hasattr(overworld, "get_spawn_point")
        ):
            dest_world = overworld
        if dest_world is not None and dest_world is not self.world:
            pos = self.player.respawn_position(world=dest_world)
            self._switch_local_world(dest_world, pos)
        pos = self.player.respawn()
        self.eye = (pos[0], pos[1] + self.player.eye, pos[2])
        self.camera = self.eye
        self._reset_breaking()
        if cause:
            self.chat.add_message(f"You died: {cause}", sender="", color=(255, 100, 100, 255))
        where = "your spawn point" if had_spawn else "the world spawn"
        self.chat.add_message(f"You respawned at {where}.", sender="", color=(255, 215, 0, 255))

    def _network_tick(self, dt):
        if self.network_client is None:
            return

        perf = getattr(self, "perf", None)
        events = list(getattr(self, "_pending_net_events", None) or [])
        events.extend(self.network_client.poll_events())
        self._pending_net_events = []
        chunks_applied = 0
        for index, pkt in enumerate(events):
            p_type = pkt.get("type")
            if p_type == "chunk":
                # A stalled frame can queue a whole view of chunks. Applying
                # them all at once is the overworld-return freeze.
                if chunks_applied >= 12:
                    self._pending_net_events = events[index:]
                    break
                chunks_applied += 1
            if p_type == "disconnect":
                reason = pkt.get("reason", "Server closed connection")
                self._handle_server_disconnect(reason)
                return
            elif p_type == "login_ack":
                self.gamemode = pkt.get("gamemode", "survival")
                self._reset_breaking()
                self.world = World(
                    seed=pkt.get("seed", 0),
                    day_time=pkt.get("day_time", 1000.0),
                    dimension=pkt.get("dimension", "overworld"),
                )
                self.world.remote_players = self.other_players
                self.world.spawner = None
                # The server is authoritative in multiplayer. Applying its
                # block changes must not re-run world simulation locally, or
                # clients spawn their own falling blocks/fluids/drops and
                # drift away from the server.
                self.world.simulate_blocks = False
                self.player = Player(self.world)
                self.player.gamemode = self.gamemode
                skin = load_skin_rgba(self.profile["skin"])
                self.player.apply_identity(self.profile["uuid"], skin)
                self.renderer.set_skin(skin)
                pos = pkt.get("pos", [0.5, 30.0, 0.5])
                self.player.pos = list(pos)
                if "yaw" in pkt:
                    self.player.yaw = float(pkt["yaw"])
                if "pitch" in pkt:
                    self.player.pitch = float(pkt["pitch"])
                self.player.max_health = float(pkt.get("max_health", DEFAULT_MAX_HEALTH))
                self.player.set_health(pkt.get("health", self.player.max_health))
                if "hunger" in pkt:
                    self.player.hunger = float(pkt["hunger"])
                if "max_hunger" in pkt:
                    self.player.max_hunger = float(pkt["max_hunger"])
                if "saturation" in pkt:
                    self.player.saturation = float(pkt["saturation"])
                self.player.hurt_time = float(pkt.get("hurt_time", 0.0))
                if getattr(self, "_transfer_health", None) is not None:
                    self.player.set_health(self._transfer_health)
                    self._transfer_health = None
                if getattr(self, "_transfer_hunger", None) is not None:
                    self.player.set_hunger(self._transfer_hunger)
                    self._transfer_hunger = None
                self.eye = (pos[0], pos[1] + self.player.eye, pos[2])
                self.camera = self.eye
                # Chunk packets arrive after login. Stay on the loading screen
                # and mesh them on the frame budget so the return trip does not
                # freeze while the overworld streams in.
                self.ready = False
                self.mode = "loading"
                self._status = f"Entering {pkt.get('dimension', 'world')}"
                self.other_players.clear()
                for p in pkt.get("players", []):
                    self._add_remote_player(p)
                if "entities" in pkt:
                    self.world.entities.clear()
                    for ed in pkt["entities"]:
                        e = entity_from_dict(ed)
                        if getattr(e, "is_mob", False):
                            e.is_remote = True
                            e.target_pos = list(e.pos)
                            e.target_yaw = float(e.yaw)
                            e.target_pitch = float(e.pitch)
                        self.world.entities.append(e)
                        self._link_mob_prey(e, ed)
                if not self._smoke:
                    self.set_exclusive_mouse(True)
            elif p_type == "dimension_transfer":
                self._follow_dimension_transfer(pkt)
                return
            elif p_type == "teleport":
                if self.player is not None:
                    pos = list(pkt.get("pos", self.player.pos))
                    self.player.pos = pos
                    self.player.vel = list(pkt.get("vel", [0.0, 0.0, 0.0]))
                    self.eye = (pos[0], pos[1] + self.player.eye, pos[2])
                    self.camera = self.eye
            elif p_type == "health":
                if self.player is not None:
                    self.player.max_health = float(pkt.get("max_health", self.player.max_health))
                    if "health_boost" in pkt:
                        self.player._net_health_boost = float(pkt.get("health_boost") or 0.0)
                    if "arcana" in pkt:
                        self.player.arcana = float(pkt.get("arcana") or 0.0)
                    if "max_arcana" in pkt:
                        self.player.max_arcana = float(pkt.get("max_arcana") or 0.0)
                    self.player.sync_health_boost()
                    self.player.set_health(pkt.get("health", self.player.health))
                    if "hunger" in pkt:
                        self.player.hunger = float(pkt["hunger"])
                    if "max_hunger" in pkt:
                        self.player.max_hunger = float(pkt["max_hunger"])
                    if "saturation" in pkt:
                        self.player.saturation = float(pkt["saturation"])
                    self.player.hurt_time = float(pkt.get("hurt_time", self.player.hurt_time))
                    if "fire_kind" in pkt:
                        self.player.fire_kind = str(pkt.get("fire_kind") or "")
                    if "bound_time" in pkt:
                        self.player.bound_time = float(pkt.get("bound_time") or 0.0)
                    if "bound_kind" in pkt:
                        self.player.bound_kind = str(pkt.get("bound_kind") or "")
                    if "carried_by" in pkt:
                        carrier_id = pkt.get("carried_by")
                        carrier = None
                        if carrier_id is not None and self.world is not None:
                            carrier = next((e for e in self.world.entities if e.id == carrier_id), None)
                        self.player.carried_by = carrier
                    if pkt.get("dead"):
                        self.player.dead = True
                    if "effects" in pkt and getattr(self.player, "effects", None) is not None:
                        self.player.effects.load_list(pkt.get("effects") or [])
            elif p_type == "gamemode":
                self.gamemode = str(pkt.get("gamemode") or "survival").lower()
                if self.player is not None:
                    self.player.gamemode = self.gamemode
                self._reset_breaking()
            elif p_type == "player_join":
                self._add_remote_player(pkt)
            elif p_type == "player_move":
                u = pkt.get("uuid")
                other = self.other_players.get(u)
                if other is not None:
                    new_pos = list(pkt.get("pos", other.pos))
                    dx = new_pos[0] - other.pos[0]
                    dz = new_pos[2] - other.pos[2]
                    dist = math.hypot(dx, dz)
                    now = time.monotonic()
                    last_time = getattr(other, "_last_move_time", now)
                    dt_move = max(0.001, now - last_time)
                    other._last_move_time = now
                    other.pos = new_pos
                    other.vel = list(pkt.get("vel", other.vel))
                    other.yaw = float(pkt.get("yaw", other.yaw))
                    other.pitch = float(pkt.get("pitch", other.pitch))
                    other.held_item = str(pkt.get("held", other.held_item))
                    if "fire" in pkt:
                        other.fire_kind = str(pkt.get("fire") or "")
                    other.bow_pull = max(0.0, min(1.0, float(pkt.get("pull", 0.0) or 0.0)))
                    other.nocked_arrow = str(pkt.get("nock", "") or "")
                    self._apply_remote_bind(other, pkt)
                    self._apply_remote_effects(other, pkt)
                    hspeed = math.hypot(other.vel[0], other.vel[2])
                    if dist > 0.02 and hspeed >= 0.1:
                        other._move_speed = dist / dt_move
                    elif dist > 0.02:
                        other._move_speed = dist / dt_move
                    else:
                        other._move_speed = 0.0
            elif p_type == "player_leave":
                self.other_players.pop(pkt.get("uuid"), None)
            elif p_type == "chunk":
                if self.world is not None:
                    cx = pkt.get("cx")
                    cy = pkt.get("cy")
                    cz = pkt.get("cz")
                    chunk_data = decode_chunk(pkt.get("data"))
                    from server.world import Chunk
                    ch = Chunk(cx, cy, cz)
                    ch.data[:, :, :] = chunk_data
                    sub_cells_data = pkt.get("sub_cells")
                    if sub_cells_data:
                        from server.sub_cell import SubCell
                        for k, v in sub_cells_data.items():
                            lx, ly, lz = map(int, k.split(","))
                            ch.sub_cells[(lx, ly, lz)] = SubCell.from_dict(v)
                    if perf is not None:
                        with perf.span("chunk_commit"):
                            self.world._remember(ch)
                    else:
                        self.world._remember(ch)
            elif p_type == "block_change":
                self._apply_remote_block_change(
                    pkt.get("x"), pkt.get("y"), pkt.get("z"), pkt.get("block"), pkt.get("sub_cell")
                )
            elif p_type == "spawn_item":
                if self.world is not None:
                    if not any(e.id == pkt["id"] for e in self.world.entities):
                        self.world.entities.append(ItemEntity.from_dict(pkt))
            elif p_type == "spawn_falling_block":
                if self.world is not None:
                    if not any(e.id == pkt["id"] for e in self.world.entities):
                        self.world.entities.append(FallingBlockEntity.from_dict(pkt))
            elif p_type == "spawn_arrow":
                if self.world is not None and not any(e.id == pkt.get("id") for e in self.world.entities):
                    data = dict(pkt)
                    data["type"] = "arrow"
                    arrow = ArrowEntity.from_dict(data)
                    arrow.is_remote = True
                    arrow.target_pos = list(arrow.pos)
                    arrow.target_vel = list(arrow.vel)
                    self.world.entities.append(arrow)
            elif p_type == "projectiles_update":
                if self.world is not None:
                    by_id = {e.id: e for e in self.world.entities if getattr(e, "is_projectile", False)}
                    for data in pkt.get("projectiles", []):
                        arrow = by_id.get(data.get("id"))
                        if arrow is None:
                            arrow = entity_from_dict(data)
                            if getattr(arrow, "is_projectile", False):
                                arrow.is_remote = True
                                self.world.entities.append(arrow)
                        if arrow is None or not getattr(arrow, "is_projectile", False):
                            continue
                        arrow.is_remote = True
                        arrow.target_pos = list(data.get("pos", arrow.pos))
                        arrow.target_vel = list(data.get("vel", arrow.vel))
            elif p_type == "spawn_mob":
                if self.world is not None:
                    if not any(e.id == pkt["id"] for e in self.world.entities):
                        mob = entity_from_dict(pkt)
                        if getattr(mob, "is_mob", False):
                            mob.is_remote = True
                            mob.target_pos = list(mob.pos)
                            mob.target_yaw = float(mob.yaw)
                            mob.target_pitch = float(mob.pitch)
                        self.world.entities.append(mob)
                        self._link_mob_prey(mob, pkt)
            elif p_type == "mobs_update":
                if self.world is not None:
                    by_id = {e.id: e for e in self.world.entities if getattr(e, "is_mob", False)}
                    for md in pkt.get("mobs", []):
                        mid = md.get("id")
                        mob = by_id.get(mid)
                        if mob is not None:
                            mob.is_remote = True
                            mob.target_pos = list(md.get("pos", mob.pos))
                            mob.target_yaw = float(md.get("yaw", mob.yaw))
                            mob.target_pitch = float(md.get("pitch", mob.pitch))
                            mob.vel = list(md.get("vel", mob.vel))
                            mob.health = float(md.get("health", mob.health))
                            mob.hurt_time = float(md.get("hurt_time", mob.hurt_time))
                            if "sheared" in md:
                                mob.sheared = bool(md["sheared"])
                            if "color" in md:
                                mob.color = str(md["color"])
                            if "bow_pull" in md:
                                mob.bow_pull = float(md["bow_pull"] or 0.0)
                            if "age" in md:
                                mob.age = float(md["age"] or 0.0)
                                if hasattr(mob, "_apply_growth_size"):
                                    mob._apply_growth_size()
                            if "love" in md:
                                mob.love_time = float(md["love"] or 0.0)
                            if ("equipment" in md or "attributes" in md) and hasattr(mob, "restore_instance"):
                                from server.attributes import equipment_to_mapping

                                extra = {}
                                extra["equipment"] = md["equipment"] if "equipment" in md else equipment_to_mapping(getattr(mob, "equipment", None))
                                extra["attributes"] = md["attributes"] if "attributes" in md else (
                                    getattr(mob, "attributes", None).to_mapping() if getattr(mob, "attributes", None) else {}
                                )
                                mob.restore_instance(extra)
                            self._link_mob_prey(mob, md)
                        else:
                            mob = entity_from_dict(md)
                            if getattr(mob, "is_mob", False):
                                mob.is_remote = True
                                mob.target_pos = list(mob.pos)
                                mob.target_yaw = float(mob.yaw)
                                mob.target_pitch = float(mob.pitch)
                            self.world.entities.append(mob)
                            self._link_mob_prey(mob, md)
            elif p_type == "damage_mob":
                if self.world is not None:
                    mid = pkt.get("id")
                    mob = next((e for e in self.world.entities if e.id == mid), None)
                    if mob is not None:
                        mob.health = float(pkt.get("health", mob.health))
                        mob.hurt_time = float(pkt.get("hurt_time", 0.4))
                        if mob.health <= 0:
                            mob.alive = False
                        if "vel" in pkt:
                            mob.vel = list(pkt["vel"])
                        if "pos" in pkt:
                            mob.pos = list(pkt["pos"])
                            mob.target_pos = list(pkt["pos"])
            elif p_type == "player_hurt":
                hurt_uuid = pkt.get("uuid")
                ht = float(pkt.get("hurt_time", 0.4))
                if hurt_uuid == self.profile["uuid"]:
                    if self.player is not None:
                        self.player.hurt_time = ht
                elif hurt_uuid in self.other_players:
                    self.other_players[hurt_uuid].hurt_time = ht
            elif p_type == "player_knockback":
                if self.player is not None:
                    self.player.vel = list(pkt.get("vel", [0.0, 0.0, 0.0]))
                    self.player.hurt_time = 0.4
            elif p_type == "give_item":
                item = pkt.get("item")
                count = int(pkt.get("count", 1))
                dmg = int(pkt.get("damage", 0))
                if item and count > 0:
                    leftover = add_to_inventory([self.hotbar, self.storage], item, count, damage=dmg)
                    if leftover > 0 and self.network_client is not None and self.player is not None:
                        # The inventory is full. Put the remainder back on the
                        # ground instead of silently losing it, with a delay so
                        # it is not immediately picked up again.
                        pos = [self.player.pos[0], self.player.pos[1] + 0.5, self.player.pos[2]]
                        self.network_client.send_drop_item(
                            item, leftover, pos, [0.0, 1.0, 0.0], pickup_delay=2.0
                        )
            elif p_type == "remove_entity":
                eid = pkt.get("id")
                if self.world is not None:
                    self.world.remove_entity(eid)
            elif p_type == "furnace_sync":
                f_data = pkt.get("furnace")
                if f_data and self.world is not None:
                    from server.stacks import normalize_stack
                    fx = int(f_data.get("x", 0))
                    fy = int(f_data.get("y", 0))
                    fz = int(f_data.get("z", 0))
                    furnace = self.world.get_or_create_furnace(fx, fy, fz, block_id=f_data.get("block_id"))
                    furnace.input = normalize_stack(f_data.get("input", furnace.input))
                    furnace.fuel = normalize_stack(f_data.get("fuel", furnace.fuel))
                    furnace.output = normalize_stack(f_data.get("output", furnace.output))
                    furnace.burn_time = float(f_data.get("burn_time", furnace.burn_time))
                    furnace.burn_duration = float(f_data.get("burn_duration", furnace.burn_duration))
                    furnace.cook_time = float(f_data.get("cook_time", furnace.cook_time))
                    furnace.cook_duration = float(f_data.get("cook_duration", furnace.cook_duration))
                    furnace.cook_speed = float(f_data.get("cook_speed", furnace.cook_speed))
                    if "recipe_types" in f_data:
                        furnace.recipe_types = tuple(f_data["recipe_types"])
                    if (
                        getattr(self.inventory, "container_type", None) == "furnace"
                        and self.inventory.furnace is not None
                        and (self.inventory.furnace.x, self.inventory.furnace.y, self.inventory.furnace.z) == (fx, fy, fz)
                    ):
                        self.inventory.furnace = furnace
            elif p_type == "chest_sync":
                c_data = pkt.get("chest")
                if c_data and self.world is not None:
                    from server.chest import Chest
                    from server.stacks import normalize_stack

                    chests = getattr(self.world, "chests", None)
                    if chests is not None:
                        cx_ = int(c_data.get("x", 0))
                        cy_ = int(c_data.get("y", 0))
                        cz_ = int(c_data.get("z", 0))
                        chest = chests.get_or_create(cx_, cy_, cz_, block_id=c_data.get("block_id"))
                        if chest is not None:
                            incoming = c_data.get("slots") or []
                            chest.ensure_size(max(len(incoming), len(chest.slots)))
                            for i, stack in enumerate(incoming):
                                if i < len(chest.slots):
                                    chest.slots[i] = normalize_stack(stack)
                            if (
                                getattr(self.inventory, "container_type", None) == "chest"
                                and self.inventory.chest is not None
                                and (self.inventory.chest.x, self.inventory.chest.y, self.inventory.chest.z) == (cx_, cy_, cz_)
                            ):
                                self.inventory.chest = chest
            elif p_type == "furnace_progress":
                if self.world is not None:
                    fx = int(pkt.get("x", 0))
                    fy = int(pkt.get("y", 0))
                    fz = int(pkt.get("z", 0))
                    furnace = self.world.get_furnace(fx, fy, fz)
                    if furnace is not None:
                        if "burn_time" in pkt:
                            furnace.burn_time = float(pkt["burn_time"])
                        if "burn_duration" in pkt:
                            furnace.burn_duration = float(pkt["burn_duration"])
                        if "cook_time" in pkt:
                            furnace.cook_time = float(pkt["cook_time"])
                        if "cook_duration" in pkt:
                            furnace.cook_duration = float(pkt["cook_duration"])
                        if (
                            getattr(self.inventory, "container_type", None) == "furnace"
                            and self.inventory.furnace is not None
                            and (self.inventory.furnace.x, self.inventory.furnace.y, self.inventory.furnace.z) == (fx, fy, fz)
                        ):
                            self.inventory.furnace = furnace
            elif p_type == "talk":
                self._open_talk(pkt)
            elif p_type == "chat":
                if getattr(self.talk, "open", False) and pkt.get("sender") == "Silkin":
                    self.talk.text = str(pkt.get("text") or "")
                    if "hearts" in pkt:
                        self.talk.apply({"text": pkt.get("text"), "hearts": pkt.get("hearts"), "options": pkt.get("options")})
                self.chat.add_message(
                    pkt.get("text", ""),
                    sender=pkt.get("sender", ""),
                    color=pkt.get("color"),
                )
            elif p_type == "time_update":
                if self.world is not None and "day_time" in pkt:
                    self.world.day_time = float(pkt["day_time"])
            elif p_type == "weather":
                if self.world is not None:
                    self.world.weather = pkt
                    self.world.weather_at = time.perf_counter()

        if not self.network_client.connected:
            err = self.network_client.error or "Server closed connection"
            self._handle_server_disconnect(err)
            return

        if self.ready and self.player is not None:
            self._net_timer += dt
            if self._net_timer >= 0.04:
                self._net_timer = 0.0
                held = selected_item_id(self.hotbar, self.selected)
                inp = getattr(self.player, "input", None)
                self.network_client.send_move(
                    self.player.pos,
                    self.player.vel,
                    self.player.yaw,
                    self.player.pitch,
                    held,
                    pull=float(getattr(self.player, "bow_pull", 0.0) or 0.0),
                    nock=str(getattr(self.player, "nocked_arrow", "") or ""),
                    jump=bool(getattr(inp, "jump", False)),
                    sneak=bool(getattr(inp, "sneak", False)),
                )

    def _handle_server_disconnect(self, message="Connection lost"):
        was_loading = (self.mode == "loading")
        if self.network_client is not None:
            self.network_client.disconnect()
            self.network_client = None
        self._pending_net_events = []
        self.other_players.clear()
        self._drop_view()
        if not self._smoke:
            try:
                self.set_exclusive_mouse(False)
            except Exception:
                pass
        self.keys.clear()
        self.mode = "servers"
        self.menu.screen = "servers"
        self.menu.servers = load_servers()
        self.menu.selected = 0 if self.menu.servers else -1
        self.menu.scroll = 0
        prefix = "Failed to connect" if was_loading else "Disconnected"
        self.menu.message = f"{prefix}: {message}"

    def _add_remote_player(self, data):
        u = data.get("uuid")
        if not u or u == self.profile["uuid"]:
            return
        skin = decode_skin(data.get("skin"))
        remote = Player(self.world)
        remote.apply_identity(u, skin)
        remote.pos = list(data.get("pos", [0.5, 30.0, 0.5]))
        remote.yaw = float(data.get("yaw", 0.0))
        remote.pitch = float(data.get("pitch", 0.0))
        remote.username = str(data.get("username", "Player"))
        remote.held_item = str(data.get("held", ""))
        remote._move_speed = 0.0
        remote._last_move_time = time.monotonic()
        self.other_players[u] = remote
        self._apply_remote_bind(remote, data)
        self._apply_remote_effects(remote, data)
        if skin is not None:
            self.renderer.set_skin(skin, player_id=u)

    def _apply_remote_bind(self, other, data):
        if other is None or not isinstance(data, dict):
            return
        if "bound_time" in data:
            other.bound_time = float(data.get("bound_time") or 0.0)
        if "bound_kind" in data:
            other.bound_kind = str(data.get("bound_kind") or "")
        if "carried_by" not in data:
            return
        carrier_id = data.get("carried_by")
        carrier = None
        if carrier_id is not None and self.world is not None:
            carrier = next((e for e in self.world.entities if e.id == carrier_id), None)
        other.carried_by = carrier
        if carrier is not None:
            carrier.prey = other

    def _apply_remote_effects(self, other, data):
        if other is None or not isinstance(data, dict) or "effects" not in data:
            return
        effects = getattr(other, "effects", None)
        if effects is not None and hasattr(effects, "load_list"):
            effects.load_list(data.get("effects") or [])

    def _link_mob_prey(self, mob, data):
        if mob is None or not isinstance(data, dict) or "prey" not in data:
            return
        prey_key = str(data.get("prey") or "")
        kind = str(data.get("prey_kind") or "")
        prey = None
        if prey_key and self.player is not None and str(getattr(self.player, "uuid", "")) == prey_key:
            prey = self.player
        elif prey_key and prey_key in getattr(self, "other_players", {}):
            prey = self.other_players[prey_key]
        elif prey_key and self.world is not None:
            prey = next(
                (
                    entity
                    for entity in self.world.entities
                    if str(getattr(entity, "uuid", "")) == prey_key or str(getattr(entity, "id", "")) == prey_key
                ),
                None,
            )
        previous = getattr(mob, "prey", None)
        if previous is not None and previous is not prey and getattr(previous, "carried_by", None) is mob:
            if previous is not self.player:
                previous.carried_by = None
        mob.prey = prey
        if prey is None:
            return
        if kind:
            prey.bound_kind = kind
        if prey is not self.player:
            prey.carried_by = mob


    def _bootstrap_step(self):
        if self.player is None or self.world is None:
            return
        if self._gen_left is None:
            cx = math.floor(self.player.pos[0] / CHUNK_SIZE)
            cy = min(SECTION_COUNT - 1, max(0, math.floor(self.player.pos[1] / CHUNK_SIZE)))
            cz = math.floor(self.player.pos[2] / CHUNK_SIZE)
            self._center = (cx, cy, cz)
            self._total = self.world.load_span(cx, cy, cz)
            self._gen_left = self._total
            self._generated = 0
            self._meshed = 0
            self._mesh_queue = []
        if self._gen_left:
            built, _removed = self.world.sync(*self._center)
            if built is None:
                self._gen_left = 0
                gpu = getattr(self.renderer, "chunks", None) or {}
                queued = set(self._mesh_queue)
                for key in self.world.chunks:
                    if key not in queued and key not in gpu:
                        self._mesh_queue.append(key)
                if self._mesh_queue and not self._meshed:
                    self._total = len(self._mesh_queue)
            else:
                self._mesh_queue.append(built)
                self._generated += 1
                self._gen_left -= 1
                self._status = f"Generating terrain  {self._generated}/{self._total}"
                return
        if self._mesh_queue:
            key = self._mesh_queue.pop(0)
            self._upload(key)
            self.world.dirty.discard(key)
            self._meshed += 1
            self._status = f"Building the world  {self._meshed}/{self._total}"
            return
        if self.world.dirty:
            key = self.world.dirty.pop()
            if key in self.world.chunks:
                self._upload(key)
            return
        if self._fresh_spawn:
            self.player.spawn(math.floor(self.player.pos[0]), math.floor(self.player.pos[2]))
        if self.network_client is None and self.world is not None:
            from server.skylands import clear_testing_spawn_portal

            clear_testing_spawn_portal(self.world)
        self.ready = True
        self.mode = "play"
        self._persist_world()
        if self.world is not None:
            self.world.start_background_generator()
        if not self._smoke:
            self.set_exclusive_mouse(True)

    def _stream(self):
        if self.world is None or self.player is None:
            return
        cx = math.floor(self.player.pos[0] / CHUNK_SIZE)
        cy = min(SECTION_COUNT - 1, max(0, math.floor(self.player.pos[1] / CHUNK_SIZE)))
        cz = math.floor(self.player.pos[2] / CHUNK_SIZE)
        center = (cx, cy, cz)

        last_center = getattr(self, "_last_stream_center", None)
        if center != last_center:
            self._last_stream_center = center
            removed = self.world.evict_distant([center])
            for key in removed:
                self.renderer.drop(key)

        committed = self.world.poll_generated_chunks(max_count=16, centers=[center])
        self.world.request_chunks([center], max_in_flight=16)

    def _upload(self, key):
        mesh = build_chunk_mesh(self.world, key[0], key[1], key[2])
        self.renderer.set_chunk(key, mesh, chunk_origin(key))

    def _upload_multiplayer_dirty(self, limit, budget):
        """Mesh queued multiplayer chunks without spending a whole frame on them."""
        if self.world is None:
            return
        pos = self.player.pos if self.player is not None else None
        started = time.perf_counter()
        batch = self.world.take_dirty(limit, player_pos=pos)
        for idx, key in enumerate(batch):
            if key in self.world.chunks:
                self._upload(key)
            if (time.perf_counter() - started) >= budget:
                for leftover in batch[idx + 1:]:
                    self.world.dirty.add(leftover)
                break

    def _multiplayer_ground_ready(self):
        """True once the chunks under the player have arrived and been meshed."""
        if self.world is None or self.player is None:
            return False
        cx = math.floor(self.player.pos[0] / CHUNK_SIZE)
        cy = min(SECTION_COUNT - 1, max(0, math.floor(self.player.pos[1] / CHUNK_SIZE)))
        cz = math.floor(self.player.pos[2] / CHUNK_SIZE)
        keys = [(cx, cy, cz)]
        if cy > 0:
            keys.append((cx, cy - 1, cz))
        return all(key in self.world.chunks and key not in self.world.dirty for key in keys)

    def _finish_multiplayer_load(self):
        if self.mode != "loading" or self.network_client is None:
            return
        if not self._multiplayer_ground_ready():
            loaded = len(self.world.chunks) if self.world is not None else 0
            self._status = f"Loading terrain  {loaded}"
            return
        self.ready = True
        self.mode = "play"
        if not self._smoke:
            self.set_exclusive_mouse(True)

    def _apply_remote_block_change(self, x, y, z, block, sub_cell=None):
        """Apply a block change from the server and rebuild affected meshes.

        Local edits call :meth:`_upload_block_change` immediately; remote edits
        must do the same, otherwise the change sits in the dirty-chunk queue and
        the world can look different from other players' for a long time.

        A change for a chunk the client has not received yet is ignored: the
        server streams chunks with authoritative data, so the change is already
        included by the time that chunk arrives. Returns True when applied.
        """
        if self.world is None or x is None or y is None or z is None:
            return False
        old_block = self.world.get_block(x, y, z)
        old_sub = self.world.get_sub_cell(x, y, z)
        if sub_cell is not None:
            from server.sub_cell import SubCell
            self.world.set_sub_cell(x, y, z, SubCell.from_dict(sub_cell))
        else:
            if not self.world.set_block(x, y, z, block):
                return False
        self._upload_block_change(x, y, z)
        if getattr(self, "sound_manager", None) and getattr(self, "player", None):
            is_break = False
            broken_id = None
            if block == AIR and old_block and old_block != AIR:
                is_break = True
                broken_id = old_block
            elif sub_cell is not None and old_sub is not None:
                new_sub_data = sub_cell.get("octants", [])
                if not any(new_sub_data):
                    is_break = True
                    for m in old_sub.octants:
                        if m:
                            broken_id = m
                            break
            if is_break and broken_id:
                px, py, pz = self.player.pos
                if math.hypot(x + 0.5 - px, y + 0.5 - py, z + 0.5 - pz) <= 32:
                    self.sound_manager.play_break_sound(broken_id)
            else:
                from server.blocks import get_door_info, is_door, is_fence_gate, is_trapdoor
                is_door_toggle = is_door(old_block) and is_door(block) and (get_door_info(block) or {}).get("half") == "lower"
                is_trapdoor_toggle = is_trapdoor(old_block) and is_trapdoor(block)
                is_fence_gate_toggle = is_fence_gate(old_block) and is_fence_gate(block)
                if is_door_toggle or is_trapdoor_toggle or is_fence_gate_toggle:
                    px, py, pz = self.player.pos
                    if math.hypot(x + 0.5 - px, y + 0.5 - py, z + 0.5 - pz) <= 32:
                        self.sound_manager.play_walk_sound("planks")
        return True

    def _upload_block_changes(self, coords):
        if getattr(self._upload_block_change, "__func__", None) is not Game._upload_block_change:
            for x, y, z in coords:
                self._upload_block_change(x, y, z)
            return
        affected = set()
        centers = []
        for x, y, z in coords:
            cx = x // CHUNK_SIZE
            cy = y // CHUNK_SIZE
            cz = z // CHUNK_SIZE
            lx = x % CHUNK_SIZE
            ly = y % CHUNK_SIZE
            lz = z % CHUNK_SIZE
            centers.append((cx, cy, cz))
            affected.add((cx, cy, cz))
            if lx == 0:
                affected.add((cx - 1, cy, cz))
            elif lx == CHUNK_SIZE - 1:
                affected.add((cx + 1, cy, cz))
            if ly == 0 and cy > 0:
                affected.add((cx, cy - 1, cz))
            elif ly == CHUNK_SIZE - 1 and cy < SECTION_COUNT - 1:
                affected.add((cx, cy + 1, cz))
            if lz == 0:
                affected.add((cx, cy, cz - 1))
            elif lz == CHUNK_SIZE - 1:
                affected.add((cx, cy, cz + 1))
        if not centers:
            return
        for k in affected:
            if k in self.world.chunks:
                self._upload(k)
                self.world.dirty.discard(k)
        adjacent_dirty = [
            (min(abs(k[0] - cx) + abs(k[1] - cy) + abs(k[2] - cz) for cx, cy, cz in centers), k)
            for k in self.world.dirty
            if any(abs(k[0] - cx) <= 1 and abs(k[1] - cy) <= 1 and abs(k[2] - cz) <= 1 for cx, cy, cz in centers)
        ]
        # Upload up to 2 closest adjacent dirty chunks synchronously to keep frame latency smooth;
        # any remaining dirty chunks will be budgeted and uploaded by update() via take_dirty(4).
        for _, k in sorted(adjacent_dirty)[:2]:
            if k in self.world.chunks:
                self._upload(k)
                self.world.dirty.discard(k)

    def _upload_block_change(self, x, y, z):
        self._upload_block_changes(((x, y, z),))

    def _defer_block_meshes(self, step):
        """Run a world tick whose block edits are meshed on the frame budget.

        Snowfall and freezing rewrite whole chunks. Uploading each edit in the
        tick that placed it is a frame hitch, so the chunks wait for the
        budgeted uploader instead.
        """
        if self.world is None:
            return
        changed = []
        previous = getattr(self.world, "on_block_set", None)

        def _collect(x, y, z, _block):
            changed.append((x, y, z))

        self.world.on_block_set = _collect
        try:
            step()
        finally:
            self.world.on_block_set = previous
        for x, y, z in changed:
            cx = x // CHUNK_SIZE
            cy = y // CHUNK_SIZE
            cz = z // CHUNK_SIZE
            lx = x % CHUNK_SIZE
            ly = y % CHUNK_SIZE
            lz = z % CHUNK_SIZE
            self.world.mark_dirty(cx, cy, cz)
            if lx == 0:
                self.world.mark_dirty(cx - 1, cy, cz)
            elif lx == CHUNK_SIZE - 1:
                self.world.mark_dirty(cx + 1, cy, cz)
            if ly == 0 and cy > 0:
                self.world.mark_dirty(cx, cy - 1, cz)
            elif ly == CHUNK_SIZE - 1 and cy < SECTION_COUNT - 1:
                self.world.mark_dirty(cx, cy + 1, cz)
            if lz == 0:
                self.world.mark_dirty(cx, cy, cz - 1)
            elif lz == CHUNK_SIZE - 1:
                self.world.mark_dirty(cx, cy, cz + 1)

    def _update_fluids(self, dt):
        """Run one fluid tick, then rebuild each touched chunk once.

        ``on_block_set`` rebuilds a chunk immediately. Flowing milk (and the
        tall grass it breaks) changes many cells in one tick, so collecting
        those edits and uploading them together keeps the frame from hitching.
        """
        if self.world is None:
            return
        changed = []
        previous = getattr(self.world, "on_block_set", None)

        def _collect(x, y, z, _block):
            changed.append((x, y, z))

        self.world.on_block_set = _collect
        try:
            self.world.update_fluids(dt)
            self.world.update_fire(dt)
            self.world.update_pit_kilns(dt)
        finally:
            self.world.on_block_set = previous
        if changed:
            self._upload_block_changes(changed)

    def _apply_input(self):
        inp = self.player.input
        if self.chat.open or getattr(self.talk, "open", False) or (self.player is not None and self.player.is_bound()):
            from server.silkin import player_in_cocoon

            cocooned = self.player is not None and player_in_cocoon(self.player)
            inp.forward = False
            inp.back = False
            inp.left = False
            inp.right = False
            inp.jump = bool(cocooned and key.SPACE in self.keys)
            inp.sprint = False
            inp.sneak = bool(cocooned and (key.LSHIFT in self.keys or key.RSHIFT in self.keys or key.C in self.keys))
            inp.down = False
            return
        inp.forward = key.W in self.keys
        inp.back = key.S in self.keys
        inp.left = key.A in self.keys
        inp.right = key.D in self.keys
        inp.jump = key.SPACE in self.keys
        inp.sprint = key.LCTRL in self.keys or key.RCTRL in self.keys
        inp.sneak = key.LSHIFT in self.keys or key.RSHIFT in self.keys or key.C in self.keys
        if inp.sneak:
            inp.sprint = False
        inp.down = inp.sneak

    def _apply_arrow_look(self, dt):
        """Rotate the camera with the arrow keys when the option is enabled."""
        if not getattr(self, "arrow_key_camera", False):
            return
        if self.player is None or getattr(self.chat, "open", False):
            return
        from server.silkin import player_in_cocoon

        if player_in_cocoon(self.player):
            return
        speed = 2.0 * dt
        yaw = 0.0
        pitch = 0.0
        if key.LEFT in self.keys:
            yaw += speed
        if key.RIGHT in self.keys:
            yaw -= speed
        if key.UP in self.keys:
            pitch += speed
        if key.DOWN in self.keys:
            pitch -= speed
        if yaw:
            self.player.yaw += yaw
        if pitch:
            self.player.pitch = max(-1.45, min(1.45, self.player.pitch + pitch))

    def _clear_input(self):
        self.keys.clear()
        if self.player is not None and self.mode == "play":
            self._apply_input()

    def _aim(self):
        if self.player is None:
            self.target = None
            return
        ex, ey, ez = self.player.pos
        ey += self.player.eye
        self.eye = (ex, ey, ez)
        self.forward = look_direction(self.player.yaw, self.player.pitch)
        self.camera = self._camera_from_view()
        if self.mode == "play":
            held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
            held_item = ITEMS.get(held_id)
            reach = float(getattr(held_item, "reach", 6.0) or 6.0)
            self.target = self.world.raycast(*self.eye, *self.forward, reach)
        else:
            self.target = None

    def _draw_structure_guides(self, vp):
        from server.structure_markers import iter_structure_guides

        held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
        target = None
        if self.target is not None:
            target = (self.target["x"], self.target["y"], self.target["z"])
        eye = self.player.pos if self.player is not None else (0, 0, 0)
        for guide in iter_structure_guides(self.world, eye, target=target, held_id=held_id):
            kind = guide[0]
            if kind == "box":
                _kind, box, mode, focused = guide
                if mode == "load":
                    color = (0.95, 0.4, 0.9, 1.0) if focused else (0.75, 0.3, 0.7, 0.85)
                else:
                    color = (0.35, 0.9, 1.0, 1.0) if focused else (0.25, 0.7, 0.85, 0.85)
                self.renderer.draw_box_edges(vp, box, color, through_world=True)
            elif kind == "arrow":
                _kind, x, y, z, facing, focused = guide
                color = (1.0, 0.85, 0.25, 1.0) if focused else (0.85, 0.65, 0.2, 0.85)
                self.renderer.draw_direction_arrow(vp, x, y, z, facing, color)

    def _camera_from_view(self):
        if self.view_mode == VIEW_FIRST or self.player is None:
            return self.eye
        fx, fy, fz = self.forward
        if self.view_mode == VIEW_THIRD_BACK:
            rx = -fx * VIEW_DISTANCE
            ry = -fy * VIEW_DISTANCE + 0.4
            rz = -fz * VIEW_DISTANCE
        else:
            rx = fx * VIEW_DISTANCE
            ry = fy * VIEW_DISTANCE + 0.4
            rz = fz * VIEW_DISTANCE

        if self.world is None:
            return (self.eye[0] + rx, self.eye[1] + ry, self.eye[2] + rz)

        max_dist = math.sqrt(rx * rx + ry * ry + rz * rz)
        if max_dist < 1e-4:
            return self.eye

        dx = rx / max_dist
        dy = ry / max_dist
        dz = rz / max_dist

        ox, oy, oz = self.eye
        margin = 0.2
        min_allowed = max_dist

        # Sample rays from center and 8 near-frustum offsets
        offsets = (
            (0.0, 0.0, 0.0),
            (-0.1, -0.1, -0.1),
            (-0.1, -0.1, 0.1),
            (-0.1, 0.1, -0.1),
            (-0.1, 0.1, 0.1),
            (0.1, -0.1, -0.1),
            (0.1, -0.1, 0.1),
            (0.1, 0.1, -0.1),
            (0.1, 0.1, 0.1),
        )
        for sx, sy, sz in offsets:
            rox = ox + sx
            roy = oy + sy
            roz = oz + sz
            if self.world.is_solid(math.floor(rox), math.floor(roy), math.floor(roz)):
                continue
            hit = self.world.raycast(rox, roy, roz, dx, dy, dz, max_dist, solid_only=True)
            if hit is not None and isinstance(hit, dict):
                dist_val = float(hit.get("dist", max_dist))
                allowed = max(0.0, dist_val - margin)
                if allowed < min_allowed:
                    min_allowed = allowed

        cam_x = ox + dx * min_allowed
        cam_y = oy + dy * min_allowed
        cam_z = oz + dz * min_allowed

        # Pull forward out of solid blocks if still inside any
        step = 0.05
        while min_allowed > 0.0 and self.world.is_solid(math.floor(cam_x), math.floor(cam_y), math.floor(cam_z)):
            min_allowed = max(0.0, min_allowed - step)
            cam_x = ox + dx * min_allowed
            cam_y = oy + dy * min_allowed
            cam_z = oz + dz * min_allowed

        return (cam_x, cam_y, cam_z)

    def _cycle_view(self):
        self.view_mode = (self.view_mode + 1) % 3

    def _reset_breaking(self):
        self._breaking_block = None
        self._breaking_target_block = None
        self._break_time = 0.0
        self._break_required = 0.0
        self._break_progress = 0.0
        if getattr(self, "sound_manager", None):
            self.sound_manager.stop_breaking_sound()

    def _fallen_block_on_player(self):
        """Return the block id of a fallen block at the local player's head height.

        A falling block that comes to rest at the player's head height takes over
        the first-person view so the player cannot see through the world. A block
        resting on the player's feet does not occlude the view. Returns
        None when no fallen block is at the player's head height.
        """
        world = getattr(self, "world", None)
        player = getattr(self, "player", None)
        if world is None or player is None:
            return None
        entities = getattr(world, "entities", None) or []
        px = float(player.pos[0])
        py = float(player.pos[1])
        pz = float(player.pos[2])
        radius = float(getattr(player, "radius", 0.3) or 0.3)
        top = py + float(getattr(player, "height", 1.8) or 1.8)
        best_block = None
        best_y = None
        for entity in entities:
            if not (getattr(entity, "is_falling_block", False) or hasattr(entity, "block_id")):
                continue
            if not getattr(entity, "alive", True):
                continue
            block_id = str(getattr(entity, "block_id", "") or "")
            if not block_id or block_id not in BLOCKS:
                continue
            fx = float(entity.pos[0])
            fy = float(entity.pos[1])
            fz = float(entity.pos[2])
            # Only a block at the player's head height occludes the first-person
            # view; one resting at the feet does not.
            if fy + 1.0 <= top - 0.5 or fy >= top:
                continue
            if fx + 0.5 <= px - radius or fx - 0.5 >= px + 1.0 + radius:
                continue
            if fz + 0.5 <= pz - radius or fz - 0.5 >= pz + 1.0 + radius:
                continue
            if best_y is None or fy > best_y:
                best_y = fy
                best_block = block_id
        if best_block is not None:
            return best_block
        # Landed fallen blocks become world blocks; treat a full solid block at
        # the player's head height as the fallen block taking over the view.
        # Partial blocks (slabs, vertical slabs, etc.) never fall and only
        # occupy part of the cell, so they must not trigger the overlay.
        head_y = top - 0.2
        head_block = ""
        try:
            head_block = str(world.get_block(int(math.floor(px)), int(math.floor(head_y)), int(math.floor(pz))) or "")
        except Exception:
            return None
        head_obj = BLOCKS.get(head_block)
        if head_obj is not None and head_obj.solid and head_obj.full_cube:
            return head_block
        return None

    def _start_breaking(self, target_or_pos):
        if isinstance(target_or_pos, dict):
            target = target_or_pos
            x, y, z = target["x"], target["y"], target["z"]
            target_half = target.get("slab_half")
        elif len(target_or_pos) == 4:
            x, y, z, target_half = target_or_pos
            target = {"x": x, "y": y, "z": z, "slab_half": target_half}
        else:
            x, y, z = target_or_pos
            target_half = None
            target = {"x": x, "y": y, "z": z}

        target_key = (x, y, z, target_half)
        block_id = self.world.get_block(x, y, z)
        if not block_id or block_id == AIR:
            self._reset_breaking()
            return

        from server.blocks import (
            get_double_vertical_slab_info,
            get_offset_info,
            get_offset_torch_info,
            get_slab_info,
            get_vertical_slab_torch_info,
            is_offset_block,
            is_slab,
        )

        o_info = get_offset_info(block_id)
        t_info = get_offset_torch_info(block_id)
        s_info = get_slab_info(block_id)
        dv_info = get_double_vertical_slab_info(block_id)
        bt_info = get_vertical_slab_torch_info(block_id)
        if o_info is not None and o_info.get("capped"):
            half = target_half or ("top" if target.get("local_y", 0.5) >= 0.5 else "offset")
            sub_id = o_info["top_slab"] if half == "top" else o_info["base_id"]
            block = BLOCKS.get(sub_id) or BLOCKS.get(block_id)
        elif t_info is not None and t_info.get("capped"):
            half = target_half or ("top" if target.get("local_y", 0.5) >= 0.5 else "offset_torch")
            sub_id = t_info["top_slab"] if half == "top" else t_info["base_id"]
            block = BLOCKS.get(sub_id) or BLOCKS.get(block_id)
        elif dv_info is not None:
            sub_id = (
                dv_info["positive_block"]
                if target_half not in ("vertical_negative", "vertical_offset_negative")
                else dv_info["negative_block"]
            )
            block = BLOCKS.get(sub_id) or BLOCKS.get(block_id)
        elif bt_info is not None:
            sub_id = (
                bt_info["torch_block"]
                if target_half == "torch_back"
                else bt_info["slab_block"]
            )
            block = BLOCKS.get(sub_id) or BLOCKS.get(block_id)
        elif s_info is not None and s_info.get("double"):
            half = target_half or ("top" if target.get("local_y", 0.5) >= 0.5 else "bottom")
            sub_id = s_info["top"] if half == "top" else s_info["bottom"]
            block = BLOCKS.get(sub_id) or BLOCKS.get(block_id)
        elif block_id == "sub_cell" or getattr(BLOCKS.get(block_id), "properties", {}).get("sub_cell"):
            sub = self.world.get_sub_cell(x, y, z)
            broken_mat = "stone"
            if sub is not None:
                octant = target.get("octant")
                if octant is None:
                    ox = 1 if target.get("local_x", 0.5) >= 0.5 else 0
                    oy = 1 if target.get("local_y", 0.5) >= 0.5 else 0
                    oz = 1 if target.get("local_z", 0.5) >= 0.5 else 0
                    octant = (ox, oy, oz)
                broken_mat = sub.get_octant(*octant)
                if not broken_mat:
                    for o in sub.octants:
                        if o:
                            broken_mat = o
                            break
            block = BLOCKS.get(broken_mat) or BLOCKS.get("stone")
        else:
            block = BLOCKS.get(block_id)

        held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
        held_item = ITEMS.get(held_id)
        req_time = calculate_break_time(block, held_item)
        if req_time <= 0.0:
            self._break_block()
            self._reset_breaking()
        else:
            self._breaking_block = target_key
            self._breaking_target_block = block
            self._break_time = 0.0
            self._break_required = req_time
            self._break_progress = 0.0
            if getattr(self, "sound_manager", None):
                self.sound_manager.start_breaking_sound(self._breaking_target_block, loop=True)

    def _break_block(self):
        player = getattr(self, "player", None)
        if player is not None and player.is_bound():
            return
        self._aim()
        hit = self.target
        if hit is None:
            return
        x, y, z = hit["x"], hit["y"], hit["z"]
        block_id = self.world.get_block(x, y, z)
        if not block_id or block_id == AIR:
            return

        if self.gamemode == "survival" and getattr(self, "player", None) is not None:
            self.player.add_exhaustion(0.025)

        from server.sub_cell import SUB_CELL_BLOCK, is_sub_cell
        sub = self.world.get_sub_cell(x, y, z)
        if sub is not None:
            octant = hit.get("octant")
            if octant is None:
                hx = 1 if hit.get("local_x", 0.0) >= 0.5 else 0
                hy = 1 if hit.get("local_y", 0.0) >= 0.5 else 0
                hz = 1 if hit.get("local_z", 0.0) >= 0.5 else 0
                octant = (hx, hy, hz)
            ox, oy, oz = octant
            broken_mat = sub.get_octant(ox, oy, oz)
            if not broken_mat:
                for idx, mat in enumerate(sub.octants):
                    if mat:
                        from server.sub_cell import OCTANT_COORDS
                        ox, oy, oz = OCTANT_COORDS[idx]
                        broken_mat = mat
                        break

            if broken_mat:
                horiz_group = [(cx, oy, cz) for cx in (0, 1) for cz in (0, 1) if sub.get_octant(cx, oy, cz) == broken_mat]
                vert_z_group = [(cx, cy, oz) for cx in (0, 1) for cy in (0, 1) if sub.get_octant(cx, cy, oz) == broken_mat]
                vert_x_group = [(ox, cy, cz) for cy in (0, 1) for cz in (0, 1) if sub.get_octant(ox, cy, cz) == broken_mat]

                # Check if this group is paired with 4 octants in an adjacent cell (horizontally or vertically offset full block!)
                paired_cell_pos = None
                paired_octants = None

                if len(vert_z_group) == 4:
                    adj_z = z + (1 if oz == 1 else -1)
                    target_paired_oz = 0 if oz == 1 else 1
                    adj_sub = self.world.get_sub_cell(x, y, adj_z)
                    if adj_sub is not None:
                        matching = [(cx, cy, target_paired_oz) for cx in (0, 1) for cy in (0, 1) if adj_sub.get_octant(cx, cy, target_paired_oz) == broken_mat]
                        if len(matching) == 4:
                            paired_cell_pos = (x, y, adj_z)
                            paired_octants = matching
                            group_to_clear = vert_z_group
                            drop_item = broken_mat  # Full block!
                if paired_cell_pos is None and len(vert_x_group) == 4:
                    adj_x = x + (1 if ox == 1 else -1)
                    target_paired_ox = 0 if ox == 1 else 1
                    adj_sub = self.world.get_sub_cell(adj_x, y, z)
                    if adj_sub is not None:
                        matching = [(target_paired_ox, cy, cz) for cy in (0, 1) for cz in (0, 1) if adj_sub.get_octant(target_paired_ox, cy, cz) == broken_mat]
                        if len(matching) == 4:
                            paired_cell_pos = (adj_x, y, z)
                            paired_octants = matching
                            group_to_clear = vert_x_group
                            drop_item = broken_mat  # Full block!
                if paired_cell_pos is None and len(horiz_group) == 4:
                    adj_y = y + (1 if oy == 1 else -1)
                    target_paired_oy = 0 if oy == 1 else 1
                    adj_sub = self.world.get_sub_cell(x, adj_y, z)
                    if adj_sub is not None:
                        matching = [(cx, target_paired_oy, cz) for cx in (0, 1) for cz in (0, 1) if adj_sub.get_octant(cx, target_paired_oy, cz) == broken_mat]
                        if len(matching) == 4:
                            paired_cell_pos = (x, adj_y, z)
                            paired_octants = matching
                            group_to_clear = horiz_group
                            drop_item = broken_mat  # Full block!

                if paired_cell_pos is None:
                    sh = hit.get("slab_half", "")
                    if all(sub.octants[i] == broken_mat for i in range(8)) and (sh == "sub_full" or not sh):
                        group_to_clear = [(cx, cy, cz) for cx in (0, 1) for cy in (0, 1) for cz in (0, 1)]
                        drop_item = broken_mat
                    elif (sh.startswith("sub_vslabz_") or len(vert_z_group) == 4) and len(vert_z_group) == 4 and not sh.startswith("sub_slaby_"):
                        group_to_clear = vert_z_group
                        drop_item = f"{broken_mat}_slab" if f"{broken_mat}_slab" in BLOCKS else broken_mat
                    elif (sh.startswith("sub_vslabx_") or len(vert_x_group) == 4) and len(vert_x_group) == 4 and not sh.startswith("sub_slaby_"):
                        group_to_clear = vert_x_group
                        drop_item = f"{broken_mat}_slab" if f"{broken_mat}_slab" in BLOCKS else broken_mat
                    elif len(horiz_group) == 4:
                        group_to_clear = horiz_group
                        drop_item = f"{broken_mat}_slab" if f"{broken_mat}_slab" in BLOCKS else broken_mat
                    else:
                        group_to_clear = [(ox, oy, oz)]
                        drop_item = f"{broken_mat}_slab" if f"{broken_mat}_slab" in BLOCKS else broken_mat

                for cx, cy, cz in group_to_clear:
                    sub.set_octant(cx, cy, cz, "")

                if paired_cell_pos is not None and paired_octants is not None:
                    px, py, pz = paired_cell_pos
                    p_sub = self.world.get_sub_cell(px, py, pz).copy()
                    for cx, cy, cz in paired_octants:
                        p_sub.set_octant(cx, cy, cz, "")
                    if self.network_client is not None:
                        if p_sub.is_empty():
                            self.network_client.send_set_block(px, py, pz, AIR)
                        else:
                            self.network_client.send_set_block(px, py, pz, SUB_CELL_BLOCK, sub_cell=p_sub.to_dict())
                    self.world.set_sub_cell(px, py, pz, p_sub)
                    self._upload_block_change(px, py, pz)

                held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
                held_item = ITEMS.get(held_id)
                if self.gamemode == "survival":
                    drops = get_block_drops(BLOCKS.get(drop_item) or BLOCKS.get(broken_mat), held_item)
                    if drops:
                        self._spawn_break_drops(drops, x, y + 0.5, z)
                    if hasattr(self, "_use_held_tool"):
                        self._use_held_tool()

                if getattr(self, "sound_manager", None):
                    self.sound_manager.play_break_sound(drop_item or broken_mat)

                if self.network_client is not None:
                    if sub.is_empty():
                        self.network_client.send_set_block(x, y, z, AIR)
                    else:
                        self.network_client.send_set_block(x, y, z, SUB_CELL_BLOCK, sub_cell=sub.to_dict())

                self.world.set_sub_cell(x, y, z, sub)
                self._upload_block_change(x, y, z)
                self._reset_breaking()
                return

        from server.blocks import (
            get_door_info,
            get_double_vertical_slab_info,
            get_offset_info,
            get_offset_torch_info,
            get_slab_info,
            get_tall_plant_info,
            get_trapdoor_info,
            get_vertical_slab_info,
            get_vertical_slab_offset_block,
            get_vertical_slab_offset_info,
            get_vertical_slab_torch_info,
            is_door,
            is_offset_block,
            is_slab,
            is_trapdoor,
            rotation_variant,
        )

        tp_info = get_tall_plant_info(block_id)
        if tp_info is not None:
            base_id = tp_info["base_id"]
            partner_y = y + 1 if tp_info["half"] == "lower" else y - 1
            partner_block = self.world.get_block(x, partner_y, z)
            partner_info = get_tall_plant_info(partner_block)
            has_partner = partner_info is not None and partner_info["base_id"] == base_id

            if self.gamemode == "survival":
                held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
                held_item = ITEMS.get(held_id)
                drops = get_block_drops(BLOCKS.get(base_id), held_item)
                drop_y = float(min(y, partner_y)) + 0.2
                self._spawn_break_drops(drops, x, drop_y, z)
                if hasattr(self, "_use_held_tool"):
                    self._use_held_tool()

            if getattr(self, "sound_manager", None):
                self.sound_manager.play_break_sound(base_id)

            if self.network_client is not None:
                self.network_client.send_set_block(x, y, z, AIR)
                if has_partner:
                    self.network_client.send_set_block(x, partner_y, z, AIR)

            changed = [(x, y, z)]
            self.world.set_block(x, y, z, AIR)
            if has_partner:
                if self.world.get_block(x, partner_y, z) != AIR:
                    self.world.set_block(x, partner_y, z, AIR)
                changed.append((x, partner_y, z))
            self._upload_block_changes(changed)

            self._reset_breaking()
            return

        d_info = get_door_info(block_id)
        if d_info is not None:
            base_id = d_info["base_id"]
            partner_y = y + 1 if d_info["half"] == "lower" else y - 1
            partner_block = self.world.get_block(x, partner_y, z)
            partner_info = get_door_info(partner_block)

            if self.gamemode == "survival":
                held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
                held_item = ITEMS.get(held_id)
                drops = get_block_drops(BLOCKS.get(base_id), held_item)
                drop_y = float(min(y, partner_y)) + 0.5
                self._spawn_break_drops(drops, x, drop_y, z)
                if hasattr(self, "_use_held_tool"):
                    self._use_held_tool()

            if getattr(self, "sound_manager", None):
                self.sound_manager.play_break_sound(base_id)

            if self.network_client is not None:
                self.network_client.send_set_block(x, y, z, AIR)
                if partner_info is not None and partner_info["base_id"] == base_id:
                    self.network_client.send_set_block(x, partner_y, z, AIR)

            changed = [(x, y, z)]
            self.world.set_block(x, y, z, AIR)
            if partner_info is not None and partner_info["base_id"] == base_id:
                self.world.set_block(x, partner_y, z, AIR)
                changed.append((x, partner_y, z))
            self._upload_block_changes(changed)

            self._reset_breaking()
            return

        td_info = get_trapdoor_info(block_id)
        if td_info is not None:
            base_id = td_info["base_id"]
            if self.gamemode == "survival":
                held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
                held_item = ITEMS.get(held_id)
                drops = get_block_drops(BLOCKS.get(base_id), held_item)
                self._spawn_break_drops(drops, x, y + 0.5, z)
                if hasattr(self, "_use_held_tool"):
                    self._use_held_tool()

            if getattr(self, "sound_manager", None):
                self.sound_manager.play_break_sound(base_id)

            if self.network_client is not None:
                self.network_client.send_set_block(x, y, z, AIR)

            self.world.set_block(x, y, z, AIR)
            self._upload_block_change(x, y, z)
            self._reset_breaking()
            return

        o_info = get_offset_info(block_id)
        t_info = get_offset_torch_info(block_id)
        dv_info = get_double_vertical_slab_info(block_id)
        bt_info = get_vertical_slab_torch_info(block_id)
        if dv_info is not None:
            target_half = hit.get("slab_half") or "vertical_positive"
            held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
            held_item = ITEMS.get(held_id)
            if target_half in ("vertical_negative", "vertical_offset_negative"):
                broken_item = dv_info["negative"]
                remaining_block = rotation_variant(
                    dv_info["positive"], dv_info["positive_facing"]
                )
                drop_y = y + 0.75
            else:
                broken_item = dv_info["positive"]
                remaining_block = rotation_variant(
                    dv_info["negative"], dv_info["negative_facing"]
                )
                drop_y = y + 0.25

            if is_offset_block(block_id):
                remaining_block = get_vertical_slab_offset_block(remaining_block)
                if o_info is not None and o_info.get("capped") and o_info.get("top_slab"):
                    from server.blocks import get_capped_vertical_slab_offset
                    remaining_block = get_capped_vertical_slab_offset(remaining_block, o_info["top_slab"])

            if self.gamemode == "survival":
                drops = get_block_drops(broken_item, held_item)
                self._spawn_break_drops(drops, x, drop_y, z)
                if hasattr(self, "_use_held_tool"):
                    self._use_held_tool()

            if getattr(self, "sound_manager", None):
                self.sound_manager.play_break_sound(broken_item)

            if self.network_client is not None:
                self.network_client.send_set_block(x, y, z, remaining_block)
            if self.world.set_block(x, y, z, remaining_block):
                self._upload_block_change(x, y, z)
            return

        if bt_info is not None:
            target_half = hit.get("slab_half") or "vertical"
            held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
            held_item = ITEMS.get(held_id)
            if target_half == "torch_back":
                broken_item = bt_info["torch_block"]
                remaining_block = bt_info["slab_block"]
                drop_y = y + 0.6
                drops = get_block_drops(broken_item, held_item)
            else:
                remaining_block = AIR
                drop_y = y + 0.3
                drops = []
                for item_id in (bt_info["slab_block"], bt_info["torch_block"]):
                    drops.extend(get_block_drops(item_id, held_item))

            if self.gamemode == "survival":
                self._spawn_break_drops(drops, x, drop_y, z)
                if hasattr(self, "_use_held_tool"):
                    self._use_held_tool()

            if getattr(self, "sound_manager", None):
                self.sound_manager.play_break_sound(broken_item)

            if self.network_client is not None:
                self.network_client.send_set_block(x, y, z, remaining_block)
            if self.world.set_block(x, y, z, remaining_block):
                self._upload_block_change(x, y, z)
            return

        v_off_info = get_vertical_slab_offset_info(block_id)
        if v_off_info is not None and v_off_info.get("capped"):
            target_half = hit.get("slab_half") or ("top" if hit.get("local_y", 0.5) >= 0.5 else "offset")
            base_id = v_off_info["base_id"]
            top_slab = v_off_info["top_slab"]
            if target_half == "top":
                broken_item = top_slab
                remaining_block = get_vertical_slab_offset_block(block_id)
                drop_y = y + 0.75
            else:
                broken_item = base_id
                remaining_block = f"{top_slab}_top"
                drop_y = y + 0.0

            if self.gamemode == "survival":
                held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
                held_item = ITEMS.get(held_id)
                drops = get_block_drops(broken_item, held_item)
                self._spawn_break_drops(drops, x, drop_y, z)
                if hasattr(self, "_use_held_tool"):
                    self._use_held_tool()

            if getattr(self, "sound_manager", None):
                self.sound_manager.play_break_sound(broken_item)

            if self.network_client is not None:
                self.network_client.send_set_block(x, y, z, remaining_block)
            if self.world.set_block(x, y, z, remaining_block):
                self._upload_block_change(x, y, z)
            return

        if (o_info is not None and o_info.get("capped")) or (t_info is not None and t_info.get("capped")):
            cap_info = o_info if (o_info is not None and o_info.get("capped")) else t_info
            target_half = hit.get("slab_half") or ("top" if hit.get("local_y", 0.5) >= 0.5 else "offset")
            base_id = cap_info["base_id"]
            top_slab = cap_info["top_slab"]
            if target_half == "top":
                broken_item = top_slab
                remaining_block = f"{base_id}_offset"
                drop_y = y + 0.75
            else:
                broken_item = base_id
                remaining_block = f"{top_slab}_top"
                drop_y = y + 0.0

            if self.gamemode == "survival":
                held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
                held_item = ITEMS.get(held_id)
                drops = get_block_drops(broken_item, held_item)
                self._spawn_break_drops(drops, x, drop_y, z)
                if hasattr(self, "_use_held_tool"):
                    self._use_held_tool()

            if getattr(self, "sound_manager", None):
                self.sound_manager.play_break_sound(broken_item)

            if self.network_client is not None:
                self.network_client.send_set_block(x, y, z, remaining_block)
            if self.world.set_block(x, y, z, remaining_block):
                self._upload_block_change(x, y, z)
            return

        s_info = get_slab_info(block_id)
        if s_info is not None and s_info.get("double"):
            target_half = hit.get("slab_half") or ("top" if hit.get("local_y", 0.5) >= 0.5 else "bottom")
            bottom_id = s_info["bottom"]
            top_id = s_info["top"]
            if target_half == "top":
                broken_item = top_id
                remaining_block = bottom_id
                drop_y = y + 0.75
            else:
                broken_item = bottom_id
                remaining_block = f"{top_id}_top"
                drop_y = y + 0.25

            if self.gamemode == "survival":
                held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
                held_item = ITEMS.get(held_id)
                drops = get_block_drops(broken_item, held_item)
                self._spawn_break_drops(drops, x, drop_y, z)
                if hasattr(self, "_use_held_tool"):
                    self._use_held_tool()

            if getattr(self, "sound_manager", None):
                self.sound_manager.play_break_sound(broken_item)

            if self.network_client is not None:
                self.network_client.send_set_block(x, y, z, remaining_block)
            if self.world.set_block(x, y, z, remaining_block):
                self._upload_block_change(x, y, z)
            return

        next_block = AIR
        v_info = get_vertical_slab_info(block_id)
        if o_info is not None:
            broken_id = o_info["base_id"]
        elif s_info is not None:
            broken_id = s_info["base_id"]
            if s_info.get("waterlogged"):
                from server.fluid import fluid_block_at_level, get_fluid_type

                next_block = fluid_block_at_level(get_fluid_type(block_id), s_info.get("level", 8))
        elif v_info is not None:
            broken_id = v_info["base_id"]
            if v_info.get("waterlogged"):
                from server.fluid import fluid_block_at_level, get_fluid_type

                next_block = fluid_block_at_level(get_fluid_type(block_id), v_info.get("level", 8))
        else:
            broken_id = block_id

        if self.gamemode == "survival":
            held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
            held_item = ITEMS.get(held_id)
            drops = get_block_drops(broken_id, held_item)
            self._spawn_break_drops(drops, x, y + 0.3, z)
            if hasattr(self, "_use_held_tool"):
                self._use_held_tool()

        if getattr(self, "sound_manager", None):
            self.sound_manager.play_break_sound(broken_id)

        if self.network_client is not None:
            self.network_client.send_set_block(x, y, z, next_block)
        if self.world.set_block(x, y, z, next_block):
            self._upload_block_change(x, y, z)
            if y + 1 < WORLD_HEIGHT:
                self._upload_block_change(x, y + 1, z)

    def _spawn_loose_item(self, item_id, count, pos, vel=None, pickup_delay=0.0):
        """Put a loose item into the world.

        Singleplayer spawns the entity locally. Multiplayer asks the server,
        which spawns it and broadcasts ``spawn_item`` so every client sees the
        same entity with the same id.
        """
        if not item_id or count <= 0:
            return
        if self.network_client is not None:
            self.network_client.send_drop_item(
                item_id, count, pos, vel or [0.0, 0.0, 0.0], pickup_delay
            )
        else:
            self.world.spawn_item(item_id, count=count, pos=pos, vel=vel, pickup_delay=pickup_delay)

    def _spawn_break_drops(self, drops, x, drop_y, z):
        """Spawn the items dropped by a broken block."""
        for drop_id, count in drops:
            if count <= 0:
                continue
            vx = random.uniform(-0.8, 0.8)
            vy = random.uniform(2.2, 3.8)
            vz = random.uniform(-0.8, 0.8)
            pos = [x + 0.5, drop_y, z + 0.5]
            self._spawn_loose_item(drop_id, count, pos, [vx, vy, vz], pickup_delay=0.3)

    def _use_held_tool(self, amount=1):
        """Reduce durability on the held item in survival mode."""
        if self.gamemode != "survival":
            return
        if self.selected >= len(self.hotbar):
            return
        slot = self.hotbar[self.selected]
        from server.stacks import damage_tool
        new_slot = damage_tool(slot, amount=amount)
        if new_slot != slot:
            self.hotbar[self.selected] = new_slot

    @staticmethod
    def _intersect_aabb(ox, oy, oz, dx, dy, dz, min_x, min_y, min_z, max_x, max_y, max_z, max_t):
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if length == 0:
            return None
        ndx, ndy, ndz = dx / length, dy / length, dz / length
        tmin = 0.0
        tmax = float(max_t)
        if abs(ndx) > 1e-8:
            tx1 = (min_x - ox) / ndx
            tx2 = (max_x - ox) / ndx
            tmin = max(tmin, min(tx1, tx2))
            tmax = min(tmax, max(tx1, tx2))
        elif ox < min_x or ox > max_x:
            return None
        if abs(ndy) > 1e-8:
            ty1 = (min_y - oy) / ndy
            ty2 = (max_y - oy) / ndy
            tmin = max(tmin, min(ty1, ty2))
            tmax = min(tmax, max(ty1, ty2))
        elif oy < min_y or oy > max_y:
            return None
        if abs(ndz) > 1e-8:
            tz1 = (min_z - oz) / ndz
            tz2 = (max_z - oz) / ndz
            tmin = max(tmin, min(tz1, tz2))
            tmax = min(tmax, max(tz1, tz2))
        elif oz < min_z or oz > max_z:
            return None
        if tmax >= tmin and tmin < max_t:
            return tmin
        return None

    def _raycast_attack_target(self, ex, ey, ez, fx, fy, fz, max_dist=3.5):
        """Find the closest attackable mob or remote player in line of sight."""
        if self.world is None:
            return None
        block_hit = self.world.raycast(ex, ey, ez, fx, fy, fz, max_dist, solid_only=True)
        best_t = float(block_hit["dist"]) if block_hit is not None else float(max_dist)
        best_target = None

        # Check mobs
        for entity in self.world.entities:
            if not getattr(entity, "is_mob", False) or not getattr(entity, "alive", True):
                continue
            r = float(getattr(entity, "radius", 0.45))
            h = float(getattr(entity, "height", 0.9))
            t = self._intersect_aabb(
                ex, ey, ez, fx, fy, fz,
                entity.pos[0] - r, entity.pos[1], entity.pos[2] - r,
                entity.pos[0] + r, entity.pos[1] + h, entity.pos[2] + r,
                best_t,
            )
            if t is not None and t < best_t:
                best_t = t
                best_target = ("mob", entity)

        # Check remote players in multiplayer
        if self.network_client is not None and getattr(self, "other_players", None):
            for u, other in self.other_players.items():
                if not getattr(other, "alive", True):
                    continue
                r = 0.4
                h = 1.8
                t = self._intersect_aabb(
                    ex, ey, ez, fx, fy, fz,
                    other.pos[0] - r, other.pos[1], other.pos[2] - r,
                    other.pos[0] + r, other.pos[1] + h, other.pos[2] + r,
                    best_t,
                )
                if t is not None and t < best_t:
                    best_t = t
                    best_target = ("player", u, other)

        return best_target

    def _drop_held_item(self):
        if self.player is None or self.world is None:
            return
        if self.selected >= len(self.hotbar):
            return
        slot = self.hotbar[self.selected]
        item_id = stack_id(slot)
        count = stack_count(slot)
        if not item_id or count <= 0:
            return

        if count > 1:
            self.hotbar[self.selected] = make_stack(item_id, count - 1)
        else:
            self.hotbar[self.selected] = empty_stack()

        px = self.player.pos[0]
        py = self.player.pos[1] + self.player.eye - 0.2
        pz = self.player.pos[2]
        fx, fy, fz = self.forward
        vx = fx * 5.5 + self.player.vel[0] * 0.4
        vy = fy * 5.5 + 1.2
        vz = fz * 5.5 + self.player.vel[2] * 0.4
        pos = [px, py, pz]
        vel = [vx, vy, vz]
        self._spawn_loose_item(item_id, 1, pos, vel, pickup_delay=1.0)

    def _place_block(self):
        self._aim()
        hit = self.target
        if hit is None:
            return

        held = ITEMS.get(stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else "")
        if held is None or held.right != "place" or not held.block:
            return

        from server.blocks import (
            FACING_DIRECTIONS,
            FACING_NORMALS,
            OPPOSITE_FACING,
            can_place_block,
            can_support_torch,
            facing_from_normal,
            get_capped_offset_block,
            get_capped_offset_torch,
            get_capped_vertical_slab_offset,
            get_double_slab,
            get_double_vertical_slab,
            get_offset_block,
            get_offset_info,
            get_offset_torch,
            get_offset_torch_info,
            get_slab_info,
            get_vertical_slab_info,
            get_vertical_slab_info,
            get_vertical_slab_offset_block,
            get_vertical_slab_offset_info,
            get_vertical_slab_torch,
            get_vertical_slab_torch_info,
            has_half_offset_top,
            is_vertical_slab,
            is_vertical_slab_offset,
            is_offset_block,
            is_offset_torch,
            is_slab,
            is_torch,
            combine_vine,
            placement_block,
            player_facing_from_yaw,
            rotation_variant,
            vertical_slab_bounds,
            vertical_slab_offset_bounds,
        )
        from server.fluid import is_fluid, is_water

        held_is_slab = is_slab(held.block)

        from server.blocks import (
            is_door,
            get_door_info,
            get_door_block,
            door_bounds,
            get_door_relative_offsets,
        )
        if is_door(held.block):
            target_id = self.world.get_block(hit["x"], hit["y"], hit["z"])
            from server.fluid import is_water
            if target_id in ("", AIR, None) or is_water(target_id) or getattr(BLOCKS.get(target_id), "plant", False):
                px, py, pz = hit["x"], hit["y"], hit["z"]
            else:
                px = hit["x"] + hit["nx"]
                py = hit["y"] + hit["ny"]
                pz = hit["z"] + hit["nz"]

            if py <= 0 or py + 1 >= WORLD_HEIGHT:
                return

            if not self.world.is_solid(px, py - 1, pz):
                return

            low_b = self.world.get_block(px, py, pz)
            high_b = self.world.get_block(px, py + 1, pz)
            if not (low_b in ("", AIR, None) or is_water(low_b) or getattr(BLOCKS.get(low_b), "plant", False)):
                return
            if not (high_b in ("", AIR, None) or is_water(high_b) or getattr(BLOCKS.get(high_b), "plant", False)):
                return

            d_info = get_door_info(held.block)
            base_id = d_info["base_id"] if d_info else held.block
            facing = player_facing_from_yaw(self.player.yaw if self.player else 0.0)

            (left_dx, left_dz), (right_dx, right_dz) = get_door_relative_offsets(facing)
            left_block = self.world.get_block(px + left_dx, py, pz + left_dz)
            right_block = self.world.get_block(px + right_dx, py, pz + right_dz)
            left_info = get_door_info(left_block)
            if left_info is None:
                left_info = get_door_info(self.world.get_block(px + left_dx, py + 1, pz + left_dz))
            right_info = get_door_info(right_block)
            if right_info is None:
                right_info = get_door_info(self.world.get_block(px + right_dx, py + 1, pz + right_dz))

            hinge = "left"
            if left_info is not None and left_info["facing"] == facing and left_info.get("hinge", "left") == "left":
                hinge = "right"
            elif right_info is not None and right_info["facing"] == facing:
                hinge = "left"
                if right_info.get("hinge", "left") == "left":
                    # Mirror adjacent right door to right hinge so they form a double door pair
                    r_base = right_info["base_id"]
                    r_open = right_info["open"]
                    r_lower = get_door_block(r_base, "lower", facing, open=r_open, hinge="right")
                    r_upper = get_door_block(r_base, "upper", facing, open=r_open, hinge="right")
                    rx, rz = px + right_dx, pz + right_dz
                    if self.network_client is not None:
                        self.network_client.send_set_block(rx, py, rz, r_lower)
                        self.network_client.send_set_block(rx, py + 1, rz, r_upper)
                    if self.world.set_block(rx, py, rz, r_lower):
                        self._upload_block_change(rx, py, rz)
                    if self.world.set_block(rx, py + 1, rz, r_upper):
                        self._upload_block_change(rx, py + 1, rz)
            else:
                left_solid = self.world.is_solid(px + left_dx, py, pz + left_dz)
                right_solid = self.world.is_solid(px + right_dx, py, pz + right_dz)
                if right_solid and not left_solid:
                    hinge = "right"
                else:
                    hinge = "left"

            low_box = door_bounds(px, py, pz, facing, is_open=False, hinge=hinge)
            high_box = door_bounds(px, py + 1, pz, facing, is_open=False, hinge=hinge)

            if self.player is not None:
                pl_x, pl_y, pl_z = self.player.pos
                rad, hgt = self.player.radius, self.player.height
                p_min_x, p_max_x = pl_x - rad, pl_x + rad
                p_min_y, p_max_y = pl_y, pl_y + hgt
                p_min_z, p_max_z = pl_z - rad, pl_z + rad
                for bx0, by0, bz0, bx1, by1, bz1 in (low_box, high_box):
                    if p_max_x > bx0 and p_min_x < bx1 and p_max_y > by0 and p_min_y < by1 and p_max_z > bz0 and p_min_z < bz1:
                        return

            lower_id = get_door_block(base_id, "lower", facing, open=False, hinge=hinge)
            upper_id = get_door_block(base_id, "upper", facing, open=False, hinge=hinge)

            if self.network_client is not None:
                self.network_client.send_set_block(px, py, pz, lower_id)
                self.network_client.send_set_block(px, py + 1, pz, upper_id)

            changed = []
            if self.world.set_block(px, py, pz, lower_id):
                changed.append((px, py, pz))
            if self.world.set_block(px, py + 1, pz, upper_id):
                changed.append((px, py + 1, pz))
            if changed:
                self._upload_block_changes(changed)

            if self.gamemode == "survival":
                cur_slot = self.hotbar[self.selected]
                c = stack_count(cur_slot)
                if c > 1:
                    self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                else:
                    self.hotbar[self.selected] = empty_stack()

            if getattr(self, "sound_manager", None):
                self.sound_manager.play_walk_sound("planks")
            return

        from server.blocks import is_trapdoor, get_trapdoor_info, get_trapdoor_block, trapdoor_bounds
        if is_trapdoor(held.block):
            target_id = self.world.get_block(hit["x"], hit["y"], hit["z"])
            from server.fluid import is_water
            if target_id in ("", AIR, None) or is_water(target_id) or getattr(BLOCKS.get(target_id), "plant", False):
                px, py, pz = hit["x"], hit["y"], hit["z"]
            else:
                px = hit["x"] + hit["nx"]
                py = hit["y"] + hit["ny"]
                pz = hit["z"] + hit["nz"]

            if py < 0 or py >= WORLD_HEIGHT:
                return

            dest_b = self.world.get_block(px, py, pz)
            if not (dest_b in ("", AIR, None) or is_water(dest_b) or getattr(BLOCKS.get(dest_b), "plant", False)):
                return

            td_info = get_trapdoor_info(held.block)
            base_id = td_info["base_id"] if td_info else held.block

            ny = hit.get("ny", 0)
            nx = hit.get("nx", 0)
            nz = hit.get("nz", 0)
            local_y = hit.get("local_y", 0.5)

            if ny == 1:
                half = "bottom"
                facing = player_facing_from_yaw(self.player.yaw if self.player else 0.0)
            elif ny == -1:
                half = "top"
                facing = player_facing_from_yaw(self.player.yaw if self.player else 0.0)
            else:
                half = "top" if local_y >= 0.5 else "bottom"
                if nx == 1:
                    facing = "west"
                elif nx == -1:
                    facing = "east"
                elif nz == 1:
                    facing = "north"
                elif nz == -1:
                    facing = "south"
                else:
                    facing = player_facing_from_yaw(self.player.yaw if self.player else 0.0)

            td_box = trapdoor_bounds(px, py, pz, half, facing, is_open=False)
            if self.player is not None:
                pl_x, pl_y, pl_z = self.player.pos
                rad, hgt = self.player.radius, self.player.height
                p_min_x, p_max_x = pl_x - rad, pl_x + rad
                p_min_y, p_max_y = pl_y, pl_y + hgt
                p_min_z, p_max_z = pl_z - rad, pl_z + rad
                bx0, by0, bz0, bx1, by1, bz1 = td_box
                if p_max_x > bx0 and p_min_x < bx1 and p_max_y > by0 and p_min_y < by1 and p_max_z > bz0 and p_min_z < bz1:
                    return

            placed_id = get_trapdoor_block(base_id, half, facing, open=False)
            if self.network_client is not None:
                self.network_client.send_set_block(px, py, pz, placed_id)

            if self.world.set_block(px, py, pz, placed_id):
                self._upload_block_change(px, py, pz)

            if self.gamemode == "survival":
                cur_slot = self.hotbar[self.selected]
                c = stack_count(cur_slot)
                if c > 1:
                    self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                else:
                    self.hotbar[self.selected] = empty_stack()

            if getattr(self, "sound_manager", None):
                self.sound_manager.play_walk_sound("planks")
            return

        from server.blocks import is_fence_gate, get_fence_gate_info, get_fence_gate_block, fence_gate_bounds
        if is_fence_gate(held.block):
            target_id = self.world.get_block(hit["x"], hit["y"], hit["z"])
            from server.fluid import is_water
            if target_id in ("", AIR, None) or is_water(target_id) or getattr(BLOCKS.get(target_id), "plant", False):
                px, py, pz = hit["x"], hit["y"], hit["z"]
            else:
                px = hit["x"] + hit["nx"]
                py = hit["y"] + hit["ny"]
                pz = hit["z"] + hit["nz"]

            if py < 0 or py >= WORLD_HEIGHT:
                return

            dest_b = self.world.get_block(px, py, pz)
            if not (dest_b in ("", AIR, None) or is_water(dest_b) or getattr(BLOCKS.get(dest_b), "plant", False)):
                return

            fg_info = get_fence_gate_info(held.block)
            base_id = fg_info["base_id"] if fg_info else held.block

            player_yaw = self.player.yaw if self.player is not None else 0.0
            facing = player_facing_from_yaw(player_yaw)

            fg_box = fence_gate_bounds(px, py, pz, facing, is_open=False)
            if self.player is not None and fg_box is not None:
                pl_x, pl_y, pl_z = self.player.pos
                rad, hgt = self.player.radius, self.player.height
                p_min_x, p_max_x = pl_x - rad, pl_x + rad
                p_min_y, p_max_y = pl_y, pl_y + hgt
                p_min_z, p_max_z = pl_z - rad, pl_z + rad
                bx0, by0, bz0, bx1, by1, bz1 = fg_box
                if p_max_x > bx0 and p_min_x < bx1 and p_max_y > by0 and p_min_y < by1 and p_max_z > bz0 and p_min_z < bz1:
                    return

            placed_id = get_fence_gate_block(base_id, facing, open=False)
            if self.network_client is not None:
                self.network_client.send_set_block(px, py, pz, placed_id)

            if self.world.set_block(px, py, pz, placed_id):
                self._upload_block_change(px, py, pz)

            if self.gamemode == "survival":
                cur_slot = self.hotbar[self.selected]
                c = stack_count(cur_slot)
                if c > 1:
                    self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                else:
                    self.hotbar[self.selected] = empty_stack()

            if getattr(self, "sound_manager", None):
                self.sound_manager.play_walk_sound("planks")
            return

        # 1. Try combining with targeted block if it's a single slab or an uncapped offset block
        target_pos = (hit["x"], hit["y"], hit["z"])
        target_block = self.world.get_block(*target_pos)
        target_slab_info = get_slab_info(target_block)
        target_offset_info = get_offset_info(target_block)
        target_v_info = get_vertical_slab_info(target_block)
        target_back_torch_info = get_vertical_slab_torch_info(target_block)
        target_v_offset_info = get_vertical_slab_offset_info(target_block)
        held_v_info = get_vertical_slab_info(held.block)
        held_v_offset_info = get_vertical_slab_offset_info(held.block)
        hit_normal = (hit["nx"], hit["ny"], hit["nz"])

        from server.sub_cell import (
            SUB_CELL_BLOCK,
            calculate_horizontal_offset_placement,
            calculate_sub_cell_placement,
            calculate_vertical_offset_placement,
            is_sub_cell,
            sub_cell_has_half_offset_top,
        )

        target_is_sub = target_block == SUB_CELL_BLOCK or is_sub_cell(target_block) or self.world.get_sub_cell(*target_pos) is not None
        adj_pos = (hit["x"] + hit["nx"], hit["y"] + hit["ny"], hit["z"] + hit["nz"])
        adj_is_sub = self.world.get_block(*adj_pos) == SUB_CELL_BLOCK or self.world.get_sub_cell(*adj_pos) is not None

        # Full-block offset placement into sub-cells (XZ against vertical slabs, Y on horizontal slabs)
        if not held_is_slab and held_v_info is None and not is_torch(held.block):
            player_yaw = self.player.yaw if self.player is not None else 0.0
            placed_block_id = placement_block(
                held.block,
                hit_normal,
                player_yaw,
                hit.get("local_y"),
            )
            offset_res = None
            if target_v_info is not None or target_is_sub:
                offset_res = calculate_horizontal_offset_placement(
                    self.world, hit, placed_block_id, player_yaw
                )
            if offset_res is None:
                offset_res = calculate_vertical_offset_placement(
                    self.world, hit, placed_block_id, player_yaw
                )
            if offset_res is not None:
                if self.player is not None:
                    px, py, pz = self.player.pos
                    rad, hgt = self.player.radius, self.player.height
                    collision = False
                    for cx, cy, cz, new_sub in offset_res:
                        prev_sub = self.world.get_sub_cell(cx, cy, cz)
                        for ox in (0, 1):
                            for oy in (0, 1):
                                for oz in (0, 1):
                                    if new_sub.get_octant(ox, oy, oz) and (prev_sub is None or not prev_sub.get_octant(ox, oy, oz)):
                                        bx0 = cx + ox * 0.5
                                        by0 = cy + oy * 0.5
                                        bz0 = cz + oz * 0.5
                                        bx1, by1, bz1 = bx0 + 0.5, by0 + 0.5, bz0 + 0.5
                                        if (
                                            px + rad > bx0
                                            and px - rad < bx1
                                            and py + hgt > by0
                                            and py < by1
                                            and pz + rad > bz0
                                            and pz - rad < bz1
                                        ):
                                            collision = True
                                            break
                                if collision:
                                    break
                            if collision:
                                break
                        if collision:
                            break
                    if collision:
                        return

                changed = []
                for cx, cy, cz, new_sub in offset_res:
                    if self.network_client is not None:
                        if new_sub.is_empty():
                            self.network_client.send_set_block(cx, cy, cz, AIR)
                        else:
                            self.network_client.send_set_block(cx, cy, cz, SUB_CELL_BLOCK, sub_cell=new_sub.to_dict())
                    self.world.set_sub_cell(cx, cy, cz, new_sub)
                    changed.append((cx, cy, cz))
                if hasattr(self, "_upload_block_changes"):
                    self._upload_block_changes(changed)
                else:
                    for cx, cy, cz in changed:
                        self._upload_block_change(cx, cy, cz)

                if self.gamemode == "survival":
                    cur_slot = self.hotbar[self.selected]
                    c = stack_count(cur_slot)
                    if c > 1:
                        self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                    else:
                        self.hotbar[self.selected] = empty_stack()
                return
        if target_is_sub or adj_is_sub:
            player_yaw = self.player.yaw if self.player is not None else 0.0
            placed_block_id = placement_block(
                held.block,
                hit_normal,
                player_yaw,
                hit.get("local_y"),
            )
            sub_res = calculate_sub_cell_placement(self.world, hit, placed_block_id, player_yaw)
            if sub_res is not None:
                cx, cy, cz, new_sub = sub_res
                if self.player is not None:
                    px, py, pz = self.player.pos
                    rad, hgt = self.player.radius, self.player.height
                    collision = False
                    prev_sub = self.world.get_sub_cell(cx, cy, cz)
                    for ox in (0, 1):
                        for oy in (0, 1):
                            for oz in (0, 1):
                                if new_sub.get_octant(ox, oy, oz) and (prev_sub is None or not prev_sub.get_octant(ox, oy, oz)):
                                    bx0 = cx + ox * 0.5
                                    by0 = cy + oy * 0.5
                                    bz0 = cz + oz * 0.5
                                    bx1, by1, bz1 = bx0 + 0.5, by0 + 0.5, bz0 + 0.5
                                    if (
                                        px + rad > bx0
                                        and px - rad < bx1
                                        and py + hgt > by0
                                        and py < by1
                                        and pz + rad > bz0
                                        and pz - rad < bz1
                                    ):
                                        collision = True
                                        break
                            if collision:
                                break
                        if collision:
                            break
                    if collision:
                        return

                if self.network_client is not None:
                    if new_sub.is_empty():
                        self.network_client.send_set_block(cx, cy, cz, AIR)
                    else:
                        self.network_client.send_set_block(cx, cy, cz, SUB_CELL_BLOCK, sub_cell=new_sub.to_dict())

                if self.world.set_sub_cell(cx, cy, cz, new_sub):
                    self._upload_block_change(cx, cy, cz)
                    if self.gamemode == "survival":
                        cur_slot = self.hotbar[self.selected]
                        c = stack_count(cur_slot)
                        if c > 1:
                            self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                        else:
                            self.hotbar[self.selected] = empty_stack()
                    return

        # Fill the open half of a targeted vertical slab, making a full cell.
        t_v_info = target_v_info or target_v_offset_info
        if (
            held_v_info is not None
            and t_v_info is not None
            and target_back_torch_info is None
            and (
                hit_normal == FACING_NORMALS[OPPOSITE_FACING[t_v_info["facing"]]]
                or (hit["ny"] == -1 and t_v_info.get("capped", False))
            )
        ):
            tx, ty, tz = target_pos
            new_facing = OPPOSITE_FACING[t_v_info["facing"]]
            held_oriented = rotation_variant(held.block, new_facing)
            double_id = get_double_vertical_slab(target_block, held_oriented)
            if double_id is not None:
                new_box = (
                    vertical_slab_offset_bounds(tx, ty, tz, new_facing)
                    if is_vertical_slab_offset(target_block)
                    else vertical_slab_bounds(tx, ty, tz, new_facing)
                )
                if self.player is not None:
                    px, py, pz = self.player.pos
                    rad, hgt = self.player.radius, self.player.height
                    bx0, by0, bz0, bx1, by1, bz1 = new_box
                    if (
                        px + rad > bx0
                        and px - rad < bx1
                        and py + hgt > by0
                        and py < by1
                        and pz + rad > bz0
                        and pz - rad < bz1
                    ):
                        return
                if self.network_client is not None:
                    self.network_client.send_set_block(tx, ty, tz, double_id)
                if self.world.set_block(tx, ty, tz, double_id):
                    self._upload_block_change(tx, ty, tz)
                    if self.gamemode == "survival":
                        cur_slot = self.hotbar[self.selected]
                        c = stack_count(cur_slot)
                        if c > 1:
                            self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                        else:
                            self.hotbar[self.selected] = empty_stack()
                    return

        # Placing a vertical slab into a targeted top slab to make a capped offset vertical slab
        if (
            held_v_info is not None
            and target_slab_info is not None
            and not target_slab_info["double"]
            and target_slab_info["half"] == "top"
        ):
            tx, ty, tz = target_pos
            player_yaw = self.player.yaw if self.player is not None else None
            new_facing = player_facing_from_yaw(player_yaw)
            off_id = get_vertical_slab_offset_block(rotation_variant(held.block, new_facing))
            if off_id is not None:
                capped_id = get_capped_vertical_slab_offset(off_id, target_block)
                if capped_id is not None:
                    below_target = self.world.get_block(tx, ty - 1, tz)
                    below_v_off = get_vertical_slab_offset_info(below_target)
                    below_t_info = get_offset_torch_info(below_target)
                    if (
                        below_target in ("", AIR, None)
                        or has_half_offset_top(below_target)
                        or (below_v_off is not None and not below_v_off["capped"])
                        or (below_t_info is not None and not below_t_info["capped"])
                    ):
                        new_box = vertical_slab_offset_bounds(tx, ty, tz, new_facing)
                        if self.player is not None:
                            px, py, pz = self.player.pos
                            rad, hgt = self.player.radius, self.player.height
                            bx0, by0, bz0, bx1, by1, bz1 = new_box
                            if (
                                px + rad > bx0
                                and px - rad < bx1
                                and py + hgt > by0
                                and py < by1
                                and pz + rad > bz0
                                and pz - rad < bz1
                            ):
                                return
                        if self.network_client is not None:
                            self.network_client.send_set_block(tx, ty, tz, capped_id)
                        if self.world.set_block(tx, ty, tz, capped_id):
                            self._upload_block_change(tx, ty, tz)
                            if self.gamemode == "survival":
                                cur_slot = self.hotbar[self.selected]
                                c = stack_count(cur_slot)
                                if c > 1:
                                    self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                                else:
                                    self.hotbar[self.selected] = empty_stack()
                            return

        # Placing a full block into a targeted top slab to make a capped offset block
        if (
            not held_is_slab
            and held_v_info is None
            and target_slab_info is not None
            and not target_slab_info["double"]
            and target_slab_info["half"] == "top"
        ):
            tx, ty, tz = target_pos
            off_candidate = get_offset_block(held.block)
            if off_candidate is not None:
                capped_id = get_capped_offset_block(off_candidate, target_block)
                if capped_id is not None:
                    below_target = self.world.get_block(tx, ty - 1, tz)
                    below_v_off = get_vertical_slab_offset_info(below_target)
                    below_t_info = get_offset_torch_info(below_target)
                    if (
                        below_target in ("", AIR, None)
                        or has_half_offset_top(below_target)
                        or (below_v_off is not None and not below_v_off["capped"])
                        or (below_t_info is not None and not below_t_info["capped"])
                    ):
                        if self.player is not None:
                            px, py, pz = self.player.pos
                            rad, hgt = self.player.radius, self.player.height
                            bx0, by0, bz0, bx1, by1, bz1 = (float(tx), float(ty) - 0.5, float(tz), float(tx + 1), float(ty) + 0.5, float(tz + 1))
                            if (
                                px + rad > bx0
                                and px - rad < bx1
                                and py + hgt > by0
                                and py < by1
                                and pz + rad > bz0
                                and pz - rad < bz1
                            ):
                                return
                        if self.network_client is not None:
                            self.network_client.send_set_block(tx, ty, tz, capped_id)
                        if self.world.set_block(tx, ty, tz, capped_id):
                            self._upload_block_change(tx, ty, tz)
                            if self.gamemode == "survival":
                                cur_slot = self.hotbar[self.selected]
                                c = stack_count(cur_slot)
                                if c > 1:
                                    self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                                else:
                                    self.hotbar[self.selected] = empty_stack()
                            return

        # A torch on the back long face sits in the empty half of the same cell.
        if (
            is_torch(held.block)
            and target_v_info is not None
            and target_back_torch_info is None
            and hit_normal == FACING_NORMALS[OPPOSITE_FACING[target_v_info["facing"]]]
        ):
            tx, ty, tz = target_pos
            combined_id = get_vertical_slab_torch(target_block, held.block)
            if combined_id is not None:
                if self.network_client is not None:
                    self.network_client.send_set_block(tx, ty, tz, combined_id)
                if self.world.set_block(tx, ty, tz, combined_id):
                    self._upload_block_change(tx, ty, tz)
                    if self.gamemode == "survival":
                        cur_slot = self.hotbar[self.selected]
                        c = stack_count(cur_slot)
                        if c > 1:
                            self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                        else:
                            self.hotbar[self.selected] = empty_stack()
                    return

        if held_is_slab and target_offset_info is not None and not target_offset_info["capped"]:
            tx, ty, tz = target_pos
            above_target = self.world.get_block(tx, ty + 1, tz)
            if hit["ny"] == 1 and not is_offset_block(above_target) and not is_offset_torch(above_target):
                capped_id = get_capped_offset_block(target_block, held.block)
                if capped_id is not None:
                    if self.player is not None:
                        px, py, pz = self.player.pos
                        rad, hgt = self.player.radius, self.player.height
                        if (
                            px + rad > tx
                            and px - rad < tx + 1
                            and py + hgt > ty + 0.5
                            and py < ty + 1.0
                            and pz + rad > tz
                            and pz - rad < tz + 1
                        ):
                            return
                    if self.network_client is not None:
                        self.network_client.send_set_block(tx, ty, tz, capped_id)
                    if self.world.set_block(tx, ty, tz, capped_id):
                        self._upload_block_change(tx, ty, tz)
                        if self.gamemode == "survival":
                            cur_slot = self.hotbar[self.selected]
                            c = stack_count(cur_slot)
                            if c > 1:
                                self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                            else:
                                self.hotbar[self.selected] = empty_stack()
                        return

        if held_is_slab and target_slab_info is not None and not target_slab_info["double"]:
            tx, ty, tz = target_pos
            above_target = self.world.get_block(tx, ty + 1, tz)
            if not is_offset_block(above_target) and not is_offset_torch(above_target):
                can_combine = False
                double_id = None
                if target_slab_info["half"] == "bottom":
                    if hit["ny"] == 1 or (hit["ny"] == 0 and hit.get("local_y", 0.0) >= 0.5):
                        double_id = get_double_slab(target_slab_info["base_id"], held.block)
                        can_combine = True
                elif target_slab_info["half"] == "top":
                    if hit["ny"] == -1 or (hit["ny"] == 0 and hit.get("local_y", 1.0) < 0.5):
                        double_id = get_double_slab(held.block, target_slab_info["base_id"])
                        can_combine = True

                if can_combine and double_id is not None:
                    if self.player is not None:
                        px, py, pz = self.player.pos
                        rad, hgt = self.player.radius, self.player.height
                        new_y0 = ty + 0.5 if target_slab_info["half"] == "bottom" else ty
                        new_y1 = ty + 1.0 if target_slab_info["half"] == "bottom" else ty + 0.5
                        if (
                            px + rad > tx
                            and px - rad < tx + 1
                            and py + hgt > new_y0
                            and py < new_y1
                            and pz + rad > tz
                            and pz - rad < tz + 1
                        ):
                            return
                    if self.network_client is not None:
                        self.network_client.send_set_block(tx, ty, tz, double_id)
                    if self.world.set_block(tx, ty, tz, double_id):
                        self._upload_block_change(tx, ty, tz)
                        if self.gamemode == "survival":
                            cur_slot = self.hotbar[self.selected]
                            c = stack_count(cur_slot)
                            if c > 1:
                                self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                            else:
                                self.hotbar[self.selected] = empty_stack()
                        return

        # 2. Placing into the adjacent block (or combining with existing slab / uncapped offset block there)
        x = hit["x"] + hit["nx"]
        y = hit["y"] + hit["ny"]
        z = hit["z"] + hit["nz"]
        place_local_y = hit.get("local_y")
        if held_is_slab and hit["ny"] == 0 and (place_local_y or 0.0) < 0.0:
            sh = hit.get("slab_half") or ""
            if sh == "offset" or str(sh).startswith("sub_offy_"):
                y -= 1
                place_local_y = (place_local_y or 0.0) + 1.0

        adj_block = self.world.get_block(x, y, z)
        adj_slab_info = get_slab_info(adj_block)
        adj_offset_info = get_offset_info(adj_block)
        adj_v_info = get_vertical_slab_info(adj_block)
        adjacent_facing = facing_from_normal(hit_normal)

        # If the destination cell already holds a vertical slab whose solid
        # half is away from the clicked face, fill its open half.
        a_v_info = adj_v_info or get_vertical_slab_offset_info(adj_block)
        if (
            held_v_info is not None
            and a_v_info is not None
            and get_vertical_slab_torch_info(adj_block) is None
            and (
                adjacent_facing == a_v_info["facing"]
                or (hit["ny"] in (-1, 1) and is_vertical_slab_offset(adj_block))
            )
        ):
            new_facing = OPPOSITE_FACING[a_v_info["facing"]]
            held_oriented = rotation_variant(held.block, new_facing)
            double_id = get_double_vertical_slab(adj_block, held_oriented)
            if double_id is not None:
                new_box = (
                    vertical_slab_offset_bounds(x, y, z, new_facing)
                    if is_vertical_slab_offset(adj_block)
                    else vertical_slab_bounds(x, y, z, new_facing)
                )
                if self.player is not None:
                    px, py, pz = self.player.pos
                    rad, hgt = self.player.radius, self.player.height
                    bx0, by0, bz0, bx1, by1, bz1 = new_box
                    if (
                        px + rad > bx0
                        and px - rad < bx1
                        and py + hgt > by0
                        and py < by1
                        and pz + rad > bz0
                        and pz - rad < bz1
                    ):
                        return
                if self.network_client is not None:
                    self.network_client.send_set_block(x, y, z, double_id)
                if self.world.set_block(x, y, z, double_id):
                    self._upload_block_change(x, y, z)
                    if self.gamemode == "survival":
                        cur_slot = self.hotbar[self.selected]
                        c = stack_count(cur_slot)
                        if c > 1:
                            self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                        else:
                            self.hotbar[self.selected] = empty_stack()
                    return

        # Placing a vertical slab into an adjacent top slab to make a capped offset vertical slab
        if (
            held_v_info is not None
            and adj_slab_info is not None
            and not adj_slab_info["double"]
            and adj_slab_info["half"] == "top"
        ):
            player_yaw = self.player.yaw if self.player is not None else None
            new_facing = player_facing_from_yaw(player_yaw)
            off_id = get_vertical_slab_offset_block(rotation_variant(held.block, new_facing))
            if off_id is not None:
                capped_id = get_capped_vertical_slab_offset(off_id, adj_block)
                if capped_id is not None:
                    below_adj = self.world.get_block(x, y - 1, z)
                    below_v_off = get_vertical_slab_offset_info(below_adj)
                    below_t_info = get_offset_torch_info(below_adj)
                    if (
                        below_adj in ("", AIR, None)
                        or has_half_offset_top(below_adj)
                        or (below_v_off is not None and not below_v_off["capped"])
                        or (below_t_info is not None and not below_t_info["capped"])
                    ):
                        new_box = vertical_slab_offset_bounds(x, y, z, new_facing)
                        if self.player is not None:
                            px, py, pz = self.player.pos
                            rad, hgt = self.player.radius, self.player.height
                            bx0, by0, bz0, bx1, by1, bz1 = new_box
                            if (
                                px + rad > bx0
                                and px - rad < bx1
                                and py + hgt > by0
                                and py < by1
                                and pz + rad > bz0
                                and pz - rad < bz1
                            ):
                                return
                        if self.network_client is not None:
                            self.network_client.send_set_block(x, y, z, capped_id)
                        if self.world.set_block(x, y, z, capped_id):
                            self._upload_block_change(x, y, z)
                            if self.gamemode == "survival":
                                cur_slot = self.hotbar[self.selected]
                                c = stack_count(cur_slot)
                                if c > 1:
                                    self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                                else:
                                    self.hotbar[self.selected] = empty_stack()
                            return

        # Placing a vertical slab above an adjacent bottom slab to make an offset vertical slab
        if (
            held_v_info is not None
            and adj_slab_info is not None
            and not adj_slab_info["double"]
            and adj_slab_info["half"] == "bottom"
            and hit["ny"] == 0
        ):
            if place_local_y is None or place_local_y >= 0.5:
                player_yaw = self.player.yaw if self.player is not None else None
                new_facing = player_facing_from_yaw(player_yaw)
                off_id = get_vertical_slab_offset_block(rotation_variant(held.block, new_facing))
                if off_id is not None:
                    above_block = self.world.get_block(x, y + 1, z)
                    above_slab_info = get_slab_info(above_block)
                    block_to_place = off_id
                    if (
                        above_slab_info is not None
                        and not above_slab_info["double"]
                        and above_slab_info["half"] == "top"
                    ):
                        capped_id = get_capped_vertical_slab_offset(off_id, above_block)
                        if capped_id is not None:
                            block_to_place = capped_id
                    elif above_block not in ("", AIR, None) and self.world.is_solid(x, y + 1, z):
                        return

                    new_box = vertical_slab_offset_bounds(x, y + 1, z, new_facing)
                    if self.player is not None:
                        px, py, pz = self.player.pos
                        rad, hgt = self.player.radius, self.player.height
                        bx0, by0, bz0, bx1, by1, bz1 = new_box
                        if (
                            px + rad > bx0
                            and px - rad < bx1
                            and py + hgt > by0
                            and py < by1
                            and pz + rad > bz0
                            and pz - rad < bz1
                        ):
                            return
                    if self.network_client is not None:
                        self.network_client.send_set_block(x, y + 1, z, block_to_place)
                    if self.world.set_block(x, y + 1, z, block_to_place):
                        self._upload_block_change(x, y + 1, z)
                        if self.gamemode == "survival":
                            cur_slot = self.hotbar[self.selected]
                            c = stack_count(cur_slot)
                            if c > 1:
                                self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                            else:
                                self.hotbar[self.selected] = empty_stack()
                        return
            else:
                return

        # Placing a full block into an adjacent top slab to make a capped offset block
        if (
            not held_is_slab
            and held_v_info is None
            and adj_slab_info is not None
            and not adj_slab_info["double"]
            and adj_slab_info["half"] == "top"
        ):
            off_candidate = get_offset_block(held.block)
            if off_candidate is not None:
                capped_id = get_capped_offset_block(off_candidate, adj_block)
                if capped_id is not None:
                    below_adj = self.world.get_block(x, y - 1, z)
                    below_v_off = get_vertical_slab_offset_info(below_adj)
                    below_t_info = get_offset_torch_info(below_adj)
                    if (
                        below_adj in ("", AIR, None)
                        or has_half_offset_top(below_adj)
                        or (below_v_off is not None and not below_v_off["capped"])
                        or (below_t_info is not None and not below_t_info["capped"])
                    ):
                        if self.player is not None:
                            px, py, pz = self.player.pos
                            rad, hgt = self.player.radius, self.player.height
                            bx0, by0, bz0, bx1, by1, bz1 = (float(x), float(y) - 0.5, float(z), float(x + 1), float(y) + 0.5, float(z + 1))
                            if (
                                px + rad > bx0
                                and px - rad < bx1
                                and py + hgt > by0
                                and py < by1
                                and pz + rad > bz0
                                and pz - rad < bz1
                            ):
                                return
                        if self.network_client is not None:
                            self.network_client.send_set_block(x, y, z, capped_id)
                        if self.world.set_block(x, y, z, capped_id):
                            self._upload_block_change(x, y, z)
                            if self.gamemode == "survival":
                                cur_slot = self.hotbar[self.selected]
                                c = stack_count(cur_slot)
                                if c > 1:
                                    self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                                else:
                                    self.hotbar[self.selected] = empty_stack()
                            return

        if held_is_slab and adj_offset_info is not None and not adj_offset_info["capped"]:
            above_adj = self.world.get_block(x, y + 1, z)
            if not is_offset_block(above_adj) and not is_offset_torch(above_adj):
                capped_id = get_capped_offset_block(adj_block, held.block)
                if capped_id is not None:
                    if self.player is not None:
                        px, py, pz = self.player.pos
                        rad, hgt = self.player.radius, self.player.height
                        if (
                            px + rad > x
                            and px - rad < x + 1
                            and py + hgt > y + 0.5
                            and py < y + 1.0
                            and pz + rad > z
                            and pz - rad < z + 1
                        ):
                            return
                    if self.network_client is not None:
                        self.network_client.send_set_block(x, y, z, capped_id)
                    if self.world.set_block(x, y, z, capped_id):
                        self._upload_block_change(x, y, z)
                        if self.gamemode == "survival":
                            cur_slot = self.hotbar[self.selected]
                            c = stack_count(cur_slot)
                            if c > 1:
                                self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                            else:
                                self.hotbar[self.selected] = empty_stack()
                        return

        if held_is_slab and adj_slab_info is not None and not adj_slab_info["double"]:
            above_adj = self.world.get_block(x, y + 1, z)
            if not is_offset_block(above_adj) and not is_offset_torch(above_adj):
                double_id = None
                if adj_slab_info["half"] == "bottom":
                    double_id = get_double_slab(adj_slab_info["base_id"], held.block)
                elif adj_slab_info["half"] == "top":
                    double_id = get_double_slab(held.block, adj_slab_info["base_id"])
                if double_id is not None:
                    if self.player is not None:
                        px, py, pz = self.player.pos
                        rad, hgt = self.player.radius, self.player.height
                        new_y0 = y + 0.5 if adj_slab_info["half"] == "bottom" else y
                        new_y1 = y + 1.0 if adj_slab_info["half"] == "bottom" else y + 0.5
                        if (
                            px + rad > x
                            and px - rad < x + 1
                            and py + hgt > new_y0
                            and py < new_y1
                            and pz + rad > z
                            and pz - rad < z + 1
                        ):
                            return
                    if self.network_client is not None:
                        self.network_client.send_set_block(x, y, z, double_id)
                    if self.world.set_block(x, y, z, double_id):
                        self._upload_block_change(x, y, z)
                        if self.gamemode == "survival":
                            cur_slot = self.hotbar[self.selected]
                            c = stack_count(cur_slot)
                            if c > 1:
                                self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                            else:
                                self.hotbar[self.selected] = empty_stack()
                        return

        # Fallback SubCell combination if legacy combination was not registered
        if (held_is_slab or held_v_info is not None) and (
            target_slab_info is not None or target_v_info is not None or adj_slab_info is not None or get_vertical_slab_info(adj_block) is not None
        ):
            fallback_yaw = self.player.yaw if self.player is not None else 0.0
            sub_res = calculate_sub_cell_placement(self.world, hit, held.block, fallback_yaw)
            if sub_res is not None and self.world.get_block(sub_res[0], sub_res[1], sub_res[2]) not in ("", AIR, None):
                cx, cy, cz, new_sub = sub_res
                if self.player is not None:
                    px, py, pz = self.player.pos
                    rad, hgt = self.player.radius, self.player.height
                    collision = False
                    prev_sub = self.world.get_sub_cell(cx, cy, cz)
                    for ox in (0, 1):
                        for oy in (0, 1):
                            for oz in (0, 1):
                                if new_sub.get_octant(ox, oy, oz) and (prev_sub is None or not prev_sub.get_octant(ox, oy, oz)):
                                    bx0 = cx + ox * 0.5
                                    by0 = cy + oy * 0.5
                                    bz0 = cz + oz * 0.5
                                    bx1, by1, bz1 = bx0 + 0.5, by0 + 0.5, bz0 + 0.5
                                    if (
                                        px + rad > bx0
                                        and px - rad < bx1
                                        and py + hgt > by0
                                        and py < by1
                                        and pz + rad > bz0
                                        and pz - rad < bz1
                                    ):
                                        collision = True
                                        break
                            if collision:
                                break
                        if collision:
                            break
                    if collision:
                        return

                if self.network_client is not None:
                    if new_sub.is_empty():
                        self.network_client.send_set_block(cx, cy, cz, AIR)
                    else:
                        self.network_client.send_set_block(cx, cy, cz, SUB_CELL_BLOCK, sub_cell=new_sub.to_dict())

                if self.world.set_sub_cell(cx, cy, cz, new_sub):
                    self._upload_block_change(cx, cy, cz)
                    if self.gamemode == "survival":
                        cur_slot = self.hotbar[self.selected]
                        c = stack_count(cur_slot)
                        if c > 1:
                            self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                        else:
                            self.hotbar[self.selected] = empty_stack()
                    return

        player_yaw = self.player.yaw if self.player is not None else None
        block_to_place = placement_block(
            held.block,
            (hit["nx"], hit["ny"], hit["nz"]),
            yaw=player_yaw,
            local_y=place_local_y,
        )
        block_to_place = combine_vine(self.world.get_block(x, y, z), block_to_place)

        if is_torch(block_to_place) and hit["ny"] == 1 and (
            has_half_offset_top(target_block)
            or sub_cell_has_half_offset_top(self.world, hit["x"], hit["y"], hit["z"])
        ):
            offset_torch_id = get_offset_torch(block_to_place)
            if offset_torch_id is not None:
                block_to_place = offset_torch_id

        adj_torch_info = get_offset_torch_info(adj_block)
        if held_is_slab and block_to_place.endswith("_top") and adj_torch_info is not None and not adj_torch_info["capped"]:
            above_adj = self.world.get_block(x, y + 1, z)
            if not is_offset_block(above_adj) and not is_offset_torch(above_adj):
                capped_t = get_capped_offset_torch(adj_block, held.block)
                if capped_t is not None:
                    block_to_place = capped_t
        elif (
            is_offset_torch(block_to_place)
            and adj_slab_info is not None
            and not adj_slab_info["double"]
            and adj_slab_info["half"] == "top"
        ):
            capped_t = get_capped_offset_torch(block_to_place, adj_block)
            if capped_t is not None:
                block_to_place = capped_t

        # If placing a slab beneath an offset block (clicking underside ny == -1), place a bottom slab
        if held_is_slab and hit["ny"] == -1 and is_offset_block(self.world.get_block(x, y + 1, z)):
            s_base = get_slab_info(held.block)
            if s_base is not None:
                block_to_place = s_base["base_id"]

        # If placing a full solid block on top of a bottom slab or an uncapped offset block
        # (or adjacent to an offset block where the space below is half-offset/open), place it offset by half height
        if not held_is_slab:
            offset_candidate = get_offset_block(block_to_place)
            if offset_candidate is not None:
                below_block = self.world.get_block(x, y - 1, z)
                should_offset = False
                target_v_off = get_vertical_slab_offset_info(target_block)
                below_v_off = get_vertical_slab_offset_info(below_block)
                if hit["ny"] == 1 and (has_half_offset_top(target_block) or (target_v_off is not None and not target_v_off["capped"])):
                    should_offset = True
                elif has_half_offset_top(below_block) or (below_v_off is not None and not below_v_off["capped"]):
                    should_offset = True
                elif (
                    hit["ny"] == 0
                    and hit.get("slab_half") in ("offset", "vertical_offset")
                    and (below_block in ("", AIR, None) or not self.world.is_solid(x, y - 1, z))
                ):
                    should_offset = True
                if should_offset:
                    block_to_place = offset_candidate

        # A slab placed in a fluid keeps that fluid in its open half.
        if (held_is_slab or is_vertical_slab(held.block)) and is_fluid(adj_block):
            from server.fluid import get_fluid_level, get_fluid_type, is_fluid_source
            from server.blocks import (
                get_fluidlogged_slab,
                get_fluidlogged_vertical_slab,
                get_slab_info,
                get_vertical_slab_info,
            )
            f_level = get_fluid_level(adj_block)
            is_src = is_fluid_source(adj_block) or f_level >= 8
            target_level = 8 if is_src else f_level
            fluid = get_fluid_type(adj_block) or "water"

            v_info = get_vertical_slab_info(block_to_place)
            s_info = get_slab_info(block_to_place)
            if v_info is not None:
                wl_v = get_fluidlogged_vertical_slab(block_to_place, level=target_level, fluid=fluid)
                if wl_v:
                    block_to_place = wl_v
            elif s_info is not None:
                half = s_info["half"]
                if half == "bottom":
                    if is_src or f_level > 4:
                        wl_s = get_fluidlogged_slab(s_info["base_id"], half="bottom", level=target_level, fluid=fluid)
                        if wl_s:
                            block_to_place = wl_s
                    else:
                        # Shallow flow stays below the top of a bottom slab, so the slab stays dry.
                        pass
                elif half == "top":
                    wl_s = get_fluidlogged_slab(s_info["base_id"], half="top", level=target_level, fluid=fluid)
                    if wl_s:
                        block_to_place = wl_s

        b_obj = BLOCKS.get(block_to_place)
        is_solid = b_obj is not None and b_obj.solid
        if is_solid:
            if hasattr(self.world, "collides_box") and self.player is not None:
                px, py, pz = self.player.pos
                rad = self.player.radius
                hgt = self.player.height
                p_min_x, p_max_x = px - rad, px + rad
                p_min_y, p_max_y = py, py + hgt
                p_min_z, p_max_z = pz - rad, pz + rad

                slab_info = get_slab_info(block_to_place)
                v_off_info = get_vertical_slab_offset_info(block_to_place)
                offset_info = get_offset_info(block_to_place)
                torch_info = get_offset_torch_info(block_to_place)
                v_info = get_vertical_slab_info(block_to_place)
                from server.blocks import fence_collision_boxes, is_fence, is_stairs, is_wall, stair_collision_boxes, wall_collision_boxes
                if is_fence(block_to_place):
                    b_boxes = fence_collision_boxes(self.world, x, y, z)
                elif is_wall(block_to_place):
                    b_boxes = wall_collision_boxes(self.world, x, y, z)
                elif is_stairs(block_to_place):
                    b_boxes = stair_collision_boxes(self.world, x, y, z, block_to_place)
                elif torch_info is not None and torch_info["capped"]:
                    b_boxes = [(float(x), float(y) + 0.5, float(z), float(x + 1), float(y) + 1.0, float(z + 1))]
                elif v_off_info is not None:
                    v_box = vertical_slab_offset_bounds(x, y, z, v_off_info["facing"])
                    if v_off_info["capped"]:
                        b_boxes = [v_box, (float(x), float(y) + 0.5, float(z), float(x + 1), float(y) + 1.0, float(z + 1))]
                    else:
                        b_boxes = [v_box]
                elif offset_info is not None:
                    b_boxes = [(float(x), float(y) - 0.5, float(z), float(x + 1), float(y) + 0.5, float(z + 1))]
                elif v_info is not None:
                    b_boxes = [vertical_slab_bounds(x, y, z, v_info["facing"])]
                elif slab_info is not None and slab_info["half"] == "bottom":
                    b_boxes = [(float(x), float(y), float(z), float(x + 1), float(y) + 0.5, float(z + 1))]
                elif slab_info is not None and slab_info["half"] == "top":
                    b_boxes = [(float(x), float(y) + 0.5, float(z), float(x + 1), float(y) + 1, float(z + 1))]
                else:
                    b_boxes = [(float(x), float(y), float(z), float(x + 1), float(y + 1), float(z + 1))]

                collides = False
                for bx0, by0, bz0, bx1, by1, bz1 in b_boxes:
                    if p_max_x > bx0 and p_min_x < bx1 and p_max_y > by0 and p_min_y < by1 and p_max_z > bz0 and p_min_z < bz1:
                        collides = True
                        break
                if collides:
                    return
            elif self.player.overlaps_block(x, y, z):
                return

        placing_capped_torch = (t_place_info := get_offset_torch_info(block_to_place)) is not None and t_place_info["capped"]
        if not placing_capped_torch and (self.world.is_solid(x, y, z) or is_torch(self.world.get_block(x, y, z))):
            return

        from server.blocks import can_place_block, get_tall_plant_info

        if not can_place_block(self.world, x, y, z, block_to_place, hit=hit):
            return
        tp_info = get_tall_plant_info(block_to_place)
        if self.network_client is not None:
            self.network_client.send_set_block(x, y, z, block_to_place)
            if tp_info is not None and tp_info["half"] == "lower":
                self.network_client.send_set_block(x, y + 1, z, tp_info["upper"])
        if self.world.set_block(x, y, z, block_to_place):
            self._upload_block_change(x, y, z)
            if tp_info is not None and tp_info["half"] == "lower":
                self._upload_block_change(x, y + 1, z)
            if self.gamemode == "survival":
                cur_slot = self.hotbar[self.selected]
                c = stack_count(cur_slot)
                if c > 1:
                    self.hotbar[self.selected] = make_stack(stack_id(cur_slot), c - 1)
                else:
                    self.hotbar[self.selected] = empty_stack()

    def _open_world(self, info):
        self._drop_view()
        self.info = info
        self.gamemode = getattr(info, "gamemode", "survival")
        self._reset_breaking()
        self.world = World(
            seed=info.seed,
            store=self.catalog.store_for(info.id),
            day_time=getattr(info, "day_time", 1000.0),
            spawn_point=getattr(info, "spawn", None),
            dimension="overworld",
            world_type=getattr(info, "world_type", "default"),
        )
        from server.storage import apply_world_rules

        apply_world_rules(self.world, info)
        self.overworld = self.world
        self.skylands = None
        self._portal_armed = True
        self._bind_local_world(self.world)
        self.player = Player(self.world)
        self.player.gamemode = self.gamemode
        skin = load_skin_rgba(self.profile["skin"])
        self.player.apply_identity(self.profile["uuid"], skin)
        self.world.register_player(self.player)
        self.renderer.set_skin(skin)
        self.inventory.clear_held()
        self.inventory.scroll = 0
        self.inventory.hover = None
        self.view_mode = VIEW_FIRST
        self._play_time = 0.0
        saved = info.player or None
        if saved:
            self.player.pos[:] = [saved["x"], saved["y"], saved["z"]]
            self.player.yaw = saved.get("yaw", 0.0)
            self.player.pitch = saved.get("pitch", 0.0)
            self.hotbar = normalize_slots(saved.get("hotbar"), HOTBAR_SLOTS)
            self.storage = normalize_slots(saved.get("inventory"), INVENTORY_SLOTS)
            self.craft = normalize_slots(saved.get("craft"), CRAFT_SLOTS)
            carried = normalize_stack(saved.get("carried"))
            if stack_id(carried):
                self.inventory.held = stack_id(carried)
                self.inventory.held_count = stack_count(carried)
                self.inventory.stash_held(self.hotbar, self.storage, self.craft)
            if saved.get("dimension") == "skylands":
                self._enter_local_skylands(keep_pos=True)
            self.selected = int(saved.get("slot", 0)) % HOTBAR_SLOTS
            self.player.max_health = float(saved.get("max_health", DEFAULT_MAX_HEALTH))
            self.player.set_health(saved.get("health", self.player.max_health))
            self.player.max_hunger = float(saved.get("max_hunger", getattr(self.player, "max_hunger", 20.0)))
            self.player.set_hunger(saved.get("hunger", self.player.max_hunger))
            if "saturation" in saved:
                try:
                    self.player.saturation = float(saved["saturation"])
                except (TypeError, ValueError):
                    pass
            from server.arcana import restore_arcana

            restore_arcana(self.player, saved)
            if self.player.health <= 0:
                self.player.health = self.player.max_health
                self.player.dead = False
            saved_spawn = saved.get("spawn")
            if isinstance(saved_spawn, (list, tuple)) and len(saved_spawn) >= 3:
                try:
                    self.player.spawn_point = [float(saved_spawn[0]), float(saved_spawn[1]), float(saved_spawn[2])]
                    self.player.pos[:] = self.player.spawn_point
                    self.player.vel = [0.0, 0.0, 0.0]
                except (TypeError, ValueError):
                    self.player.spawn_point = None
            saved_home = saved.get("home")
            if isinstance(saved_home, (list, tuple)) and len(saved_home) >= 3:
                try:
                    self.player.home_point = [float(saved_home[0]), float(saved_home[1]), float(saved_home[2])]
                except (TypeError, ValueError):
                    self.player.home_point = None
            try:
                self.player.silkin_feedings = int(saved.get("silkin_feedings", 0) or 0)
            except (TypeError, ValueError):
                self.player.silkin_feedings = 0
            self._fresh_spawn = False
        else:
            self.hotbar = empty_slots(HOTBAR_SLOTS)
            self.storage = empty_slots(INVENTORY_SLOTS)
            self.craft = empty_slots(CRAFT_SLOTS)
            self.selected = 0
            sp_x, sp_y, sp_z = self.world.get_spawn_point()
            self.player.spawn(int(math.floor(sp_x)), int(math.floor(sp_z)))
            self.player.pos[:] = [float(sp_x), max(float(self.player.pos[1]), float(sp_y)), float(sp_z)]
            self.player.yaw = 0.6
            self._fresh_spawn = True
        self.ready = False
        self._gen_left = None
        self._mesh_queue = []
        self.target = None
        self._autosave = 0.0
        self.keys.clear()
        self.mode = "loading"
        self._status = "Generating terrain"
        self._start_weather()

    def _skylands_store(self):
        from server.storage import ChunkStore

        folder = self.catalog._folder(self.info.id) / "skylands" / "chunks"
        return ChunkStore(folder)

    def _ensure_skylands(self):
        if getattr(self, "skylands", None) is not None:
            return self.skylands
        overworld = getattr(self, "overworld", None) or self.world
        store = self._skylands_store() if self.info is not None else None
        self.skylands = World(
            seed=overworld.seed,
            store=store,
            day_time=overworld.day_time,
            dimension="skylands",
        )
        self.skylands.clock_slave = True
        self._bind_local_world(self.skylands)
        return self.skylands

    def _bind_local_world(self, world):
        if world is None:
            return
        world.remote_players = self.other_players
        world.on_block_set = lambda bx, by, bz, bid: self._upload_block_change(bx, by, bz)

    def _switch_local_world(self, world, pos):
        player = self.player
        if player is None:
            return
        if self.world is not None and player.uuid:
            self.world.unregister_player(player.uuid)
        for key in list(self.renderer.chunks):
            self.renderer.drop(key)
        self.world = world
        self._bind_local_world(world)
        player.world = world
        world.register_player(player)
        player.pos[:] = [float(pos[0]), float(pos[1]), float(pos[2])]
        player.vel = [0.0, 0.0, 0.0]
        self._last_stream_center = None
        self._fresh_spawn = False
        self._portal_armed = False
        self.ready = False
        self.mode = "loading"
        self._status = "Crossing worlds"
        self._gen_left = None
        self._mesh_queue = []
        # Block data is still in RAM, but GPU meshes were dropped.
        if world is not None:
            for key in world.chunks:
                world.dirty.add(key)

    def _enter_local_skylands(self, keep_pos=False):
        sky = self._ensure_skylands()
        if keep_pos and self.player is not None:
            pos = list(self.player.pos)
        else:
            from server.skylands import arrival_in_skylands

            pos = arrival_in_skylands(sky, self.player.pos[0], self.player.pos[2])
        self._switch_local_world(sky, pos)

    def _cross_local_dimension(self):
        if self.player is None or self.world is None:
            return
        from server.skylands import (
            arrival_in_overworld,
            arrival_in_skylands,
            crossed_overworld_ceiling,
            crossed_skylands_floor,
            player_touches_portal,
            portal_arrival_in_overworld,
            portal_arrival_in_skylands,
        )

        overworld = getattr(self, "overworld", None)
        if overworld is not None:
            overworld.day_time = overworld.day_time
            sky = getattr(self, "skylands", None)
            if sky is not None:
                sky.day_time = overworld.day_time
        dimension = getattr(self.world, "dimension", "overworld")
        in_portal = player_touches_portal(self.world, self.player.pos)
        if not in_portal:
            self._portal_armed = True
        use_portal = in_portal and getattr(self, "_portal_armed", True)
        if dimension == "skylands" and (use_portal or crossed_skylands_floor(self.player.pos[1])):
            if overworld is None:
                return
            if use_portal:
                pos = portal_arrival_in_overworld(overworld, self.player.pos[0], self.player.pos[2])
            else:
                pos = arrival_in_overworld(self.player.pos[0], self.player.pos[2])
            self._switch_local_world(overworld, pos)
        elif dimension != "skylands" and (use_portal or crossed_overworld_ceiling(self.player.pos[1])):
            sky = self._ensure_skylands()
            if use_portal:
                pos = portal_arrival_in_skylands(sky, self.player.pos[0], self.player.pos[2])
            else:
                pos = arrival_in_skylands(sky, self.player.pos[0], self.player.pos[2])
            self._switch_local_world(sky, pos)

    def _follow_dimension_transfer(self, packet):
        host = str(packet.get("host") or "127.0.0.1")
        port = int(packet.get("port") or 0)
        token = str(packet.get("token") or "")
        if not port:
            return
        hotbar = list(self.hotbar)
        storage = list(self.storage)
        craft = list(self.craft)
        selected = self.selected
        health = float(self.player.health) if self.player is not None else None
        hunger = float(getattr(self.player, "hunger", 20.0)) if self.player is not None else None
        if self.network_client is not None:
            self.network_client.disconnect()
            self.network_client = None
        self._pending_net_events = []
        self.other_players.clear()
        for key in list(self.renderer.chunks):
            self.renderer.drop(key)
        self.world = None
        self.player = None
        skin = load_skin_rgba(self.profile["skin"])
        self.network_client = NetworkClient(
            host, port, self.profile["uuid"], username=self.profile.get("username", "Player"), skin_rgba=skin
        )
        if not self.network_client.connect(timeout=4.0, transfer=token):
            self.mode = "servers"
            self.menu.screen = "servers"
            self.menu.message = "Could not enter the other world."
            return
        self.hotbar = hotbar
        self.storage = storage
        self.craft = craft
        self.selected = selected
        self._transfer_health = health
        self._transfer_hunger = hunger
        self.ready = False
        self.mode = "loading"
        self._status = f"Entering {packet.get('dimension', 'world')}"

    def _persist_world(self):
        if self.world is None or self.info is None or self.player is None:
            return
        self.world.flush()
        sky = getattr(self, "skylands", None)
        if sky is not None and sky is not self.world:
            sky.flush()
        overworld = getattr(self, "overworld", None)
        if overworld is not None:
            overworld.flush()
            if hasattr(overworld, "day_time"):
                self.info.day_time = float(overworld.day_time)
            if hasattr(overworld, "get_spawn_point"):
                self.info.spawn = list(overworld.get_spawn_point())
        elif hasattr(self.world, "day_time"):
            self.info.day_time = float(self.world.day_time)
        if overworld is None and hasattr(self.world, "get_spawn_point"):
            self.info.spawn = list(self.world.get_spawn_point())
        self.info.player = {
            "x": float(self.player.pos[0]),
            "y": float(self.player.pos[1]),
            "z": float(self.player.pos[2]),
            "yaw": float(self.player.yaw),
            "pitch": float(self.player.pitch),
            "slot": int(self.selected),
            "hotbar": [pack_stack(slot) for slot in self.hotbar],
            "inventory": [pack_stack(slot) for slot in self.storage],
            "craft": [pack_stack(slot) for slot in self.craft],
            "dimension": getattr(self.world, "dimension", "overworld"),
            "carried": pack_stack(make_stack(self.inventory.held, self.inventory.held_count))
            if self.inventory.held and not self.inventory.held_infinite
            else "",
            "spawn": list(self.player.spawn_point) if getattr(self.player, "spawn_point", None) else None,
            "home": list(self.player.home_point) if getattr(self.player, "home_point", None) else None,
            "silkin_feedings": int(getattr(self.player, "silkin_feedings", 0) or 0),
            "health": float(self.player.health),
            "max_health": float(self.player.max_health),
            "hunger": float(getattr(self.player, "hunger", 20.0)),
            "max_hunger": float(getattr(self.player, "max_hunger", 20.0)),
            "saturation": float(getattr(self.player, "saturation", 5.0)),
            "arcana": float(getattr(self.player, "arcana", 0.0) or 0.0),
            "max_arcana": float(getattr(self.player, "max_arcana", 0.0) or 0.0),
        }
        self.info.last_played = time.time()
        self.catalog.write(self.info)

    def _submit_chat(self, line):
        line = line.strip()
        if not line:
            return
        if self.network_client is not None:
            self.network_client.send_chat(line)
        else:
            if line.startswith("/"):
                ctx = CommandContext(
                    sender="Player",
                    player=self.player,
                    world=self.world,
                )
                ctx.app = self
                self.command_handler.execute(ctx, line)
                for reply_text, color in ctx.responses:
                    self.chat.add_message(reply_text, sender="", color=color)
            else:
                from server.silkin import SILKIN_COLOR, nearby_talk_target, talk_state, try_chat

                self.chat.add_message(line, sender=self.profile.get("username", "Player"))
                reply = try_chat(self.world, self.player, line)
                if reply:
                    self.chat.add_message(reply, sender="Silkin", color=SILKIN_COLOR)
                    target = nearby_talk_target(self.world, self.player)
                    if target is not None and getattr(self.talk, "open", False):
                        self.talk.apply(talk_state(target, self.player, reply))

    def _start_weather(self):
        weather_world = getattr(self, "overworld", None) or self.world
        if self.network_client is not None or weather_world is None or not self.weather_enabled:
            return
        self._stop_weather()
        from server.weather_link import WeatherPort
        from server.weather_server import spawn_weather_process

        host = "0.0.0.0" if self.weather_bind_port else "127.0.0.1"
        self.weather_port = WeatherPort(weather_world, host, self.weather_bind_port or 0)
        address = f"127.0.0.1:{self.weather_port.port}"
        print(f"Weather link on {self.weather_port.host}:{self.weather_port.port}")
        print(f"  python -m server.weather_server --world {address}")
        print("  The weather process is separate, so it can run under its own cgroup.")
        if self.spawn_weather:
            self.weather_proc = spawn_weather_process(address)

    def _stop_weather(self):
        proc = self.weather_proc
        self.weather_proc = None
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass
        port = self.weather_port
        self.weather_port = None
        if port is not None:
            port.close()

    def _drop_view(self):
        self._stop_weather()
        for key in list(self.renderer.chunks):
            self.renderer.drop(key)
        if self.world is not None:
            self.world.stop_background_generator()
            if self.player is not None and self.player.uuid:
                self.world.unregister_player(self.player.uuid)
        sky = getattr(self, "skylands", None)
        if sky is not None and sky is not self.world:
            sky.stop_background_generator()
            sky.flush()
        overworld = getattr(self, "overworld", None)
        if overworld is not None and overworld is not self.world:
            overworld.stop_background_generator()
            overworld.flush()
        self.skylands = None
        self.overworld = None
        self.world = None
        self.player = None
        self.ready = False
        self.target = None
        self._gen_left = None
        self._mesh_queue = []
        self.chat.close_chat()
        self.chat.messages.clear()
        self.inventory.clear_held()
        self._mouse_held_left = False
        self._reset_breaking()

    def _return_to_worlds(self):
        if self.network_client is not None:
            self.network_client.disconnect()
            self.network_client = None
            self.other_players.clear()
            self._drop_view()
            self.mode = "servers"
            self.menu.screen = "servers"
            self.menu.servers = load_servers()
            self.menu.selected = 0 if self.menu.servers else -1
            self.menu.scroll = 0
            self.set_exclusive_mouse(False)
            self.keys.clear()
            return
        self._persist_world()
        self._drop_view()
        self.info = None
        self.mode = "worlds"
        self.menu.screen = "worlds"
        self.menu.worlds = self.catalog.list_worlds()
        self.menu.selected = 0 if self.menu.worlds else -1
        self.menu.scroll = 0
        self.menu.ensure_visible()
        self.set_exclusive_mouse(False)
        self.keys.clear()

    def _save_username(self):
        name = self.menu.username.strip() or "Player"
        self.profile["username"] = name
        save_profile(self.profile, getattr(self, "profile_dir", None))
        if not getattr(self, "_custom_title", False):
            self.set_caption(f"Block Game - {name}")

    def _start_web_companion(self):
        if getattr(self, "web_companion", None) is not None:
            self.web_companion.stop()
        port = int(self.settings.get("web_ui_port", 5000))
        self.web_companion = WebCompanion(self, host="0.0.0.0", port=port)
        self.web_companion.start()

    def _stop_web_companion(self):
        if getattr(self, "web_companion", None) is not None:
            self.web_companion.stop()
            self.web_companion = None

    def _save_settings(self):
        save_settings(self.settings, getattr(self, "profile_dir", None))

    def _open_server(self, address):
        self._drop_view()
        self.info = None
        host, port = parse_address(address)
        skin = load_skin_rgba(self.profile["skin"])
        self.network_client = NetworkClient(
            host, port, self.profile["uuid"], username=self.profile.get("username", "Player"), skin_rgba=skin
        )
        if not self.network_client.connect(timeout=4.0):
            err = self.network_client.error or "Connection failed"
            self.network_client = None
            self.mode = "servers"
            self.menu.screen = "servers"
            self.menu.message = f"Failed to connect: {err}"
            return
        self.ready = False
        self.keys.clear()
        self.mode = "loading"
        self._status = f"Connecting to {host}:{port}"

    def _create_world(self):
        name = self.menu.name.strip()
        if not name:
            self.menu.message = "Give the world a name."
            return
        if self.menu.seed_text.strip():
            try:
                seed = int(self.menu.seed_text)
            except ValueError:
                self.menu.message = "Seed should be a whole number."
                return
            if seed < 0 or seed > 2_147_483_647:
                self.menu.message = "Seed should be from 0 to 2147483647."
                return
        else:
            seed = random.SystemRandom().randint(0, 2_147_483_647)
        self._open_world(self.catalog.create(name, seed, gamemode=self.menu.gamemode, world_type=getattr(self.menu, "world_type", "default")))

    def _run_action(self, action):
        if action in ("singleplayer", "multiplayer", "options", "quit"):
            self._save_username()
            self.menu.focus = ""
        if action == "singleplayer":
            self.mode = "worlds"
            self.menu.screen = "worlds"
            self.menu.worlds = self.catalog.list_worlds()
            self.menu.selected = 0 if self.menu.worlds else -1
            self.menu.scroll = 0
        elif action == "multiplayer":
            self.mode = "servers"
            self.menu.screen = "servers"
            self.menu.servers = load_servers()
            self.menu.selected = 0 if self.menu.servers else -1
            self.menu._row_click = 0.0
            self.menu.scroll = 0
            self.menu.message = ""
            self.menu.local_ips = get_local_ips()
        elif action == "add-server":
            self.mode = "add_server"
            self.menu.screen = "add_server"
            self.menu.server_name = ""
            self.menu.server_address = ""
            self.menu.focus = "server_name"
            self.menu.message = ""
        elif action == "save-server":
            name = self.menu.server_name.strip() or "Block Game Server"
            addr = self.menu.server_address.strip() or "127.0.0.1:25565"
            self.menu.servers.append({"name": name, "address": addr})
            save_servers(self.menu.servers)
            self.mode = "servers"
            self.menu.screen = "servers"
            self.menu.selected = len(self.menu.servers) - 1
            self.menu.message = ""
        elif action == "cancel-server":
            self.mode = "servers"
            self.menu.screen = "servers"
            self.menu.message = ""
        elif action == "delete-server":
            server = self.menu.selected_server()
            if server is not None:
                self.menu.servers.remove(server)
                save_servers(self.menu.servers)
                self.menu.selected = min(self.menu.selected, len(self.menu.servers) - 1)
        elif action == "direct-connect":
            self.mode = "direct_connect"
            self.menu.screen = "direct_connect"
            self.menu.server_address = "127.0.0.1:25565"
            self.menu.focus = "server_address"
            self.menu.message = ""
            self.menu.local_ips = get_local_ips()
        elif action == "cancel-direct":
            self.mode = "servers"
            self.menu.screen = "servers"
            self.menu.message = ""
        elif action == "join-direct":
            addr = self.menu.server_address.strip() or "127.0.0.1:25565"
            self._open_server(addr)
        elif action == "join-server":
            server = self.menu.selected_server()
            if server is not None:
                self._open_server(server["address"])
        elif action == "quit":
            self._quit()
        elif action == "options":
            self.mode = "options"
            self.menu.screen = "options"
            self.menu.local_ips = get_local_ips()
            self.menu.arrow_key_camera = bool(getattr(self, "arrow_key_camera", False))
            self.menu.focus = ""
        elif action == "toggle-web-ui":
            self.settings["web_ui_enabled"] = self.menu.web_ui_enabled
            self.menu.local_ips = get_local_ips()
            self._save_settings()
            if self.menu.web_ui_enabled:
                self._start_web_companion()
            else:
                self._stop_web_companion()
        elif action == "toggle-arrow-camera":
            self.arrow_key_camera = bool(self.menu.arrow_key_camera)
            self.settings["arrow_key_camera"] = self.arrow_key_camera
            self._save_settings()
        elif action == "back-options":
            self.mode = self.menu.screen
            self.settings["web_ui_port"] = self.menu.web_ui_port
            self.settings["arrow_key_camera"] = bool(self.menu.arrow_key_camera)
            self.arrow_key_camera = bool(self.menu.arrow_key_camera)
            self._save_settings()
            if self.menu.web_ui_enabled:
                self._start_web_companion()
        elif action == "back":
            self.mode = "title"
            self.menu.screen = "title"
            self.menu.username = self.profile.get("username", "Player")
            self.menu.focus = ""
        elif action == "new":
            self.mode = "create"
            self.menu.screen = "create"
            self.menu.name = ""
            self.menu.seed_text = ""
            self.menu.gamemode = "survival"
            self.menu.world_type = "default"
            self.menu.focus = "name"
            self.menu.message = ""
        elif action == "back-worlds":
            self.mode = "worlds"
            self.menu.screen = "worlds"
        elif action == "play":
            info = self.menu.selected_world()
            if info is not None:
                self._open_world(info)
        elif action == "delete":
            if self.menu.selected_world() is not None:
                self.mode = "confirm"
                self.menu.screen = "confirm"
        elif action == "cancel-delete":
            self.mode = "worlds"
            self.menu.screen = "worlds"
        elif action == "confirm-delete":
            info = self.menu.selected_world()
            if info is not None:
                self.catalog.delete(info.id)
            self.menu.worlds = self.catalog.list_worlds()
            self.menu.selected = 0 if self.menu.worlds else -1
            self.menu.scroll = 0
            self.mode = "worlds"
            self.menu.screen = "worlds"
        elif action == "create":
            self._create_world()
        elif action == "resume":
            self.mode = "play"
            if not self._smoke:
                self.set_exclusive_mouse(True)
        elif action == "save-quit":
            self._return_to_worlds()

    def _menu_frame(self):
        self.menu.screen = self.mode
        frame = self.menu.layout(self.width, self.height)
        hover = self.menu.hit_test(frame, *self._mouse)
        if hover != self.menu.hover:
            self.menu.hover = hover
            frame = self.menu.layout(self.width, self.height)
        return frame

    def _collect_nametags(self, vp, fw, fh):
        if not self.other_players or vp is None:
            return [], []

        rects = []
        labels = []
        cam = np.array(self.camera, dtype=np.float32)

        for other in self.other_players.values():
            name = getattr(other, "username", "")
            if not name:
                continue

            # Tag is placed above head: feet + 2.25 units
            pos_world = np.array([other.pos[0], other.pos[1] + 2.25, other.pos[2], 1.0], dtype=np.float32)
            clip = vp @ pos_world
            w_clip = clip[3]
            if w_clip <= 0.1:
                continue

            ndc_x = clip[0] / w_clip
            ndc_y = clip[1] / w_clip
            ndc_z = clip[2] / w_clip

            if not (-1.2 <= ndc_x <= 1.2 and -1.2 <= ndc_y <= 1.2 and 0.0 <= ndc_z <= 1.0):
                continue

            dist = float(np.linalg.norm(pos_world[:3] - cam))
            if dist > 64.0:
                continue

            has_los = True
            if self.world is not None and hasattr(self.world, "raycast"):
                dx = float(pos_world[0] - cam[0])
                dy = float(pos_world[1] - cam[1])
                dz = float(pos_world[2] - cam[2])
                hit = self.world.raycast(float(cam[0]), float(cam[1]), float(cam[2]), dx, dy, dz, dist, solid_only=True)
                if isinstance(hit, dict) and hit.get("dist", dist) < dist - 0.6:
                    has_los = False

            # Window space coordinates
            sx = (ndc_x * 0.5 + 0.5) * self.width
            sy = (ndc_y * 0.5 + 0.5) * self.height

            box_w = max(50, len(name) * 9 + 16)
            box_h = 22
            box_x = sx - box_w / 2
            box_y = sy - box_h / 2

            bg_alpha = 0.45 if has_los else 0.2
            text_alpha = 255 if has_los else 120

            rects.append((box_x, box_y, box_w, box_h, (0.0, 0.0, 0.0, bg_alpha)))
            labels.append(LabelSpec(name, sx, sy, size=13, anchor_x="center", anchor_y="center", color=(255, 255, 255, text_alpha)))

        return rects, labels

    def on_draw(self):
        perf = getattr(self, "perf", None)
        if perf is not None:
            perf.begin("draw")
        try:
            self._draw()
        finally:
            if perf is not None:
                perf.end("draw")
                perf.finish_frame()

    def _draw(self):
        fw, fh = self.get_framebuffer_size()
        self.ctx.viewport = (0, 0, max(fw, 1), max(fh, 1))
        overworld = getattr(self, "overworld", None)
        if overworld is not None:
            day_time = float(overworld.day_time)
        elif self.world is not None:
            day_time = float(getattr(self.world, "day_time", 1000.0))
        else:
            day_time = 1000.0
        sky_color = self.renderer.get_sky_color(day_time) if hasattr(self.renderer, "get_sky_color") else SKY
        self._aim()
        if self.world is not None and self.camera is not None:
            from server.weather import rain_at

            wet = rain_at(getattr(self.world, "weather", None), self.camera[0], self.camera[2])
            if wet > 0.0:
                dim = 1.0 - 0.35 * wet
                sky_color = tuple(channel * dim for channel in sky_color)
        fluid_fog = None
        if hasattr(self.renderer, "set_view_fog"):
            fluid_fog = self.renderer.set_view_fog(self.world, self.camera, sky_color)
            if fluid_fog is not None:
                sky_color = fluid_fog
        self.ctx.clear(*sky_color, 1.0, depth=1.0)
        vp = None
        if self.mode in ("play", "pause", "loading", "inventory", "book", "options") and self.world is not None:
            aspect = max(fw, 1) / max(fh, 1)
            # Near plane stays short for world detail; the FP hand is placed past 0.2.
            projection = perspective(75, aspect, 0.05, 480)
            if self.view_mode == VIEW_THIRD_FRONT:
                view = look_at(self.camera, self.eye)
            else:
                lx, ly, lz = self.forward
                view = look_at(self.camera, (self.camera[0] + lx, self.camera[1] + ly, self.camera[2] + lz))
            vp = projection @ view
            if fluid_fog is None and hasattr(self.renderer, "draw_sky"):
                self.renderer.draw_sky(vp, self.camera, day_time)
            if fluid_fog is None and hasattr(self.renderer, "draw_clouds"):
                self.renderer.draw_clouds(vp, self.world, self.camera, self._play_time)
            self.renderer.draw_world(vp, self.camera, cutout=True, day_time=day_time)
            if self.mode in ("play", "pause", "inventory", "book", "options") and self.player is not None and self.ready:
                if self.other_players:
                    self.renderer.draw_other_players(
                        vp,
                        self.camera,
                        self.other_players,
                        self._play_time,
                        day_time=day_time,
                    )
                if self.world is not None and getattr(self.world, "entities", None):
                    self.renderer.draw_item_entities(
                        vp,
                        self.camera,
                        self.world.entities,
                        self._play_time,
                        day_time=day_time,
                    )
                    if getattr(self, "particles", None) is not None and self.particles.particles:
                        self.renderer.draw_particles(vp, self.camera, self.particles)
            if self.mode == "play" and self.target is not None:
                target_coords = (self.target["x"], self.target["y"], self.target["z"])
                target_box = self.target.get("box")
                self.renderer.draw_outline(vp, target_coords, box=target_box)
                target_key = (self.target["x"], self.target["y"], self.target["z"], self.target.get("slab_half"))
                if self.gamemode == "survival" and self._breaking_block == target_key:
                    stage = min(9, max(0, int(self._break_progress * 10)))
                    self.renderer.draw_crack(vp, target_coords, stage, box=target_box)
            if self.mode == "play" and self.world is not None and self.player is not None:
                self._draw_structure_guides(vp)
            if self.mode in ("play", "pause", "inventory", "book", "options") and self.player is not None and self.ready:
                if self.view_mode != VIEW_FIRST:
                    self.renderer.draw_player(
                        vp,
                        self.camera,
                        self.player,
                        self.hotbar,
                        self.selected,
                        self.view_mode,
                        self._play_time,
                        day_time=day_time,
                    )
            self.renderer.draw_translucent(vp, self.camera, day_time=day_time)
            if hasattr(self.renderer, "draw_rain"):
                self.renderer.draw_rain(vp, self.world, self.camera, self._play_time)
            if (
                self.mode in ("play", "pause", "inventory", "book", "options")
                and self.player is not None
                and self.ready
                and self.view_mode == VIEW_FIRST
            ):
                fallen_block = self._fallen_block_on_player()
                if fallen_block is not None:
                    # A block that fell onto the player takes over the first-person
                    # view (its texture fills the screen) so the player cannot see
                    # through the world. HUD and GUI render after this and are
                    # unaffected.
                    self.renderer.draw_fallen_block_overlay(fw, fh, fallen_block)
            if self.mode in ("play", "pause", "inventory", "book", "options") and self.player is not None and self.ready:
                if self.view_mode == VIEW_FIRST:
                    self.renderer.draw_player(
                        vp,
                        self.camera,
                        self.player,
                        self.hotbar,
                        self.selected,
                        self.view_mode,
                        self._play_time,
                        day_time=day_time,
                    )
        scale = fw / max(self.width, 1)
        if vp is not None and self.other_players and self.mode in ("play", "pause", "inventory", "book", "options"):
            tag_rects, self._nametag_labels = self._collect_nametags(vp, fw, fh)
            if tag_rects:
                self.renderer.draw_rects(
                    fw,
                    fh,
                    [(r[0] * scale, r[1] * scale, r[2] * scale, r[3] * scale, r[4]) for r in tag_rects],
                )
        else:
            self._nametag_labels = []

        if self.mode == "play" and self.ready:
            if (
                self.player is not None
                and self.view_mode == VIEW_FIRST
                and getattr(self.player, "fire_kind", "")
            ):
                self.renderer.draw_fire_overlay(fw, fh, self.player.fire_kind, day_time)
            if (
                self.player is not None
                and self.view_mode == VIEW_FIRST
                and getattr(self.player, "is_bound", lambda: False)()
            ):
                from server.silkin import player_cocoon_wrapped

                kind = getattr(self.player, "bound_kind", "")
                if player_cocoon_wrapped(self.player):
                    kind = "silkin_silk"
                self.renderer.draw_bind_overlay(fw, fh, kind)
            if self.gamemode == "survival" and self.player is not None and self.player.hurt_time > 0:
                self.renderer.draw_hurt_flash(fw, fh, min(1.0, self.player.hurt_time / 0.4))
            break_prog = self._break_progress if (self.gamemode == "survival" and self._breaking_block is not None) else 0.0
            effect_rows = self.player.status_effects() if self.player is not None else []
            self.renderer.draw_hud(
                fw,
                fh,
                self.hotbar,
                self.selected,
                crosshair=True,
                break_progress=break_prog,
                health=self.player.health if (self.gamemode == "survival" and self.player is not None) else None,
                max_health=self.player.health_cap() if self.player is not None else 20.0,
                health_boost=self.player.health_boost() if self.player is not None else 0.0,
                hunger=self.player.hunger if (self.gamemode == "survival" and self.player is not None) else None,
                max_hunger=self.player.max_hunger if self.player is not None else 20.0,
                effects=effect_rows,
                arcana=getattr(self.player, "arcana", None) if (self.gamemode == "survival" and self.player is not None) else None,
                max_arcana=getattr(self.player, "max_arcana", None) if (self.gamemode == "survival" and self.player is not None) else None,
            )
            self._effect_hud_labels = self._layout_effect_labels(effect_rows, fw, fh, scale)
            self._arcana_hud_labels = self._layout_arcana_label(fw, fh, scale)
            chat_rects, self._chat_labels = self.chat.layout(self.width, self.height, scale)
            if chat_rects:
                self.renderer.draw_rects(
                    fw,
                    fh,
                    [(r[0] * scale, r[1] * scale, r[2] * scale, r[3] * scale, r[4]) for r in chat_rects],
                )
            talk_rects, self._talk_labels = self.talk.layout(self.width, self.height, hover=self._talk_hover())
            if talk_rects:
                self.renderer.draw_rects(
                    fw,
                    fh,
                    [(r[0] * scale, r[1] * scale, r[2] * scale, r[3] * scale, r[4]) for r in talk_rects],
                )
        elif self.mode == "book":
            frame = self._book_frame()
            self.renderer.draw_rects(
                fw,
                fh,
                [(rect[0] * scale, rect[1] * scale, rect[2] * scale, rect[3] * scale, rect[4]) for rect in frame.rects],
            )
        elif self.mode == "inventory":
            frame = self._inventory_frame()
            self.renderer.draw_rects(
                fw,
                fh,
                [(rect[0] * scale, rect[1] * scale, rect[2] * scale, rect[3] * scale, rect[4]) for rect in frame.rects],
            )
            self.renderer.draw_icons(
                fw,
                fh,
                [
                    (icon[0] * scale, icon[1] * scale, icon[2] * scale, icon[3] * scale, *icon[4:])
                    for icon in frame.icons
                ],
            )
        elif self.mode == "loading":
            self.renderer.draw_panel(fw, fh, 560 * scale, 120 * scale)
        elif self.mode in ("title", "worlds", "servers", "add_server", "direct_connect", "create", "confirm", "pause", "options"):
            frame = self._menu_frame()
            self.renderer.draw_rects(
                fw,
                fh,
                [(rect[0] * scale, rect[1] * scale, rect[2] * scale, rect[3] * scale, rect[4]) for rect in frame.rects],
            )
        self._draw_text(scale)
        self._draw_perf_overlay()

    def _draw_perf_overlay(self):
        if not getattr(self, "perf", None) or not self.perf.enabled:
            return
        from client.menu import LabelSpec

        pool = getattr(self, "_perf_labels", None)
        if pool is None:
            pool = LabelPool()
            self._perf_labels = pool
        specs = []
        y = self.height - 72
        for line in self.perf.lines():
            specs.append(
                LabelSpec(
                    line,
                    16,
                    y,
                    size=13,
                    anchor_x="left",
                    anchor_y="top",
                    color=(255, 220, 70, 255),
                )
            )
            y -= 16
        pool.draw(specs)

    def _draw_pit_label(self):
        label = getattr(self, "pit_label", None)
        if label is None or self.target is None or self.world is None:
            return
        from server.mortar import mortar_status
        from server.pit_kiln import pit_status

        text = pit_status(
            self.world,
            self.target["x"],
            self.target["y"],
            self.target["z"],
            self.target.get("nx", 0),
            self.target.get("ny", 0),
            self.target.get("nz", 0),
        )
        if not text:
            text = mortar_status(
                self.world,
                self.target["x"],
                self.target["y"],
                self.target["z"],
            )
        label.text = text
        if not text:
            return
        label.x = self.width / 2
        label.y = self.height / 2 + 22
        label.draw()

    def _draw_text(self, scale):
        if not self._text_ok:
            return
        try:
            while glGetError():
                pass
            glBindVertexArray(0)
            self.ctx.disable(moderngl.DEPTH_TEST)
            self.ctx.enable(moderngl.BLEND)
            if self.mode == "play" and self.ready and self.player is not None:
                px, py, pz = self.player.pos
                ipx, ipy, ipz = int(px), int(py), int(pz)
                biome_str = ""
                if self.world is not None and getattr(self.world, "biomes", None):
                    if getattr(self, "_cached_biome_pos", None) == (ipx, ipy, ipz):
                        biome_str = getattr(self, "_cached_biome_str", "")
                    else:
                        from server.biomes import biome_at
                        cur_biome = biome_at(
                            ipx,
                            ipz,
                            getattr(self.world, "seed", 0),
                            self.world.biomes,
                            y=ipy,
                            underground_biomes=getattr(self.world, "underground_biomes", None),
                        )
                        if cur_biome:
                            biome_title = getattr(cur_biome, "name", None) or cur_biome.id.replace("_", " ").title()
                            biome_str = f"   {biome_title}"
                        self._cached_biome_pos = (ipx, ipy, ipz)
                        self._cached_biome_str = biome_str
                name = ""
                if self.target is not None:
                    from server.sub_cell import is_sub_cell
                    target_b = self.world.get_block(self.target["x"], self.target["y"], self.target["z"])
                    if target_b == "sub_cell" or is_sub_cell(target_b):
                        sub = self.world.get_sub_cell(self.target["x"], self.target["y"], self.target["z"])
                        if sub is not None:
                            octant = self.target.get("octant", (0, 0, 0))
                            mat = sub.get_octant(*octant)
                            if not mat:
                                for o in sub.octants:
                                    if o:
                                        mat = o
                                        break
                            if mat:
                                target_b = mat
                    block = BLOCKS.get(target_b)
                    name = f"\n{block.name}" if block else ""
                held_block = ITEMS.get(stack_id(self.hotbar[self.selected]))
                held = held_block.name if held_block else "Empty"
                self.labels.draw(self._hotbar_counts(scale))
                if self._nametag_labels:
                    self.labels.draw(self._nametag_labels)
                if self._chat_labels:
                    self.labels.draw(self._chat_labels)
                if getattr(self, "_talk_labels", None):
                    self.labels.draw(self._talk_labels)
                if getattr(self, "_effect_hud_labels", None):
                    self.labels.draw(self._effect_hud_labels)
                if getattr(self, "_arcana_hud_labels", None):
                    self.labels.draw(self._arcana_hud_labels)
                self.readout.text = f"{px:.1f}   {py:.1f}   {pz:.1f}{biome_str}{name}\nHolding {held}"
                self.readout.x = 16
                self.readout.y = self.height - 16
                self.readout.draw()
                self.readout.x = 16
                self.readout.y = self.height - 16
                self.readout.draw()
                self._draw_pit_label()
            elif self.mode == "loading":
                self.status_label.text = self._status
                self.status_label.x = self.width / 2
                self.status_label.y = self.height / 2
                self.status_label.draw()
            elif self.mode == "book":
                self.labels.draw(self._book_frame().labels)
            elif self.mode == "inventory":
                self.labels.draw(self._inventory_frame().labels)
            elif self.mode in ("title", "worlds", "servers", "add_server", "direct_connect", "create", "confirm", "pause", "options"):
                self.labels.draw(self._menu_frame().labels)
        except Exception as exc:
            print(f"On-screen text error: {exc}", file=sys.stderr)

    def on_resize(self, width, height):
        super().on_resize(width, height)
        if hasattr(self, "ctx"):
            self.ctx.viewport = (0, 0, *self.get_framebuffer_size())

    def on_key_press(self, symbol, modifiers):
        if self.chat.open:
            if symbol == key.ESCAPE:
                self.chat.close_chat()
                if not self._smoke:
                    self.set_exclusive_mouse(True)
                return
            if symbol in (key.ENTER, key.RETURN):
                line = self.chat.send_current()
                if not self._smoke:
                    self.set_exclusive_mouse(True)
                if line:
                    self._submit_chat(line)
                return
            if symbol == key.BACKSPACE:
                self.chat.backspace()
                return
            if symbol == key.DELETE:
                self.chat.delete()
                return
            if symbol == key.LEFT:
                self.chat.cursor_left()
                return
            if symbol == key.RIGHT:
                self.chat.cursor_right()
                return
            if symbol == key.HOME:
                self.chat.cursor_home()
                return
            if symbol == key.END:
                self.chat.cursor_end()
                return
            if symbol == key.UP:
                self.chat.history_prev()
                return
            if symbol == key.DOWN:
                self.chat.history_next()
                return
            return

        if symbol == key.F3 and self.mode in ("play", "inventory", "pause"):
            if getattr(self, "perf", None) is None:
                from pathlib import Path

                from server.perf import FrameProfiler

                log_dir = Path(getattr(self, "profile_dir", None) or ".")
                self.perf = FrameProfiler(log_path=log_dir / "perf.log")
            self.perf.enabled = not self.perf.enabled
            if self.perf.enabled:
                self.perf.log_hitches = True
                where = self.perf.log_path.name if self.perf.log_path else "perf.log"
                self.chat.add_message(f"Profiler on  (F3)  hitches -> {where}", sender="")
            else:
                self.chat.add_message("Profiler off", sender="")
            return

        if self.mode == "play":
            if symbol == key.T:
                self.chat.open_chat("")
                self._ignore_next_char = "t"
                self.set_exclusive_mouse(False)
                self.keys.clear()
                if self.player is not None:
                    self.player.input.forward = self.player.input.back = self.player.input.left = self.player.input.right = self.player.input.jump = self.player.input.sprint = False
                return
            if symbol == key.SLASH:
                self.chat.open_chat("/")
                self._ignore_next_char = "/"
                self.set_exclusive_mouse(False)
                self.keys.clear()
                if self.player is not None:
                    self.player.input.forward = self.player.input.back = self.player.input.left = self.player.input.right = self.player.input.jump = self.player.input.sprint = False
                return
            if symbol in (key.V, key.L):
                modes = ["Normal", "UV Vision", "Infrared / Thermal", "Full Spectrum"]
                self.vision_mode = (getattr(self, "vision_mode", 0) + 1) % len(modes)
                if hasattr(self, "renderer") and self.renderer is not None:
                    self.renderer.vision_mode = self.vision_mode
                self.chat.add_message(f"Vision Mode: {modes[self.vision_mode]}", sender="")
                return

        if symbol == key.BACKSPACE:
            if self.mode == "title":
                if self.menu.focus == "username":
                    self.menu.username = self.menu.username[:-1]
                    self._save_username()
                    return
            elif self.mode == "create":
                if self.menu.focus == "name":
                    self.menu.name = self.menu.name[:-1]
                elif self.menu.focus == "seed":
                    self.menu.seed_text = self.menu.seed_text[:-1]
                self.menu.message = ""
            elif self.mode == "options":
                if self.menu.focus == "web_ui_port":
                    port_str = str(self.menu.web_ui_port)
                    self.menu.web_ui_port = int(port_str[:-1]) if len(port_str) > 1 else 0
                    self.settings["web_ui_port"] = self.menu.web_ui_port
                    self._save_settings()
                    return
                return
            elif self.mode in ("add_server", "direct_connect"):
                if self.menu.focus == "server_name":
                    self.menu.server_name = self.menu.server_name[:-1]
                elif self.menu.focus == "server_address":
                    self.menu.server_address = self.menu.server_address[:-1]
                self.menu.message = ""
                return
        if symbol == key.ESCAPE:
            self._on_escape()
            return
        if symbol in (key.ENTER, key.RETURN):
            if self.mode == "title":
                self.menu.focus = ""
                self._save_username()
                return
            elif self.mode == "worlds":
                self._run_action("play")
            elif self.mode == "create":
                self._run_action("create")
            elif self.mode == "pause":
                self._run_action("resume")
            elif self.mode == "options":
                self._run_action("back-options")
            elif self.mode == "servers":
                self._run_action("join-server")
            elif self.mode == "add_server":
                self._run_action("save-server")
            elif self.mode == "direct_connect":
                self._run_action("join-direct")
            return
        if self.mode in ("worlds", "servers") and symbol in (key.UP, key.DOWN):
            self.menu.move_selection(-1 if symbol == key.UP else 1)
            return
        if self.mode == "inventory" and symbol in (key.UP, key.DOWN, key.LEFT, key.RIGHT):
            if symbol == key.UP:
                self.inventory.scroll_by(-1)
            elif symbol == key.DOWN:
                self.inventory.scroll_by(1)
            else:
                self.inventory.cycle_tab(-1 if symbol == key.LEFT else 1, self.gamemode)
            return
        if symbol == key.E and self.mode == "book":
            self._close_book()
            return
        if self.mode == "book" and symbol in (key.LEFT, key.RIGHT, key.A, key.D):
            self.book_view.turn(-1 if symbol in (key.LEFT, key.A) else 1)
            return
        if symbol == key.E and self.mode in ("play", "inventory"):
            self._set_inventory(self.mode != "inventory")
            return
        if symbol == key.F5 and self.mode in ("play", "inventory", "pause"):
            self._cycle_view()
            return
        if symbol == key.Q and self.mode == "play" and not self.chat.open:
            self._drop_held_item()
            return
        number = {
            key._1: 0,
            key._2: 1,
            key._3: 2,
            key._4: 3,
            key._5: 4,
            key._6: 5,
            key._7: 6,
            key._8: 7,
            key._9: 8,
        }
        if symbol in number and self.mode in ("play", "inventory"):
            self.selected = number[symbol]
            return
        if self.mode != "play":
            return
        self.keys.add(symbol)

    def _layout_arcana_label(self, fw, fh, scale):
        if self.gamemode != "survival" or self.player is None:
            return []
        arcana = getattr(self.player, "arcana", None)
        cap = getattr(self.player, "max_arcana", None)
        if arcana is None or cap is None:
            return []
        scale = max(float(scale), 0.001)
        y = (28 + 50 + 10 + 18 + 8 + 4) / scale
        return [
            LabelSpec(
                f"Arcana {float(arcana):.0f} / {float(cap):.0f}",
                (fw / 2) / scale,
                y,
                size=12,
                anchor_x="center",
                anchor_y="bottom",
                color=(214, 190, 245, 255),
                bold=True,
            )
        ]

    def _layout_effect_labels(self, effects, fw, fh, scale):
        if not effects:
            return []
        size = 16
        x = (16 + size + 6) / max(scale, 0.001)
        y0 = (28 + 50 + 36) / max(scale, 0.001)
        step = (size + 6) / max(scale, 0.001)
        roman = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII")
        specs = []
        for index, effect in enumerate(effects):
            amp = int(effect.get("amplifier") or 0)
            intensity = roman[min(max(amp, 0), 7)]
            seconds = max(0, int(math.ceil(float(effect.get("duration") or 0.0))))
            if seconds >= 60:
                time_text = f"{seconds // 60}:{seconds % 60:02d}"
            else:
                time_text = f"{seconds}s"
            name = effect.get("name") or str(effect.get("id") or "Effect")
            text = f"{name} {intensity}  {time_text}"
            specs.append(
                LabelSpec(
                    text,
                    x,
                    y0 + index * step + (size / 2) / max(scale, 0.001),
                    size=12,
                    anchor_x="left",
                    anchor_y="center",
                    color=(244, 240, 230, 255),
                    bold=True,
                )
            )
        return specs

    def _hotbar_counts(self, scale):
        slot = 50 / scale
        gap = 8 / scale
        total = HOTBAR_SLOTS * slot + (HOTBAR_SLOTS - 1) * gap
        x = (self.width - total) / 2
        y = 28 / scale
        specs = []
        for index, slot_stack in enumerate(self.hotbar):
            count = stack_count(slot_stack)
            if count <= 1:
                continue
            sx = x + index * (slot + gap)
            specs.append(LabelSpec(str(count), sx + slot - 6, y + 4, 12, "right", "bottom"))
        return specs

    def _inventory_frame(self):
        frame = self.inventory.layout(
            self.width,
            self.height,
            self.hotbar,
            self.selected,
            self._mouse,
            self.storage,
            self.craft,
            gamemode=self.gamemode,
            container_type=self.inventory.container_type,
            furnace=self.inventory.furnace,
            chest=self.inventory.chest,
        )
        hover = self.menu.hit_test(frame, *self._mouse)
        if hover != self.inventory.hover:
            self.inventory.hover = hover
            frame = self.inventory.layout(
                self.width,
                self.height,
                self.hotbar,
                self.selected,
                self._mouse,
                self.storage,
                self.craft,
                gamemode=self.gamemode,
                container_type=self.inventory.container_type,
                furnace=self.inventory.furnace,
                chest=self.inventory.chest,
            )
        return frame

    def _capture_furnace_slots(self):
        if (
            self.network_client is not None
            and getattr(self.inventory, "container_type", None) == "furnace"
            and self.inventory.furnace is not None
        ):
            f = self.inventory.furnace
            from server.stacks import stack_count, stack_id
            return {
                "input": (stack_id(f.input), stack_count(f.input)),
                "fuel": (stack_id(f.fuel), stack_count(f.fuel)),
                "output": (stack_id(f.output), stack_count(f.output)),
            }
        return None

    def _sync_furnace_changes(self, prev_slots):
        if (
            prev_slots is not None
            and self.network_client is not None
            and getattr(self.inventory, "container_type", None) == "furnace"
            and self.inventory.furnace is not None
        ):
            f = self.inventory.furnace
            from server.stacks import stack_count, stack_id
            changed = {}
            if (stack_id(f.input), stack_count(f.input)) != prev_slots.get("input"):
                changed["input"] = f.input
            if (stack_id(f.fuel), stack_count(f.fuel)) != prev_slots.get("fuel"):
                changed["fuel"] = f.fuel
            if (stack_id(f.output), stack_count(f.output)) != prev_slots.get("output"):
                changed["output"] = f.output
            if changed:
                self.network_client.send_furnace_update_slots(f.x, f.y, f.z, changed)

    def _capture_chest_slots(self):
        if (
            self.network_client is not None
            and getattr(self.inventory, "container_type", None) == "chest"
            and self.inventory.chest is not None
        ):
            from server.stacks import stack_count, stack_id

            return [(stack_id(s), stack_count(s)) for s in self.inventory.chest.slots]
        return None

    def _sync_chest_changes(self, prev_slots):
        if (
            prev_slots is not None
            and self.network_client is not None
            and getattr(self.inventory, "container_type", None) == "chest"
            and self.inventory.chest is not None
        ):
            from server.stacks import stack_count, stack_id

            chest = self.inventory.chest
            changed = {}
            for i, stack in enumerate(chest.slots):
                cur = (stack_id(stack), stack_count(stack))
                prev = prev_slots[i] if i < len(prev_slots) else ("", 0)
                if cur != prev:
                    changed[str(i)] = stack
            if changed:
                self.network_client.send_chest_update_slots(chest.x, chest.y, chest.z, changed)

    def _set_inventory(self, opened, container_type="player", furnace_pos=None, container_block=None, catalyst_count=0, chest_pos=None):
        if self.chat.open:
            self.chat.close_chat()
        if not opened:
            if (
                self.network_client is not None
                and getattr(self.inventory, "container_type", None) == "furnace"
                and self.inventory.furnace is not None
            ):
                f = self.inventory.furnace
                self.network_client.send_furnace_close(f.x, f.y, f.z)
            if (
                self.network_client is not None
                and getattr(self.inventory, "container_type", None) == "chest"
                and self.inventory.chest is not None
            ):
                c = self.inventory.chest
                self.network_client.send_chest_close(c.x, c.y, c.z)
            player_pos = tuple(self.player.pos) if self.player and getattr(self.player, "pos", None) is not None else None
            self.inventory.dismiss_container(self.hotbar, self.storage, self.world, player_pos)
            self.inventory.dismiss_held(self.hotbar, self.storage, self.craft)
        self.keys.clear()
        if self.player is not None:
            self._apply_input()
        if opened:
            self.inventory.container_type = container_type
            self.inventory.container_block = container_block
            if container_type == "crafting_table":
                player_pos = tuple(self.player.pos) if self.player and getattr(self.player, "pos", None) is not None else None
                self.inventory.set_catalyst_count(catalyst_count, self.hotbar, self.storage, self.world, player_pos)
            else:
                self.inventory.set_catalyst_count(0, self.hotbar, self.storage)
            if container_type == "furnace" and furnace_pos is not None and self.world is not None:
                self.inventory.furnace = self.world.get_or_create_furnace(*furnace_pos, block_id=container_block)
                if self.network_client is not None:
                    self.network_client.send_furnace_open(furnace_pos[0], furnace_pos[1], furnace_pos[2])
            else:
                self.inventory.furnace = None
            if container_type == "chest" and chest_pos is not None and self.world is not None:
                chests = getattr(self.world, "chests", None)
                self.inventory.chest = chests.get_or_create(*chest_pos, block_id=container_block) if chests is not None else None
                if self.network_client is not None:
                    self.network_client.send_chest_open(chest_pos[0], chest_pos[1], chest_pos[2])
            else:
                self.inventory.chest = None
            self.mode = "inventory"
            self.set_exclusive_mouse(False)
            return
        self.mode = "play"
        if not self._smoke:
            self.set_exclusive_mouse(True)

    def _toggle_door(self, x, y, z):
        from server.blocks import get_door_block, get_door_info, get_door_relative_offsets
        block_id = self.world.get_block(x, y, z)
        info = get_door_info(block_id)
        if info is None:
            return
        base_id = info["base_id"]
        facing = info["facing"]
        hinge = info.get("hinge", "left")
        new_open = not info["open"]
        if info["half"] == "lower":
            lower_y = y
            upper_y = y + 1
        else:
            lower_y = y - 1
            upper_y = y

        lower_block = self.world.get_block(x, lower_y, z)
        upper_block = self.world.get_block(x, upper_y, z)
        lower_info = get_door_info(lower_block)
        upper_info = get_door_info(upper_block)

        new_lower = get_door_block(base_id, "lower", facing, new_open, hinge=hinge)
        new_upper = get_door_block(base_id, "upper", facing, new_open, hinge=hinge)

        changed = []
        if lower_info is not None and lower_info["base_id"] == base_id:
            if self.network_client is not None:
                self.network_client.send_set_block(x, lower_y, z, new_lower)
            if self.world.set_block(x, lower_y, z, new_lower):
                changed.append((x, lower_y, z))

        if upper_info is not None and upper_info["base_id"] == base_id:
            if self.network_client is not None:
                self.network_client.send_set_block(x, upper_y, z, new_upper)
            if self.world.set_block(x, upper_y, z, new_upper):
                changed.append((x, upper_y, z))

        # Check for adjacent double door partner
        (left_dx, left_dz), (right_dx, right_dz) = get_door_relative_offsets(facing)
        partner_dx, partner_dz = (right_dx, right_dz) if hinge == "left" else (left_dx, left_dz)
        px, pz = x + partner_dx, z + partner_dz
        p_lower_block = self.world.get_block(px, lower_y, pz)
        p_info = get_door_info(p_lower_block)
        if (
            p_info is not None
            and p_info["base_id"] == base_id
            and p_info["facing"] == facing
            and p_info.get("hinge", "left") != hinge
        ):
            p_hinge = p_info.get("hinge", "left")
            p_new_lower = get_door_block(base_id, "lower", facing, new_open, hinge=p_hinge)
            p_new_upper = get_door_block(base_id, "upper", facing, new_open, hinge=p_hinge)
            if self.network_client is not None:
                self.network_client.send_set_block(px, lower_y, pz, p_new_lower)
                self.network_client.send_set_block(px, upper_y, pz, p_new_upper)
            if self.world.set_block(px, lower_y, pz, p_new_lower):
                changed.append((px, lower_y, pz))
            if self.world.set_block(px, upper_y, pz, p_new_upper):
                changed.append((px, upper_y, pz))

        if changed:
            self._upload_block_changes(changed)

        if getattr(self, "sound_manager", None):
            self.sound_manager.play_walk_sound("planks")

    def _toggle_trapdoor(self, x, y, z):
        from server.blocks import get_trapdoor_block, get_trapdoor_info
        block_id = self.world.get_block(x, y, z)
        info = get_trapdoor_info(block_id)
        if info is None:
            return
        base_id = info["base_id"]
        half = info["half"]
        facing = info["facing"]
        new_open = not info["open"]
        new_block = get_trapdoor_block(base_id, half, facing, new_open)
        if self.network_client is not None:
            self.network_client.send_set_block(x, y, z, new_block)
        if self.world.set_block(x, y, z, new_block):
            self._upload_block_change(x, y, z)
        if getattr(self, "sound_manager", None):
            self.sound_manager.play_walk_sound("planks")

    def _toggle_fence_gate(self, x, y, z):
        from server.blocks import get_fence_gate_block, get_fence_gate_info
        block_id = self.world.get_block(x, y, z)
        info = get_fence_gate_info(block_id)
        if info is None:
            return
        base_id = info["base_id"]
        new_open = not info["open"]
        if new_open:
            if self.player is not None:
                pl_x, _, pl_z = self.player.pos
                if info["facing"] in ("north", "south"):
                    new_facing = "north" if pl_z > z + 0.5 else "south"
                else:
                    new_facing = "west" if pl_x > x + 0.5 else "east"
            else:
                new_facing = info["facing"]
        else:
            new_facing = info["facing"]

        new_block = get_fence_gate_block(base_id, new_facing, new_open)
        if self.network_client is not None:
            self.network_client.send_set_block(x, y, z, new_block)
        if self.world.set_block(x, y, z, new_block):
            self._upload_block_change(x, y, z)
        if getattr(self, "sound_manager", None):
            self.sound_manager.play_walk_sound("planks")

    def _update_bow_draw(self, dt):
        if not getattr(self, "_bow_drawing", False):
            self._sync_bow_pose()
            return
        if self.mode != "play":
            self._bow_drawing = False
            self._bow_draw = 0.0
            self._sync_bow_pose()
            return
        held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
        from server.ranged import BOWS

        if held_id not in BOWS:
            self._bow_drawing = False
            self._bow_draw = 0.0
            self._sync_bow_pose()
            return
        self._bow_draw += dt
        self._sync_bow_pose()

    def _sync_bow_pose(self):
        """Publish draw progress so the viewmodel, and other players, can pull the bow back."""
        pull = 0.0
        nock = ""
        if getattr(self, "_bow_drawing", False) and self.player is not None and self.mode == "play":
            held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
            from server.ranged import ARROWS, BOWS

            bow = BOWS.get(held_id)
            if bow is not None:
                pull = min(1.0, self._bow_draw / bow.draw_time) if bow.draw_time else 1.0
                nock = self._find_arrow() or ""
                if not nock and self.gamemode == "creative" and ARROWS:
                    nock = "arrow" if "arrow" in ARROWS else next(iter(ARROWS))
        if self.player is not None:
            self.player.bow_pull = pull
            self.player.nocked_arrow = nock

    def _begin_bow_draw(self):
        """Start drawing when the held item is a bow. Swallow the click either way."""
        if self.player is None or self.world is None or self.mode != "play":
            return False
        held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
        from server.ranged import BOWS

        if held_id not in BOWS:
            return False
        if self.gamemode != "creative" and self._find_arrow() is None:
            return True
        self._bow_drawing = True
        return True

    def _find_arrow(self):
        from server.ranged import ARROWS

        for group in (self.hotbar, getattr(self, "storage", ()) or ()):
            for slot in group:
                item_id = stack_id(slot)
                if item_id in ARROWS and stack_count(slot) > 0:
                    return item_id
        return None

    def _consume_arrow(self, arrow_id):
        if self.gamemode == "creative":
            return True
        for group in (self.hotbar, getattr(self, "storage", ()) or ()):
            for index, slot in enumerate(group):
                if stack_id(slot) != arrow_id or stack_count(slot) <= 0:
                    continue
                count = stack_count(slot)
                if count <= 1:
                    group[index] = empty_stack()
                else:
                    group[index] = make_stack(arrow_id, count - 1, damage=stack_damage(slot))
                return True
        return False

    def _release_bow(self):
        drawing = getattr(self, "_bow_drawing", False)
        draw = getattr(self, "_bow_draw", 0.0)
        self._bow_drawing = False
        self._bow_draw = 0.0
        self._sync_bow_pose()
        if not drawing or self.mode != "play" or self.player is None or self.world is None:
            return False
        held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
        from server.ranged import ARROWS, BOWS, MIN_POWER, aim_direction, fire_arrow, shot_origin

        bow = BOWS.get(held_id)
        if bow is None:
            return False
        power = min(1.0, draw / bow.draw_time) if bow.draw_time else 1.0
        if power < MIN_POWER:
            return False
        arrow_id = self._find_arrow()
        if arrow_id is None:
            if self.gamemode != "creative" or not ARROWS:
                return False
            arrow_id = "arrow" if "arrow" in ARROWS else next(iter(ARROWS))
        if not self._consume_arrow(arrow_id):
            return False
        self._use_held_tool(1)
        direction = aim_direction(bow, power, look_direction(self.player.yaw, self.player.pitch))
        if self.network_client is not None:
            self.network_client.send_shoot(direction, power, held_id, arrow_id)
            return True
        origin = shot_origin(self.player.pos, self.player.eye, direction)
        fire_arrow(
            self.world,
            bow,
            ARROWS[arrow_id],
            origin,
            direction,
            power,
            owner=str(getattr(self.player, "uuid", "") or ""),
        )
        return True

    def _book_frame(self):
        frame = self.book_view.layout(self.width, self.height)
        hover = self.menu.hit_test(frame, *self._mouse)
        if hover != self.book_view.hover:
            self.book_view.hover = hover
            frame = self.book_view.layout(self.width, self.height)
        return frame

    def _open_held_book(self):
        if self.player is None or self.selected >= len(self.hotbar):
            return False
        item = ITEMS.get(stack_id(self.hotbar[self.selected]))
        book_id = getattr(item, "book", None) if item is not None else None
        if not book_id:
            return False
        self.book_view.open(book_id)
        self.mode = "book"
        self._mouse_held_left = False
        self._reset_breaking()
        self.keys.clear()
        inp = self.player.input
        inp.forward = False
        inp.back = False
        inp.left = False
        inp.right = False
        inp.jump = False
        inp.sprint = False
        inp.sneak = False
        inp.down = False
        if not self._smoke:
            self.set_exclusive_mouse(False)
        return True

    def _close_book(self):
        if self.mode != "book":
            return
        self.mode = "play"
        self.keys.clear()
        if not self._smoke:
            self.set_exclusive_mouse(True)

    def _talk_hover(self):
        if not getattr(self.talk, "open", False):
            return None
        mouse_pos = getattr(self, "_mouse", None)
        if not mouse_pos:
            return None
        return self.talk.hit(mouse_pos[0], mouse_pos[1])

    def _open_talk(self, state):
        self.talk.open_talk(state)
        self.keys.clear()
        if not self._smoke:
            self.set_exclusive_mouse(False)

    def _close_talk(self):
        self.talk.close()
        if self.player is not None:
            self.player.talking_to = ""
        if not self._smoke:
            self.set_exclusive_mouse(True)

    def _on_talk_click(self, x, y):
        action = self.talk.hit(x, y)
        if not action:
            return
        if action == "bye":
            self._close_talk()
            return
        label = next((text for key, text in self.talk.options if key == action), "")
        if label:
            self._submit_chat(label)

    def _on_book_click(self, x, y):
        action = self.menu.hit_test(self._book_frame(), x, y)
        if action == "book:prev":
            self.book_view.turn(-1)
        elif action == "book:next":
            self.book_view.turn(1)
        elif action == "book:close":
            self._close_book()

    def _on_right_click(self, modifiers=0):
        if self.player is not None and self.player.is_bound():
            return
        if self._begin_bow_draw():
            return
        if self._open_held_book():
            return
        if self._handle_mob_interaction():
            return
        self._aim()
        hit = self.target
        if hit is not None:
            is_shift = bool(modifiers & key.MOD_SHIFT) if hasattr(key, "MOD_SHIFT") else False
            target_block = self.world.get_block(hit["x"], hit["y"], hit["z"])
            from server.blocks import is_door, is_fence_gate, is_trapdoor
            if is_door(target_block):
                held_slot = self.hotbar[self.selected] if self.selected < len(self.hotbar) else empty_stack()
                held_id = stack_id(held_slot)
                if not is_shift or not held_id:
                    self._toggle_door(hit["x"], hit["y"], hit["z"])
                    return

            if is_trapdoor(target_block):
                held_slot = self.hotbar[self.selected] if self.selected < len(self.hotbar) else empty_stack()
                held_id = stack_id(held_slot)
                if not is_shift or not held_id:
                    self._toggle_trapdoor(hit["x"], hit["y"], hit["z"])
                    return

            if is_fence_gate(target_block):
                held_slot = self.hotbar[self.selected] if self.selected < len(self.hotbar) else empty_stack()
                held_id = stack_id(held_slot)
                if not is_shift or not held_id:
                    self._toggle_fence_gate(hit["x"], hit["y"], hit["z"])
                    return

            from server.structure_markers import is_marker_block

            if is_marker_block(target_block):
                from server.structure_commands import use_structure_block

                message = use_structure_block(self.world, hit["x"], hit["y"], hit["z"], cycle=is_shift)
                if message:
                    self.chat.add_message(message, sender="")
                return

            if not is_shift and self._handle_bush_harvest(hit):
                return
            if not is_shift and self._handle_cocoon_interaction(hit):
                return

            if not is_shift and self.world is not None:
                from server.sub_cell import is_sub_cell
                target_block = self.world.get_block(hit["x"], hit["y"], hit["z"])
                furnace_pos = (hit["x"], hit["y"], hit["z"])
                if target_block == "sub_cell" or is_sub_cell(target_block):
                    sub = self.world.get_sub_cell(hit["x"], hit["y"], hit["z"])
                    if sub is not None:
                        octant = hit.get("octant", (0, 0, 0))
                        mat = sub.get_octant(*octant)
                        if not mat:
                            for o in sub.octants:
                                if o:
                                    mat = o
                                    break
                        if mat:
                            target_block = mat
                            # If this sub-cell is part of an offset pair, canonicalize furnace_pos
                            ox, oy, oz = octant
                            hx, hy, hz = hit["x"], hit["y"], hit["z"]
                            if all(sub.get_octant(cx, cy, oz) == mat for cx in (0, 1) for cy in (0, 1)):
                                adj_z = hz + (1 if oz == 1 else -1)
                                adj_sub = self.world.get_sub_cell(hx, hy, adj_z)
                                target_oz = 0 if oz == 1 else 1
                                if adj_sub is not None and all(adj_sub.get_octant(cx, cy, target_oz) == mat for cx in (0, 1) for cy in (0, 1)):
                                    furnace_pos = min((hx, hy, hz), (hx, hy, adj_z))
                            elif all(sub.get_octant(ox, cy, cz) == mat for cy in (0, 1) for cz in (0, 1)):
                                adj_x = hx + (1 if ox == 1 else -1)
                                adj_sub = self.world.get_sub_cell(adj_x, hy, hz)
                                target_ox = 0 if ox == 1 else 1
                                if adj_sub is not None and all(adj_sub.get_octant(target_ox, cy, cz) == mat for cy in (0, 1) for cz in (0, 1)):
                                    furnace_pos = min((hx, hy, hz), (adj_x, hy, hz))
                            elif all(sub.get_octant(cx, oy, cz) == mat for cx in (0, 1) for cz in (0, 1)):
                                adj_y = hy + (1 if oy == 1 else -1)
                                adj_sub = self.world.get_sub_cell(hx, adj_y, hz)
                                target_oy = 0 if oy == 1 else 1
                                if adj_sub is not None and all(adj_sub.get_octant(cx, target_oy, cz) == mat for cx in (0, 1) for cz in (0, 1)):
                                    furnace_pos = min((hx, hy, hz), (hx, adj_y, hz))

                target_obj = BLOCKS.get(target_block)
                station = getattr(target_obj, "station", None)
                base = getattr(target_obj, "base_id", target_block) if target_obj else target_block
                if station == "crafting_table" or base == "crafting_table":
                    from server.crafting import paired_catalyst_count

                    catalysts = paired_catalyst_count(self.world, hit["x"], hit["y"], hit["z"])
                    self._set_inventory(
                        True,
                        container_type="crafting_table",
                        container_block=target_block,
                        catalyst_count=catalysts,
                    )
                    return
                if station == "stonecutter" or base == "stonecutter":
                    self._set_inventory(True, container_type="stonecutter", container_block=target_block)
                    return
                if station == "mortar" or base == "mortar_and_pestle":
                    if self._handle_mortar(hit, modifiers):
                        return
                if station == "furnace" or base == "furnace":
                    self._set_inventory(True, container_type="furnace", furnace_pos=furnace_pos, container_block=target_block)
                    return
                from server.chest import is_chest_block

                if is_chest_block(target_obj) or is_chest_block(target_block):
                    self._set_inventory(
                        True,
                        container_type="chest",
                        chest_pos=(hit["x"], hit["y"], hit["z"]),
                        container_block=target_block,
                    )
                    return

        if self._handle_mortar(hit, modifiers):
            return

        if self._handle_bottle_use():
            return

        if self._handle_bucket_interaction():
            return

        if self._handle_pit_kiln(hit, modifiers):
            return

        if self._handle_portal_igniter(hit):
            return

        if self._handle_igniter(hit):
            return

        if self._handle_block_hit_interaction(hit):
            return

        if self._handle_food_interaction():
            return

        if self._handle_tool_interaction(hit):
            return

        self._place_block()

    def _handle_mob_interaction(self):
        if getattr(self, "player", None) is None or getattr(self, "world", None) is None:
            return False
        ex, ey, ez = self.player.pos
        ey += self.player.eye
        fx, fy, fz = look_direction(self.player.yaw, self.player.pitch)
        hit_mob = self.world.raycast_entity(ex, ey, ez, fx, fy, fz, max_dist=3.5)
        if hit_mob is None or not getattr(hit_mob, "alive", True):
            return False

        held_slot = self.hotbar[self.selected] if self.selected < len(self.hotbar) else empty_stack()
        held_id = stack_id(held_slot)

        if getattr(hit_mob, "mob_type", "") == "cow" and hasattr(hit_mob, "milk"):
            filled = hit_mob.milk(held_id)
            if filled:
                self._swap_held_for(filled)
                if self.network_client is not None:
                    self.network_client.send_interact_mob(hit_mob.id, held_id)
                return True
            from server.fluid import is_empty_bucket

            if is_empty_bucket(held_id):
                return True

        if getattr(hit_mob, "mob_type", "") == "sheep":
            if held_id == "shears":
                if getattr(hit_mob, "sheared", False):
                    return True
                if self.network_client is not None:
                    self.network_client.send_interact_mob(hit_mob.id, held_id)
                else:
                    hit_mob.shear(world=self.world)
                return True
            if hasattr(hit_mob, "dye") and held_id.endswith("_dye"):
                if self.network_client is not None:
                    if hit_mob.dye(held_id):
                        self.network_client.send_interact_mob(hit_mob.id, held_id)
                        if self.gamemode != "creative":
                            cnt = stack_count(held_slot)
                            if cnt <= 1:
                                self.hotbar[self.selected] = empty_stack()
                            else:
                                self.hotbar[self.selected] = make_stack(held_id, cnt - 1)
                    return True
                else:
                    if hit_mob.dye(held_id):
                        if self.gamemode != "creative":
                            cnt = stack_count(held_slot)
                            if cnt <= 1:
                                self.hotbar[self.selected] = empty_stack()
                            else:
                                self.hotbar[self.selected] = make_stack(held_id, cnt - 1)
                    return True

        if hasattr(hit_mob, "accepts_food") and hit_mob.accepts_food(held_id):
            return self._feed_mob(hit_mob, held_id)
        from server.silkin import SILKIN_COLOR, begin_talk, is_silkin

        if is_silkin(hit_mob):
            if self.network_client is not None:
                self.network_client.send_interact_mob(hit_mob.id, held_id)
            else:
                line = begin_talk(hit_mob, self.player)
                if line:
                    from server.silkin import talk_state

                    self._open_talk(talk_state(hit_mob, self.player, line))
            return True
        return False

    def _feed_mob(self, mob, item_id):
        result = mob.feed(item_id) if hasattr(mob, "feed") else ""
        if result and self.network_client is not None:
            self.network_client.send_interact_mob(mob.id, item_id)
        if result and self.gamemode != "creative":
            slot = self.hotbar[self.selected]
            count = stack_count(slot)
            if count <= 1:
                self.hotbar[self.selected] = empty_stack()
            else:
                self.hotbar[self.selected] = make_stack(item_id, count - 1)
        return True

    def _swap_held_for(self, filled_id):
        """Replace one of the held stack with filled_id. Extra results go into the inventory."""
        held_slot = self.hotbar[self.selected]
        held_id = stack_id(held_slot)
        if self.gamemode == "creative":
            self.hotbar[self.selected] = make_stack(filled_id, 1)
            return
        cnt = stack_count(held_slot)
        if cnt <= 1:
            self.hotbar[self.selected] = make_stack(filled_id, 1)
            return
        self.hotbar[self.selected] = make_stack(held_id, cnt - 1)
        leftover = add_to_inventory([self.hotbar, self.storage], filled_id, 1)
        if leftover > 0 and self.player is not None:
            self._spawn_loose_item(filled_id, leftover, list(self.player.pos), pickup_delay=0.2)

    def _handle_bush_harvest(self, hit):
        """Right-click a fruiting bush to pick it and leave the plant growing."""
        if hit is None or self.world is None or not hasattr(self.world, "harvest_bush"):
            return False
        drops = self.world.harvest_bush(hit["x"], hit["y"], hit["z"])
        if not drops:
            return False
        self._upload_block_change(hit["x"], hit["y"], hit["z"])
        return True

    def _handle_cocoon_interaction(self, hit):
        if hit is None or self.player is None or self.world is None:
            return False
        target = self.world.get_block(hit["x"], hit["y"], hit["z"])
        from server.blocks import is_cocoon_bed

        if not is_cocoon_bed(target):
            return False
        from server.silkin import enter_cocoon

        enter_cocoon(self.player, self.world, hit["x"], hit["y"], hit["z"])
        if self.network_client is not None:
            self.network_client.send_use_cocoon(hit["x"], hit["y"], hit["z"])
        self.chat.add_message("Spawn set. Jump or sneak to leave the cocoon.", sender="")
        if getattr(self, "_persist_world", None) is not None and self.network_client is None:
            self._persist_world()
        return True

    def _handle_block_hit_interaction(self, hit):
        if self.player is None or self.world is None or hit is None:
            return False
        if self.selected >= len(self.hotbar):
            return False
        held_slot = self.hotbar[self.selected]
        held_id = stack_id(held_slot)
        if not held_id:
            return False

        hx, hy, hz = hit["x"], hit["y"], hit["z"]
        from server.recipes import find_block_hit_recipe
        from server.sub_cell import is_sub_cell

        target_block = self.world.get_block(hx, hy, hz)
        if target_block == "sub_cell" or is_sub_cell(target_block):
            sub = self.world.get_sub_cell(hx, hy, hz)
            if sub is not None:
                octant = hit.get("octant", (0, 0, 0))
                mat = sub.get_octant(*octant)
                if not mat:
                    for o in sub.octants:
                        if o:
                            mat = o
                            break
                if mat:
                    target_block = mat
        recipe = find_block_hit_recipe(held_id, target_block)
        if recipe is None:
            return False

        if self.network_client is not None:
            self.network_client.send_hit_block(hx, hy, hz, held_id)
            if recipe.consume_item and self.gamemode != "creative":
                cnt = stack_count(held_slot)
                if cnt <= 1:
                    self.hotbar[self.selected] = empty_stack()
                else:
                    self.hotbar[self.selected] = make_stack(held_id, cnt - 1)
        else:
            triggered, drops, consume = self.world.hit_block_with_item(hx, hy, hz, held_id)
            if triggered:
                for drop_id, count in drops:
                    if count > 0:
                        vx = random.uniform(-0.8, 0.8)
                        vy = random.uniform(1.8, 3.2)
                        vz = random.uniform(-0.8, 0.8)
                        pos = [hx + 0.5 + hit["nx"] * 0.4, hy + 0.5 + hit["ny"] * 0.4, hz + 0.5 + hit["nz"] * 0.4]
                        self.world.spawn_item(drop_id, count=count, pos=pos, vel=[vx, vy, vz], pickup_delay=0.3)

                if consume and self.gamemode != "creative":
                    cnt = stack_count(held_slot)
                    if cnt <= 1:
                        self.hotbar[self.selected] = empty_stack()
                    else:
                        self.hotbar[self.selected] = make_stack(held_id, cnt - 1)
        return True

    def _handle_mortar(self, hit, modifiers=0):
        """Place ingredients into a mortar bowl, grind by right-clicking, or collect finished output."""
        if hit is None or self.world is None or getattr(self.world, "mortars", None) is None:
            return False
        hx, hy, hz = int(hit["x"]), int(hit["y"]), int(hit["z"])
        mortars = self.world.mortars
        if not mortars.is_mortar(hx, hy, hz):
            return False
        is_shift = bool(modifiers & key.MOD_SHIFT) if hasattr(key, "MOD_SHIFT") else False
        held_slot = self.hotbar[self.selected] if self.selected < len(self.hotbar) else empty_stack()
        held_id = stack_id(held_slot)
        creative = self.gamemode == "creative"

        # 1. If finished output is sitting in the bowl, take it
        if mortars.has_output(hx, hy, hz):
            stacks = mortars.take_output(hx, hy, hz)
            self._give_pit_stacks(stacks, hx, hy, hz)
            self._upload_block_change(hx, hy, hz)
            return True

        # 2. Shift-right-click pulls the last added ingredient back out of the bowl
        if is_shift:
            mortar = mortars.mortar_at(hx, hy, hz)
            if mortar is not None and not mortar.is_empty():
                popped = mortars.pop_item(hx, hy, hz)
                if stack_id(popped):
                    self._give_pit_stacks([popped], hx, hy, hz)
                    self._upload_block_change(hx, hy, hz)
                return True
            return False

        # 3. Try adding one item from the player's hand into the bowl
        if held_id and stack_count(held_slot) > 0:
            if mortars.add_item(hx, hy, hz, held_id, damage=stack_damage(held_slot)):
                if not creative:
                    left = stack_count(held_slot) - 1
                    if left > 0:
                        self.hotbar[self.selected] = make_stack(held_id, left, damage=stack_damage(held_slot))
                    else:
                        self.hotbar[self.selected] = empty_stack()
                self._upload_block_change(hx, hy, hz)
                return True

        # 4. Otherwise right-clicking grinds the contents in the bowl
        if mortars.can_grind(hx, hy, hz):
            status = mortars.grind(hx, hy, hz)
            if status:
                self._upload_block_change(hx, hy, hz)
                return True

        return True

    def _handle_pit_kiln(self, hit, modifiers=0):
        """Fill a one-block hole, light it, or take the finished stack."""
        if hit is None or self.world is None or getattr(self.world, "pit_kilns", None) is None:
            return False
        is_shift = bool(modifiers & key.MOD_SHIFT) if hasattr(key, "MOD_SHIFT") else False
        if is_shift:
            return False
        from server.pit_kiln import pit_cell, spend_igniter

        cell = pit_cell(
            self.world,
            hit["x"],
            hit["y"],
            hit["z"],
            hit.get("nx", 0),
            hit.get("ny", 0),
            hit.get("nz", 0),
        )
        if cell is None:
            return False
        kilns = self.world.pit_kilns
        held_slot = self.hotbar[self.selected] if self.selected < len(self.hotbar) else empty_stack()
        held_id = stack_id(held_slot)
        creative = self.gamemode == "creative"
        if kilns.has_output(*cell):
            stacks = kilns.take(*cell)
            self._give_pit_stacks(stacks, *cell)
            self._upload_block_change(*cell)
            self._upload_block_change(cell[0], cell[1] + 1, cell[2])
            return True
        if held_id and kilns.can_light(*cell, held_id):
            if kilns.ignite(*cell, held_id):
                if not creative:
                    self.hotbar[self.selected] = spend_igniter(held_slot)
                self._upload_block_change(*cell)
                self._upload_block_change(cell[0], cell[1] + 1, cell[2])
                return True
        accepted = kilns.add(*cell, held_id, stack_count(held_slot)) if held_id else 0
        if accepted:
            if not creative:
                left = stack_count(held_slot) - accepted
                if left > 0:
                    self.hotbar[self.selected] = make_stack(held_id, left, damage=stack_damage(held_slot))
                else:
                    self.hotbar[self.selected] = empty_stack()
            self._upload_block_change(*cell)
            return True
        if self.world.get_block(*cell) == kilns.block_id:
            return True
        return False

    def _give_pit_stacks(self, stacks, x, y, z):
        for stack in stacks:
            item_id = stack_id(stack)
            count = stack_count(stack)
            if not item_id or count <= 0:
                continue
            leftover = add_to_inventory(
                [self.hotbar, self.storage],
                item_id,
                count,
                damage=stack_damage(stack),
            )
            if leftover:
                self._spawn_loose_item(
                    item_id,
                    leftover,
                    [x + 0.5, y + 0.6, z + 0.5],
                    [0.0, 2.0, 0.0],
                    pickup_delay=0.2,
                )

    def _handle_portal_igniter(self, hit):
        """Light a finished skylands portal frame."""
        if hit is None or self.world is None or self.selected >= len(self.hotbar):
            return False
        held_slot = self.hotbar[self.selected]
        held_id = stack_id(held_slot)
        from server.portal import IGNITER_ITEM, light_portal

        if held_id != IGNITER_ITEM:
            return False
        changed = light_portal(self.world, hit["x"], hit["y"], hit["z"])
        if not changed:
            return True
        for x, y, z, block in changed:
            if self.network_client is not None:
                self.network_client.send_set_block(x, y, z, block)
            self._upload_block_change(x, y, z)
        if self.gamemode != "creative":
            from server.stacks import damage_tool

            self.hotbar[self.selected] = damage_tool(held_slot)
        return True

    def _handle_igniter(self, hit):
        """Flint and steel, sulfuric steel, and fire sticks light the face they click."""
        if hit is None or self.world is None or self.selected >= len(self.hotbar):
            return False
        held_slot = self.hotbar[self.selected]
        held_id = stack_id(held_slot)
        if not held_id:
            return False
        from server.pit_kiln import igniter_spec, light_face, spend_igniter

        if igniter_spec(held_id) is None:
            return False
        placed = light_face(
            self.world,
            hit["x"],
            hit["y"],
            hit["z"],
            hit.get("nx", 0),
            hit.get("ny", 0),
            hit.get("nz", 0),
            held_id,
        )
        if placed is None:
            return False
        x, y, z, kind = placed
        if self.network_client is not None:
            self.network_client.send_set_block(x, y, z, kind)
        if self.gamemode != "creative":
            self.hotbar[self.selected] = spend_igniter(held_slot)
        self._upload_block_change(x, y, z)
        return True

    def _handle_tool_interaction(self, hit):
        """Apply an asset-defined tool right-click to the targeted block."""
        if hit is None or self.world is None or self.player is None:
            return False
        if self.selected >= len(self.hotbar):
            return False
        held_id = stack_id(self.hotbar[self.selected])
        if not held_id:
            return False
        from server.interactions import tool_interaction_at

        found = tool_interaction_at(self.world, ITEMS.get(held_id), hit["x"], hit["y"], hit["z"])
        if found is None:
            return False
        x, y, z, interaction = found
        if self.network_client is not None:
            self.network_client.send_set_block(x, y, z, interaction.result)
        if not self.world.set_block(x, y, z, interaction.result):
            return False
        if interaction.damage:
            self._use_held_tool(interaction.damage)
        return True

    def _handle_food_interaction(self):
        """Eat the held food item, restoring health.

        Survival food restores health through the ``food`` value. In multiplayer
        the server is authoritative for health, so the client asks the server to
        feed via an ``eat_item`` packet and applies the resulting health update
        that arrives through the ``health`` packet. Item consumption is local,
        mirroring how block break/place consumption is handled.
        """
        if getattr(self, "player", None) is None or getattr(self, "world", None) is None:
            return False
        if self.gamemode != "survival":
            return False
        if self.selected >= len(self.hotbar):
            return False
        held_slot = self.hotbar[self.selected]
        held_id = stack_id(held_slot)
        held = ITEMS.get(held_id) if held_id else None
        if held is None or str(held.right) != "eat" or not held.food:
            return False
        if self.player.dead:
            return False
        always_edible = bool(getattr(held, "always_edible", False))
        if not always_edible and self.player.hunger >= self.player.max_hunger:
            return False

        if self.network_client is not None:
            self.network_client.send_eat_item(held_id)
        else:
            self.player.eat(held.food, getattr(held, "saturation", None))

        # Consume one unit of food.
        count = stack_count(held_slot)
        if count <= 1:
            self.hotbar[self.selected] = empty_stack()
        else:
            self.hotbar[self.selected] = make_stack(held_id, count - 1)
        return True

    def _handle_bottle_use(self):
        """Fill a glass bottle from a water source, drink a potion, or throw a splash bottle."""
        if getattr(self, "player", None) is None or getattr(self, "world", None) is None:
            return False
        if self.selected >= len(self.hotbar):
            return False
        held_slot = self.hotbar[self.selected]
        held_id = stack_id(held_slot)
        if not held_id:
            return False
        from server.fluid import (
            get_bottle_empty,
            get_bottle_fluid,
            get_filled_bottle,
            is_empty_bottle,
            is_filled_bottle,
            is_splash_bottle,
            get_fluid_type,
            is_water_source,
        )

        if is_empty_bottle(held_id) and not is_splash_bottle(held_id):
            fluid_hit = self.world.raycast(*self.eye, *self.forward, 6, fluids=True)
            if fluid_hit is not None:
                fx, fy, fz = fluid_hit["x"], fluid_hit["y"], fluid_hit["z"]
                target_block = self.world.get_block(fx, fy, fz)
                fluid_id = get_fluid_type(target_block)
                if fluid_id and is_water_source(target_block):
                    filled_id = get_filled_bottle(held_id, fluid_id)
                    if filled_id:
                        if self.gamemode != "creative":
                            self._swap_held_for(filled_id)
                        else:
                            self.hotbar[self.selected] = make_stack(filled_id, 1)
                        return True
            return False
        if is_filled_bottle(held_id):
            from server.potions import throw_potion

            if is_splash_bottle(held_id):
                direction = look_direction(self.player.yaw, self.player.pitch)
                origin = [
                    self.player.pos[0] + direction[0] * 0.4,
                    self.player.pos[1] + self.player.eye,
                    self.player.pos[2] + direction[2] * 0.4,
                ]
                throw_potion(self.world, origin, direction, held_id, owner=str(getattr(self.player, "uuid", "") or ""))
                if self.gamemode != "creative":
                    self._swap_held_for(get_bottle_empty(held_id) or "splash_bottle")
                return True
            fluid_id = get_bottle_fluid(held_id)
            empty_id = get_bottle_empty(held_id) or "glass_bottle"
            if fluid_id:
                self.player.drink_fluid(fluid_id)
                if self.network_client is not None:
                    self.network_client.send_drink(fluid_id)
                if self.gamemode != "creative":
                    self._swap_held_for(empty_id)
                return True
        return False

    def _handle_bucket_interaction(self):
        if getattr(self, "player", None) is None or getattr(self, "world", None) is None:
            return False
        if self.selected >= len(self.hotbar):
            return False
        held_slot = self.hotbar[self.selected]
        held_id = stack_id(held_slot)
        if not held_id:
            return False

        from server.fluid import (
            get_bucket_empty,
            get_bucket_fluid,
            get_filled_bucket,
            is_empty_bucket,
            is_filled_bucket,
            is_water,
            is_water_source,
            FLUIDS,
        )
        sneak = bool(getattr(self.player.input, "sneak", False))
        if sneak and is_filled_bucket(held_id):
            fluid_id = get_bucket_fluid(held_id)
            fluid_def = FLUIDS.get(fluid_id) if fluid_id else None
            if fluid_def is not None and (fluid_def.effects or fluid_def.drink_clears or str(fluid_id).endswith("_potion")):
                self.player.drink_fluid(fluid_id)
                if self.network_client is not None:
                    self.network_client.send_drink(fluid_id)
                if self.gamemode != "creative":
                    self._swap_held_for(get_bucket_empty(held_id) or "iron_bucket")
                return True

        # 1. Picking up fluid with an empty bucket
        if is_empty_bucket(held_id):
            fluid_hit = self.world.raycast(*self.eye, *self.forward, 6, fluids=True)
            if fluid_hit is not None:
                fx, fy, fz = fluid_hit["x"], fluid_hit["y"], fluid_hit["z"]
                target_block = self.world.get_block(fx, fy, fz)
                from server.blocks import (
                    get_slab_info,
                    get_unwaterlogged_vertical_slab,
                    get_vertical_slab_info,
                    is_waterlogged_slab,
                    is_waterlogged_vertical_slab,
                )
                from server.fluid import get_fluid_type, is_water_source

                if is_waterlogged_slab(target_block) and is_water_source(target_block):
                    s_info = get_slab_info(target_block)
                    unlogged_id = s_info["base_id"] if s_info["half"] == "bottom" else f"{s_info['base_id']}_top"
                    filled_id = get_filled_bucket(held_id, get_fluid_type(target_block) or "water")
                    if filled_id:
                        if self.network_client is not None:
                            self.network_client.send_set_block(fx, fy, fz, unlogged_id)
                        self.world.set_block(fx, fy, fz, unlogged_id)
                        self._upload_block_change(fx, fy, fz)

                        if self.gamemode == "creative":
                            self.hotbar[self.selected] = make_stack(filled_id, 1)
                        else:
                            cnt = stack_count(held_slot)
                            if cnt <= 1:
                                self.hotbar[self.selected] = make_stack(filled_id, 1)
                            else:
                                self.hotbar[self.selected] = make_stack(held_id, cnt - 1)
                                leftover = add_to_inventory([self.hotbar, self.storage], filled_id, 1)
                                if leftover > 0:
                                    self._spawn_loose_item(filled_id, leftover, list(self.player.pos), pickup_delay=0.5)
                        return True
                elif is_waterlogged_vertical_slab(target_block) and is_water_source(target_block):
                    unlogged_id = get_unwaterlogged_vertical_slab(target_block)
                    filled_id = get_filled_bucket(held_id, get_fluid_type(target_block) or "water")
                    if filled_id:
                        if self.network_client is not None:
                            self.network_client.send_set_block(fx, fy, fz, unlogged_id)
                        self.world.set_block(fx, fy, fz, unlogged_id)
                        self._upload_block_change(fx, fy, fz)

                        if self.gamemode == "creative":
                            self.hotbar[self.selected] = make_stack(filled_id, 1)
                        else:
                            cnt = stack_count(held_slot)
                            if cnt <= 1:
                                self.hotbar[self.selected] = make_stack(filled_id, 1)
                            else:
                                self.hotbar[self.selected] = make_stack(held_id, cnt - 1)
                                leftover = add_to_inventory([self.hotbar, self.storage], filled_id, 1)
                                if leftover > 0:
                                    self._spawn_loose_item(filled_id, leftover, list(self.player.pos), pickup_delay=0.5)
                        return True
                elif is_water_source(target_block):
                    filled_id = get_filled_bucket(held_id, get_fluid_type(target_block) or "water")
                    if filled_id:
                        if self.network_client is not None:
                            self.network_client.send_set_block(fx, fy, fz, AIR)
                        self.world.set_block(fx, fy, fz, AIR)
                        self._upload_block_change(fx, fy, fz)

                        if self.gamemode == "creative":
                            self.hotbar[self.selected] = make_stack(filled_id, 1)
                        else:
                            cnt = stack_count(held_slot)
                            if cnt <= 1:
                                self.hotbar[self.selected] = make_stack(filled_id, 1)
                            else:
                                self.hotbar[self.selected] = make_stack(held_id, cnt - 1)
                                leftover = add_to_inventory([self.hotbar, self.storage], filled_id, 1)
                                if leftover > 0:
                                    self._spawn_loose_item(filled_id, leftover, list(self.player.pos), pickup_delay=0.5)
                        return True
            return False

        # 2. Placing fluid from a filled bucket
        if is_filled_bucket(held_id):
            fluid_id = get_bucket_fluid(held_id)
            empty_id = get_bucket_empty(held_id)
            if not fluid_id:
                return False

            hit = self.world.raycast(*self.eye, *self.forward, 6, fluids=True)
            if hit is None:
                return False

            hx, hy, hz = hit["x"], hit["y"], hit["z"]
            cur_target = self.world.get_block(hx, hy, hz)
            from server.blocks import (
                get_fluidlogged_slab,
                get_fluidlogged_vertical_slab,
                get_slab_info,
                get_vertical_slab_info,
                is_slab,
                is_vertical_slab,
            )
            from server.fluid import is_water_source

            s_info = get_slab_info(cur_target)
            vs_info = get_vertical_slab_info(cur_target)
            if s_info is not None and not s_info["double"] and not is_water_source(cur_target):
                logged_id = get_fluidlogged_slab(s_info["base_id"], half=s_info["half"], level=8, fluid=fluid_id)
                if self.network_client is not None:
                    self.network_client.send_set_block(hx, hy, hz, logged_id)
                self.world.set_block(hx, hy, hz, logged_id)
                self._upload_block_change(hx, hy, hz)

                if self.gamemode != "creative":
                    cnt = stack_count(held_slot)
                    if cnt <= 1:
                        self.hotbar[self.selected] = make_stack(empty_id, 1)
                    else:
                        self.hotbar[self.selected] = make_stack(held_id, cnt - 1)
                        leftover = add_to_inventory([self.hotbar, self.storage], empty_id, 1)
                        if leftover > 0:
                            self._spawn_loose_item(empty_id, leftover, list(self.player.pos), pickup_delay=0.5)
                return True
            elif vs_info is not None and not is_water_source(cur_target):
                logged_id = get_fluidlogged_vertical_slab(cur_target, level=8, fluid=fluid_id)
                if logged_id:
                    if self.network_client is not None:
                        self.network_client.send_set_block(hx, hy, hz, logged_id)
                    self.world.set_block(hx, hy, hz, logged_id)
                    self._upload_block_change(hx, hy, hz)

                    if self.gamemode != "creative":
                        cnt = stack_count(held_slot)
                        if cnt <= 1:
                            self.hotbar[self.selected] = make_stack(empty_id, 1)
                        else:
                            self.hotbar[self.selected] = make_stack(held_id, cnt - 1)
                            leftover = add_to_inventory([self.hotbar, self.storage], empty_id, 1)
                            if leftover > 0:
                                self._spawn_loose_item(empty_id, leftover, list(self.player.pos), pickup_delay=0.5)
                    return True

            target_obj = BLOCKS.get(cur_target)
            is_plant_or_breakable = (
                target_obj is not None
                and not is_water(cur_target)
                and (
                    getattr(target_obj, "fluid_breakable", False)
                    or getattr(target_obj, "plant", False)
                    or getattr(target_obj, "requires_soil", False)
                )
            )
            if (is_water(cur_target) and not is_water_source(cur_target)) or is_plant_or_breakable:
                px, py, pz = hx, hy, hz
            else:
                px = hx + hit["nx"]
                py = hy + hit["ny"]
                pz = hz + hit["nz"]

            if py < 0 or py >= WORLD_HEIGHT:
                return False

            if self.world.is_solid(px, py, pz):
                return False

            if self.network_client is not None:
                self.network_client.send_set_block(px, py, pz, fluid_id)
            self.world.set_block(px, py, pz, fluid_id)
            self._upload_block_change(px, py, pz)

            if self.gamemode != "creative":
                cnt = stack_count(held_slot)
                if cnt <= 1:
                    self.hotbar[self.selected] = make_stack(empty_id, 1)
                else:
                    self.hotbar[self.selected] = make_stack(held_id, cnt - 1)
                    leftover = add_to_inventory([self.hotbar, self.storage], empty_id, 1)
                    if leftover > 0:
                        self._spawn_loose_item(empty_id, leftover, list(self.player.pos), pickup_delay=0.5)
            return True

        return False

    def _on_escape(self):
        self._mouse_held_left = False
        self._reset_breaking()
        if self.chat.open:
            self.chat.close_chat()
            if not self._smoke:
                self.set_exclusive_mouse(True)
            return
        if getattr(self.talk, "open", False):
            self._close_talk()
            return
        if self.mode == "book":
            self._close_book()
            return
        if self.mode == "inventory":
            self._set_inventory(False)
            return
        if self.mode == "play":
            self.mode = "pause"
            self.menu.screen = "pause"
            self.set_exclusive_mouse(False)
            self.keys.clear()
            if self.player is not None:
                self.player.input.forward = False
                self.player.input.back = False
                self.player.input.left = False
                self.player.input.right = False
                self.player.input.jump = False
                self.player.input.sprint = False
        elif self.mode == "pause":
            self._run_action("resume")
        elif self.mode == "options":
            self._run_action("back-options")
        elif self.mode == "loading":
            self._return_to_worlds()
        elif self.mode == "confirm":
            self._run_action("cancel-delete")
        elif self.mode == "create":
            self._run_action("back-worlds")
        elif self.mode == "worlds":
            self._run_action("back")
        elif self.mode in ("servers", "add_server", "direct_connect"):
            if self.mode in ("add_server", "direct_connect"):
                self.mode = "servers"
                self.menu.screen = "servers"
            else:
                self.mode = "title"
                self.menu.screen = "title"
        elif self.mode == "title":
            self._quit()

    def on_key_release(self, symbol, modifiers):
        self.keys.discard(symbol)

    def on_text(self, text):
        if not text.isprintable():
            return
        if self._ignore_next_char is not None:
            ignore = self._ignore_next_char
            self._ignore_next_char = None
            if text.lower() == ignore.lower():
                return
        if self.chat.open:
            self.chat.add_char(text)
            return
        if self.mode == "title":
            if self.menu.focus == "username" and len(self.menu.username) < 24:
                self.menu.username += text
                self._save_username()
                return
        elif self.mode == "create":
            if self.menu.focus == "name" and len(self.menu.name) < 32:
                self.menu.name += text
                self.menu.message = ""
            elif self.menu.focus == "seed" and text.isdigit() and len(self.menu.seed_text) < 10:
                self.menu.seed_text += text
                self.menu.message = ""
        elif self.mode in ("add_server", "direct_connect"):
            if self.menu.focus == "server_name" and len(self.menu.server_name) < 32:
                self.menu.server_name += text
                self.menu.message = ""
            elif self.menu.focus == "server_address" and len(self.menu.server_address) < 64:
                self.menu.server_address += text
                self.menu.message = ""
        elif self.mode == "options":
            if self.menu.focus == "web_ui_port" and text.isdigit():
                port_str = str(self.menu.web_ui_port) if self.menu.web_ui_port else ""
                if len(port_str) < 5:
                    self.menu.web_ui_port = int(port_str + text)
                    self.settings["web_ui_port"] = self.menu.web_ui_port
                    self._save_settings()

    def on_mouse_motion(self, x, y, dx, dy):
        self._mouse = (x, y)
        if self.mode == "play" and not self.chat.open and not getattr(self.talk, "open", False):
            self._look(dx, dy)

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        self._mouse = (x, y)
        if self.mode == "play" and not self.chat.open and not getattr(self.talk, "open", False):
            self._look(dx, dy)
        elif self.mode == "inventory":
            if (buttons & mouse.RIGHT) and self.inventory.held and self.inventory.held_count > 0:
                frame = self._inventory_frame()
                action = self.menu.hit_test(frame, x, y)
                if action and action not in self.inventory.drag_slots:
                    if any(
                        action.startswith(prefix)
                        for prefix in ("craft:", "table_craft:", "store:", "hotbar:", "furnace:input", "furnace:fuel", "chest:")
                    ):
                        prev_slots = self._capture_furnace_slots()
                        prev_chest = self._capture_chest_slots()
                        self.inventory.drag_slots.add(action)
                        self.inventory.apply(
                            action,
                            "right_drag",
                            self.hotbar,
                            self.selected,
                            self.storage,
                            self.craft,
                            gamemode=self.gamemode,
                            furnace=self.inventory.furnace,
                        )
                        self._sync_furnace_changes(prev_slots)
                        self._sync_chest_changes(prev_chest)

    def _look(self, dx, dy):
        if self.player is None:
            return
        from server.silkin import player_in_cocoon

        if player_in_cocoon(self.player):
            return
        self.player.yaw -= dx * 0.0022
        self.player.pitch += dy * 0.0022
        self.player.pitch = max(-1.45, min(1.45, self.player.pitch))

    def on_mouse_press(self, x, y, button, modifiers):
        self._mouse = (x, y)
        if self.chat.open:
            return
        if getattr(self.talk, "open", False):
            if button == mouse.LEFT:
                self._on_talk_click(x, y)
            return
        if self.mode == "book":
            if button == mouse.LEFT:
                self._on_book_click(x, y)
            return
        if self.mode == "inventory":
            frame = self._inventory_frame()
            button_name = "left" if button == mouse.LEFT else "right"
            action = self.menu.hit_test(frame, x, y)
            shift = bool(modifiers & key.MOD_SHIFT) if hasattr(key, "MOD_SHIFT") else False
            if button == mouse.RIGHT:
                self.inventory.drag_button = "right"
                self.inventory.drag_slots = {action} if action else set()
            prev_slots = self._capture_furnace_slots()
            prev_chest = self._capture_chest_slots()
            picked = self.inventory.apply(
                action,
                button_name,
                self.hotbar,
                self.selected,
                self.storage,
                self.craft,
                gamemode=self.gamemode,
                furnace=self.inventory.furnace,
                shift=shift,
            )
            if picked is not None:
                self.selected = picked
            self._sync_furnace_changes(prev_slots)
            self._sync_chest_changes(prev_chest)
            return
        if button != mouse.LEFT:
            if self.mode == "play":
                self._on_right_click(modifiers)
            return
        if self.mode == "play":
            if self.player is not None and self.player.is_bound():
                return
            # Check if hitting a living mob or another player first
            if self.player is not None and self.world is not None:
                held_id = stack_id(self.hotbar[self.selected]) if self.selected < len(self.hotbar) else ""
                held_item = ITEMS.get(held_id)
                attack_reach = float(getattr(held_item, "attack_reach", 3.5) or 3.5)
                ex, ey, ez = self.player.pos
                ey += self.player.eye
                fx, fy, fz = look_direction(self.player.yaw, self.player.pitch)
                target = Game._raycast_attack_target(self, ex, ey, ez, fx, fy, fz, max_dist=attack_reach)
                if target is not None:
                    # An attackable target is in range: while the attack
                    # cooldown is still active, ignore this whole click
                    # (no block break). The cooldown is consumed only when
                    # an attack actually goes through.
                    if self._attack_cooldown > 0.0:
                        return
                    attack_speed = float(getattr(held_item, "attack_speed", 1.0) or 1.0)
                    self._attack_cooldown = 1.0 / max(attack_speed, 0.01)
                    from server.items import attack_damage

                    if target[0] == "mob":
                        mob = target[1]
                        attack_dmg = attack_damage(held_item, mob)
                        if self.network_client is not None:
                            self.network_client.send_attack_mob(mob.id, item_id=held_id)
                            mob.hurt_time = 0.4
                        else:
                            mob.take_damage(attack_dmg, attacker=self.player, world=self.world)
                    elif target[0] == "player":
                        p_uuid = target[1]
                        other_player = target[2]
                        if self.network_client is not None:
                            self.network_client.send_attack_player(p_uuid, item_id=held_id)
                            other_player.hurt_time = 0.4
                    if hasattr(self, "_use_held_tool"):
                        self._use_held_tool()
                    if self.gamemode == "survival" and getattr(self, "player", None) is not None:
                        self.player.add_exhaustion(0.1)
                    return
            is_shift = bool(modifiers & key.MOD_SHIFT) if hasattr(key, "MOD_SHIFT") else False
            self._aim()
            hit = self.target
            if not is_shift and hit is not None and self._handle_block_hit_interaction(hit):
                return

            if self.gamemode == "creative":
                self._break_block()
            else:
                self._mouse_held_left = True
                self._aim()
                if self.target is not None:
                    self._start_breaking(self.target)
            return
        if self.mode == "loading":
            return
        frame = self._menu_frame()
        self._run_action(self.menu.apply(self.menu.hit_test(frame, x, y)))

    def on_mouse_release(self, x, y, button, modifiers):
        if self.mode == "inventory":
            self.inventory.drag_slots.clear()
            self.inventory.drag_button = None
        if button == mouse.LEFT:
            self._mouse_held_left = False
            self._reset_breaking()
        elif button == mouse.RIGHT and self.mode == "play":
            self._release_bow()

    def on_mouse_scroll(self, x, y, scroll_x, scroll_y):
        if scroll_y == 0:
            return
        if self.mode == "play":
            step = -1 if scroll_y > 0 else 1
            self.selected = (self.selected + step) % HOTBAR_SLOTS
        elif self.mode == "book":
            self.book_view.turn(1 if scroll_y < 0 else -1)
        elif self.mode == "inventory":
            self.inventory.scroll_by(-1 if scroll_y > 0 else 1)
        elif self.mode in ("worlds", "servers"):
            self.menu.scroll_by(-1 if scroll_y > 0 else 1)

    def on_deactivate(self):
        self._mouse_held_left = False
        self._reset_breaking()
        self._clear_input()
        if self.network_client is not None:
            return
        if self.mode == "book":
            self.mode = "pause"
            self.menu.screen = "pause"
            return
        if self.mode == "inventory":
            player_pos = tuple(self.player.pos) if self.player and getattr(self.player, "pos", None) is not None else None
            self.inventory.dismiss_container(self.hotbar, self.storage, self.world, player_pos)
            self.inventory.dismiss_held(self.hotbar, self.storage, self.craft)
            self.mode = "pause"
            self.menu.screen = "pause"
            return
        if self.mode == "play":
            self._on_escape()

    def on_close(self):
        if self._closing:
            return
        self._closing = True
        if self.world is not None:
            self.world.stop_background_generator()
        self._stop_weather()
        self._stop_web_companion()
        if self.network_client is not None:
            self.network_client.disconnect()
            self.network_client = None
        self._persist_world()
        self._release_text()
        super().on_close()

    def _release_text(self):
        import gc

        self.labels.labels.clear()
        self.status_label = None
        self.readout = None
        self.pit_label = None
        gc.collect()
        while glGetError():
            pass

    def _quit(self):
        self.on_close()

    def run_smoke(self):
        from pyglet.gl import glGetError

        self.switch_to()
        self.on_draw()
        fw, fh = self.get_framebuffer_size()
        menu_ok = self._pixel_is_panel(fw, fh)
        self._save_shot(fw, fh, "/tmp/blockgame-menu.png")
        info = self.catalog.create("Smoke Hills", 7)
        self.menu.worlds = self.catalog.list_worlds()
        self.menu.selected = 0
        self.mode = "worlds"
        self.on_draw()
        self._save_shot(fw, fh, "/tmp/blockgame-worlds.png")
        self.mode = "create"
        self.menu.name = "Smoke Hills"
        self.menu.seed_text = "7"
        self.menu.focus = "name"
        self.on_draw()
        self._save_shot(fw, fh, "/tmp/blockgame-create.png")
        self.mode = "confirm"
        self.on_draw()
        self._save_shot(fw, fh, "/tmp/blockgame-confirm.png")
        self.mode = "worlds"
        self._open_world(info)
        while self.mode == "loading":
            self._bootstrap_step()
        self.on_draw()
        terrain_ok = self._pixel_is_terrain(fw, fh)
        self._save_shot(fw, fh, "/tmp/blockgame-smoke.png")
        if self.renderer.chunks:
            self._upload(next(iter(self.renderer.chunks)))
            self.on_draw()
        self.hotbar[0] = make_stack("grass", 1)
        self.selected = 0
        self.view_mode = VIEW_FIRST
        self.on_draw()
        self._save_shot(fw, fh, "/tmp/blockgame-player-fp.png")
        self.view_mode = VIEW_THIRD_BACK
        self.player.yaw = 0.9
        self.player.pitch = -0.25
        self.on_draw()
        self._save_shot(fw, fh, "/tmp/blockgame-player-tp.png")
        self.view_mode = VIEW_FIRST
        self.mode = "inventory"
        self.on_draw()
        self._save_shot(fw, fh, "/tmp/blockgame-inventory.png")
        self.inventory.tab = "natural"
        self.on_draw()
        self._save_shot(fw, fh, "/tmp/blockgame-inventory-natural.png")
        self.inventory.tab = "tools"
        self.on_draw()
        self._save_shot(fw, fh, "/tmp/blockgame-inventory-tools.png")
        self.inventory.tab = "inventory"
        self.craft[0] = make_stack("log", 1)
        self.on_draw()
        self._save_shot(fw, fh, "/tmp/blockgame-inventory-player.png")
        self.mode = "pause"
        self.on_draw()
        self._save_shot(fw, fh, "/tmp/blockgame-pause.png")
        # Optionally run profiling ticks before closing
        perf_ticks = getattr(self, "_perf_ticks", 0)
        if perf_ticks > 0:
            self.perf.enabled = True
            self.perf.log_hitches = True
            self.perf.log_all = False
            self.perf.hitch_ms = 0.05  # Log everything for profiling analysis
            self.mode = "play"  # Enable full tick path (travel, mesh, entity_update)
            print(f"[perf] Running {perf_ticks} profiling ticks (hitch_ms={self.perf.hitch_ms})...")
            for i in range(perf_ticks):
                self.tick(1 / 60)
                self.perf.finish_frame()
                self.on_draw()
                # Report entity counters before finish_frame
                r = self.renderer
                self.perf.note("entity_draw_count", getattr(r, "_entity_draw_count", 0))
                self.perf.note("entity_buf_create_total", round(getattr(r, "_entity_buf_create_total", 0.0), 1))
                self.perf.note("entity_vao_create_total", round(getattr(r, "_entity_vao_create_total", 0.0), 1))
                self.perf.note("entity_render_total", round(getattr(r, "_entity_render_total", 0.0), 1))
                self.perf.note("entity_release_total", round(getattr(r, "_entity_release_total", 0.0), 1))
                self.perf.finish_frame()
                if (i + 1) % 100 == 0:
                    print(f"[perf]   Tick {i + 1}/{perf_ticks}")
            print(f"[perf] Done. {len(self.perf.history)} frames logged.")
        self.flip()
        while glGetError():
            pass
        self.close()
        return 0 if menu_ok and terrain_ok else 1

    def _pixel_is_panel(self, fw, fh):
        raw = self.ctx.screen.read(viewport=(fw // 2, fh // 2, 1, 1), components=3, alignment=1)
        while glGetError():
            pass
        pixel = (raw[0], raw[1], raw[2])
        sky = tuple(int(channel * 255) for channel in SKY)
        if max(pixel) < 20:
            return False
        return any(abs(pixel[i] - sky[i]) > 24 for i in range(3))

    def _pixel_is_terrain(self, fw, fh):
        sky = tuple(int(channel * 255) for channel in SKY)
        raw = self.ctx.screen.read(viewport=(fw // 2, fh // 6, 1, 1), components=3, alignment=1)
        while glGetError():
            pass
        pixel = (raw[0], raw[1], raw[2])
        if max(pixel) < 40:
            return False
        return any(abs(pixel[i] - sky[i]) > 18 for i in range(3))

    def _save_shot(self, fw, fh, path):
        raw = self.ctx.screen.read(components=3, alignment=1)
        while glGetError():
            pass
        image = pyglet.image.ImageData(fw, fh, "RGB", raw)
        image.save(path)


def main(argv=None):
    raw_args = sys.argv[1:] if argv is None else argv
    if "--server" in raw_args:
        from server.network import main as server_main
        server_args = [a for a in raw_args if a != "--server"]
        return server_main(server_args)

    parser = argparse.ArgumentParser(description="Block Game Client")
    parser.add_argument("--smoke", action="store_true", help="Run smoke test headless")
    parser.add_argument("--saves-dir", default=None, help="Custom world storage directory")
    parser.add_argument("--profile-dir", default=None, help="Custom user profile directory")
    parser.add_argument("--username", default=None, help="Player username")
    parser.add_argument("--uuid", default=None, help="Player UUID")
    parser.add_argument("--title", default=None, help="Custom window title")
    parser.add_argument(
        "--connect",
        nargs="?",
        const="127.0.0.1:25565",
        default=None,
        help="Auto-connect to server address (default: 127.0.0.1:25565)",
    )
    parser.add_argument(
        "-m",
        "--multiplayer",
        nargs="?",
        const="127.0.0.1:25565",
        default=None,
        dest="multiplayer",
        help="Auto-connect to multiplayer server (default: 127.0.0.1:25565)",
    )
    parser.add_argument("--width", type=int, default=1280, help="Window width")
    parser.add_argument("--height", type=int, default=720, help="Window height")
    parser.add_argument("--pos", default=None, help="Window position X,Y (e.g. 50,50)")
    parser.add_argument("--no-weather", action="store_true", help="Do not run weather")
    parser.add_argument(
        "--no-spawn-weather",
        action="store_true",
        help="Listen for a weather server instead of starting one",
    )
    parser.add_argument(
        "--weather-port",
        type=int,
        default=0,
        help="Port for the weather server to connect to (0 picks one)",
    )
    parser.add_argument(
        "--perf",
        type=int,
        default=0,
        help="Run N profiling ticks after smoke test (requires --smoke)",
    )

    parsed = parser.parse_args(raw_args)

    window_pos = None
    if parsed.pos:
        try:
            parts = [int(p.strip()) for p in parsed.pos.split(",")]
            if len(parts) >= 2:
                window_pos = (parts[0], parts[1])
        except ValueError:
            pass

    saves_dir = tempfile.mkdtemp(prefix="blockgame-") if parsed.smoke else parsed.saves_dir
    connect_addr = parsed.connect or parsed.multiplayer
    game = Game(
        smoke=parsed.smoke,
        saves_dir=saves_dir,
        profile_dir=parsed.profile_dir,
        username=parsed.username,
        player_uuid=parsed.uuid,
        title=parsed.title,
        width=parsed.width,
        height=parsed.height,
        window_pos=window_pos,
        connect=connect_addr,
        _perf_ticks=int(parsed.perf or 0),
    )
    game.weather_enabled = not parsed.no_weather and not parsed.smoke
    game.spawn_weather = game.weather_enabled and not parsed.no_spawn_weather
    game.weather_bind_port = int(parsed.weather_port or 0)
    if parsed.smoke:
        return game.run_smoke()
    pyglet.app.run()
    return 0
