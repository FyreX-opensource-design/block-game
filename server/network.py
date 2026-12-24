import argparse
import base64
import json
import math
import os
from pathlib import Path
import random
import re
import select
import socket
import struct
import sys
import threading
import time
import zlib

import numpy as np

from server.blocks import CHUNK_SIZE, LOAD_RADIUS, VERTICAL_RADIUS, SECTION_COUNT
from server.commands import CommandContext, CommandHandler
from server.damage import DEFAULT_MAX_HEALTH
from server.items import ITEMS, attack_damage
from server.player import Player
from server.profile import SKIN_SIZE
from server.stacks import normalize_stack, stack_count, stack_id
from server.storage import WorldCatalog
from server.world import World

DEFAULT_PORT = 25565
_HEADER = struct.Struct(">I")


def encode_skin(skin_rgba):
    if skin_rgba is None:
        return ""
    raw = np.ascontiguousarray(skin_rgba, dtype=np.uint8).tobytes()
    return base64.b64encode(zlib.compress(raw, level=6)).decode("ascii")


def decode_skin(encoded_str):
    if not encoded_str:
        return None
    try:
        raw = zlib.decompress(base64.b64decode(encoded_str))
        if len(raw) != SKIN_SIZE * SKIN_SIZE * 4:
            return None
        return np.frombuffer(raw, dtype=np.uint8).reshape(SKIN_SIZE, SKIN_SIZE, 4).copy()
    except Exception:
        return None


def encode_chunk(chunk_data):
    raw = np.ascontiguousarray(chunk_data, dtype=np.uint16).tobytes()
    return base64.b64encode(zlib.compress(raw, level=1)).decode("ascii")


def decode_chunk(encoded_str):
    raw = zlib.decompress(base64.b64decode(encoded_str))
    if len(raw) == CHUNK_SIZE * CHUNK_SIZE * CHUNK_SIZE:
        return np.frombuffer(raw, dtype=np.uint8).astype(np.uint16).reshape(CHUNK_SIZE, CHUNK_SIZE, CHUNK_SIZE).copy()
    return np.frombuffer(raw, dtype=np.uint16).reshape(CHUNK_SIZE, CHUNK_SIZE, CHUNK_SIZE).copy()


def send_packet(sock, packet):
    payload = json.dumps(packet).encode("utf-8")
    sock.sendall(_HEADER.pack(len(payload)) + payload)


def parse_packets(buffer):
    """Parse length-prefixed JSON packets from bytearray buffer.
    
    Yields parsed dict packets and modifies the buffer in-place.
    """
    packets = []
    while len(buffer) >= 4:
        length = _HEADER.unpack_from(buffer, 0)[0]
        if len(buffer) < 4 + length:
            break
        data = buffer[4 : 4 + length]
        del buffer[: 4 + length]
        try:
            packet = json.loads(data.decode("utf-8"))
            packets.append(packet)
        except Exception:
            continue
    return packets


def _aabb_distance(origin, min_x, min_y, min_z, max_x, max_y, max_z):
    """Shortest distance from a point to an AABB (0.0 when inside)."""
    dx = max(min_x - origin[0], 0.0, origin[0] - max_x)
    dy = max(min_y - origin[1], 0.0, origin[1] - max_y)
    dz = max(min_z - origin[2], 0.0, origin[2] - max_z)
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _attack_interval(held_item):
    """Seconds between attacks while holding an item (1.0 by default)."""
    speed = float(getattr(held_item, "attack_speed", 1.0) or 1.0)
    return 1.0 / max(speed, 0.01)


def _attack_reach(held_item):
    """Entity attack distance for the held item (3.5 by default)."""
    return float(getattr(held_item, "attack_reach", 3.5) or 3.5)


# Clocks between client and server can drift a little; tolerate it when
# checking attack cooldowns so a legal rapid attack is not dropped.
ATTACK_COOLDOWN_TOLERANCE = 0.05


class RemoteClient:
    def __init__(self, sock, addr):
        self.sock = sock
        self.addr = addr
        self.uuid = ""
        self.username = ""
        self.skin_rgba = None
        self.pos = [0.5, 30.0, 0.5]
        self.vel = [0.0, 0.0, 0.0]
        self.yaw = 0.0
        self.pitch = 0.0
        self.held_item = ""
        self.bow_pull = 0.0
        self.nocked_arrow = ""
        self.sent_chunks = set()
        self.in_buffer = bytearray()
        self.out_queue = []
        self.alive = True
        self.last_attack_time = 0.0
        self.portal_armed = True

    def send(self, packet):
        if not self.alive:
            return
        payload = json.dumps(packet).encode("utf-8")
        self.out_queue.append(_HEADER.pack(len(payload)) + payload)

    def close(self):
        self.alive = False
        try:
            self.sock.close()
        except OSError:
            pass


class MultiplayerServer:
    def __init__(
        self,
        host="0.0.0.0",
        port=DEFAULT_PORT,
        world=None,
        saves_dir=None,
        world_name="multiplayer",
        seed=1337,
        gamemode="survival",
        dimension="overworld",
    ):
        self.host = host
        self.requested_port = port
        self.actual_port = port
        if saves_dir is None and Path("saves").is_dir():
            saves_dir = "saves"
        self.saves_dir = saves_dir
        self.world_name = world_name
        self.seed = seed
        self.gamemode = str(gamemode or "survival").lower()
        self.dimension = str(dimension or "overworld")
        self.world = world
        if self.world is not None:
            self._setup_world_callbacks(self.world)
        self.world_info = None
        self.world_dir = None
        self.player_dir = None
        self.players_data = {}
        self.catalog = WorldCatalog(saves_dir) if saves_dir is not None or world is None else None
        self.command_handler = CommandHandler()
        self.clients = {}  # uuid -> RemoteClient
        self.weather_client = None
        self.weather_session = None
        self.weather_proc = None
        self._weather_seq = 0
        self.skylands_client = None
        self.skylands_session = None
        self.skylands_proc = None
        self.clock_client = None
        self.master_address = None
        self.pending_transfers = {}
        self.pending_clients = []  # unauthenticated RemoteClients
        self.running = False
        self.server_sock = None
        self._thread = None
        self._last_save = time.monotonic()
        self._time_sync_timer = 0.0
        self._mob_sync_timer = 0.0
        self.open_furnaces = {}  # uuid -> (x, y, z)
        self.open_chests = {}  # uuid -> (x, y, z)
        self._furnace_sync_timer = 0.0

    def _player_file(self, uuid):
        if not self.player_dir:
            return None
        safe_uuid = re.sub(r"[^a-zA-Z0-9_-]", "", str(uuid))
        if not safe_uuid:
            return None
        return self.player_dir / f"{safe_uuid}.json"

    def _load_player_data(self, uuid):
        if uuid in self.players_data:
            return self.players_data[uuid]
        path = self._player_file(uuid)
        if path and path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self.players_data[uuid] = data
                return data
            except (OSError, json.JSONDecodeError, KeyError):
                pass
        return None

    def _save_player_data(self, client):
        if not client or not client.uuid:
            return
        existing = self.players_data.get(client.uuid) or {}
        player = self.world.players.get(client.uuid) if self.world is not None else None
        if player is not None:
            spawn = getattr(player, "spawn_point", None)
            home = getattr(player, "home_point", None)
        else:
            spawn = existing.get("spawn")
            home = existing.get("home")
        health = getattr(player, "health", None)
        if health is None:
            health = existing.get("health", DEFAULT_MAX_HEALTH)
        max_health = getattr(player, "max_health", None) or existing.get("max_health", DEFAULT_MAX_HEALTH)
        hunger = getattr(player, "hunger", None)
        if hunger is None:
            hunger = existing.get("hunger", 20.0)
        max_hunger = getattr(player, "max_hunger", None) or existing.get("max_hunger", 20.0)
        saturation = getattr(player, "saturation", None)
        if saturation is None:
            saturation = existing.get("saturation", 5.0)
        data = {
            "uuid": client.uuid,
            "username": client.username,
            "pos": [float(v) for v in client.pos],
            "yaw": float(client.yaw),
            "pitch": float(client.pitch),
            "held": str(client.held_item),
            "spawn": [float(v) for v in spawn] if spawn else None,
            "home": [float(v) for v in home] if home else None,
            "silkin_feedings": int(getattr(player, "silkin_feedings", existing.get("silkin_feedings", 0)) or 0) if player is not None else int(existing.get("silkin_feedings", 0) or 0),
            "gamemode": str(getattr(player, "gamemode", existing.get("gamemode", self.gamemode) or "survival")).lower(),
            "health": float(health),
            "max_health": float(max_health),
            "hunger": float(hunger),
            "max_hunger": float(max_hunger),
            "saturation": float(saturation),
            "arcana": float(getattr(player, "arcana", existing.get("arcana", 0.0)) or existing.get("arcana", 0.0) or 0.0) if player is not None else existing.get("arcana"),
            "max_arcana": float(getattr(player, "max_arcana", existing.get("max_arcana", 0.0)) or existing.get("max_arcana", 0.0) or 0.0) if player is not None else existing.get("max_arcana"),
            "last_played": time.time(),
        }
        self.players_data[client.uuid] = data
        path = self._player_file(client.uuid)
        if path:
            try:
                tmp = path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp, path)
            except OSError:
                pass

    def set_player_spawn(self, uuid, spawn):
        """Store a player's personal spawn point, persisting it immediately."""
        uuid = str(uuid or "")
        if not uuid:
            return None
        data = self._load_player_data(uuid) or {"uuid": uuid}
        client = self.clients.get(uuid)
        if client is not None:
            player = self.world.players.get(uuid) if self.world is not None else None
            data.update(
                {
                    "username": client.username,
                    "pos": [float(v) for v in client.pos],
                    "yaw": float(client.yaw),
                    "pitch": float(client.pitch),
                    "held": str(client.held_item),
                    "health": float(getattr(player, "health", data.get("health", DEFAULT_MAX_HEALTH))),
                    "max_health": float(getattr(player, "max_health", data.get("max_health", DEFAULT_MAX_HEALTH))),
                    "hunger": float(getattr(player, "hunger", data.get("hunger", 20.0))),
                    "max_hunger": float(getattr(player, "max_hunger", data.get("max_hunger", 20.0))),
                    "saturation": float(getattr(player, "saturation", data.get("saturation", 5.0))),
                    "last_played": time.time(),
                }
            )
        data["spawn"] = [float(v) for v in spawn] if spawn else None
        player = self.world.players.get(uuid) if self.world is not None else None
        home = getattr(player, "home_point", None) if player is not None else data.get("home")
        data["home"] = [float(v) for v in home] if home else None
        self.players_data[uuid] = data
        path = self._player_file(uuid)
        if path:
            try:
                tmp = path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp, path)
            except OSError:
                pass
        return data.get("spawn")

    def _setup_world_callbacks(self, world):
        world.server = self

        def _on_block_set(bx, by, bz, b):
            msg = {"type": "block_change", "x": bx, "y": by, "z": bz, "block": b}
            from server.sub_cell import SUB_CELL_BLOCK, is_sub_cell
            if b == SUB_CELL_BLOCK or is_sub_cell(b):
                sub = world.get_sub_cell(bx, by, bz)
                if sub is not None:
                    msg["sub_cell"] = sub.to_dict()
            self.broadcast(msg)

        world.on_block_set = _on_block_set
        world.on_entity_spawn = self._broadcast_entity_spawn

    def start(self):
        """Start the server on a background daemon thread."""
        if self.world is None:
            existing = None
            if self.catalog is not None:
                for w in self.catalog.list_worlds():
                    if w.name.lower() == self.world_name.lower():
                        existing = w
                        break
            if existing is not None:
                info = existing
                self.gamemode = getattr(existing, "gamemode", self.gamemode)
            else:
                seed_val = self.seed if self.seed is not None else random.randint(0, 2_147_483_647)
                info = self.catalog.create(self.world_name, seed_val, gamemode=self.gamemode)
            self.seed = info.seed
            self.world = World(
                seed=info.seed,
                store=self.catalog.store_for(info.id),
                day_time=getattr(info, "day_time", 1000.0),
                spawn_point=getattr(info, "spawn", None),
                dimension=self.dimension,
                world_type=getattr(info, "world_type", "default"),
            )
            from server.storage import apply_world_rules

            apply_world_rules(self.world, info)
            if self.dimension == "skylands":
                self.world.clock_slave = True
            self._setup_world_callbacks(self.world)
            self.world_info = info
            self.world_dir = self.catalog._folder(info.id)
        elif self.world.store is not None and hasattr(self.world.store, "folder"):
            self.world_dir = Path(self.world.store.folder).parent

        if self.world_dir is not None:
            self.player_dir = Path(self.world_dir) / "players"
            try:
                self.player_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                self.player_dir = None
        self.server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_sock.bind((self.host, self.requested_port))
        self.actual_port = self.server_sock.getsockname()[1]
        self.server_sock.listen(16)
        self.server_sock.setblocking(False)
        self.running = True
        from server.weather_link import WeatherSession

        self.weather_session = WeatherSession(self.world)
        from server.skylands import clear_testing_spawn_portal

        clear_testing_spawn_portal(self.world)

        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()

    def run(self):
        """Run the server blocking on the current thread."""
        self.start()
        try:
            while self.running:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self):
        self.running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self.world:
            self.world.flush()
            if self.world_info and self.catalog:
                self.world_info.day_time = float(self.world.day_time)
                self.world_info.spawn = list(self.world.get_spawn_point())
                self.catalog.write(self.world_info)
        for client in list(self.clients.values()):
            self._save_player_data(client)
        if self.weather_proc is not None:
            self.weather_proc.terminate()
            try:
                self.weather_proc.wait(timeout=1.0)
            except Exception:
                pass
            self.weather_proc = None
        if self.skylands_proc is not None:
            self.skylands_proc.terminate()
            try:
                self.skylands_proc.wait(timeout=1.0)
            except Exception:
                pass
            self.skylands_proc = None
        if self.weather_client is not None:
            self.weather_client.close()
            self.weather_client = None
        if self.skylands_client is not None:
            self.skylands_client.close()
            self.skylands_client = None
        if self.clock_client is not None:
            self.clock_client.close()
            self.clock_client = None
        for client in list(self.clients.values()) + list(self.pending_clients):
            try:
                send_packet(client.sock, {"type": "disconnect", "reason": "Server closed"})
            except OSError:
                pass
            client.close()
        self.clients.clear()
        self.pending_clients.clear()
        if self.server_sock:
            try:
                self.server_sock.close()
            except OSError:
                pass
            self.server_sock = None
        if self.world:
            self.world.flush()

    def _run_loop(self):
        while self.running:
            self.tick()
            time.sleep(0.02)  # ~50 ticks/sec

    def tick(self):
        if self.server_sock is not None and self.running:
            all_socks = [self.server_sock]
            tracked = self.pending_clients + list(self.clients.values())
            if self.weather_client is not None:
                tracked.append(self.weather_client)
            if self.skylands_client is not None:
                tracked.append(self.skylands_client)
            active_clients = [c for c in tracked if c.alive and getattr(c, "sock", None) is not None]
            client_by_sock = {c.sock: c for c in active_clients}
            all_socks.extend(client_by_sock.keys())

            # Select readable sockets
            try:
                readable, writable, _ = select.select(
                    all_socks,
                    [c.sock for c in active_clients if c.out_queue],
                    [],
                    0.01,
                )
            except (ValueError, OSError):
                readable, writable = [], []

            for s in readable:
                if s is self.server_sock:
                    try:
                        conn, addr = self.server_sock.accept()
                        conn.setblocking(False)
                        client = RemoteClient(conn, addr)
                        self.pending_clients.append(client)
                    except OSError:
                        pass
                else:
                    client = client_by_sock.get(s)
                    if client is None:
                        continue
                    try:
                        data = s.recv(16384)
                        if not data:
                            self._disconnect_client(client)
                        else:
                            client.in_buffer.extend(data)
                            packets = parse_packets(client.in_buffer)
                            for pkt in packets:
                                try:
                                    self._handle_packet(client, pkt)
                                except Exception:
                                    import traceback

                                    traceback.print_exc()
                                    self._disconnect_client(client)
                                    break
                    except OSError:
                        self._disconnect_client(client)

            for s in writable:
                client = client_by_sock.get(s)
                if client is None or not client.out_queue:
                    continue
                try:
                    while client.out_queue:
                        data = client.out_queue[0]
                        sent = s.send(data)
                        if sent >= len(data):
                            if client.out_queue:
                                client.out_queue.pop(0)
                        else:
                            if client.out_queue:
                                client.out_queue[0] = data[sent:]
                            break
                except BlockingIOError:
                    pass
                except OSError:
                    self._disconnect_client(client)

        # Sync chunks around all online players
        self._sync_player_chunks()

        # Update world entities, furnaces, fluids, and time
        if self.world:
            # Player physics runs on the clients, so the server never calls
            # Player.update. Run the support scan under each player itself,
            # otherwise generated sand/gravel only falls on the stepping
            # client and the other players never see it.
            self._update_player_falling()
            prev_entities = {e.id: e for e in self.world.entities}
            if self.clock_client is not None:
                self.clock_client.pump(self.world)
                pending = getattr(self.clock_client, "pending_arrivals", None)
                if pending:
                    self.pending_transfers.update(pending)
                    pending.clear()
            self.world.advance_time(0.02)
            from server.silkin import tick_cocoon_sleep

            sleep_note = tick_cocoon_sleep(self.world)
            if sleep_note and sleep_note != getattr(self.world, "_sleep_note", None):
                self.world._sleep_note = sleep_note
                self.broadcast({"type": "chat", "sender": "", "text": sleep_note, "color": [255, 255, 85, 255]})
                if sleep_note == "The night passes.":
                    self.broadcast({"type": "time_update", "day_time": float(self.world.day_time)})
            elif sleep_note is None:
                self.world._sleep_note = None
            self._tick_weather(0.02)
            self._tick_skylands(0.02)
            self._check_dimension_crossings()
            self._time_sync_timer += 0.02
            if self._time_sync_timer >= 2.0:
                self._time_sync_timer = 0.0
                if self.clients:
                    self.broadcast({"type": "time_update", "day_time": float(self.world.day_time)})
            self.world.update_entities(0.02)
            curr_entities = {e.id: e for e in self.world.entities}
            # New entities are announced by World.on_entity_spawn as they are
            # created. Only removals need diffing here.
            for eid in prev_entities:
                if eid not in curr_entities:
                    self.broadcast({"type": "remove_entity", "id": eid})

            # Item pickups & magnetic pull for connected players (even if tabbed out)
            if getattr(self.world, "entities", None) and self.clients:
                for entity in list(self.world.entities):
                    if (
                        not getattr(entity, "count", 0)
                        or getattr(entity, "pickup_delay", 0) > 0
                        or not hasattr(entity, "item")
                        or getattr(entity, "is_falling_block", False)
                    ):
                        continue
                    ex, ey, ez = entity.pos
                    for client in list(self.clients.values()):
                        if not client.alive or not client.uuid:
                            continue
                        cx, cy, cz = client.pos
                        dx = ex - cx
                        dy = ey - (cy + 0.8)
                        dz = ez - cz
                        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                        if dist < 2.5:
                            pull = (2.5 - dist) * 4.0 * 0.02
                            entity.vel[0] -= dx * pull
                            entity.vel[2] -= dz * pull
                        if dist <= 1.6:
                            item_id = entity.item
                            count = entity.count
                            eid = entity.id
                            self.world.remove_entity(eid)
                            self.broadcast({"type": "remove_entity", "id": eid})
                            client.send({
                                "type": "give_item",
                                "id": eid,
                                "item": item_id,
                                "count": count,
                            })
                            break

            self._mob_sync_timer += 0.02
            if self._mob_sync_timer >= 0.1:
                self._mob_sync_timer = 0.0
                mobs = [e.to_dict() for e in curr_entities.values() if getattr(e, "is_mob", False)]
                if mobs and self.clients:
                    self.broadcast({"type": "mobs_update", "mobs": mobs})
                shots = [e.to_dict() for e in curr_entities.values() if getattr(e, "is_projectile", False)]
                if shots and self.clients:
                    self.broadcast({"type": "projectiles_update", "projectiles": shots})
            for event in list(getattr(self.world, "pending_hurts", ())):
                target_uuid = str(event.get("uuid", ""))
                target_client = self.clients.get(target_uuid)
                target_player = self.world.players.get(target_uuid)
                if target_client is None or target_player is None:
                    continue
                if event.get("vel") is not None:
                    target_client.vel = list(event["vel"])
                    target_client.send({"type": "player_knockback", "vel": list(event["vel"])})
                self._send_player_health(target_client, target_player)
                self.broadcast({
                    "type": "player_hurt",
                    "uuid": target_uuid,
                    "hurt_time": target_player.hurt_time,
                })
            self.world.pending_hurts.clear()

            # Track furnace slot and lit state transitions before update
            pre_slots = {}
            pre_lit = {}
            if getattr(self.world, "furnaces", None):
                for pos, f in self.world.furnaces.items():
                    pre_lit[pos] = f.is_lit
                    pre_slots[pos] = (
                        (stack_id(f.input), stack_count(f.input)),
                        (stack_id(f.fuel), stack_count(f.fuel)),
                        (stack_id(f.output), stack_count(f.output)),
                    )

            self.world.update_furnaces(0.02)

            if getattr(self.world, "furnaces", None):
                for pos, f in self.world.furnaces.items():
                    lit_changed = pos in pre_lit and pre_lit[pos] != f.is_lit
                    cur_slots = (
                        (stack_id(f.input), stack_count(f.input)),
                        (stack_id(f.fuel), stack_count(f.fuel)),
                        (stack_id(f.output), stack_count(f.output)),
                    )
                    slots_changed = pos in pre_slots and pre_slots[pos] != cur_slots
                    if lit_changed:
                        self.broadcast({"type": "furnace_sync", "furnace": f.to_dict()})
                    elif slots_changed:
                        # Full sync to viewers because an item finished smelting or fuel was consumed
                        sync_msg = {"type": "furnace_sync", "furnace": f.to_dict()}
                        for c_uuid, f_pos in list(self.open_furnaces.items()):
                            if f_pos == pos and c_uuid in self.clients:
                                self.clients[c_uuid].send(sync_msg)

            # Periodic progress update (cook_time and burn_time ONLY, does NOT touch item slots)
            self._furnace_sync_timer += 0.02
            if self._furnace_sync_timer >= 0.1:
                self._furnace_sync_timer = 0.0
                if self.open_furnaces and getattr(self.world, "furnaces", None):
                    for pos in set(self.open_furnaces.values()):
                        furnace = self.world.furnaces.get(pos)
                        if furnace is not None:
                            prog_msg = {
                                "type": "furnace_progress",
                                "x": furnace.x,
                                "y": furnace.y,
                                "z": furnace.z,
                                "burn_time": furnace.burn_time,
                                "burn_duration": furnace.burn_duration,
                                "cook_time": furnace.cook_time,
                                "cook_duration": furnace.cook_duration,
                            }
                            for c_uuid, f_pos in list(self.open_furnaces.items()):
                                if f_pos == pos and c_uuid in self.clients:
                                    self.clients[c_uuid].send(prog_msg)
            self.world.update_leaves(0.02)
            self.world.update_transformations(0.02)
            self.world.update_snow(0.02)
            self.world.update_saplings(0.02)
            self.world.update_crops(0.02)
            changed = self.world.update_fluids(0.02)
            self.world.update_fire(0.02)
            self.world.update_pit_kilns(0.02)
            if getattr(self.world, "on_block_set", None) is None:
                for x, y, z, block in changed:
                    self.broadcast(
                        {
                            "type": "block_change",
                            "x": x,
                            "y": y,
                            "z": z,
                            "block": block,
                        }
                    )

        # Survival health (the server is authoritative in multiplayer).
        self._update_player_health(0.02)

        # Autosave world and players
        now = time.monotonic()
        if now - self._last_save > 10.0:
            self._last_save = now
            if self.world:
                self.world.flush()
                if self.world_info and self.catalog:
                    self.world_info.day_time = float(self.world.day_time)
                    self.world_info.spawn = list(self.world.get_spawn_point())
                    self.catalog.write(self.world_info)
            for client in list(self.clients.values()):
                self._save_player_data(client)

    def _send_player_health(self, client, player):
        client.send(
            {
                "type": "health",
                "health": float(player.health),
                "max_health": float(player.max_health),
                "health_boost": float(player.health_boost()) if hasattr(player, "health_boost") else 0.0,
                "arcana": float(getattr(player, "arcana", 0.0) or 0.0),
                "max_arcana": float(getattr(player, "max_arcana", 0.0) or 0.0),
                "hunger": float(getattr(player, "hunger", 20.0)),
                "max_hunger": float(getattr(player, "max_hunger", 20.0)),
                "saturation": float(getattr(player, "saturation", 5.0)),
                "hurt_time": float(player.hurt_time),
                "dead": bool(player.dead),
                "fire_kind": str(getattr(player, "fire_kind", "") or ""),
                "bound_time": float(getattr(player, "bound_time", 0.0) or 0.0),
                "bound_kind": str(getattr(player, "bound_kind", "") or ""),
                "carried_by": getattr(getattr(player, "carried_by", None), "id", None),
                "effects": self._player_effect_rows(player),
            }
        )

    def _player_effect_rows(self, player):
        effects = getattr(player, "effects", None)
        if effects is None or not hasattr(effects, "to_list"):
            return []
        return effects.to_list()

    def _player_effect_key(self, player):
        rows = self._player_effect_rows(player)
        return tuple(sorted((str(row.get("id", "")), int(row.get("amplifier", 0) or 0)) for row in rows))

    def _player_bind_fields(self, player):
        return {
            "bound_time": float(getattr(player, "bound_time", 0.0) or 0.0),
            "bound_kind": str(getattr(player, "bound_kind", "") or ""),
            "carried_by": getattr(getattr(player, "carried_by", None), "id", None),
            "effects": self._player_effect_rows(player),
        }

    def broadcast_player_state(self, uuid):
        """Tell the other clients where a player is, including a Silkin carry."""
        client = self.clients.get(uuid)
        player = self.world.players.get(uuid) if self.world is not None else None
        if client is None or player is None:
            return
        msg = {
            "type": "player_move",
            "uuid": uuid,
            "pos": list(player.pos),
            "vel": list(getattr(player, "vel", None) or [0.0, 0.0, 0.0]),
            "yaw": float(getattr(player, "yaw", getattr(client, "yaw", 0.0))),
            "pitch": float(getattr(player, "pitch", getattr(client, "pitch", 0.0))),
            "held": str(getattr(client, "held_item", "") or ""),
            "pull": float(getattr(client, "bow_pull", 0.0) or 0.0),
            "nock": str(getattr(client, "nocked_arrow", "") or ""),
            "fire": str(getattr(player, "fire_kind", "") or ""),
        }
        msg.update(self._player_bind_fields(player))
        self.broadcast(msg, exclude=uuid)

    def _respawn_client_player(self, client, player, cause=""):
        had_spawn = player.get_spawn_point() is not None
        if self._try_respawn_from_skylands(client, player, cause, had_spawn):
            return
        pos = player.respawn()
        client.pos = list(pos)
        client.vel = [0.0, 0.0, 0.0]
        client.send({"type": "teleport", "pos": list(pos), "vel": [0.0, 0.0, 0.0]})
        self._send_player_health(client, player)
        where = "your spawn point" if had_spawn else "the world spawn"
        text = "You died" + (f": {cause}" if cause else "") + f". You respawned at {where}."
        client.send({"type": "chat", "sender": "", "text": text, "color": [255, 100, 100, 255]})
        self._save_player_data(client)

    def _try_respawn_from_skylands(self, client, player, cause, had_spawn):
        """Send a skylands death back to overworld spawn or the player's home."""
        if getattr(self, "dimension", "overworld") != "skylands":
            return False
        master = getattr(self, "master_address", None)
        clock = getattr(self, "clock_client", None)
        if not master or clock is None:
            return False
        import secrets

        from server.dimension_link import transfer_packet
        from server.skylands import arrival_in_overworld

        player.respawn()
        pos = player.get_spawn_point()
        if pos is None:
            pos = getattr(clock, "overworld_spawn", None)
        if pos is None:
            pos = arrival_in_overworld(player.pos[0], player.pos[2])
        pos = [float(pos[0]), float(pos[1]), float(pos[2])]
        token = secrets.token_hex(8)
        clock.send_arrival(
            {
                "type": "player_arrive",
                "token": token,
                "uuid": client.uuid,
                "username": getattr(client, "username", ""),
                "pos": pos,
                "yaw": float(getattr(client, "yaw", 0.0) or 0.0),
                "pitch": float(getattr(client, "pitch", 0.0) or 0.0),
                "via": "respawn",
                "health": float(player.health),
            }
        )
        client.send(transfer_packet(master[0], master[1], token, pos, "overworld"))
        client.transferring = True
        client.pos = list(pos)
        client.vel = [0.0, 0.0, 0.0]
        self._send_player_health(client, player)
        where = "your spawn point" if had_spawn else "the world spawn"
        text = "You died" + (f": {cause}" if cause else "") + f". You respawned at {where}."
        client.send({"type": "chat", "sender": "", "text": text, "color": [255, 100, 100, 255]})
        self._save_player_data(client)
        return True

    def _update_player_falling(self):
        """Re-check block support under every connected player.

        Player movement is simulated on the clients, so ``Player.update`` (and
        its falling-block scan) never runs on the server. Generated sand or
        gravel can therefore sit on air until a player walks over it. Do the
        scan server-side so the resulting fall is authoritative and broadcast
        to every client, instead of only happening in the stepping player's
        local world.
        """
        if self.world is None:
            return
        for uuid, client in list(self.clients.items()):
            if not getattr(client, "alive", True) or not client.uuid:
                continue
            player = self.world.players.get(uuid)
            radius = getattr(player, "radius", 0.3)
            pos = getattr(client, "pos", None)
            if not pos:
                continue
            by = math.floor(pos[1] - 0.05)
            min_x = math.floor(pos[0] - radius)
            max_x = math.floor(pos[0] + radius - 1e-6)
            min_z = math.floor(pos[2] - radius)
            max_z = math.floor(pos[2] + radius - 1e-6)
            for x in range(min_x, max_x + 1):
                for z in range(min_z, max_z + 1):
                    self.world.notify_neighbors_falling(x, by, z)

    def _update_player_health(self, dt):
        if self.world is None:
            return
        for uuid, client in list(self.clients.items()):
            if not getattr(client, "alive", True):
                continue
            player = self.world.players.get(uuid)
            if player is None:
                continue
            vel = getattr(client, "vel", None) or [0.0, 0.0, 0.0]
            try:
                grounded = abs(float(vel[1])) < 1e-3
            except (IndexError, TypeError, ValueError):
                grounded = True
            try:
                in_water = player.in_water()
            except Exception:
                in_water = False
            player.tick_bind(dt)
            if getattr(player, "effects", None) is not None:
                player.effects.tick(dt, host=player)
                fluid_id = player.standing_fluid()
                if fluid_id:
                    from server.effects import apply_fluid_contact

                    apply_fluid_contact(player, fluid_id, drink=False)
            if player.is_bound():
                client.pos = list(player.pos)
                client.vel = [0.0, 0.0, 0.0]
                client.send({"type": "teleport", "pos": list(player.pos), "vel": [0.0, 0.0, 0.0]})
            events = player.update_health(dt, grounded=grounded, in_water=in_water)
            if player.dead:
                cause = ""
                for event in events:
                    if event.fatal and event.message:
                        cause = event.message
                if not cause:
                    cause = str(getattr(player, "death_cause", "") or "")
                self._respawn_client_player(client, player, cause)
                client._last_synced_fire = str(getattr(player, "fire_kind", "") or "")
            fire_kind = str(getattr(player, "fire_kind", "") or "")
            effect_key = self._player_effect_key(player)
            if not player.dead and (
                events
                or getattr(client, "_last_synced_health", None) != player.health
                or getattr(client, "_last_synced_hunger", None) != player.hunger
                or getattr(client, "_last_synced_fire", None) != fire_kind
                or getattr(client, "_last_synced_bound", None) != float(getattr(player, "bound_time", 0.0) or 0.0)
                or getattr(client, "_last_synced_effects", None) != effect_key
            ):
                client._last_synced_health = player.health
                client._last_synced_hunger = player.hunger
                client._last_synced_fire = fire_kind
                client._last_synced_bound = float(getattr(player, "bound_time", 0.0) or 0.0)
                client._last_synced_effects = effect_key
                self._send_player_health(client, player)
            bind_key = (
                str(getattr(player, "bound_kind", "") or ""),
                getattr(getattr(player, "carried_by", None), "id", None),
            )
            if (
                player.is_bound()
                or getattr(client, "_last_broadcast_bind", ("", None)) != bind_key
                or getattr(client, "_last_broadcast_effects", None) != effect_key
            ):
                client._last_broadcast_bind = bind_key
                client._last_broadcast_effects = effect_key
                self.broadcast_player_state(uuid)
            elif getattr(client, "_last_broadcast_fire", "") != fire_kind:
                client._last_broadcast_fire = fire_kind
                self.broadcast_player_state(uuid)

    def _tick_weather(self, dt):
        session = self.weather_session
        client = self.weather_client
        if session is None or client is None or not client.alive:
            return
        from server.weather_link import weather_focus

        session.tick(dt, weather_focus(self.world))
        for packet in session.take_outgoing():
            client.send(packet)
        if session.state_seq != self._weather_seq:
            self._weather_seq = session.state_seq
            relay = session.client_packet()
            if relay is not None:
                self.broadcast(relay)

    def _attach_weather(self, client):
        if self.weather_client is not None and self.weather_client is not client and self.weather_client.alive:
            client.send({"type": "disconnect", "reason": "A weather server is already connected"})
            client.close()
            return
        if client in self.pending_clients:
            self.pending_clients.remove(client)
        client.role = "weather"
        self.weather_client = client
        if self.weather_session is None and self.world is not None:
            from server.weather_link import WeatherSession

            self.weather_session = WeatherSession(self.world)
        if self.weather_session is None:
            client.close()
            return
        self.weather_session.sync_left = 0.0
        self.weather_session.map_left = 0.0
        client.send(self.weather_session.welcome())

    def _attach_skylands(self, client):
        if self.skylands_client is not None and self.skylands_client is not client and self.skylands_client.alive:
            client.send({"type": "disconnect", "reason": "A skylands server is already connected"})
            client.close()
            return
        if client in self.pending_clients:
            self.pending_clients.remove(client)
        client.role = "skylands"
        self.skylands_client = client
        if self.skylands_session is None and self.world is not None:
            from server.dimension_link import SkylandsSession

            self.skylands_session = SkylandsSession(self.world)
        if self.skylands_session is None:
            client.close()
            return
        self.skylands_session.sync_left = 0.0
        client.send(self.skylands_session.welcome())
        hello_port = int(getattr(client, "_hello_port", 0) or 0)
        hello_host = str(getattr(client, "_hello_host", "") or "127.0.0.1")
        if hello_port:
            self.skylands_session.address = (hello_host, hello_port)

    def _tick_skylands(self, dt):
        session = self.skylands_session
        client = self.skylands_client
        if session is None or client is None or not client.alive:
            return
        session.tick(dt)
        for packet in session.take_outgoing():
            client.send(packet)

    def _arrival_for(self, token):
        token = str(token or "")
        if not token:
            return None
        if token in self.pending_transfers:
            return self.pending_transfers.pop(token)
        if self.skylands_session is not None:
            return self.skylands_session.take_arrival(token)
        return None

    def _drain_link(self, client):
        if client is None or not client.alive or getattr(client, "sock", None) is None:
            return
        try:
            while True:
                data = client.sock.recv(16384)
                if not data:
                    break
                client.in_buffer.extend(data)
        except (BlockingIOError, OSError):
            pass
        for packet in parse_packets(client.in_buffer):
            self._handle_packet(client, packet)

    def _pump_arrivals(self):
        """Read dimension-link packets that may still be waiting during login."""
        if self.clock_client is not None:
            self.clock_client.pump(self.world)
            pending = getattr(self.clock_client, "pending_arrivals", None)
            if pending:
                self.pending_transfers.update(pending)
                pending.clear()
        self._drain_link(self.skylands_client)

    def _await_arrival(self, token, timeout=0.35):
        token = str(token or "")
        if not token:
            return None
        deadline = time.time() + float(timeout)
        while True:
            arrival = self._arrival_for(token)
            if arrival is not None or time.time() >= deadline:
                return arrival
            self._pump_arrivals()
            time.sleep(0.01)

    def _check_dimension_crossings(self):
        if self.world is None:
            return
        from server.dimension_link import transfer_packet
        from server.skylands import (
            arrival_in_overworld,
            arrival_in_skylands,
            crossed_overworld_ceiling,
            crossed_skylands_floor,
            player_touches_portal,
        )
        import secrets

        if self.dimension == "skylands":
            master = self.master_address
            clock = self.clock_client
            if master is None or clock is None:
                return
            for client in list(self.clients.values()):
                if not client.alive or not client.uuid or getattr(client, "transferring", False):
                    continue
                in_portal = player_touches_portal(self.world, client.pos)
                if not in_portal:
                    client.portal_armed = True
                    client.safe_pos = list(client.pos)
                use_portal = in_portal and getattr(client, "portal_armed", True)
                if not use_portal and not crossed_skylands_floor(client.pos[1]):
                    continue
                token = secrets.token_hex(8)
                if use_portal:
                    pos = [float(client.pos[0]), float(client.pos[1]), float(client.pos[2])]
                    client.portal_armed = False
                else:
                    pos = arrival_in_overworld(client.pos[0], client.pos[2])
                clock.send_arrival(
                    {
                        "type": "player_arrive",
                        "token": token,
                        "uuid": client.uuid,
                        "pos": pos,
                        "yaw": client.yaw,
                        "pitch": client.pitch,
                        "via": "portal" if use_portal else "fall",
                    }
                )
                client.send(transfer_packet(master[0], master[1], token, pos, "overworld"))
                client.transferring = True
                client.pos = list(pos)
            return

        session = self.skylands_session
        link = self.skylands_client
        if session is None or link is None or not link.alive or not session.address:
            return
        host, port = session.address
        sky = None
        for client in list(self.clients.values()):
            if not client.alive or not client.uuid or getattr(client, "transferring", False):
                continue
            in_portal = player_touches_portal(self.world, client.pos)
            if not in_portal:
                client.portal_armed = True
                client.safe_pos = list(client.pos)
            use_portal = in_portal and getattr(client, "portal_armed", True)
            if not use_portal and not crossed_overworld_ceiling(client.pos[1]):
                continue
            token = secrets.token_hex(8)
            if use_portal:
                pos = [float(client.pos[0]), float(client.pos[1]), float(client.pos[2])]
                client.portal_armed = False
            else:
                if sky is None:
                    from server.world import World

                    sky = World(seed=self.world.seed, dimension="skylands", caves=[], ores=[], load_entities=False)
                pos = arrival_in_skylands(sky, client.pos[0], client.pos[2])
            link.send(
                {
                    "type": "player_arrive",
                    "token": token,
                    "uuid": client.uuid,
                    "pos": pos,
                    "yaw": client.yaw,
                    "pitch": client.pitch,
                    "via": "portal" if use_portal else "rise",
                }
            )
            client.send(transfer_packet(host, port, token, pos, "skylands"))
            client.transferring = True
            client.pos = list(pos)

    def _handle_packet(self, client, packet):
        p_type = packet.get("type")
        if p_type == "weather_hello":
            self._attach_weather(client)
            return
        if p_type == "skylands_hello":
            client._hello_host = str(packet.get("host") or "127.0.0.1")
            client._hello_port = int(packet.get("port") or 0)
            self._attach_skylands(client)
            return
        if getattr(client, "role", "player") == "weather":
            if self.weather_session is not None:
                self.weather_session.on_packet(packet)
                for reply in self.weather_session.take_outgoing():
                    client.send(reply)
            return
        if getattr(client, "role", "player") == "skylands":
            if self.skylands_session is not None:
                self.skylands_session.on_packet(packet)
                if packet.get("type") == "skylands_listen":
                    host = str(packet.get("host") or "127.0.0.1")
                    port = int(packet.get("port") or 0)
                    if port:
                        self.skylands_session.address = (host, port)
                if packet.get("type") == "time_set" and self.world is not None:
                    self.broadcast({"type": "time_update", "day_time": float(self.world.day_time)})
                    if self.world_info is not None:
                        self.world_info.day_time = float(self.world.day_time)
                for reply in self.skylands_session.take_outgoing():
                    client.send(reply)
            return
        if p_type == "login":
            uuid = str(packet.get("uuid", "")).strip()
            if not uuid:
                client.close()
                return
            client.uuid = uuid
            client.username = str(packet.get("username", "Player"))
            client.skin_rgba = decode_skin(packet.get("skin"))

            # Load saved player data early so gamemode restoration can use it
            saved = self._load_player_data(uuid)

            if client in self.pending_clients:
                self.pending_clients.remove(client)
            self.clients[uuid] = client

            # Register player in world
            player = Player(self.world)
            player.apply_identity(uuid, client.skin_rgba)
            # Restore player's gamemode from saved data; fall back to world gamemode.
            # A first visit has no player file, so saved is None.
            saved_mode = saved.get("gamemode") if isinstance(saved, dict) else None
            player.gamemode = str(saved_mode or self.gamemode or "survival").lower()
            self.world.register_player(player)

            # Determine spawn position: personal spawn point, then saved position,
            # then the world spawn point.
            personal = None
            if saved:
                raw_spawn = saved.get("spawn")
                if isinstance(raw_spawn, (list, tuple)) and len(raw_spawn) >= 3:
                    try:
                        personal = [float(raw_spawn[0]), float(raw_spawn[1]), float(raw_spawn[2])]
                    except (TypeError, ValueError):
                        personal = None
            if personal is not None:
                player.spawn_point = list(personal)
                client.pos = list(personal)
                client.yaw = float(saved.get("yaw", 0.0))
                client.pitch = float(saved.get("pitch", 0.0))
                client.held_item = str(saved.get("held", ""))
                player.pos = list(client.pos)
                player.yaw = client.yaw
                player.pitch = client.pitch
            elif saved and "pos" in saved:
                client.pos = [float(v) for v in saved["pos"]]
                client.yaw = float(saved.get("yaw", 0.0))
                client.pitch = float(saved.get("pitch", 0.0))
                client.held_item = str(saved.get("held", ""))
                player.pos = list(client.pos)
                player.yaw = client.yaw
                player.pitch = client.pitch
            else:
                sp_x, sp_y, sp_z = self.world.get_spawn_point()
                ground = self.world.column_top(int(math.floor(sp_x)), int(math.floor(sp_z)))
                client.pos = [float(sp_x), float(max(sp_y, ground + 1.0)), float(sp_z)]
                player.pos = list(client.pos)

            transfer = packet.get("transfer")
            arrival = self._await_arrival(transfer) if transfer else None
            if arrival:
                pos = [float(v) for v in arrival.get("pos", client.pos)]
                if arrival.get("via") == "portal":
                    from server.skylands import resolve_portal_arrival

                    pos = resolve_portal_arrival(self.world, pos)
                    client.portal_armed = False
                client.pos = pos
                client.yaw = float(arrival.get("yaw", client.yaw))
                client.pitch = float(arrival.get("pitch", client.pitch))
                player.pos = list(client.pos)
                player.yaw = client.yaw
                player.pitch = client.pitch
            elif transfer:
                # The player crossed before the link packet arrived. Keep them
                # out of the portal so the return trip does not fire again.
                from server.skylands import player_touches_portal, resolve_portal_arrival

                if player_touches_portal(self.world, client.pos):
                    client.pos = resolve_portal_arrival(self.world, client.pos)
                    player.pos = list(client.pos)
                client.portal_armed = False

            # Restore health; a saved fatal value means the player respawns.
            try:
                player.max_health = float(saved.get("max_health", DEFAULT_MAX_HEALTH)) if saved else DEFAULT_MAX_HEALTH
            except (TypeError, ValueError):
                player.max_health = DEFAULT_MAX_HEALTH
            saved_health = saved.get("health") if saved else None
            try:
                saved_health = float(saved_health) if saved_health is not None else None
            except (TypeError, ValueError):
                saved_health = None
            if saved_health is None or saved_health <= 0.0:
                player.health = player.max_health
                player.dead = False
            else:
                player.set_health(saved_health)

            if saved:
                try:
                    player.max_hunger = float(saved.get("max_hunger", 20.0))
                except (TypeError, ValueError):
                    player.max_hunger = 20.0
                saved_hunger = saved.get("hunger")
                try:
                    saved_hunger = float(saved_hunger) if saved_hunger is not None else player.max_hunger
                except (TypeError, ValueError):
                    saved_hunger = player.max_hunger
                player.set_hunger(saved_hunger)
                try:
                    player.saturation = float(saved.get("saturation", 5.0))
                except (TypeError, ValueError):
                    player.saturation = 5.0
                from server.arcana import restore_arcana

                restore_arcana(player, saved)
                raw_home = saved.get("home")
                if isinstance(raw_home, (list, tuple)) and len(raw_home) >= 3:
                    try:
                        player.home_point = [float(raw_home[0]), float(raw_home[1]), float(raw_home[2])]
                    except (TypeError, ValueError):
                        player.home_point = None
                try:
                    player.silkin_feedings = int(saved.get("silkin_feedings", 0) or 0)
                except (TypeError, ValueError):
                    player.silkin_feedings = 0

            player.reset_damage_state()

            # Build list of already-connected players
            existing_players = []
            for other_uuid, other in self.clients.items():
                if other_uuid != uuid and other.alive:
                    other_player = self.world.players.get(other_uuid) if self.world is not None else None
                    entry = {
                        "uuid": other.uuid,
                        "username": other.username,
                        "pos": list(other_player.pos) if other_player is not None else list(other.pos),
                        "yaw": other.yaw,
                        "pitch": other.pitch,
                        "skin": encode_skin(other.skin_rgba),
                        "held": other.held_item,
                    }
                    if other_player is not None:
                        entry.update(self._player_bind_fields(other_player))
                    existing_players.append(entry)

            # Send login_ack
            client.send(
                {
                    "type": "login_ack",
                    "uuid": uuid,
                    "seed": self.world.seed,
                    "gamemode": player.gamemode,
                    "pos": list(client.pos),
                    "yaw": client.yaw,
                    "pitch": client.pitch,
                    "players": existing_players,
                    "entities": [e.to_dict() for e in self.world.entities] if self.world else [],
                    "day_time": self.world.day_time if self.world else 1000.0,
                    "dimension": getattr(self.world, "dimension", self.dimension),
                    "health": float(player.health),
                    "max_health": float(player.max_health),
                    "hunger": float(getattr(player, "hunger", 20.0)),
                    "max_hunger": float(getattr(player, "max_hunger", 20.0)),
                    "saturation": float(getattr(player, "saturation", 5.0)),
                    "hurt_time": float(player.hurt_time),
                }
            )

            # Broadcast player_join to all others
            join_msg = {
                "type": "player_join",
                "uuid": uuid,
                "username": client.username,
                "pos": list(client.pos),
                "yaw": client.yaw,
                "pitch": client.pitch,
                "skin": encode_skin(client.skin_rgba),
                "held": client.held_item,
            }
            join_msg.update(self._player_bind_fields(player))
            self.broadcast(join_msg, exclude=uuid)
            self.broadcast(
                {
                    "type": "chat",
                    "sender": "",
                    "text": f"{client.username} joined the game",
                    "color": [255, 255, 85, 255],
                }
            )

        elif p_type == "player_move":
            if not client.uuid:
                return
            bound_player = self.world.players.get(client.uuid) if self.world is not None else None
            if bound_player is not None and bound_player.is_bound():
                from server.silkin import player_in_cocoon

                if player_in_cocoon(bound_player) and (packet.get("jump") or packet.get("sneak")):
                    from server.silkin import try_leave_cocoon

                    try_leave_cocoon(bound_player, self.world)
                    client.pos = list(bound_player.pos)
                    client.vel = [0.0, 0.0, 0.0]
                    client.send({"type": "teleport", "pos": list(bound_player.pos), "vel": [0.0, 0.0, 0.0]})
                    self._send_player_health(client, bound_player)
                    self.broadcast_player_state(client.uuid)
                    return
                client.pos = list(bound_player.pos)
                client.vel = [0.0, 0.0, 0.0]
                client.send({"type": "teleport", "pos": list(bound_player.pos), "vel": [0.0, 0.0, 0.0]})
                self.broadcast_player_state(client.uuid)
                return
            client.pos = list(packet.get("pos", client.pos))
            client.vel = list(packet.get("vel", client.vel))
            client.yaw = float(packet.get("yaw", client.yaw))
            client.pitch = float(packet.get("pitch", client.pitch))
            client.held_item = str(packet.get("held", client.held_item))
            client.bow_pull = max(0.0, min(1.0, float(packet.get("pull", 0.0) or 0.0)))
            client.nocked_arrow = str(packet.get("nock", "") or "")

            # Update world player
            player = self.world.players.get(client.uuid)
            if player is not None:
                if player.survival:
                    moved = math.hypot(client.pos[0] - player.pos[0], client.pos[2] - player.pos[2])
                    if moved > 0.001:
                        speed = moved / 0.04
                        is_sprinting = speed > 5.0
                        player.add_exhaustion((0.08 if is_sprinting else 0.01) * moved)
                player.pos = list(client.pos)
                player.vel = list(client.vel)
                player.yaw = client.yaw
                player.pitch = client.pitch
                player.held_item = client.held_item

            # Keep in-memory player record up to date
            previous = self.players_data.get(client.uuid) or {}
            self.players_data[client.uuid] = {
                "uuid": client.uuid,
                "username": client.username,
                "pos": list(client.pos),
                "yaw": client.yaw,
                "pitch": client.pitch,
                "held": client.held_item,
                "spawn": previous.get("spawn"),
                "health": player.health if player else previous.get("health", DEFAULT_MAX_HEALTH),
                "max_health": player.max_health if player else previous.get("max_health", DEFAULT_MAX_HEALTH),
                "hunger": getattr(player, "hunger", previous.get("hunger", 20.0)) if player else previous.get("hunger", 20.0),
                "max_hunger": getattr(player, "max_hunger", previous.get("max_hunger", 20.0)) if player else previous.get("max_hunger", 20.0),
                "saturation": getattr(player, "saturation", previous.get("saturation", 5.0)) if player else previous.get("saturation", 5.0),
                "last_played": time.time(),
            }

            # Relay movement to other clients
            move_msg = {
                "type": "player_move",
                "uuid": client.uuid,
                "pos": client.pos,
                "vel": client.vel,
                "yaw": client.yaw,
                "pitch": client.pitch,
                "held": client.held_item,
                "pull": client.bow_pull,
                "nock": client.nocked_arrow,
                "fire": str(getattr(player, "fire_kind", "") or "") if player is not None else "",
            }
            if player is not None:
                move_msg.update(self._player_bind_fields(player))
            self.broadcast(move_msg, exclude=client.uuid)

        elif p_type == "set_block":
            actor = self.world.players.get(client.uuid) if self.world is not None else None
            if actor is not None and actor.is_bound():
                return
            x = int(packet.get("x", 0))
            y = int(packet.get("y", 0))
            z = int(packet.get("z", 0))
            block = str(packet.get("block", ""))
            sub_cell_data = packet.get("sub_cell")
            cx, cy, cz = self.world.chunk_key(x, y, z)
            if (cx, cy, cz) not in self.world.chunks:
                self.world.load_chunk(cx, cy, cz)

            if sub_cell_data is not None:
                from server.sub_cell import SubCell
                sub = SubCell.from_dict(sub_cell_data)
                if sub.is_empty():
                    player = self.world.players.get(client.uuid)
                    if player is not None and player.survival:
                        player.add_exhaustion(0.005)
                if self.world.set_sub_cell(x, y, z, sub):
                    if getattr(self.world, "on_block_set", None) is None:
                        msg = {
                            "type": "block_change",
                            "x": x,
                            "y": y,
                            "z": z,
                            "block": "air" if sub.is_empty() else "sub_cell",
                        }
                        if not sub.is_empty():
                            msg["sub_cell"] = sub.to_dict()
                        self.broadcast(msg)
            else:
                if block in ("", "air"):
                    player = self.world.players.get(client.uuid)
                    if player is not None and player.survival:
                        player.add_exhaustion(0.005)
                else:
                    from server.blocks import BLOCKS, can_place_block, placement_block

                    if block in BLOCKS and BLOCKS[block].properties.get("rotation") == "horizontal" and not BLOCKS[block].is_variant:
                        block = placement_block(block, (0, 1, 0), yaw=getattr(client, "yaw", 0.0))

                    if not can_place_block(self.world, x, y, z, block):
                        return
                if self.world.set_block(x, y, z, block):
                    if getattr(self.world, "on_block_set", None) is None:
                        self.broadcast(
                            {
                                "type": "block_change",
                                "x": x,
                                "y": y,
                                "z": z,
                                "block": block,
                            }
                        )

        elif p_type == "hit_block":
            x = int(packet.get("x", 0))
            y = int(packet.get("y", 0))
            z = int(packet.get("z", 0))
            item = str(packet.get("item", ""))
            if self.world is not None and item:
                triggered, drops, _consume = self.world.hit_block_with_item(x, y, z, item)
                if triggered:
                    for drop_id, count in drops:
                        if count > 0:
                            pos = [x + 0.5, y + 0.8, z + 0.5]
                            self.world.spawn_item(drop_id, count=count, pos=pos)


        elif p_type == "drop_item":
            actor = self.world.players.get(client.uuid) if self.world is not None else None
            if actor is not None and actor.is_bound():
                return
            item = str(packet.get("item", ""))
            count = int(packet.get("count", 1))
            pos = list(packet.get("pos", [0.0, 0.0, 0.0]))
            vel = list(packet.get("vel", [0.0, 0.0, 0.0]))
            delay = float(packet.get("pickup_delay", 0.0))
            if self.world is not None and item:
                self.world.spawn_item(item, count, pos=pos, vel=vel, pickup_delay=delay)

        elif p_type == "pickup_item":
            entity_id = int(packet.get("id", 0))
            if self.world is not None:
                entity = next((e for e in self.world.entities if e.id == entity_id), None)
                if entity is not None:
                    self.world.remove_entity(entity_id)
                    self.broadcast({"type": "remove_entity", "id": entity_id})

        elif p_type == "eat_item":
            actor = self.world.players.get(client.uuid) if self.world is not None else None
            if actor is not None and actor.is_bound():
                return
            item_id = str(packet.get("item", ""))
            if self.world is not None and item_id and client.uuid:
                player = self.world.players.get(client.uuid)
                item = ITEMS.get(item_id)
                nutrition = float(getattr(item, "food", 0) or 0) if item is not None else 0.0
                if player is not None and player.survival and not player.dead and nutrition > 0.0:
                    always_edible = bool(getattr(item, "always_edible", False))
                    if always_edible or player.hunger < player.max_hunger:
                        player.eat(nutrition, getattr(item, "saturation", None))
                        self._send_player_health(client, player)

        elif p_type == "drink":
            actor = self.world.players.get(client.uuid) if self.world is not None else None
            if actor is None or actor.is_bound() or actor.dead:
                return
            fluid_id = str(packet.get("fluid", "") or "")
            if fluid_id and actor.drink_fluid(fluid_id):
                self._send_player_health(client, actor)
                self.broadcast_player_state(client.uuid)

        elif p_type == "furnace_open":
            fx = int(packet.get("x", 0))
            fy = int(packet.get("y", 0))
            fz = int(packet.get("z", 0))
            self.open_furnaces[client.uuid] = (fx, fy, fz)
            if self.world is not None:
                cx, cy, cz = self.world.chunk_key(fx, fy, fz)
                if (cx, cy, cz) not in self.world.chunks:
                    self.world.load_chunk(cx, cy, cz)
                furnace = self.world.get_or_create_furnace(fx, fy, fz)
                client.send({"type": "furnace_sync", "furnace": furnace.to_dict()})

        elif p_type == "furnace_close":
            self.open_furnaces.pop(client.uuid, None)

        elif p_type == "furnace_update":
            fx = int(packet.get("x", 0))
            fy = int(packet.get("y", 0))
            fz = int(packet.get("z", 0))
            if self.world is not None:
                from server.stacks import normalize_stack
                cx, cy, cz = self.world.chunk_key(fx, fy, fz)
                if (cx, cy, cz) not in self.world.chunks:
                    self.world.load_chunk(cx, cy, cz)
                furnace = self.world.get_or_create_furnace(fx, fy, fz)

                slots = packet.get("slots")
                if slots is None:
                    slots = {}
                    for k in ("input", "fuel", "output"):
                        if k in packet:
                            slots[k] = packet[k]

                if "input" in slots:
                    furnace.input = normalize_stack(slots["input"])
                if "fuel" in slots:
                    furnace.fuel = normalize_stack(slots["fuel"])
                if "output" in slots:
                    furnace.output = normalize_stack(slots["output"])

                # Broadcast update only to OTHER clients viewing this furnace
                sync_msg = {"type": "furnace_sync", "furnace": furnace.to_dict()}
                for c_uuid, pos in list(self.open_furnaces.items()):
                    if pos == (fx, fy, fz) and c_uuid != client.uuid and c_uuid in self.clients:
                        self.clients[c_uuid].send(sync_msg)

        elif p_type == "chest_open":
            cx_ = int(packet.get("x", 0))
            cy_ = int(packet.get("y", 0))
            cz_ = int(packet.get("z", 0))
            self.open_chests[client.uuid] = (cx_, cy_, cz_)
            if self.world is not None and getattr(self.world, "chests", None) is not None:
                chx, chy, chz = self.world.chunk_key(cx_, cy_, cz_)
                if (chx, chy, chz) not in self.world.chunks:
                    self.world.load_chunk(chx, chy, chz)
                chest = self.world.chests.get_or_create(cx_, cy_, cz_)
                if chest is not None:
                    client.send({"type": "chest_sync", "chest": chest.to_dict()})

        elif p_type == "chest_close":
            self.open_chests.pop(client.uuid, None)

        elif p_type == "chest_update":
            cx_ = int(packet.get("x", 0))
            cy_ = int(packet.get("y", 0))
            cz_ = int(packet.get("z", 0))
            if self.world is not None and getattr(self.world, "chests", None) is not None:
                from server.stacks import normalize_stack

                chx, chy, chz = self.world.chunk_key(cx_, cy_, cz_)
                if (chx, chy, chz) not in self.world.chunks:
                    self.world.load_chunk(chx, chy, chz)
                chest = self.world.chests.get_or_create(cx_, cy_, cz_)
                if chest is not None:
                    slots = packet.get("slots") or {}
                    for key, stack in slots.items():
                        try:
                            idx = int(key)
                        except (TypeError, ValueError):
                            continue
                        if 0 <= idx < len(chest.slots):
                            chest.slots[idx] = normalize_stack(stack)
                    sync_msg = {"type": "chest_sync", "chest": chest.to_dict()}
                    for c_uuid, pos in list(self.open_chests.items()):
                        if pos == (cx_, cy_, cz_) and c_uuid != client.uuid and c_uuid in self.clients:
                            self.clients[c_uuid].send(sync_msg)

        elif p_type == "shoot":
            actor = self.world.players.get(client.uuid) if self.world is not None else None
            if actor is not None and actor.is_bound():
                return
            from server.ranged import ARROWS, BOWS, MIN_POWER, fire_arrow, shot_origin

            bow = BOWS.get(str(packet.get("bow", "")))
            arrow = ARROWS.get(str(packet.get("arrow", "")))
            if bow is None or arrow is None or self.world is None:
                return
            try:
                power = max(0.0, min(1.0, float(packet.get("power", 0))))
                raw_dir = packet.get("dir") or (0, 0, 0)
                direction = (float(raw_dir[0]), float(raw_dir[1]), float(raw_dir[2]))
            except (TypeError, ValueError, IndexError):
                return
            if power < MIN_POWER:
                return
            origin = shot_origin(client.pos, 1.62, direction)
            fire_arrow(
                self.world,
                bow,
                arrow,
                origin,
                direction,
                power,
                owner=str(getattr(client, "uuid", "") or ""),
            )

        elif p_type == "attack_entity":
            actor = self.world.players.get(client.uuid) if self.world is not None else None
            if actor is not None and actor.is_bound():
                return
            entity_id = int(packet.get("id", 0))
            item_id = str(packet.get("item") or getattr(client, "held_item", "") or "")
            if self.world is not None:
                entity = next((e for e in self.world.entities if e.id == entity_id), None)
                if entity is not None and getattr(entity, "is_mob", False) and getattr(entity, "alive", True):
                    held = ITEMS.get(item_id)
                    p_pos = client.pos
                    e_pos = entity.pos
                    radius = float(getattr(entity, "radius", 0.45) or 0.45)
                    height = float(getattr(entity, "height", 1.0) or 1.0)
                    dist = _aabb_distance(
                        (p_pos[0], p_pos[1] + 1.62, p_pos[2]),
                        e_pos[0] - radius, e_pos[1], e_pos[2] - radius,
                        e_pos[0] + radius, e_pos[1] + height, e_pos[2] + radius,
                    )
                    if dist <= _attack_reach(held):
                        now = time.monotonic()
                        if now - float(getattr(client, "last_attack_time", 0.0)) >= _attack_interval(held) - ATTACK_COOLDOWN_TOLERANCE:
                            client.last_attack_time = now
                            attacker_player = self.world.players.get(client.uuid)
                            if attacker_player is not None and attacker_player.survival:
                                attacker_player.add_exhaustion(0.1)
                            attack_dmg = attack_damage(held, entity)
                            damaged = entity.take_damage(attack_dmg, attacker=client, world=self.world)
                            if damaged:
                                self.broadcast({
                                    "type": "damage_mob",
                                    "id": entity.id,
                                    "health": entity.health,
                                    "hurt_time": entity.hurt_time,
                                    "vel": entity.vel,
                                    "pos": entity.pos,
                                })

        elif p_type == "attack_player":
            actor = self.world.players.get(client.uuid) if self.world is not None else None
            if actor is not None and actor.is_bound():
                return
            target_uuid = str(packet.get("uuid", ""))
            item_id = str(packet.get("item") or getattr(client, "held_item", "") or "")
            if self.world is not None and target_uuid in self.world.players:
                target_player = self.world.players[target_uuid]
                target_client = self.clients.get(target_uuid)
                if target_client is not None and target_player.survival and not target_player.dead and target_player.hurt_time <= 0:
                    held = ITEMS.get(item_id)
                    p_pos = client.pos
                    t_pos = target_client.pos
                    t_radius = float(getattr(target_player, "radius", 0.3) or 0.3)
                    t_height = float(getattr(target_player, "height", 1.8) or 1.8)
                    dist = _aabb_distance(
                        (p_pos[0], p_pos[1] + 1.62, p_pos[2]),
                        t_pos[0] - t_radius, t_pos[1], t_pos[2] - t_radius,
                        t_pos[0] + t_radius, t_pos[1] + t_height, t_pos[2] + t_radius,
                    )
                    if dist <= _attack_reach(held):
                        now = time.monotonic()
                        if now - float(getattr(client, "last_attack_time", 0.0)) >= _attack_interval(held) - ATTACK_COOLDOWN_TOLERANCE:
                            client.last_attack_time = now
                            attacker_player = self.world.players.get(client.uuid)
                            if attacker_player is not None and attacker_player.survival:
                                attacker_player.add_exhaustion(0.1)
                            attack_dmg = attack_damage(held, target_player)
                            dealt = target_player.take_damage(attack_dmg)
                            if dealt > 0.0:
                                kdx = t_pos[0] - p_pos[0]
                                kdz = t_pos[2] - p_pos[2]
                                klen = math.hypot(kdx, kdz)
                                if klen > 0.001:
                                    kdx /= klen
                                    kdz /= klen
                                else:
                                    kdx, kdz = 0.0, 1.0
                                kb_speed = 5.0
                                new_vel = [kdx * kb_speed, 3.5, kdz * kb_speed]
                                target_client.vel = new_vel
                                target_client.send({
                                    "type": "player_knockback",
                                    "vel": new_vel,
                                })
                                self._send_player_health(target_client, target_player)
                                self.broadcast({
                                    "type": "player_hurt",
                                    "uuid": target_uuid,
                                    "hurt_time": target_player.hurt_time,
                                })
                                if target_player.dead:
                                    attacker_name = getattr(client, "username", "Player")
                                    self._respawn_client_player(target_client, target_player, cause=f"slain by {attacker_name}")

        elif p_type == "leave_cocoon":
            actor = self.world.players.get(client.uuid) if self.world is not None else None
            if actor is None:
                return
            from server.silkin import player_in_cocoon, try_leave_cocoon

            if player_in_cocoon(actor) and try_leave_cocoon(actor, self.world):
                client.pos = list(actor.pos)
                client.vel = [0.0, 0.0, 0.0]
                client.send({"type": "teleport", "pos": list(actor.pos), "vel": [0.0, 0.0, 0.0]})
                self._send_player_health(client, actor)

        elif p_type == "use_cocoon":
            actor = self.world.players.get(client.uuid) if self.world is not None else None
            if actor is None or actor.is_bound() or self.world is None:
                return
            raw = packet.get("pos") or [packet.get("x"), packet.get("y"), packet.get("z")]
            try:
                x, y, z = int(raw[0]), int(raw[1]), int(raw[2])
            except (TypeError, ValueError, IndexError):
                return
            from server.blocks import is_cocoon_bed

            if not is_cocoon_bed(self.world.get_block(x, y, z)):
                return
            dist = math.hypot(actor.pos[0] - (x + 0.5), actor.pos[2] - (z + 0.5))
            if dist > 6.0 or abs(actor.pos[1] - y) > 4.0:
                return
            from server.silkin import enter_cocoon

            enter_cocoon(actor, self.world, x, y, z)
            client.pos = list(actor.pos)
            client.vel = [0.0, 0.0, 0.0]
            self.set_player_spawn(client.uuid, actor.get_spawn_point())
            client.send({"type": "teleport", "pos": list(actor.pos), "vel": [0.0, 0.0, 0.0]})
            self._send_player_health(client, actor)

        elif p_type == "interact_entity":
            actor = self.world.players.get(client.uuid) if self.world is not None else None
            if actor is not None and actor.is_bound():
                return
            entity_id = int(packet.get("id", 0))
            item_id = str(packet.get("item", ""))
            if self.world is not None:
                entity = next((e for e in self.world.entities if e.id == entity_id), None)
                if entity is not None and getattr(entity, "is_mob", False) and getattr(entity, "alive", True):
                    p_pos = client.pos
                    dist = math.hypot(entity.pos[0] - p_pos[0], entity.pos[2] - p_pos[2])
                    if dist <= 6.0:
                        if getattr(entity, "mob_type", "") == "cow" and hasattr(entity, "milk"):
                            entity.milk(item_id)
                        elif getattr(entity, "mob_type", "") == "sheep":
                            if item_id in ("shears", ""):
                                drops = entity.shear(world=self.world)
                                if drops:
                                    self.broadcast({"type": "mobs_update", "mobs": [entity.to_dict()]})
                            elif hasattr(entity, "dye") and entity.dye(item_id):
                                self.broadcast({"type": "mobs_update", "mobs": [entity.to_dict()]})
                        if hasattr(entity, "feed") and entity.feed(item_id):
                            self.broadcast({"type": "mobs_update", "mobs": [entity.to_dict()]})
                        from server.silkin import SILKIN_COLOR, begin_talk, is_silkin

                        if is_silkin(entity):
                            from server.silkin import talk_state

                            line = begin_talk(entity, actor)
                            if line:
                                client.send({"type": "talk", **talk_state(entity, actor, line)})

        elif p_type == "chat":
            text = str(packet.get("message", "")).strip()
            if not text:
                return
            if text.startswith("/"):
                player = self.world.players.get(client.uuid)
                ctx = CommandContext(
                    sender=client.username,
                    player=player,
                    world=self.world,
                    server=self,
                )
                self.command_handler.execute(ctx, text)
                for reply_text, color in ctx.responses:
                    client.send(
                        {
                            "type": "chat",
                            "sender": "",
                            "text": reply_text,
                            "color": list(color),
                        }
                    )
            else:
                self.broadcast(
                    {
                        "type": "chat",
                        "sender": client.username,
                        "text": text,
                    }
                )
                from server.silkin import SILKIN_COLOR, try_chat

                player = self.world.players.get(client.uuid) if self.world is not None else None
                reply = try_chat(self.world, player, text) if player is not None else None
                if reply:
                    from server.silkin import nearby_talk_target, talk_state

                    payload = {
                        "type": "chat",
                        "sender": "Silkin",
                        "text": reply,
                        "color": list(SILKIN_COLOR),
                    }
                    target = nearby_talk_target(self.world, player)
                    if target is not None:
                        payload.update(talk_state(target, player, reply))
                    client.send(payload)

        elif p_type == "disconnect":
            self._disconnect_client(client)

    def _sync_player_chunks(self):
        """Load and stream chunks around all connected players."""
        centers = []
        for client in self.clients.values():
            if client.alive and client.uuid:
                cx = math.floor(client.pos[0] / CHUNK_SIZE)
                cy = min(SECTION_COUNT - 1, max(0, math.floor(client.pos[1] / CHUNK_SIZE)))
                cz = math.floor(client.pos[2] / CHUNK_SIZE)
                centers.append((cx, cy, cz))

        if not centers:
            return

        # Generate / load nearest missing chunks around players
        for _ in range(4):  # up to 4 chunks per tick
            built, removed = self.world.sync_players(centers)
            if removed:
                for rem_key in removed:
                    for cl in list(self.clients.values()):
                        cl.sent_chunks.discard(rem_key)
            if built is None:
                break

        # Send newly available chunks to players who need them
        for client in list(self.clients.values()):
            if not client.alive or not client.uuid:
                continue
            cx = math.floor(client.pos[0] / CHUNK_SIZE)
            cy = min(SECTION_COUNT - 1, max(0, math.floor(client.pos[1] / CHUNK_SIZE)))
            cz = math.floor(client.pos[2] / CHUNK_SIZE)

            candidates = []
            for dz in range(-LOAD_RADIUS, LOAD_RADIUS + 1):
                for dx in range(-LOAD_RADIUS, LOAD_RADIUS + 1):
                    h_dist = dx * dx + dz * dz
                    for dy in range(VERTICAL_RADIUS, -VERTICAL_RADIUS - 1, -1):
                        ty = cy + dy
                        if ty < 0 or ty >= SECTION_COUNT:
                            continue
                        key = (cx + dx, ty, cz + dz)
                        if key in client.sent_chunks:
                            continue
                        if key in self.world.chunks:
                            candidates.append((h_dist, -ty, key))

            candidates.sort(key=lambda item: (item[0], item[1]))
            for _, _, key in candidates[:12]:
                chunk = self.world.chunks.get(key)
                if chunk is not None:
                    chunk_pkt = {
                        "type": "chunk",
                        "cx": key[0],
                        "cy": key[1],
                        "cz": key[2],
                        "data": encode_chunk(chunk.data),
                    }
                    if getattr(chunk, "sub_cells", None):
                        chunk_pkt["sub_cells"] = {
                            f"{lx},{ly},{lz}": sub.to_dict()
                            for (lx, ly, lz), sub in chunk.sub_cells.items()
                            if sub and not sub.is_empty()
                        }
                    client.send(chunk_pkt)
                    client.sent_chunks.add(key)

    def _broadcast_entity_spawn(self, entity):
        """Announce a newly spawned entity to every client.

        Called by :class:`~server.world.World` the moment an entity is added.
        Announcing at spawn time (rather than diffing the entity list once per
        tick) matters because entities can be created while handling packets or
        during fluid updates, i.e. outside the narrow window the old diff saw.
        Falling blocks were the visible symptom: the sand fell on the server but
        no client ever received ``spawn_falling_block``.
        """
        if not getattr(self, "clients", None):
            return
        if getattr(entity, "is_falling_block", False):
            self.broadcast(
                {
                    "type": "spawn_falling_block",
                    "id": entity.id,
                    "block": entity.block_id,
                    "pos": entity.pos,
                    "vel": entity.vel,
                }
            )
        elif getattr(entity, "is_projectile", False):
            pkt = entity.to_dict()
            pkt["type"] = "spawn_arrow"
            self.broadcast(pkt)
        elif getattr(entity, "is_mob", False):
            packet = {
                "type": "spawn_mob",
                "id": entity.id,
                "uuid": getattr(entity, "uuid", None),
                "mob_type": entity.mob_type,
                "pos": entity.pos,
                "vel": entity.vel,
                "yaw": entity.yaw,
                "pitch": entity.pitch,
                "health": entity.health,
                "age": float(getattr(entity, "age", 0.0) or 0.0),
                "love": float(getattr(entity, "love_time", 0.0) or 0.0),
            }
            if hasattr(entity, "color"):
                packet["color"] = entity.color
                packet["sheared"] = bool(getattr(entity, "sheared", False))
            self.broadcast(packet)
        elif hasattr(entity, "item"):
            pkt = {
                "type": "spawn_item",
                "id": entity.id,
                "item": entity.item,
                "count": entity.count,
                "pos": entity.pos,
                "vel": entity.vel,
                "pickup_delay": entity.pickup_delay,
            }
            if getattr(entity, "damage", 0):
                pkt["damage"] = entity.damage
            self.broadcast(pkt)

    def broadcast(self, packet, exclude=None):
        for uuid, client in self.clients.items():
            if uuid != exclude and client.alive:
                client.send(packet)

    def _disconnect_client(self, client):
        if getattr(client, "role", "player") == "weather" or client is self.weather_client:
            client.close()
            if client in self.pending_clients:
                self.pending_clients.remove(client)
            if self.weather_client is client:
                self.weather_client = None
            return
        if getattr(client, "transferring", False):
            safe = getattr(client, "safe_pos", None)
            if safe is not None:
                client.pos = list(safe)
        self._save_player_data(client)
        client.close()
        self.open_furnaces.pop(client.uuid, None)
        self.open_chests.pop(client.uuid, None)
        if client in self.pending_clients:
            self.pending_clients.remove(client)
        username = client.username
        if client.uuid and client.uuid in self.clients:
            del self.clients[client.uuid]
            self.world.unregister_player(client.uuid)
            self.broadcast({"type": "player_leave", "uuid": client.uuid})
            if username:
                self.broadcast(
                    {
                        "type": "chat",
                        "sender": "",
                        "text": f"{username} left the game",
                        "color": [255, 255, 85, 255],
                    }
                )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Block Game Multiplayer Server")
    parser.add_argument("--server", action="store_true", help="Run dedicated server")
    parser.add_argument("--host", default="0.0.0.0", help="Host address to bind (default 0.0.0.0)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port to listen on (default 25565)")
    parser.add_argument("--world", default="multiplayer", help="World name")
    parser.add_argument("--seed", type=int, default=None, help="World generation seed (random if omitted)")
    parser.add_argument("--gamemode", default="survival", choices=["survival", "creative"], help="Default server game mode (default: survival)")
    parser.add_argument("--saves-dir", default=None, help="Custom world storage directory")
    parser.add_argument(
        "--no-spawn-weather",
        action="store_true",
        help="Do not start a local weather process; wait for one to connect",
    )
    parser.add_argument(
        "--no-spawn-skylands",
        action="store_true",
        help="Do not start a local skylands process; wait for one to connect",
    )
    parser.add_argument("--skylands-port", type=int, default=25567, help="Port for the local skylands server")
    args = parser.parse_args(argv)

    server = MultiplayerServer(
        host=args.host,
        port=args.port,
        world_name=args.world,
        seed=args.seed,
        gamemode=args.gamemode,
        saves_dir=args.saves_dir,
    )
    server.start()
    print(f"Block Game server running on port {server.actual_port} (World: {server.world_name}, Seed: {server.seed})")
    print(f"  • Connect on this device: 127.0.0.1:{server.actual_port}")
    weather_target = f"127.0.0.1:{server.actual_port}"
    if args.no_spawn_weather:
        print(f"  • Weather: waiting for a weather server aimed at this world")
    else:
        from server.weather_server import spawn_weather_process

        server.weather_proc = spawn_weather_process(weather_target)
        print(f"  • Weather: local process following {weather_target}")
    print("  • A weather server on another machine connects with:")
    print(f"      python -m server.weather_server --world HOST:{server.actual_port}")
    print("    That process is separate, so it can run under its own cgroup.")
    skylands_port = int(args.skylands_port or 25567)
    if args.no_spawn_skylands:
        print("  • Skylands: waiting for a skylands server aimed at this world")
    else:
        from server.skylands_server import spawn_skylands_process

        server.skylands_proc = spawn_skylands_process(
            weather_target,
            port=skylands_port,
            saves_dir=args.saves_dir,
            world_name=args.world,
            seed=server.seed,
        )
        print(f"  • Skylands: local process on port {skylands_port} following {weather_target}")
    print("  • A skylands server on another machine connects with:")
    print(f"      python -m server.skylands_server --world HOST:{server.actual_port} --port {skylands_port}")
    print("    The main world is the PTP master clock, the same role it holds for weather.")
    try:
        from client.settings import get_local_ips
        local_ips = get_local_ips()
        if local_ips:
            for ip in local_ips:
                print(f"  • Connect from other devices: {ip}:{server.actual_port}")
        elif args.host != "0.0.0.0":
            print(f"  • Host: {args.host}:{server.actual_port}")
    except Exception:
        pass
    try:
        while server.running:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    main()
