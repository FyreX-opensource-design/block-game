"""Skylands process.

Runs the skylands world as its own game server, and follows the main
world clock with Precision Time Protocol. The main world is the master.

    python -m server.skylands_server --world 127.0.0.1:25565 --port 25567
"""

import argparse
import socket
import time

from server.network import MultiplayerServer
from server.servers import parse_address
from server.skylands import DIMENSION, arrival_in_overworld, crossed_skylands_floor
from server.weather import SlaveClock, dump_packet, read_packets


class ClockClient:
    """PTP slave. The main world server is the master clock."""

    def __init__(self, host, port, listen_host, listen_port, timeout=5.0):
        self.sock = socket.create_connection((host, int(port)), timeout=timeout)
        self.sock.settimeout(0.05)
        self.buf = bytearray()
        self.out = []
        self.clock = SlaveClock()
        self.day_time = 1000.0
        self.day_at = None
        self.seed = 0
        self.overworld_spawn = None
        self.alive = True
        self.welcomed = False
        self.pending_arrivals = {}
        self.out.append(
            {
                "type": "skylands_hello",
                "protocol": 1,
                "host": listen_host if listen_host not in ("0.0.0.0", "") else "127.0.0.1",
                "port": int(listen_port),
            }
        )

    def close(self):
        self.alive = False
        try:
            self.sock.close()
        except OSError:
            pass

    def estimated_day(self, master_now):
        if self.day_at is None:
            return self.day_time
        return (self.day_time + (float(master_now) - self.day_at) * 20.0) % 24000.0

    def pump(self, world=None):
        if not self.alive:
            return False
        self._send()
        self._recv()
        if world is not None and self.clock.synced:
            world.day_time = self.estimated_day(self.clock.master_now(time.time()))
            world.clock_slave = True
        return self.alive

    def send_arrival(self, packet):
        self.out.append(packet)
        self._send()

    def send_time_set(self, day_time):
        """Ask the overworld master to take a new day clock."""
        self.day_time = float(day_time) % 24000.0
        now = time.time()
        if self.clock.synced:
            self.day_at = self.clock.master_now(now)
        else:
            self.day_at = now
        self.out.append({"type": "time_set", "day_time": self.day_time})
        self._send()

    def _on_packet(self, packet):
        kind = packet.get("type")
        if kind == "skylands_welcome":
            self.welcomed = True
            self.seed = int(packet.get("seed", 0))
            self.day_time = float(packet.get("day_time", 1000.0))
            spawn = packet.get("spawn")
            if isinstance(spawn, (list, tuple)) and len(spawn) >= 3:
                self.overworld_spawn = [float(spawn[0]), float(spawn[1]), float(spawn[2])]
            self.day_at = None
        elif kind == "ptp_sync":
            t2 = time.time()
            t3 = time.time()
            self.out.append(
                {
                    "type": "ptp_delay_req",
                    "t1": packet.get("t1"),
                    "t2": t2,
                    "t3": t3,
                }
            )
        elif kind == "ptp_delay_resp":
            t1, t2, t3, t4 = packet.get("t1"), packet.get("t2"), packet.get("t3"), packet.get("t4")
            if None not in (t1, t2, t3, t4):
                self.clock.observe(t1, t2, t3, t4)
            if "day_time" in packet and packet.get("t4") is not None:
                self.day_time = float(packet["day_time"])
                self.day_at = float(packet["t4"])
        elif kind == "player_arrive":
            token = str(packet.get("token") or "")
            if token:
                self.pending_arrivals[token] = packet
        elif kind == "disconnect":
            self.alive = False

    def _recv(self):
        try:
            data = self.sock.recv(65536)
        except socket.timeout:
            return
        except OSError:
            self.alive = False
            return
        if not data:
            self.alive = False
            return
        self.buf.extend(data)
        for packet in read_packets(self.buf):
            self._on_packet(packet)

    def _send(self):
        while self.out:
            try:
                self.sock.sendall(dump_packet(self.out[0]))
            except OSError:
                self.alive = False
                return
            self.out.pop(0)


def spawn_skylands_process(world_address, port=25567, saves_dir=None, world_name="multiplayer", seed=None):
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        "-m",
        "server.skylands_server",
        "--world",
        str(world_address),
        "--port",
        str(int(port)),
        "--name",
        str(world_name),
    ]
    if saves_dir:
        cmd.extend(["--saves-dir", str(saves_dir)])
    if seed is not None:
        cmd.extend(["--seed", str(int(seed))])
    cmd.append("--exit-with-parent")
    return subprocess.Popen(cmd, cwd=str(root))


def serve(world_address, host, port, saves_dir, world_name, gamemode, seed=None):
    master_host, master_port = parse_address(world_address)
    server = MultiplayerServer(
        host=host,
        port=port,
        world_name=f"{world_name}_skylands",
        seed=seed,
        gamemode=gamemode,
        saves_dir=saves_dir,
        dimension=DIMENSION,
    )
    try:
        server.start()
    except OSError as exc:
        import errno

        if exc.errno == errno.EADDRINUSE:
            print(f"Skylands port {port} is already in use.")
            return 1
        raise
    listen_host = host if host not in ("0.0.0.0", "") else "127.0.0.1"
    print(f"Skylands server running on port {server.actual_port}")
    print(f"  Following main world {master_host}:{master_port} as the PTP master clock.")
    clock = None
    try:
        while server.running:
            if clock is None or not clock.alive:
                try:
                    clock = ClockClient(master_host, master_port, listen_host, server.actual_port)
                    server.clock_client = clock
                    server.master_address = (master_host, master_port)
                except OSError:
                    time.sleep(0.5)
                    continue
            _eject_fallen_players(server, clock, master_host, master_port)
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        if clock is not None:
            clock.close()
        server.stop()
    return 0


def _eject_fallen_players(server, clock, master_host, master_port):
    import secrets

    from server.dimension_link import transfer_packet

    for client in list(server.clients.values()):
        if not client.alive or not client.uuid:
            continue
        if not crossed_skylands_floor(client.pos[1]):
            continue
        token = secrets.token_hex(8)
        pos = arrival_in_overworld(client.pos[0], client.pos[2], world=server.world)
        clock.send_arrival(
            {
                "type": "player_arrive",
                "token": token,
                "uuid": client.uuid,
                "username": client.username,
                "pos": pos,
                "yaw": client.yaw,
                "pitch": client.pitch,
                "health": float(getattr(server.world.players.get(client.uuid), "health", 20.0)),
            }
        )
        client.send(transfer_packet(master_host, master_port, token, pos, "overworld"))
        client.pos = list(pos)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Block Game skylands server")
    parser.add_argument("--world", required=True, help="Main world server host:port. That server is the PTP master clock.")
    parser.add_argument("--host", default="0.0.0.0", help="Host address to bind")
    parser.add_argument("--port", type=int, default=25567, help="Port players use to enter the skylands")
    parser.add_argument("--name", default="multiplayer", help="Main world name, used to name the skylands save")
    parser.add_argument("--saves-dir", default=None, help="Custom world storage directory")
    parser.add_argument("--gamemode", default="survival", choices=["survival", "creative"])
    parser.add_argument("--seed", type=int, default=None, help="World seed; defaults to the main world seed from the clock welcome")
    parser.add_argument("--exit-with-parent", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.exit_with_parent:
        from server.servers import exit_with_parent

        exit_with_parent()
    return serve(args.world, args.host, args.port, args.saves_dir, args.name, args.gamemode, seed=args.seed)


if __name__ == "__main__":
    raise SystemExit(main())
