"""Clock and transfer link between the main world and a skylands server.

The main world is the Precision Time Protocol master, the same role it
holds for the weather server. The skylands process connects in, follows
that clock, and hands players back when they fall out of the islands.
"""

import time

from server.weather import dump_packet, read_packets


class SkylandsSession:
    """Protocol state for one connected skylands server."""

    def __init__(self, world):
        self.world = world
        self.outgoing = []
        self.sync_left = 0.0
        self.address = None
        self.arrivals = {}

    def welcome(self):
        return {
            "type": "skylands_welcome",
            "seed": int(self.world.seed),
            "day_time": float(self.world.day_time),
            "time": time.time(),
            "dimension": "overworld",
            "spawn": list(self.world.get_spawn_point()),
        }

    def send(self, packet):
        self.outgoing.append(packet)

    def take_outgoing(self):
        pending = self.outgoing
        self.outgoing = []
        return pending

    def on_packet(self, packet):
        kind = packet.get("type")
        if kind == "ptp_delay_req":
            self.send(
                {
                    "type": "ptp_delay_resp",
                    "t1": packet.get("t1"),
                    "t2": packet.get("t2"),
                    "t3": packet.get("t3"),
                    "t4": time.time(),
                    "day_time": float(self.world.day_time),
                    "rate": 20.0,
                }
            )
        elif kind == "skylands_listen":
            host = str(packet.get("host") or "127.0.0.1")
            port = int(packet.get("port") or 0)
            if port:
                self.address = (host, port)
        elif kind == "time_set":
            try:
                self.world.day_time = float(packet.get("day_time", self.world.day_time)) % 24000.0
            except (TypeError, ValueError):
                pass
        elif kind == "player_arrive":
            token = str(packet.get("token") or "")
            if token:
                self.arrivals[token] = packet

    def tick(self, dt):
        self.sync_left -= float(dt)
        if self.sync_left <= 0.0:
            self.sync_left = 1.0
            self.send({"type": "ptp_sync", "t1": time.time()})

    def take_arrival(self, token):
        return self.arrivals.pop(str(token), None)


def transfer_packet(host, port, token, pos, dimension):
    return {
        "type": "dimension_transfer",
        "host": str(host),
        "port": int(port),
        "token": str(token),
        "pos": [float(pos[0]), float(pos[1]), float(pos[2])],
        "dimension": str(dimension),
    }
