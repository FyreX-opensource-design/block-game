"""Frame profiler for hitch hunting.

F3 toggles the on-screen overlay. ``/perf`` prints a sample in chat.
``/perf log on`` appends hitch lines to ``perf.log``. Spans are always
recorded so the first overlay frame already has a breakdown.
"""

from __future__ import annotations

import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path


HITCH_MS = 33.0
HISTORY = 180


class _Span:
    def __init__(self, profiler, name):
        self.profiler = profiler
        self.name = name

    def __enter__(self):
        self.profiler.begin(self.name)
        return self

    def __exit__(self, *_exc):
        self.profiler.end(self.name)


class FrameProfiler:
    def __init__(self, log_path=None):
        self.enabled = False
        self.log_hitches = False
        self.log_all = False
        self.hitch_ms = HITCH_MS
        self.log_path = Path(log_path) if log_path else None
        self._starts = {}
        self._acc = {}
        self._smooth = {}
        self.extras = {}
        self.fps = 0.0
        self.frame_ms = 0.0
        self._frame_t0 = time.perf_counter()
        self.history = deque(maxlen=HISTORY)
        self._log_intro = False

    def now(self):
        """Return high-resolution timestamp in nanoseconds."""
        return time.perf_counter_ns()

    def span(self, name):
        return _Span(self, name)

    def begin(self, name):
        self._starts[name] = time.perf_counter()

    def end(self, name):
        started = self._starts.pop(name, None)
        if started is None:
            return
        self._acc[name] = self._acc.get(name, 0.0) + (time.perf_counter() - started)

    def note(self, key, value):
        self.extras[key] = value

    def finish_frame(self):
        now = time.perf_counter()
        dt = now - self._frame_t0
        self._frame_t0 = now
        self.frame_ms = dt * 1000.0
        if dt > 1e-6:
            inst = 1.0 / dt
            self.fps = inst if self.fps <= 0.0 else self.fps * 0.85 + inst * 0.15
        names = set(self._smooth) | set(self._acc)
        snapshot = {}
        for name in names:
            sample = self._acc.get(name, 0.0) * 1000.0
            prev = self._smooth.get(name, sample)
            self._smooth[name] = prev * 0.75 + sample * 0.25
            snapshot[name] = sample
        record = {
            "ms": self.frame_ms,
            "fps": self.fps,
            "spans": snapshot,
            "extras": dict(self.extras),
            "t": now,
        }
        self.history.append(record)
        self._acc.clear()
        self._starts.clear()
        self._write_log(record)

    def _write_log(self, record):
        if self.log_path is None:
            return
        hitch = record["ms"] >= self.hitch_ms
        if not self.log_all and not (self.log_hitches and hitch):
            return
        if not self._log_intro:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_intro = True
        stamp = datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]
        parts = [f"{stamp}  {record['ms']:6.1f}ms  {record['fps']:5.1f}fps"]
        for name, ms in sorted(record["spans"].items(), key=lambda row: -row[1]):
            if ms >= 0.05:
                parts.append(f"{name}={ms:.1f}")
        for key, value in record["extras"].items():
            parts.append(f"{key}={value}")
        if hitch:
            parts.append("HITCH")
        try:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(" ".join(parts) + "\n")
        except OSError:
            pass

    def lines(self):
        rows = [f"{self.fps:5.1f} fps   {self.frame_ms:5.1f} ms/frame"]
        if len(self.history) >= 8:
            recent = [row["ms"] for row in list(self.history)[-60:]]
            rows.append(
                f"avg {sum(recent) / len(recent):5.1f}  p95 {_percentile(recent, 0.95):5.1f}  max {max(recent):5.1f}"
            )
        for name, ms in sorted(self._smooth.items(), key=lambda row: -row[1]):
            if ms < 0.05:
                continue
            rows.append(f"{ms:5.2f} ms  {name}")
        tick_ms = self._smooth.get("tick", 0.0)
        draw_ms = self._smooth.get("draw", 0.0)
        other = self.frame_ms - tick_ms - draw_ms
        if other >= 0.5:
            rows.append(f"{other:5.2f} ms  other")
        for key, value in self.extras.items():
            rows.append(f"{key}  {value}")
        if self.log_path is not None and (self.log_hitches or self.log_all):
            rows.append(f"log  {self.log_path.name}")
        return rows

    def dump(self):
        return " | ".join(self.lines())

    def save_history(self, path=None):
        """Write the ring buffer to a file. Returns the path, or None."""
        dest = Path(path) if path else None
        if dest is None and self.log_path is not None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
            dest = self.log_path.with_name(f"perf-{stamp}.log")
        if dest is None:
            dest = Path(f"perf-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}.log")
        dest.parent.mkdir(parents=True, exist_ok=True)
        lines = ["# ms fps | spans | extras"]
        for row in self.history:
            spans = " ".join(
                f"{name}={ms:.1f}"
                for name, ms in sorted(row["spans"].items(), key=lambda item: -item[1])
                if ms >= 0.05
            )
            extras = " ".join(f"{key}={value}" for key, value in row["extras"].items())
            lines.append(f"{row['ms']:6.1f} {row['fps']:5.1f}  {spans}  {extras}".rstrip())
        dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return dest


def _percentile(values, fraction):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]
