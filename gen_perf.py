#!/usr/bin/env python
"""Generate a perf.log for draw optimization verification."""
import sys
import os
import time

# Create a temp directory for saves so the game can run
import tempfile
saves_dir = tempfile.mkdtemp(prefix="blockgame-perf-")

from client.app import Game

# Create game with smoke mode enabled
game = Game(
    smoke=True,
    saves_dir=saves_dir,
    profile_dir=saves_dir,  # profiler logs here
    username="perf",
    width=1280,
    height=720,
)

# Enable profiler
game.perf.enabled = True
game.perf.log_hitches = True
print(f"Profiler enabled, logging to {game.perf.log_path}")

# Run smoke test first to get into playable state
game.run_smoke()

# Now run many ticks to collect performance data
NUM_TICKS = 500
print(f"Running {NUM_TICKS} ticks for profiling...")
start = time.perf_counter()

for i in range(NUM_TICKS):
    game.tick(1/60)
    if i % 100 == 0:
        print(f"  Tick {i}/{NUM_TICKS}")

elapsed = time.perf_counter() - start
print(f"Completed {NUM_TICKS} ticks in {elapsed:.2f}s")

# Save a shot for visual verification
fw, fh = game.get_framebuffer_size()
game._save_shot(fw, fh, "/tmp/blockgame-perf-shot.png")

# Close game
game.close()

# Report perf.log stats
if game.perf.log_path and game.perf.log_path.exists():
    lines = game.perf.log_path.read_text().strip().split("\n")
    print(f"\nperf.log generated: {len(lines)} frames")
    
    # Parse and show top spans
    from collections import defaultdict
    span_totals = defaultdict(float)
    frame_count = 0
    
    for line in lines:
        if line.startswith("frame"):
            frame_count += 1
        elif line.startswith("span "):
            parts = line.split()
            if len(parts) >= 3:
                span_name = parts[1]
                try:
                    ms = float(parts[2])
                    span_totals[span_name] += ms
                except ValueError:
                    pass
    
    if frame_count > 0:
        print(f"\nFrame count: {frame_count}")
        print("\nSpan statistics (avg ms):")
        for name in sorted(span_totals, key=lambda n: span_totals[n], reverse=True):
            avg = span_totals[name] / frame_count
            if avg >= 0.01:  # only show spans >= 0.01ms avg
                pct = (avg / 16.67) * 100  # rough estimate of tick time
                print(f"  {name:20s} {avg:8.3f} ms  ({pct:5.1f}% of tick)")

print("\nDone.")
