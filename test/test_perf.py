import tempfile
import unittest
from pathlib import Path

from server.perf import FrameProfiler


class FrameProfilerTests(unittest.TestCase):
    def test_spans_record_before_the_overlay_is_on(self):
        perf = FrameProfiler()
        with perf.span("fluids"):
            total = sum(i * i for i in range(8000))
        self.assertGreater(total, 0)
        perf.finish_frame()
        text = "\n".join(perf.lines())
        self.assertIn("fps", text)
        self.assertIn("fluids", text)

    def test_enabled_profiler_records_a_span(self):
        perf = FrameProfiler()
        perf.enabled = True
        with perf.span("mesh"):
            total = sum(i * i for i in range(20000))
        self.assertGreater(total, 0)
        perf.note("dirty chunks", 3)
        perf.finish_frame()
        text = "\n".join(perf.lines())
        self.assertIn("fps", text)
        self.assertIn("mesh", text)
        self.assertIn("dirty chunks", text)
        self.assertIn("ms", perf.dump())

    def test_hitch_log_and_history_save(self):
        with tempfile.TemporaryDirectory() as folder:
            log_path = Path(folder) / "perf.log"
            perf = FrameProfiler(log_path=log_path)
            perf.log_hitches = True
            perf.hitch_ms = 0.0
            with perf.span("tick"):
                sum(i for i in range(5000))
            perf.note("chunks", 12)
            perf.finish_frame()
            self.assertTrue(log_path.is_file())
            logged = log_path.read_text(encoding="utf-8")
            self.assertIn("tick", logged)
            self.assertIn("HITCH", logged)
            saved = perf.save_history(Path(folder) / "perf-dump.log")
            self.assertTrue(saved.is_file())
            dump = saved.read_text(encoding="utf-8")
            self.assertIn("tick", dump)
            self.assertEqual(len(perf.history), 1)
