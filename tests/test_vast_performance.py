import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import vast_doctor
from vast_performance import (
    APP_QUERY, GPU_QUERY, Process, compare_performance, cpu_metrics, gpu_sample,
    process_table, top_cpu_processes,
)


class PerformanceTests(unittest.TestCase):
    def test_cpu_metrics_separate_work_wait_and_steal(self):
        self.assertEqual(
            cpu_metrics((0,) * 8, (40, 0, 10, 30, 15, 0, 0, 5)),
            {"cpu_busy_pct": 50.0, "cpu_io_wait_pct": 15.0, "cpu_steal_pct": 5.0},
        )
        self.assertEqual(cpu_metrics((0,) * 8, (0,) * 8), {})

    def test_process_stat_handles_parentheses_and_ignores_reused_pid(self):
        with TemporaryDirectory() as folder:
            proc = Path(folder)
            process_path = proc / "42"
            process_path.mkdir()
            fields = ["0"] * 20
            fields[11], fields[12], fields[19] = "20", "5", "100"
            (process_path / "stat").write_text("42 (parent) name) S " + " ".join(fields[1:]))
            after = process_table(proc)
            self.assertEqual(after[42], Process("parent) name", 25, 100))
            self.assertEqual(top_cpu_processes(proc, {42: Process("old", 5, 1)}, after, 1, 100), [])
            self.assertEqual(
                top_cpu_processes(proc, {42: Process("parent) name", 5, 100)}, after, 1, 100),
                [(0.2, 42, "Unattributed", None)],
            )

    def test_gpu_processes_and_missing_fields(self):
        responses = {
            GPU_QUERY: vast_doctor.ProbeResult(0, "0, GPU-test-secret, 15, 460, 24576, N/A, 25, 350\n"),
            APP_QUERY: vast_doctor.ProbeResult(0, "GPU-test-secret, 7, 450\n"),
        }
        with TemporaryDirectory() as folder:
            devices, rows, note = gpu_sample(responses.__getitem__, Path(folder), {})
        self.assertEqual((devices[0]["compute_processes"], devices[0]["temperature_c"]), (1, None))
        self.assertEqual(rows, [(0, 7, 450.0, "Unattributed", None)])
        self.assertEqual(note, "")
        self.assertNotIn("GPU-test-secret", json.dumps(devices))

    def test_comparison_checks_gpu_layout_and_cpu_count(self):
        baseline = {
            "performance_schema_version": 1,
            "host": {"logical_cpus": 2, "cpu_busy_pct": 5},
            "top_cpu_cores_by_context": {"System service": 0.2},
            "gpus": [{"index": 0, "memory_used_mib": 100, "memory_total_mib": 8000}],
        }
        current = {
            **baseline,
            "host": {"logical_cpus": 2, "cpu_busy_pct": 55},
            "top_cpu_cores_by_context": {"Your user session": 1.0},
            "gpus": [{"index": 0, "memory_used_mib": 1100, "memory_total_mib": 8000}],
        }
        comparison = compare_performance(current, baseline)
        self.assertEqual(comparison["host"]["cpu_busy_pct"]["change"], 50)
        self.assertEqual(comparison["gpus"][0]["metrics"]["memory_used_mib"]["change"], 1000)
        self.assertEqual(comparison["top_cpu_cores_by_context"]["Your user session"]["change"], 1.0)
        swapped = {**current, "gpus": [{"index": 1, "memory_total_mib": 8000}]}
        self.assertEqual(compare_performance(swapped, baseline)["gpus"], [])
        with self.assertRaises(ValueError):
            compare_performance({**current, "host": {"logical_cpus": 8}}, baseline)

    def test_save_and_compare_baseline_via_cli_hides_process_names(self):
        snapshot = {
            "performance_schema_version": 1,
            "cpu_sample_seconds": 2,
            "host": {"logical_cpus": 2, "cpu_busy_pct": 10},
            "gpus": [],
            "gpu_note": "Unavailable.",
        }
        with TemporaryDirectory() as folder, patch("vast_doctor.platform.system", return_value="Linux"):
            path = Path(folder) / "idle.json"
            with patch("vast_doctor.collect_performance", return_value=(snapshot, [], [])):
                with redirect_stdout(io.StringIO()):
                    self.assertEqual(vast_doctor.main(["--save-baseline", str(path), "--json"]), 0)
                self.assertEqual(json.loads(path.read_text()), snapshot)
            loaded = {**snapshot, "host": {"logical_cpus": 2, "cpu_busy_pct": 70}}
            private = [(1.0, 42, "Your user session", "local-private-workload")]
            with patch("vast_doctor.collect_performance", return_value=(loaded, private, [])):
                with redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(vast_doctor.main(["--compare-baseline", str(path), "--json"]), 0)
                report = json.loads(output.getvalue())
                self.assertEqual(report["comparison"]["host"]["cpu_busy_pct"]["change"], 60)
                self.assertNotIn("local-private-workload", output.getvalue())


if __name__ == "__main__":
    unittest.main()
