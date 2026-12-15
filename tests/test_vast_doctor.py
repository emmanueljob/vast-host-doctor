import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import vast_doctor


FIXTURES = Path(__file__).resolve().parent / "fixtures"
CLI = FIXTURES.parent.parent / "vast_doctor.py"


class DiagnosticTests(unittest.TestCase):
    def test_mock_cases_via_cli(self):
        cases = {
            "manager-missing": (1, "manager_missing"),
            "nvml-mismatch": (1, "nvml_driver_mismatch"),
            "mount-missing": (1, "docker_mount_missing"),
            "logs-unreadable": (2, "manager_log_unavailable"),
            "marketplace-unknown": (0, "marketplace_check_needed"),
        }
        for name, (exit_code, primary_code) in cases.items():
            with self.subTest(name=name):
                output = subprocess.run(
                    [sys.executable, "-B", str(CLI), "--fixture", str(FIXTURES / f"{name}.json"), "--json"],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(output.returncode, exit_code, output.stderr)
                self.assertEqual(output.stderr, "")
                report = json.loads(output.stdout)
                self.assertEqual(report["mode"], "fixture")
                self.assertEqual(report["schema_version"], 1)
                self.assertEqual(report["primary"]["code"], primary_code)
                self.assertTrue(report["primary"]["next_step"])
                for finding in report["findings"]:
                    if finding["status"] in {"fail", "unknown"}:
                        self.assertTrue(finding["help_url"].startswith("https://"))
                    else:
                        self.assertIsNone(finding["help_url"])
                outbound = next(item for item in report["findings"] if item["check"] == "Outbound HTTPS")
                self.assertEqual(outbound["status"], "skip")
                self.assertNotIn("GPU-mock-private-id", output.stdout)
                self.assertNotIn("mock-log-secret", output.stdout)
                if name == "nvml-mismatch":
                    self.assertIn("manager_restarting", {item["code"] for item in report["findings"]})

    def test_console_prints_links_beside_distinct_failures(self):
        output = subprocess.run(
            [sys.executable, "-B", str(CLI), "--fixture", str(FIXTURES / "nvml-mismatch.json")],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(output.returncode, 1)
        self.assertIn(f"Help  {vast_doctor.OFFLINE_GUIDE}#verify-gpus-are-detected", output.stdout)
        self.assertIn(f"Help  {vast_doctor.OFFLINE_GUIDE}#2-confirm-the-vastai-service-is-running", output.stdout)
        self.assertNotIn("\033", output.stdout)

    def test_optional_network_check_via_cli(self):
        cases = {
            "http_response": ({"exit_code": 0, "stdout": "403"}, 0, "outbound_reachable", "pass"),
            "dns_failure": ({"exit_code": 6, "stderr": "raw curl error"}, 1, "outbound_dns_failed", "fail"),
            "missing_curl": ({"error": "missing_command"}, 2, "outbound_unknown", "unknown"),
        }
        fixture = json.loads((FIXTURES / "marketplace-unknown.json").read_text())
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "network.json"
            for name, (probe, exit_code, code, status) in cases.items():
                with self.subTest(name=name):
                    path.write_text(json.dumps({**fixture, "network": probe}))
                    output = subprocess.run(
                        [sys.executable, "-B", str(CLI), "--fixture", str(path), "--network", "--json"],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(output.returncode, exit_code, output.stderr)
                    self.assertNotIn("raw curl error", output.stdout)
                    report = json.loads(output.stdout)
                    finding = next(item for item in report["findings"] if item["check"] == "Outbound HTTPS")
                    self.assertEqual((finding["code"], finding["status"]), (code, status))

    def test_live_runner_timeout_is_an_incomplete_gpu_check(self):
        command = vast_doctor.PROBES["gpu"]
        with patch("vast_doctor.subprocess.run", side_effect=subprocess.TimeoutExpired(command, 5)):
            result = vast_doctor.run_probe(command)
        finding = vast_doctor.check_gpu(result)
        self.assertEqual(finding.status, "unknown")
        self.assertIn("timed out", finding.evidence)

    def test_gpu_output_through_live_subprocess_runner(self):
        cases = {
            "visible": (
                "printf '%s\\n' 'GPU 0: NVIDIA GeForce RTX 4090 (UUID: GPU-test)'",
                "gpu_visible",
            ),
            "mismatch": (
                "printf '%s\\n' 'Failed to initialize NVML: Driver/library version mismatch' >&2\nexit 18",
                "nvml_driver_mismatch",
            ),
            "no_devices": ("printf '%s\\n' 'No devices were found'\nexit 6", "gpu_unavailable"),
            "unexpected_error": ("printf '%s\\n' 'Unknown Error' >&2\nexit 255", "gpu_unknown"),
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            executable = Path(temp_dir) / "nvidia-smi"
            executable.touch(mode=0o700)
            for case, (script, expected) in cases.items():
                with self.subTest(case=case):
                    executable.write_text(
                        '#!/bin/sh\n[ "$1" = "--list-gpus" ] || exit 2\n' + script + "\n",
                        encoding="utf-8",
                    )
                    result = vast_doctor.run_probe((str(executable), *vast_doctor.PROBES["gpu"][1:]))
                    self.assertEqual(vast_doctor.check_gpu(result).code, expected)

    def test_log_fallback_checks_journal(self):
        results = vast_doctor.load_fixture(FIXTURES / "logs-unreadable.json")
        results["journal"] = vast_doctor.ProbeResult(0, "Started Vast Manager.\n")
        _, primary = vast_doctor.diagnose(results)
        self.assertEqual(primary.code, "marketplace_check_needed")

    def test_log_fallback_reports_journal_permission_when_log_file_is_missing(self):
        results = vast_doctor.load_fixture(FIXTURES / "logs-unreadable.json")
        results["manager_log"] = vast_doctor.ProbeResult(1, stderr="tail: No such file or directory")
        finding = vast_doctor.check_logs(results)
        self.assertEqual(finding.status, "unknown")
        self.assertIn("Permission was denied", finding.evidence)

    def test_zero_free_inodes_is_a_storage_failure(self):
        results = vast_doctor.load_fixture(FIXTURES / "marketplace-unknown.json")
        results["space"] = vast_doctor.ProbeResult(0, "Avail IFree\n100 0\n")
        self.assertEqual(vast_doctor.check_storage(results).code, "docker_storage_exhausted")

    def test_setup_guide_checks(self):
        cases = [
            (vast_doctor.check_installer_log(vast_doctor.ProbeResult(0, "HTTP/2 403\n")), "installer_http_403"),
            (vast_doctor.check_secure_boot(vast_doctor.ProbeResult(0, "SecureBoot enabled\n")), "secure_boot_enabled"),
            (vast_doctor.check_project_quotas(vast_doctor.ProbeResult(0, "xfs rw,prjquota\n")), "xfs_quota_enabled"),
            (vast_doctor.check_project_quotas(vast_doctor.ProbeResult(0, "xfs rw,noquota\n")), "xfs_quota_missing"),
        ]
        gpu = vast_doctor.ProbeResult(0, "GPU 0: Dummy\nGPU 1: Dummy\n")
        for raw, code in [
            ("16384-16393", "host_ports_configured"),
            ("16384-16392", "host_ports_too_few"),
            ("16384-16393\n", "host_ports_invalid"),
            ("65530-65536", "host_ports_invalid"),
        ]:
            cases.append((vast_doctor.check_port_range(vast_doctor.ProbeResult(0, raw), gpu), code))
        for finding, code in cases:
            with self.subTest(code=code):
                self.assertEqual(finding.code, code)

    def test_offline_network_checks(self):
        ping = vast_doctor.ProbeResult(0, "4 packets transmitted, 4 received, 0% packet loss")
        self.assertEqual(vast_doctor.check_ping(ping).code, "ping_ok")
        blocked = vast_doctor.ProbeResult(1, "4 packets transmitted, 0 received, 100% packet loss")
        self.assertEqual(vast_doctor.check_ping(blocked).status, "unknown")

        resolver_only = vast_doctor.ProbeResult(1, "Server: 127.0.0.53\nAddress: 127.0.0.53#53\n")
        self.assertEqual(vast_doctor.check_dns(resolver_only).status, "unknown")
        answer = vast_doctor.ProbeResult(0, resolver_only.stdout + "Name: vast.ai\nAddress: 76.76.21.21\n")
        self.assertEqual(vast_doctor.check_dns(answer).code, "dns_resolves")

        public_ip = vast_doctor.ProbeResult(0, "1.2.3.4\n")
        self.assertEqual(vast_doctor.check_public_ipv4(public_ip, None).code, "public_ipv4_seen")
        private_ip = vast_doctor.ProbeResult(0, "192.168.1.2\n")
        self.assertEqual(vast_doctor.check_public_ipv4(private_ip, None).status, "unknown")
        mismatch = vast_doctor.check_public_ipv4(public_ip, private_ip)
        self.assertEqual(mismatch.code, "public_ipv4_mismatch")
        self.assertNotIn("1.2.3.4", mismatch.evidence)

    def test_offline_gpu_and_kernel_checks(self):
        self.assertEqual(vast_doctor.check_gpu_detail(None, 1, 2).code, "gpu_count_mismatch")
        detail = vast_doctor.ProbeResult(0, "GPU Power Readings: ERR!\n")
        self.assertEqual(vast_doctor.check_gpu_detail(detail, 1, 1).code, "gpu_detail_error")
        denied = vast_doctor.ProbeResult(1, stderr="Insufficient permissions")
        benign = vast_doctor.ProbeResult(0, "PCIe port initialized\n")
        self.assertEqual(vast_doctor.check_kernel_events({"kernel_journal": benign}).code, "kernel_gpu_clear")
        empty = vast_doctor.ProbeResult(1)
        self.assertEqual(vast_doctor.check_kernel_events({"kernel_journal": empty}).code, "kernel_gpu_clear")
        errors = vast_doctor.ProbeResult(0, "NVRM: Xid (PCI:0000:01:00): 79\n")
        finding = vast_doctor.check_kernel_events({"kernel_journal": denied, "kernel_dmesg": errors})
        self.assertEqual(finding.code, "kernel_gpu_errors")
        self.assertNotIn("0000:01:00", finding.evidence)


if __name__ == "__main__":
    unittest.main()
