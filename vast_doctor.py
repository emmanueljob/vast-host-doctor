"""Read-only diagnostics for a Vast.ai Ubuntu host."""

import argparse
import ipaddress
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import textwrap
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Mapping, Optional

from vast_performance import collect_performance, compare_performance, observations, print_performance


__version__ = "0.1.0"


PROBES = {
    "os": ("cat", "/etc/os-release"),
    "manager": ("systemctl", "show", "--property=LoadState,ActiveState,SubState,ActiveEnterTimestamp,NRestarts", "vastai.service"),
    "gpu": ("nvidia-smi", "--list-gpus"),
    "gpu_detail": ("nvidia-smi", "-q"),
    "docker": ("systemctl", "show", "--property=LoadState,ActiveState,SubState", "docker.service"),
    "docker_config": ("cat", "/etc/docker/daemon.json"),
    "toolkit": ("nvidia-ctk", "--version"),
    "mount": ("findmnt", "--noheadings", "--output", "FSTYPE,OPTIONS", "--mountpoint", "/var/lib/docker"),
    "space": ("df", "--block-size=1", "--output=avail,iavail", "--", "/var/lib/docker"),
    "manager_log": ("tail", "-c", "32768", "--", "/var/lib/vastai_kaalia/kaalia.log"),
    "journal": ("journalctl", "--unit=vastai.service", "--lines=40", "--no-pager", "--quiet"),
    "installer_log": ("tail", "-c", "32768", "--", "vast_host_install.log"),
    "port_range": ("head", "-c", "64", "--", "/var/lib/vastai_kaalia/host_port_range"),
    "secure_boot": ("mokutil", "--sb-state"),
    "kernel_journal": (
        "journalctl", "-k", "-b", "--no-pager", "--quiet", "--lines=150",
        "--grep=(?i)nvrm|xid|pcie|pci express|aer:",
    ),
    "kernel_dmesg": ("dmesg", "-T"),
    "ping": ("ping", "-c", "4", "-w", "4", "-W", "1", "1.1.1.1"),
    "dns": ("nslookup", "-timeout=2", "-retry=1", "vast.ai"),
    "public_ip": (
        "curl", "--disable", "--silent", "--show-error", "--fail", "--ipv4",
        "--noproxy", "*", "--connect-timeout", "3", "--max-time", "4", "https://ifconfig.me/ip",
    ),
    "configured_ip": ("head", "-c", "64", "--", "/var/lib/vastai_kaalia/host_ipaddr"),
    "network": (
        "curl", "--disable", "--silent", "--show-error", "--head",
        "--noproxy", "*", "--connect-timeout", "3", "--max-time", "4",
        "--output", "/dev/null", "--write-out", "%{http_code}", "https://cloud.vast.ai/",
    ),
}

HELP_CHECKS = """What Vast Host Doctor checks
  Ubuntu and Vast Manager     Ubuntu release, systemd service state, recent log signatures
  Manager installer log      Recent HTTP 403 or install errors in vast_host_install.log
  NVIDIA driver and GPUs      Whether nvidia-smi can see GPUs or reports a driver error
  GPU detail and kernel logs  GPU health output and NVIDIA/PCIe errors from this boot
  Secure Boot                 Firmware state when mokutil can read it
  Docker service and config   Whether Docker is running and declares an NVIDIA runtime
  NVIDIA Container Toolkit    Whether the nvidia-ctk command is available
  Docker storage              XFS at /var/lib/docker, project quotas, space and inodes
  Host port configuration     Configured range syntax and ports per visible GPU
  Offline network checks      Ping 1.1.1.1, resolve vast.ai, look up public IPv4 with
                              ifconfig.me, and reach cloud.vast.ai over HTTPS
  Performance mode           Sample CPU, pressure, GPU metrics and visible work;
                              save an idle baseline and compare during a workload

Run from the Manager install directory to include its installer log, or use
--install-log. External port reachability, bandwidth, GPU workload tests,
and marketplace registration require separate validation.

Report statuses
  PASS     The named check succeeded
  FAIL     The check found a problem
  UNKNOWN  The check could not establish a result
  SKIP     The optional check was not enabled
  INFO     An observation that does not determine readiness

Failed and inconclusive checks include troubleshooting links.
Exits 0 after checks pass, 1 for a failure, or 2 for an incomplete result or usage error.
"""

OFFLINE_GUIDE = "https://docs.vast.ai/host/machine-offline"
HOST_SETUP_GUIDE = "https://cloud.vast.ai/host/setup/"
DOCKER_GUIDE = "https://docs.docker.com/engine/daemon/troubleshoot/"
CHECK_GUIDES = {
    "Internet ICMP": f"{OFFLINE_GUIDE}#check-basic-connectivity",
    "Vast.ai DNS": f"{OFFLINE_GUIDE}#check-dns-resolution",
    "Public IPv4": f"{OFFLINE_GUIDE}#check-your-public-ipv4-address",
    "Outbound HTTPS": f"{OFFLINE_GUIDE}#1-verify-internet-connectivity",
    "Operating system": HOST_SETUP_GUIDE,
    "Vast Manager service": f"{OFFLINE_GUIDE}#2-confirm-the-vastai-service-is-running",
    "Manager installer log": HOST_SETUP_GUIDE,
    "NVIDIA driver and GPUs": f"{OFFLINE_GUIDE}#verify-gpus-are-detected",
    "GPU detail and count": f"{OFFLINE_GUIDE}#debugging-commands",
    "Kernel GPU and PCIe logs": f"{OFFLINE_GUIDE}#debugging-commands",
    "Docker service": DOCKER_GUIDE,
    "Docker storage": HOST_SETUP_GUIDE,
    "XFS project quotas": HOST_SETUP_GUIDE,
    "Docker runtime config": DOCKER_GUIDE,
    "NVIDIA Container Toolkit": "https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html",
    "Vast Manager logs": f"{OFFLINE_GUIDE}#debugging-commands",
    "Configured host ports": HOST_SETUP_GUIDE,
}
FINDING_GUIDES = {
    "manager_missing": HOST_SETUP_GUIDE,
    "docker_storage_exhausted": (
        "https://vast-ai.crisp.help/en/article/expanding-varlibdocker-storage-on-a-vastai-host-q4hwi5/"
    ),
}


@dataclass(frozen=True)
class ProbeResult:
    exit_code: Optional[int] = None
    stdout: str = ""
    stderr: str = ""
    error: str = ""

    @property
    def ok(self):
        return self.exit_code == 0 and not self.error

    @property
    def text(self):
        return (self.stdout + "\n" + self.stderr).casefold()


@dataclass(frozen=True)
class Finding:
    code: str
    status: str
    evidence: str
    next_step: str = ""
    check: str = ""
    help_url: Optional[str] = None


def run_probe(command):
    try:
        result = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True,
            encoding="utf-8", errors="replace", timeout=5,
            env={**os.environ, "LC_ALL": "C"}, check=False,
        )
    except FileNotFoundError:
        return ProbeResult(error="missing_command")
    except subprocess.TimeoutExpired:
        return ProbeResult(error="timeout")
    except OSError:
        return ProbeResult(error="unavailable")
    return ProbeResult(result.returncode, result.stdout, result.stderr)


def collect(probe, network=False, supplemental=False):
    results = {}
    for name in ("os", "manager", "gpu", "docker", "docker_config", "toolkit", "mount", "manager_log"):
        results[name] = probe(name)
    if results["mount"].ok and results["mount"].stdout.strip():
        results["space"] = probe("space")
    if not results["manager_log"].ok or not results["manager_log"].stdout.strip():
        results["journal"] = probe("journal")
    if supplemental:
        for name in ("installer_log", "port_range", "secure_boot", "kernel_journal"):
            results[name] = probe(name)
        if not journal_readable(results["kernel_journal"]):
            results["kernel_dmesg"] = probe("kernel_dmesg")
        if gpu_count(results["gpu"]):
            results["gpu_detail"] = probe("gpu_detail")
    if network:
        for name in ("network", "ping", "dns", "public_ip", "configured_ip"):
            results[name] = probe(name)
    return results


def properties(result):
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)


def incomplete(code, subject, result, next_step):
    if result.error == "timeout":
        evidence = f"{subject} did not respond before the probe timed out."
    elif result.error == "missing_command":
        evidence = f"The command needed to check {subject} is unavailable."
    elif any(message in result.text for message in (
        "permission denied", "insufficient permission", "access denied", "operation not permitted",
    )):
        evidence = f"Permission was denied while checking {subject}."
    else:
        evidence = f"Could not confirm {subject}."
    return Finding(code, "unknown", evidence, next_step)


def check_os(result):
    values = properties(result)
    system = values.get("ID", "").strip('"\'')
    if result.ok and system == "ubuntu":
        version = values.get("VERSION_ID", "").strip('"\'')
        if re.fullmatch(r"[0-9]{2}\.[0-9]{2}", version):
            return Finding("ubuntu", "pass", f"The host identifies itself as Ubuntu {version}.")
        return Finding("ubuntu", "pass", "The host identifies itself as Ubuntu.")
    return incomplete(
        "ubuntu_unknown", "the Ubuntu environment", result,
        "Compare the operating system with the Vast.ai Host Setup guide.",
    )


def check_service(result, name, code):
    values = properties(result)
    next_step = f"Inspect systemctl status {name} on the host."
    if values.get("LoadState") == "not-found":
        return Finding(f"{code}_missing", "fail", f"systemd could not find {name}.", next_step)
    if not result.ok or values.get("LoadState") != "loaded":
        return incomplete(f"{code}_unknown", name, result, next_step)
    if values.get("SubState") == "auto-restart":
        return Finding(f"{code}_restarting", "fail", f"{name} is waiting to restart after an exit.", next_step)
    active_state = values.get("ActiveState")
    if active_state == "active" and values.get("SubState") == "running":
        evidence = f"systemd reports {name} running."
        started = values.get("ActiveEnterTimestamp", "")
        if re.fullmatch(r"[A-Z][a-z]{2} [0-9]{4}-[0-9]{2}-[0-9]{2} [0-9:]{8} [A-Za-z0-9+:-]{1,10}", started):
            evidence += f" Active since {started}."
        restarts = values.get("NRestarts", "")
        if re.fullmatch(r"[1-9][0-9]{0,8}", restarts):
            evidence += f" systemd recorded {restarts} automatic restart(s)."
        return Finding(f"{code}_running", "pass", evidence)
    if active_state in {"inactive", "failed"}:
        return Finding(f"{code}_stopped", "fail", f"systemd reports {name} {active_state}.", next_step)
    return incomplete(f"{code}_unknown", name, result, next_step)


DRIVER_MISMATCH = "driver/library version mismatch"


def check_gpu(result):
    next_step = "Run nvidia-smi -L on the host and inspect its result."
    if DRIVER_MISMATCH in result.text:
        return Finding(
            "nvml_driver_mismatch", "fail",
            "nvidia-smi reports an NVML driver/library version mismatch.",
            "Compare the loaded NVIDIA driver with the installed user-space driver. "
            "If a driver update is pending a reboot, plan maintenance, then rerun this check.",
        )
    if result.ok:
        count = gpu_count(result)
        if count == 1:
            return Finding("gpu_visible", "pass", "nvidia-smi detected one GPU through the NVIDIA driver.")
        if count > 1:
            return Finding("gpu_visible", "pass", f"nvidia-smi detected {count} GPUs through the NVIDIA driver.")
    if "no devices were found" in result.text:
        return Finding("gpu_unavailable", "fail", "nvidia-smi reported no visible GPUs.", next_step)
    if "couldn't communicate with the nvidia driver" in result.text:
        return Finding("gpu_unavailable", "fail", "nvidia-smi could not communicate with the NVIDIA driver.", next_step)
    return incomplete("gpu_unknown", "GPU access", result, next_step)


def gpu_count(result):
    if not result.ok:
        return 0
    return sum(line.startswith("GPU ") for line in result.stdout.splitlines())


def check_gpu_detail(result, detected, expected):
    if expected is not None and detected and detected != expected:
        return Finding(
            "gpu_count_mismatch", "fail", f"Expected {expected} GPUs. nvidia-smi detected {detected}.",
            "Check GPU power, PCIe seating, and kernel Xid or PCIe error messages.",
        )
    if result is None:
        return Finding("gpu_detail_skipped", "skip", "Detailed GPU diagnostics require a visible GPU.")
    if any(marker in result.text for marker in ("err!", "unknown error", "fallen off the bus")):
        return Finding(
            "gpu_detail_error", "fail", "The detailed NVIDIA report contains a GPU error marker.",
            "Review nvidia-smi -q and recent NVIDIA or PCIe kernel messages locally.",
        )
    if result.ok and result.stdout.strip():
        return Finding("gpu_detail_readable", "pass", "The detailed NVIDIA report had no recognized error markers.")
    return incomplete(
        "gpu_detail_unknown", "the detailed NVIDIA report", result,
        "Check whether nvidia-smi -q completes on the host.",
    )


KERNEL_GPU_ERROR = re.compile(
    r"\bnvrm:\s+xid\b|\bxid\s*\(pci|\bgpu\b.*fell off the bus"
    r"|\baer:.*(?:error|fatal)|\bpcie\b.*(?:uncorrected|bus error|link down)", re.IGNORECASE,
)


def check_kernel_events(results):
    journal = results.get("kernel_journal")
    if journal is None:
        return Finding("kernel_gpu_skipped", "skip", "The replay does not include kernel logs.")
    fallback = results.get("kernel_dmesg")
    if journal_readable(journal):
        source = journal
    elif fallback is not None and fallback.ok:
        source = fallback
    else:
        return incomplete(
            "kernel_gpu_unknown", "current-boot NVIDIA and PCIe kernel messages", journal,
            "Have an authorized host operator review current-boot kernel logs.",
        )
    matches = sum(bool(KERNEL_GPU_ERROR.search(line)) for line in source.stdout.splitlines())
    if matches:
        return Finding(
            "kernel_gpu_errors", "info",
            f"Found {matches} NVIDIA Xid, GPU bus, or PCIe error line(s) in the current-boot sample.",
            "Match the error timestamps to the outage and inspect the affected GPU or link.",
        )
    return Finding("kernel_gpu_clear", "info", "No recognized NVIDIA or PCIe errors in the current-boot sample.")


def journal_readable(result):
    # journalctl --grep can return 1 silently when there are no matching entries.
    return result.ok or (result.exit_code == 1 and not result.error and not result.text.strip())

def check_toolkit(result):
    if result.ok:
        return Finding("toolkit_present", "pass", "nvidia-ctk is available.")
    return incomplete(
        "toolkit_unknown", "the NVIDIA Container Toolkit", result,
        "Check the NVIDIA Container Toolkit installation for this host.",
    )


def check_docker_config(result):
    next_step = "Review the Docker daemon configuration used by this host."
    if not result.ok:
        if "no such file or directory" in result.text:
            return Finding("docker_config_default", "info", "There is no file at /etc/docker/daemon.json.")
        return incomplete("docker_config_unknown", "the standard Docker daemon config", result, next_step)
    try:
        config = json.loads(result.stdout)
    except ValueError:
        return Finding("docker_config_invalid", "unknown", "/etc/docker/daemon.json is invalid JSON.", next_step)
    if not isinstance(config, dict):
        return Finding("docker_config_invalid", "unknown", "/etc/docker/daemon.json must contain a JSON object.", next_step)
    runtimes = config.get("runtimes")
    if isinstance(runtimes, dict) and "nvidia" in runtimes:
        return Finding("docker_nvidia_configured", "info", "/etc/docker/daemon.json defines an NVIDIA runtime.")
    return Finding("docker_nvidia_unlisted", "info", "/etc/docker/daemon.json has no NVIDIA runtime entry.")


def check_storage(results):
    mount = results["mount"]
    next_step = "Check the expected Docker mount with findmnt --mountpoint /var/lib/docker."
    if mount.exit_code == 1 and not mount.error and not mount.text.strip():
        return Finding(
            "docker_mount_missing", "fail",
            "There is no mount at the standard Vast.ai Docker storage path /var/lib/docker.",
            next_step + " If you configured a different storage path, verify that mount instead.",
        )
    if not mount.ok or not mount.stdout.strip():
        return incomplete("docker_mount_unknown", "the Docker storage mount", mount, next_step)
    if mount.stdout.split()[0] != "xfs":
        return Finding(
            "docker_mount_not_xfs", "unknown",
            "The filesystem at /var/lib/docker differs from the XFS layout in Vast.ai Host Setup.",
            "Verify whether the storage layout was customized.",
        )

    space = results["space"]
    if space.ok:
        lines = space.stdout.splitlines()
        fields = lines[-1].split() if len(lines) >= 2 else []
        if len(fields) == 2 and all(re.fullmatch(r"[0-9]{1,24}", value) for value in fields):
            available_bytes, free_inodes = map(int, fields)
            if available_bytes == 0 or free_inodes == 0:
                return Finding(
                    "docker_storage_exhausted", "fail",
                    "XFS Docker storage reports no available disk space or no free inodes.",
                    "Inspect space and inode usage with df before planning any cleanup.",
                )
            space_available = f"{available_bytes:,} bytes"
            if available_bytes >= 1024 ** 3:
                space_available = f"{available_bytes / 1024 ** 3:,.1f} GiB"
            return Finding(
                "docker_storage_ready", "pass",
                f"XFS at /var/lib/docker has {space_available} available and {free_inodes:,} free inodes.",
            )
    return incomplete("docker_space_unknown", "free space and inodes on the Docker mount", space, next_step)


def check_project_quotas(mount):
    fields = mount.stdout.split()
    if not mount.ok or len(fields) != 2 or fields[0] != "xfs":
        return Finding("xfs_quota_skipped", "skip", "Project quota checking requires a readable XFS Docker mount.")
    if {"pquota", "prjquota"} & set(fields[1].split(",")):
        return Finding("xfs_quota_enabled", "pass", "The XFS Docker mount has project quotas enabled.")
    return Finding(
        "xfs_quota_missing", "fail", "The XFS Docker mount does not report enabled project quotas.",
        "Check the mount options against the Vast.ai Host Setup guide before changing storage.",
    )


def check_installer_log(result):
    if result is None:
        return Finding("installer_log_skipped", "skip", "The replay does not include an installer log.")
    if "no such file or directory" in result.stderr.casefold():
        return Finding(
            "installer_log_missing", "info",
            "vast_host_install.log was not found. Use --install-log if it is in another directory.",
        )
    if not result.ok:
        return incomplete(
            "installer_log_unknown", "the Vast Manager installer log", result,
            "Check that your host account can read the installer log.",
        )
    if re.search(r"\b(?:http(?:/[\d.]+)?(?: error)?|error:)\s+403\b|\b403\s+forbidden\b", result.text):
        return Finding(
            "installer_http_403", "info", "The installer log contains an HTTP 403 rejection.",
            "Check the hosting agreement and team machine permissions, then obtain a fresh install command.",
        )
    if re.search(r"^\s*(?:\[error\]|error:)|\bdaemon update failed\b", result.text, re.MULTILINE):
        return Finding(
            "installer_log_error", "info", "The installer log contains an error marker.",
            "Inspect the installer log privately for the full error.",
        )
    return Finding("installer_log_readable", "info", "Recent installer log output contains no recognized error markers.")


def check_port_range(result, gpu):
    if result is None:
        return Finding("host_ports_skipped", "skip", "The replay does not include a configured port range.")
    if "no such file or directory" in result.stderr.casefold():
        return Finding("host_ports_missing", "info", "No Vast Manager port range file was found.")
    next_step = "Review the configured range at /var/lib/vastai_kaalia/host_port_range."
    if not result.ok:
        return incomplete("host_ports_unknown", "the Vast Manager port range", result, next_step)
    match = re.fullmatch(r"([0-9]{1,5})-([0-9]{1,5})", result.stdout)
    if match is None or not 1 <= int(match[1]) <= int(match[2]) <= 65535:
        return Finding(
            "host_ports_invalid", "fail",
            "The Vast Manager port range must be a continuous start-end range with no trailing newline.",
            next_step,
        )
    available = int(match[2]) - int(match[1]) + 1
    count = gpu_count(gpu)
    if count and available < 5 * count:
        return Finding(
            "host_ports_too_few", "fail", f"{available:,} ports are configured for {count} visible GPUs.",
            "Configure at least five ports per GPU and verify external TCP and UDP reachability.",
        )
    if not count:
        return Finding("host_ports_unverified", "info", f"{available:,} ports are configured. GPU count is unavailable.")
    return Finding(
        "host_ports_configured", "pass", f"{available:,} ports are configured, meeting the five-per-GPU minimum.",
    )


def check_secure_boot(result):
    if result is None:
        return Finding("secure_boot_skipped", "skip", "The replay does not include a Secure Boot reading.")
    if result.ok and "secureboot disabled" in result.text:
        return Finding("secure_boot_disabled", "pass", "Firmware reports Secure Boot disabled.")
    if result.ok and "secureboot enabled" in result.text:
        return Finding(
            "secure_boot_enabled", "info", "Firmware reports Secure Boot enabled.",
            "If the NVIDIA driver cannot load, verify its module signature and firmware settings.",
        )
    return Finding("secure_boot_unavailable", "info", "Secure Boot state is unavailable from mokutil.")


def check_logs(results):
    log = results["manager_log"]
    journal = results.get("journal")
    readable = []
    if log.ok and log.stdout.strip():
        readable.append(log)
    if journal and journal.ok and journal.stdout.strip() not in {"", "-- No entries --"}:
        readable.append(journal)
    if not readable:
        result = log
        if journal and not journal.ok and (log.ok or "no such file or directory" in log.text):
            result = journal
        return incomplete(
            "manager_log_unavailable", "recent Vast Manager logs", result,
            "Review the Manager log or service journal with an authorized host account, then rerun.",
        )
    if any(DRIVER_MISMATCH in result.text for result in readable):
        return Finding(
            "manager_log_driver_mismatch", "info",
            "Recent Manager log output mentions an NVML driver/library mismatch.",
            "Use the current nvidia-smi result to check whether the mismatch persists.",
        )
    return Finding("manager_log_readable", "info", "Recent Vast Manager log output was readable.")


def check_network(result):
    if result is None:
        return Finding("outbound_skipped", "skip", "Use --network to check direct HTTPS to cloud.vast.ai.")
    http_status = result.stdout.strip()
    if result.ok and re.fullmatch(r"[1-5][0-9]{2}", http_status):
        return Finding(
            "outbound_reachable", "pass",
            f"cloud.vast.ai responded over direct HTTPS (HTTP {http_status}).",
        )
    failures = {
        6: ("outbound_dns_failed", "DNS could not resolve cloud.vast.ai.", "Check the host's DNS resolver."),
        7: ("outbound_connect_failed", "Could not connect to cloud.vast.ai on TCP port 443.",
            "Check the host's route and outbound firewall."),
        28: ("outbound_timeout", "The connection to cloud.vast.ai timed out.",
             "Check outbound HTTPS and rerun with --network."),
        35: ("outbound_tls_failed", "The TLS handshake with cloud.vast.ai failed.",
             "Check the host clock and TLS settings."),
        60: ("outbound_certificate_failed", "Could not verify the certificate for cloud.vast.ai.",
             "Check the host clock and trusted CA certificates."),
    }
    if not result.error and result.exit_code in failures:
        code, evidence, next_step = failures[result.exit_code]
        return Finding(code, "fail", evidence, next_step)
    return incomplete(
        "outbound_unknown", "outbound HTTPS to cloud.vast.ai", result,
        "Check that curl is available and direct outbound HTTPS is permitted.",
    )


def check_ping(result):
    if result is None:
        return Finding("ping_skipped", "skip", "Use --network to send four ICMP requests to 1.1.1.1.")
    packets = re.search(r"(\d+) packets transmitted, (\d+)(?: packets)? received", result.stdout)
    if packets is not None:
        sent, received = map(int, packets.groups())
        if sent == received == 4:
            return Finding("ping_ok", "pass", "1.1.1.1 replied to all four ICMP requests.")
        return Finding(
            "ping_loss", "unknown", f"1.1.1.1 replied to {received} of {sent} ICMP requests.",
            "Check the DNS and HTTPS results too. A firewall or NAT can filter ICMP.",
        )
    if "network is unreachable" in result.text:
        return Finding("ping_no_route", "fail", "The host reports no network route to 1.1.1.1.", "Check the default route.")
    return incomplete("ping_unknown", "ICMP connectivity to 1.1.1.1", result, "Check the host's IP routing and ICMP policy.")


def check_dns(result):
    if result is None:
        return Finding("dns_skipped", "skip", "Use --network to check DNS resolution for vast.ai.")
    found_answer = False
    for line in result.stdout.splitlines():
        if line.lower().startswith("name:") and line.split(":", 1)[1].strip().lower().rstrip(".") == "vast.ai":
            found_answer = True
        if found_answer and line.startswith("Address:"):
            try:
                ipaddress.ip_address(line.split(":", 1)[1].strip())
            except ValueError:
                continue
            if result.ok:
                return Finding("dns_resolves", "pass", "The host DNS resolver returned an address for vast.ai.")
    if any(message in result.text for message in ("nxdomain", "servfail", "no servers could be reached", "refused")):
        return Finding("dns_failed", "fail", "The host DNS resolver could not resolve vast.ai.", "Check the configured DNS resolver.")
    return incomplete("dns_unknown", "DNS resolution for vast.ai", result, "Run nslookup vast.ai with the host's configured resolver.")


def check_public_ipv4(result, configured):
    if result is None:
        return Finding("public_ipv4_skipped", "skip", "Use --network to look up the outbound IPv4 via ifconfig.me.")
    if result.ok:
        try:
            address = ipaddress.IPv4Address(result.stdout.strip())
        except ValueError:
            address = None
        if address and address.is_global and not address.is_multicast:
            if configured is not None and configured.ok and configured.stdout.strip() != str(address):
                return Finding(
                    "public_ipv4_mismatch", "info",
                    "The observed public IPv4 differs from the host's configured Vast IP override.",
                    "Verify the router's forwarding address and whether asymmetric routing is intentional.",
                )
            return Finding("public_ipv4_seen", "pass", "ifconfig.me returned a public IPv4 for this host.")
    if result.exit_code in {6, 7, 28, 35, 60}:
        return Finding(
            "public_ipv4_unreachable", "fail", "Could not reach ifconfig.me over direct IPv4 HTTPS.",
            "Compare the DNS and Vast.ai HTTPS checks and review outbound routing, VPN, or proxy settings.",
        )
    return incomplete(
        "public_ipv4_unknown", "the public IPv4 lookup", result,
        "Check whether curl can reach ifconfig.me over direct IPv4 HTTPS.",
    )


def label_finding(check, finding):
    help_url = None
    if finding.status in {"fail", "unknown"}:
        help_url = FINDING_GUIDES.get(finding.code) or CHECK_GUIDES.get(check, OFFLINE_GUIDE)
    return replace(finding, check=check, help_url=help_url)


def diagnose(results: Mapping[str, ProbeResult], expected_gpus=None):
    manager = check_service(results["manager"], "vastai.service", "manager")
    if manager.code == "manager_missing":
        manager = Finding(
            manager.code, manager.status, manager.evidence,
            "Review the Vast.ai Manager installer log, then rerun once the installer registers the service.",
        )
    checks = {
        "Internet ICMP": check_ping(results.get("ping")),
        "Vast.ai DNS": check_dns(results.get("dns")),
        "Public IPv4": check_public_ipv4(results.get("public_ip"), results.get("configured_ip")),
        "Outbound HTTPS": check_network(results.get("network")),
        "Operating system": check_os(results["os"]),
        "Vast Manager service": manager,
        "Manager installer log": check_installer_log(results.get("installer_log")),
        "NVIDIA driver and GPUs": check_gpu(results["gpu"]),
        "GPU detail and count": check_gpu_detail(results.get("gpu_detail"), gpu_count(results["gpu"]), expected_gpus),
        "Kernel GPU and PCIe logs": check_kernel_events(results),
        "Secure Boot": check_secure_boot(results.get("secure_boot")),
        "Docker service": check_service(results["docker"], "docker.service", "docker"),
        "Docker storage": check_storage(results),
        "XFS project quotas": check_project_quotas(results["mount"]),
        "Docker runtime config": check_docker_config(results["docker_config"]),
        "NVIDIA Container Toolkit": check_toolkit(results["toolkit"]),
        "Vast Manager logs": check_logs(results),
        "Configured host ports": check_port_range(results.get("port_range"), results["gpu"]),
    }
    findings = [label_finding(check, finding) for check, finding in checks.items()]
    # Keep the display grouped by component while choosing a diagnosis by dependency.
    order = ("Internet ICMP", "Vast.ai DNS", "Public IPv4", "Outbound HTTPS") + (
        ("Vast Manager service", "NVIDIA driver and GPUs", "GPU detail and count", "Docker storage", "Docker service")
        if manager.code == "manager_missing"
        else ("NVIDIA driver and GPUs", "GPU detail and count", "Docker storage", "Docker service", "Vast Manager service")
    )
    ranked = sorted(findings, key=lambda finding: order.index(finding.check) if finding.check in order else len(order))
    blocker = next((finding for finding in ranked if finding.status == "fail"), None)
    if blocker is None:
        blocker = next((finding for finding in ranked if finding.status == "unknown"), None)
    if blocker is None:
        blocker = Finding(
            "marketplace_check_needed", "info",
            "The completed checks passed. Confirm host registration and marketplace status in Vast.ai.",
            "Open Host → Machines in the Vast.ai Console. If the machine is offline, review the controller "
            "recovery and Support sections at docs.vast.ai/host/machine-offline.",
            "Marketplace registration",
        )
    return findings, blocker


def load_fixture(path, network=False):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError
    results = {}
    for name, entry in data.items():
        if name not in PROBES or not isinstance(entry, dict):
            raise ValueError
        result = ProbeResult(**entry)
        if result.exit_code is not None and type(result.exit_code) is not int:
            raise ValueError
        if not all(isinstance(value, str) for value in (result.stdout, result.stderr, result.error)):
            raise ValueError
        results[name] = result

    def read_probe(name):
        if name not in results:
            raise ValueError
        return results[name]

    collected = collect(read_probe)
    if network:
        collected["network"] = read_probe("network")
        for name in ("ping", "dns", "public_ip", "configured_ip"):
            if name in results:
                collected[name] = results[name]
    for name in ("installer_log", "port_range", "secure_boot", "kernel_journal", "kernel_dmesg", "gpu_detail"):
        if name in results:
            collected[name] = results[name]
    return collected


def print_report(findings, primary, mode):
    labels = {
        "pass": ("PASS", "32"),
        "fail": ("FAIL", "31"),
        "unknown": ("UNKNOWN", "33"),
        "info": ("INFO", "36"),
        "skip": ("SKIP", "90"),
    }
    interactive = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
    color = interactive and "NO_COLOR" not in os.environ
    width = max(60, min(105, shutil.get_terminal_size().columns))
    print(f"Vast Host Doctor  |  {mode}")
    print("\nChecks")
    for finding in findings:
        label, ansi = labels[finding.status]
        status = f"{label:<7}"
        if color:
            status = f"\033[{ansi}m{status}\033[0m"
        prefix = f"  {label:<7}  {finding.check:<24}  "
        first_line, *continuation = textwrap.wrap(finding.evidence, width=width - len(prefix))
        print(f"  {status}  {finding.check:<24}  {first_line}")
        for line in continuation:
            print(" " * len(prefix) + line)
        if finding.help_url:
            link = finding.help_url
            if interactive:
                link = f"\033]8;;{link}\033\\{link}\033]8;;\033\\"
            print(" " * len(prefix) + f"Help  {link}")
    print(f"\nNext step  |  {primary.check}")
    print(textwrap.fill(primary.next_step, width=width, initial_indent="  ", subsequent_indent="  "))


def run_performance(args, parser):
    if platform.system() != "Linux":
        parser.error("performance sampling requires a Linux host")
    baseline = None
    if args.compare_baseline is not None:
        try:
            baseline = json.loads(args.compare_baseline.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            parser.error("could not read the performance baseline")
    snapshot, cpu_processes, gpu_processes = collect_performance(run_probe, args.sample_seconds)
    comparison = None
    if args.compare_baseline is not None:
        try:
            comparison = compare_performance(snapshot, baseline)
        except ValueError as error:
            parser.error(str(error))
    if args.save_baseline is not None:
        try:
            with args.save_baseline.open("x", encoding="utf-8") as output:
                json.dump(snapshot, output, indent=2)
                output.write("\n")
        except OSError as error:
            parser.error(f"could not save the baseline ({error.strerror})")
    if args.json:
        report = {**snapshot, "observations": observations(snapshot)}
        if comparison is not None:
            report["comparison"] = comparison
        print(json.dumps(report, indent=2))
    else:
        print_performance(snapshot, cpu_processes, gpu_processes, comparison)
        if args.save_baseline is not None:
            print(f"\nSaved baseline to {args.save_baseline}")
    return 0 if "cpu_busy_pct" in snapshot["host"] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, epilog=HELP_CHECKS, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--fixture", type=Path, help="replay mocked probe output on any OS")
    parser.add_argument("--json", action="store_true", help="emit a shareable JSON report")
    parser.add_argument("--network", action="store_true", help="run the Offline Machine network checks")
    parser.add_argument("--install-log", type=Path, help="read a Manager installer log at this path")
    parser.add_argument("--expected-gpus", type=int, help="compare detected GPUs with a known physical count")
    parser.add_argument("--performance", action="store_true", help="sample resource use and competing work")
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument("--save-baseline", type=Path, help="save a new performance baseline JSON file")
    baseline.add_argument("--compare-baseline", type=Path, help="compare a fresh sample with a saved baseline")
    parser.add_argument("--sample-seconds", type=int, metavar="SECONDS", help="sample CPU use for 1–15 seconds (default 2)")
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    args = parser.parse_args(argv)
    if args.expected_gpus is not None and args.expected_gpus < 1:
        parser.error("--expected-gpus must be at least 1")
    if args.performance or args.save_baseline is not None or args.compare_baseline is not None:
        if args.fixture is not None or args.network or args.install_log is not None or args.expected_gpus is not None:
            parser.error("performance sampling runs separately from readiness checks")
        args.sample_seconds = 2 if args.sample_seconds is None else args.sample_seconds
        if not 1 <= args.sample_seconds <= 15:
            parser.error("--sample-seconds must be between 1 and 15")
        return run_performance(args, parser)
    if args.sample_seconds is not None:
        parser.error("--sample-seconds requires performance sampling")

    if args.fixture is not None:
        if args.install_log is not None:
            parser.error("--install-log is only available with live checks")
        try:
            results = load_fixture(args.fixture, args.network)
        except (OSError, ValueError, TypeError):
            parser.error("could not load fixture or it lacks valid output for a required probe")
    elif platform.system() == "Linux":
        probes = dict(PROBES)
        if args.install_log is not None:
            probes["installer_log"] = (*probes["installer_log"][:-1], str(args.install_log))
        results = collect(lambda name: run_probe(probes[name]), args.network, supplemental=True)
    else:
        parser.error("live checks require an Ubuntu host; use --fixture to replay checks on this machine")

    findings, primary = diagnose(results, args.expected_gpus)
    mode = "fixture" if args.fixture is not None else "live"
    if args.json:
        print(json.dumps({
            "schema_version": 1,
            "mode": mode,
            "primary": asdict(primary),
            "findings": [asdict(finding) for finding in findings],
        }, indent=2))
    else:
        print_report(findings, primary, mode)
    return {"fail": 1, "unknown": 2, "info": 0}[primary.status]


if __name__ == "__main__":
    sys.exit(main())
