"""Read-only Linux resource sampling and baseline comparison."""

import csv
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


GPU_QUERY = (
    "nvidia-smi",
    "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
    "--format=csv,noheader,nounits",
)
APP_QUERY = (
    "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory", "--format=csv,noheader,nounits",
)
GPU_FIELDS = ("utilization_pct", "memory_used_mib", "memory_total_mib", "temperature_c", "power_w", "power_limit_w")
HOST_LABELS = {
    "cpu_busy_pct": ("CPU busy", "%"),
    "cpu_io_wait_pct": ("CPU I/O wait", "%"),
    "cpu_steal_pct": ("CPU steal", "%"),
    "cpu_pressure_pct": ("CPU pressure", "%"),
    "memory_available_pct": ("RAM available", "%"),
    "memory_pressure_pct": ("Memory pressure", "%"),
    "io_pressure_pct": ("I/O pressure", "%"),
}
GPU_LABELS = {
    "utilization_pct": ("Compute utilization", "%"),
    "memory_used_mib": ("VRAM used", " MiB"),
    "memory_total_mib": ("VRAM total", " MiB"),
    "temperature_c": ("Temperature", " °C"),
    "power_w": ("Power draw", " W"),
    "power_limit_w": ("Power limit", " W"),
    "compute_processes": ("Compute processes", ""),
}


@dataclass(frozen=True)
class Process:
    name: str
    ticks: int
    started: int


def read_text(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def number(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def cpu_times(proc):
    try:
        fields = read_text(proc / "stat").splitlines()[0].split()
        if fields[0] == "cpu" and len(fields) >= 9:
            return tuple(int(value) for value in fields[1:9])
    except (IndexError, ValueError):
        pass
    return None


def cpu_metrics(before, after):
    if before is None or after is None:
        return {}
    deltas = [new - old for old, new in zip(before, after)]
    total = sum(deltas)
    if total <= 0 or any(delta < 0 for delta in deltas):
        return {}
    idle, wait, steal = deltas[3], deltas[4], deltas[7]
    return {
        "cpu_busy_pct": 100 * (total - idle - wait - steal) / total,
        "cpu_io_wait_pct": 100 * wait / total,
        "cpu_steal_pct": 100 * steal / total,
    }


def process_table(proc):
    table = {}
    try:
        children = list(proc.iterdir())
    except OSError:
        return table
    for path in children:
        if not path.name.isascii() or not path.name.isdecimal():
            continue
        head, _, tail = read_text(path / "stat").rpartition(")")
        _, opening, name = head.partition("(")
        fields = tail.split()
        if opening and len(fields) >= 20:
            try:
                table[int(path.name)] = Process(name, int(fields[11]) + int(fields[12]), int(fields[19]))
            except ValueError:
                continue
    return table


def resource_pressure(proc, resource):
    for line in read_text(proc / "pressure" / resource).splitlines():
        if line.startswith("some "):
            average = re.search(r"\bavg10=([0-9.]+)\b", line)
            if average:
                return number(average[1])
    return None


def available_memory(proc):
    readings = dict(re.findall(r"^(MemTotal|MemAvailable):\s+(\d+) kB", read_text(proc / "meminfo"), re.MULTILINE))
    total = int(readings.get("MemTotal", 0))
    if total and "MemAvailable" in readings:
        return 100 * int(readings["MemAvailable"]) / total
    return None


def process_context(proc, pid, process):
    if process is None:
        return "Unattributed", None
    path = proc / str(pid)
    cgroups = read_text(path / "cgroup")
    if process.name.startswith(("qemu-system", "qemu-kvm")) or re.search(r"/(?:machine\.slice/[^\n]*qemu|machine-qemu)", cgroups):
        return "VM process", None
    if re.search(r"[/:-](?:docker|containerd|cri-containerd|libpod|kubepods|lxc)(?:[/.-]|$)", cgroups):
        return "Container process", None
    name = re.sub(r"[^a-zA-Z0-9_.+-]", "?", process.name)[:32]
    if "/system.slice/" in cgroups:
        return "System service", name
    owner = re.search(r"^Uid:\s*(\d+)", read_text(path / "status"), re.MULTILINE)
    if cgroups and owner and os.getuid() != 0 and int(owner[1]) == os.getuid():
        return "Your user session", name
    if "/user.slice/" in cgroups:
        return "User session", None
    return "Unattributed", None


def top_cpu_processes(proc, before, after, elapsed, ticks_per_second):
    if elapsed <= 0 or ticks_per_second <= 0:
        return []
    rates = []
    for pid, current in after.items():
        earlier = before.get(pid)
        if earlier is not None and earlier.started == current.started and current.ticks > earlier.ticks:
            rates.append(((current.ticks - earlier.ticks) / (elapsed * ticks_per_second), pid, current))
    return [
        (cores, pid, *process_context(proc, pid, process))
        for cores, pid, process in sorted(rates, reverse=True)[:5]
    ]


def csv_rows(output, columns):
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if len(row) == columns:
            yield [cell.strip() for cell in row]


def gpu_sample(run_probe, proc, processes):
    result = run_probe(GPU_QUERY)
    if not result.ok:
        return [], [], "NVIDIA telemetry is unavailable."
    devices = {}
    for index, identifier, *values in csv_rows(result.stdout, len(GPU_FIELDS) + 2):
        if re.fullmatch(r"[0-9]+", index) and identifier.startswith("GPU-"):
            devices[identifier] = {"index": int(index), **dict(zip(GPU_FIELDS, map(number, values)))}
    if not devices:
        return [], [], "No NVIDIA GPU telemetry rows were reported."
    app_result = run_probe(APP_QUERY)
    local_rows = []
    if app_result.ok:
        counts = {identifier: 0 for identifier in devices}
        rows = list(csv_rows(app_result.stdout, 3))
        message = app_result.stdout.strip().casefold()
        unmatched = bool(message and not rows and "no running processes found" not in message)
        for identifier, pid, memory in rows:
            if identifier not in devices or not re.fullmatch(r"[0-9]+", pid):
                unmatched = True
                continue
            counts[identifier] += 1
            category, name = process_context(proc, int(pid), processes.get(int(pid)))
            local_rows.append((devices[identifier]["index"], int(pid), number(memory), category, name))
        for identifier, device in devices.items():
            device["compute_processes"] = None if unmatched else counts[identifier]
        note = "Some compute rows could not be mapped to a GPU." if unmatched else ""
    else:
        note = "GPU compute process telemetry is unavailable."
    return sorted(devices.values(), key=lambda device: device["index"]), local_rows, note


def collect_performance(run_probe, seconds=2, proc=Path("/proc")):
    started = time.monotonic()
    cpu_before = cpu_times(proc)
    processes_before = process_table(proc)
    time.sleep(seconds)
    cpu_after = cpu_times(proc)
    processes_after = process_table(proc)
    elapsed = time.monotonic() - started
    host = cpu_metrics(cpu_before, cpu_after)
    host["logical_cpus"] = os.cpu_count()
    host["memory_available_pct"] = available_memory(proc)
    for resource in ("cpu", "memory", "io"):
        host[f"{resource}_pressure_pct"] = resource_pressure(proc, resource)
    top = top_cpu_processes(proc, processes_before, processes_after, elapsed, os.sysconf("SC_CLK_TCK"))
    gpus, gpu_processes, gpu_note = gpu_sample(run_probe, proc, processes_after)
    cpu_groups = {}
    for cores, _, category, _ in top:
        cpu_groups[category] = cpu_groups.get(category, 0) + cores
    snapshot = {
        "performance_schema_version": 1,
        "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cpu_sample_seconds": round(elapsed, 2),
        "host": host,
        "top_cpu_cores_by_context": cpu_groups,
        "gpus": gpus,
        "gpu_note": gpu_note,
    }
    return snapshot, top, gpu_processes


def compare_performance(current, baseline):
    if not isinstance(baseline, dict) or baseline.get("performance_schema_version") != 1:
        raise ValueError("unrecognized performance baseline")
    prior_host, prior_gpus = baseline.get("host"), baseline.get("gpus")
    if not isinstance(prior_host, dict) or not isinstance(prior_gpus, list):
        raise ValueError("invalid performance baseline")
    if any(not isinstance(device, dict) or type(device.get("index")) is not int for device in prior_gpus):
        raise ValueError("invalid GPU entries in baseline")
    if prior_host.get("logical_cpus") != current["host"]["logical_cpus"]:
        raise ValueError("baseline and current sample have different logical CPU counts")

    def changes(old, new, keys):
        output = {}
        for key in keys:
            previous = number(old.get(key))
            now = number(new.get(key))
            if previous is not None and now is not None:
                output[key] = {"baseline": previous, "current": now, "change": now - previous}
        return output

    previous_devices = {device["index"]: device for device in prior_gpus}
    current_devices = {device["index"]: device for device in current["gpus"]}
    comparable = previous_devices.keys() == current_devices.keys()
    comparable = comparable and all(
        previous_devices[index].get("memory_total_mib") == device.get("memory_total_mib")
        for index, device in current_devices.items()
    )
    previous_groups = baseline.get("top_cpu_cores_by_context", {})
    current_groups = current.get("top_cpu_cores_by_context", {})
    cpu_groups = {}
    if isinstance(previous_groups, dict):
        for context in ("System service", "Your user session", "User session", "Container process", "VM process", "Unattributed"):
            if context in previous_groups or context in current_groups:
                cpu_groups.update(changes(
                    {context: previous_groups.get(context, 0)}, {context: current_groups.get(context, 0)}, (context,),
                ))

    return {
        "host": changes(prior_host, current["host"], HOST_LABELS),
        "top_cpu_cores_by_context": cpu_groups,
        "baseline_busy_gpus": [
            index for index, device in previous_devices.items()
            if (number(device.get("compute_processes")) or 0) > 0
        ],
        "gpus": [
            {"index": index, "metrics": changes(previous_devices[index], device, GPU_LABELS)}
            for index, device in current_devices.items()
        ] if comparable else [],
        "gpu_note": "" if comparable else "GPU indices or memory capacities differ. Per-GPU changes were skipped.",
    }


def observations(snapshot):
    host = snapshot["host"]
    messages = []
    for key, threshold, message in (
        ("cpu_busy_pct", 85, "CPU use is high. Check the busiest processes and CPU pressure."),
        ("cpu_pressure_pct", 10, "Tasks are waiting for CPU time. Compare this with the idle baseline."),
        ("cpu_io_wait_pct", 10, "CPU I/O wait is elevated. Check storage activity during the workload."),
        ("memory_pressure_pct", 10, "Tasks are stalling on memory. Check available RAM and competing workloads."),
        ("io_pressure_pct", 10, "Tasks are stalling on I/O. Check storage activity while the workload runs."),
        ("cpu_steal_pct", 5, "The guest is losing CPU time to the hypervisor."),
    ):
        value = host.get(key)
        if value is not None and value >= threshold:
            messages.append(message)
    available = host.get("memory_available_pct")
    if available is not None and available <= 10:
        messages.append("The host has 10% or less RAM available. Check memory pressure and competing workloads.")
    for gpu in snapshot["gpus"]:
        used, total = gpu.get("memory_used_mib"), gpu.get("memory_total_mib")
        if used is not None and total and used / total >= 0.9:
            messages.append(f"GPU {gpu['index']} has at least 90% of its VRAM in use.")
        draw, limit = gpu.get("power_w"), gpu.get("power_limit_w")
        if draw is not None and limit and draw >= 0.95 * limit:
            messages.append(f"GPU {gpu['index']} is drawing near its reported power limit. Check clock event reasons if throughput drops.")
        utilization = gpu.get("utilization_pct")
        pressure = max(host.get(key) or 0 for key in ("cpu_pressure_pct", "io_pressure_pct", "memory_pressure_pct"))
        if gpu.get("compute_processes") and utilization is not None and utilization < 50 and pressure >= 10:
            messages.append(f"GPU {gpu['index']} has compute work but low utilization during host pressure. Check what is feeding it.")
    return messages


def print_performance(snapshot, top, gpu_processes, comparison=None):
    def value(reading, unit):
        return "unavailable" if reading is None else f"{reading:,.1f}{unit}"

    def metrics(readings, labels, changes):
        for key, (label, unit) in labels.items():
            if key in changes:
                previous = changes[key]["baseline"]
                change = changes[key]["change"]
                change_unit = " pp" if unit == "%" else unit
                extra = f"  (baseline {value(previous, unit)}, {change:+,.1f}{change_unit})"
            else:
                extra = ""
            print(f"  {label:<20} {value(readings.get(key), unit)}{extra}")

    print("Vast Host Doctor  |  Performance")
    print(f"\nHost  |  {snapshot['cpu_sample_seconds']:.1f}s CPU sample")
    metrics(snapshot["host"], HOST_LABELS, comparison["host"] if comparison else {})
    if top:
        print("\nBusiest CPU processes")
        for cores, pid, category, name in top:
            detail = f"  {name} (PID {pid})" if name else ""
            print(f"  {cores:.2f} CPU cores  {category}{detail}")
    if comparison and comparison["top_cpu_cores_by_context"]:
        print("\nCPU use by context among the five busiest processes")
        for category, changes in comparison["top_cpu_cores_by_context"].items():
            print(f"  {category:<20} {changes['baseline']:.2f} → {changes['current']:.2f} cores")
    gpu_changes = {device["index"]: device["metrics"] for device in comparison["gpus"]} if comparison else {}
    for gpu in snapshot["gpus"]:
        print(f"\nGPU {gpu['index']}")
        metrics(gpu, GPU_LABELS, gpu_changes.get(gpu["index"], {}))
        for index, pid, memory, category, name in [row for row in gpu_processes if row[0] == gpu["index"]][:5]:
            detail = f"  {name} (PID {pid})" if name else ""
            print(f"  {value(memory, ' MiB')}  {category}{detail}")
    for note in (snapshot["gpu_note"], comparison["gpu_note"] if comparison else ""):
        if note:
            print(f"\n{note}")
    if comparison and comparison["baseline_busy_gpus"]:
        indices = ", ".join(map(str, sorted(comparison["baseline_busy_gpus"])))
        print(f"\nThe baseline already had visible compute processes on GPU(s) {indices}.")
    for message in observations(snapshot):
        print(f"\n{message}")
