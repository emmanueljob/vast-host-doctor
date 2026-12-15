# Vast Host Doctor

A read-only command-line tool for GPU hosts troubleshooting a machine that appears offline or is missing from the Vast.ai console. It summarizes local evidence, suggests a next step, and links to troubleshooting guides.

**Independent community project.** The maintainers do not work for Vast.ai, and Vast.ai has no affiliation with or endorsement of this project.

**Early, partially tested version.** Automated tests run on macOS and Ubuntu, and live Linux probes were smoke-tested in an Ubuntu 24.04 ARM64 VM. NVIDIA responses and some Manager states were simulated. A real NVIDIA host, GPU access inside containers, and end-to-end Vast.ai registration and verification remain untested.

## Install

Use Python 3.9 or newer. Install directly from GitHub with [uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
uv tool install 'git+https://github.com/emmanueljob/vast-host-doctor.git'
```

Or use pip in a virtual environment:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'git+https://github.com/emmanueljob/vast-host-doctor.git'
```

## Run it on an Ubuntu host

The live checks assume Ubuntu, systemd, and the standard Vast.ai host layout. The optional network checks use `ping`, `nslookup`, and `curl`. Run as your normal host user. Restricted probes appear as `UNKNOWN`.

```sh
vast-host-doctor --help
vast-host-doctor
vast-host-doctor --network
```

Use `--expected-gpus 4` if you know the host should have four GPUs. Use `--install-log /path/to/vast_host_install.log` to inspect an installer log outside the current directory.

## What it checks

| Area | Evidence collected |
| --- | --- |
| Vast Manager | Service state, activation time, restart count, and recognized installer and daemon log messages |
| NVIDIA GPUs | GPU enumeration, known NVML errors, detailed driver output, and NVIDIA or PCIe kernel messages when readable |
| Docker and storage | Docker service, static runtime configuration, toolkit availability, XFS and project quotas, free space and inodes |
| Networking | Configured port range and, with `--network`, ICMP, DNS, public IPv4, and HTTPS reachability |

The network option pings `1.1.1.1`, resolves `vast.ai`, queries `ifconfig.me` for the outbound IPv4, and performs a direct HTTPS request to `cloud.vast.ai`. It does not use a Vast.ai API key. Inbound port forwarding, controller connectivity, active rentals, and marketplace status require separate evidence. Controller resets, service restarts, and driver changes are operator actions.

The report marks each check `PASS`, `FAIL`, `UNKNOWN`, `SKIP`, or `INFO`. Failed and inconclusive checks include troubleshooting URLs. Exit status is 0 when completed checks pass, 1 for a failure, and 2 for an incomplete result or usage error.

## Compare performance before and during a workload

On the same host and boot, capture a quiet baseline, then repeat the measurement while your normal workload is running:

```sh
vast-host-doctor --save-baseline vast-baseline-idle.json --sample-seconds 10
# Start or wait for the workload you want to investigate.
vast-host-doctor --compare-baseline vast-baseline-idle.json --sample-seconds 10
```

Use `--performance` for a one-off snapshot. The report includes CPU busy time, I/O wait, hypervisor steal, available RAM, and Linux CPU, memory, and I/O pressure. On NVIDIA hosts it also shows per-GPU utilization, VRAM, temperature, power, and visible compute processes. The comparison reports changes in these measurements and CPU usage by context among the five busiest visible processes.

GPU measurements are snapshots rather than a benchmark or a measure of Vast.ai allocation. Compare samples from the same boot because GPU indices can change across reboots. Process ownership is inferred from the Linux process and cgroup data that the current user can read. Container and VM work may belong to a renter, so the report never treats it as spare capacity. Process names and PIDs appear only in the local text view for identified system services and the caller's own visible user processes. JSON reports and baseline files omit process names, PIDs, command lines, and GPU UUIDs.

## Export a report

```sh
vast-host-doctor --network --json > vast-host-report.json
```

The report uses fixed messages and omits raw logs, GPU identifiers, the observed public IP, and configuration values. Review any report before sharing it. For a real outage, Vast.ai Support may also need the machine ID, time and timezone, rental state, and recent host changes.

## Try it without a GPU

The repository's fixtures work on macOS and Linux. They contain synthetic data and run without local system or network probes.

```sh
git clone https://github.com/emmanueljob/vast-host-doctor.git
cd vast-host-doctor
python3 vast_doctor.py --fixture tests/fixtures/nvml-mismatch.json
python3 -B -m unittest discover -s tests -v
```

Fixtures cover a missing Manager service, a driver/library mismatch during a service restart, a missing Docker mount, unreadable logs, and local checks passing while marketplace status still needs confirmation.

## Contributing

Bug reports and pull requests are welcome. For a diagnostic issue, include the OS and architecture, expected result, and actual result. Use a synthetic fixture or a reviewed report to reproduce it.

Run `uv build` from the source checkout to produce a wheel and source distribution in `dist/`.

## Publishing

The [PyPI distribution workflow](https://github.com/emmanueljob/vast-host-doctor/actions/workflows/pypi.yml) tests the code, builds the distributions, and checks their metadata. To publish a new version, update `__version__` in `vast_doctor.py` and run the workflow from `main` with **publish** enabled. With the input disabled, the workflow runs the checks and saves the build artifacts.

The first upload requires a [pending PyPI Trusted Publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) for project `vast-host-doctor`, owner `emmanueljob`, repository `vast-host-doctor`, workflow `pypi.yml`, and environment `pypi`.

[Vast.ai Offline Machine troubleshooting guide](https://docs.vast.ai/host/machine-offline) · [Vast.ai Host Setup](https://cloud.vast.ai/host/setup/)

## License

[MIT](LICENSE)
