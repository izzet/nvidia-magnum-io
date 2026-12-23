# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Runtime observation for `runtime-check`.

The other subcommands answer whether a host *can* use GDS. This module answers
whether one run of a workload *did*: it brackets the run with counters and
reports which data path the reads took. Every counter is system-wide.

Evidence, from cheapest to most specific:

  nvidia-fs stats   /proc/driver/nvidia-fs/stats, "Reads ... ok=" delta: reads
                    completed on the nvidia-fs (nvfs) route. Needs
                    rw_stats_enabled=1. Stays 0 on the PCI P2PDMA route, which
                    bypasses nvidia-fs.
  block device      /sys/class/block/<dev>/stat sectors-read delta for the
                    device backing the path. Local block devices only.
  kernel functions  optional (--kernel-trace, root): ftrace function-profile
                    call counts over the run.
                    - pci_p2pdma_map_segment (Linux 6.0 to 6.15) or
                      __pci_p2pdma_update_state (6.16 and later): peer-to-peer
                      memory mapped for DMA, the direct path on the PCI P2PDMA
                      route.
                    - nvfs_get_p2p_dma_mapping: the same on the nvidia-fs
                      route.
                    - filemap_read: buffered reads through the page cache.
                    - iomap_dio_rw: direct I/O, reads and writes.
                    The mapping functions run for writes as well as reads.

The diagnosis is a pure function of the observation and the platform's active
routes (from `gdscheck -p`), so it is testable without GPU hardware.
"""
from __future__ import annotations

import os
import re
import signal
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .result import CheckResult, GDSMode, Status

NVFS_STATS = "/proc/driver/nvidia-fs/stats"
NVFS_RW_STATS = "/sys/module/nvidia_fs/parameters/rw_stats_enabled"
TRACEFS_CANDIDATES = ("/sys/kernel/tracing", "/sys/kernel/debug/tracing")

P2PDMA_FN = "pci_p2pdma_map_segment"
# Linux 6.16 replaced pci_p2pdma_map_segment with __pci_p2pdma_update_state.
# The two are called at different granularities (per scatter-gather segment, and
# per mapped request or scatterlist), so only zero versus non-zero is compared.
# Listed in order of preference: the first one the running kernel can trace is
# used, so a kernel that has both is not counted twice.
P2PDMA_FNS = (P2PDMA_FN, "__pci_p2pdma_update_state")
NVFS_P2P_FN = "nvfs_get_p2p_dma_mapping"
PAGE_CACHE_FN = "filemap_read"
DIRECT_IO_FN = "iomap_dio_rw"
TRACE_FUNCTIONS = P2PDMA_FNS + (NVFS_P2P_FN, PAGE_CACHE_FN, DIRECT_IO_FN)

TRACE_NOT_REQUESTED = "--kernel-trace was not given"
TRACE_NEEDS_ROOT = "kernel tracing needs root"
TRACE_MITIGATION = "Rerun with --kernel-trace as root (sudo -E)."

# File-system metadata and other processes also read from the device. Below this
# much, the run is reported as not having read from it rather than as staged.
MIN_DEVICE_READ_MIB = 1.0

SECTION_WORKLOAD = "Workload"
SECTION_OBSERVED = "Observed Data Path"
SECTION_DIAGNOSIS = "Diagnosis"


# ---------------------------------------------------------------------------
# Counters
# ---------------------------------------------------------------------------

def parse_nvfs_reads(text: str) -> Tuple[Optional[int], Optional[int]]:
    """Return (completed reads, read MiB) from nvidia-fs stats, or (None, None)."""
    match = re.search(r"^\s*Reads\s*:\s*n=\d+\s+ok=(\d+)\b.*?\breadMiB=(\d+)", text, re.M)
    if not match:
        return None, None
    return int(match.group(1)), int(match.group(2))


def read_nvfs_reads(path: str = NVFS_STATS) -> Tuple[Optional[int], Optional[int]]:
    try:
        with open(path) as fh:
            return parse_nvfs_reads(fh.read())
    except OSError:
        return None, None


def nvfs_rw_stats_enabled(path: str = NVFS_RW_STATS) -> Optional[bool]:
    """True/False from the nvidia_fs module parameter, None if not loaded."""
    try:
        with open(path) as fh:
            return fh.read().strip() == "1"
    except OSError:
        return None


def parse_block_sectors_read(text: str) -> Optional[int]:
    """Sectors read (third field) from a /sys/class/block/<dev>/stat line."""
    fields = text.split()
    if len(fields) < 3:
        return None
    try:
        return int(fields[2])
    except ValueError:
        return None


def read_block_sectors(device: Optional[str]) -> Optional[int]:
    if not device:
        return None
    name = os.path.basename(device)
    try:
        with open(f"/sys/class/block/{name}/stat") as fh:
            return parse_block_sectors_read(fh.read())
    except OSError:
        return None


def parse_function_profile(texts: List[str]) -> Dict[str, int]:
    """Sum per-CPU ftrace function-profile tables (trace_stat/function*)."""
    counts: Dict[str, int] = {}
    for text in texts:
        for line in text.splitlines():
            fields = line.split()
            if len(fields) < 2 or not fields[1].isdigit():
                continue
            counts[fields[0]] = counts.get(fields[0], 0) + int(fields[1])
    return counts


def parse_ftrace_filter(text: str) -> List[str]:
    """Function names in set_ftrace_filter, in the form it accepts back.

    A module function is listed as "name [module]", but a write is split at
    white space and "[module]" would be taken as a second pattern. Lines with a
    colon are triggers such as "schedule:traceoff"; rewriting the filter leaves
    them in place, so they must not be written again."""
    return [line.split()[0] for line in text.splitlines()
            if line.strip() and not line.startswith("#") and ":" not in line]


class ProfilerError(Exception):
    """The ftrace function profiler could not be used or could not be restored."""


class FunctionProfiler:
    """Count calls to a few kernel functions over one run with the ftrace
    function profiler. Requires root and tracefs. Refuses to start when the
    profiler is already on, because it is a single global facility; restores the
    function filter and switches the profiler off afterwards."""

    def __init__(self, functions: Tuple[str, ...] = TRACE_FUNCTIONS) -> None:
        self.functions = functions
        self.tracefs = next((p for p in TRACEFS_CANDIDATES
                             if os.path.isfile(os.path.join(p, "function_profile_enabled"))), None)
        self.traced: List[str] = []
        self._saved_filter: List[str] = []

    def unavailable_reason(self) -> Optional[str]:
        if os.geteuid() != 0:
            return TRACE_NEEDS_ROOT
        if self.tracefs is None:
            return "tracefs with the ftrace function profiler is not available"
        return None

    def _path(self, name: str) -> str:
        return os.path.join(self.tracefs or "", name)

    def _read(self, name: str) -> str:
        with open(self._path(name)) as fh:
            return fh.read()

    def _write(self, name: str, value: str) -> None:
        with open(self._path(name), "w") as fh:
            fh.write(value)

    def start(self) -> None:
        """Start counting. Raises ProfilerError, with ftrace left as it was
        found, when that is not possible."""
        try:
            if self._read("function_profile_enabled").strip() != "0":
                raise ProfilerError(
                    "the ftrace function profiler is already in use; if nothing else is "
                    f"using it, write 0 to {self._path('function_profile_enabled')}")
            available = {line.split()[0]
                         for line in self._read("available_filter_functions").splitlines()
                         if line.strip()}
            self.traced = [fn for fn in self.functions if fn in available]
            if not self.traced:
                # An empty filter means every kernel function, not none.
                raise ProfilerError("this kernel can trace none of the data-path functions")
            self._saved_filter = parse_ftrace_filter(self._read("set_ftrace_filter"))
        except OSError as exc:
            raise ProfilerError(f"ftrace could not be read: {exc}") from exc
        try:
            self._write("set_ftrace_filter", "\n".join(self.traced) + "\n")
            self._write("function_profile_enabled", "1")  # also resets the counters
        except OSError as exc:
            self.restore()
            raise ProfilerError(f"ftrace could not be set up: {exc}") from exc

    def stop(self) -> Dict[str, int]:
        """Stop counting, restore ftrace and return the counts. Raises
        ProfilerError when the counts cannot be read or ftrace not restored."""
        try:
            self._write("function_profile_enabled", "0")
            texts = [self._read(os.path.join("trace_stat", name))
                     for name in sorted(os.listdir(self._path("trace_stat")))
                     if name.startswith("function")]
        except OSError as exc:
            raise ProfilerError(f"the function counts could not be read: {exc}") from exc
        finally:
            self.restore()
        counts = parse_function_profile(texts)
        return {fn: counts.get(fn, 0) for fn in self.traced}

    def restore(self) -> None:
        """Switch the profiler off and put the function filter back. Each step
        is attempted even if the other fails."""
        saved = "\n".join(self._saved_filter)
        failed = []
        for name, value in (("function_profile_enabled", "0"),
                            ("set_ftrace_filter", saved + "\n" if saved else "")):
            try:
                self._write(name, value)
            except OSError as exc:
                failed.append(f"{self._path(name)} ({exc})")
        if failed:
            raise ProfilerError("ftrace could not be restored: " + ", ".join(failed))


# ---------------------------------------------------------------------------
# Observation and diagnosis
# ---------------------------------------------------------------------------

@dataclass
class PlatformRoutes:
    """Direct routes `gdscheck -p` reports as active for the path's filesystem.
    None means unknown, for example because gdscheck is not installed."""
    native: Optional[bool] = None    # nvidia-fs (nvfs) or userspace RDMA
    p2pdma: Optional[bool] = None    # PCI P2PDMA
    c2c: Optional[bool] = None       # NVLink-C2C, leaves no trace in the counters
    detail: str = ""


@dataclass
class RuntimeObservation:
    command: str
    exit_code: int
    seconds: float
    device: Optional[str] = None
    device_read_mib: Optional[float] = None
    nvfs_stats_enabled: Optional[bool] = None  # None: nvidia_fs is not loaded
    nvfs_reads: Optional[int] = None         # delta over the run
    nvfs_read_mib: Optional[int] = None      # delta over the run
    kernel_counts: Optional[Dict[str, int]] = None
    kernel_trace_note: Optional[str] = None  # why kernel_counts is None


def p2pdma_marker(kernel_counts: Optional[Dict[str, int]]) -> Optional[str]:
    """The P2PDMA marker function that was traced in this run, or None when the
    running kernel has none of them (the P2PDMA route is then unobservable)."""
    if kernel_counts is None:
        return None
    return next((fn for fn in P2PDMA_FNS if fn in kernel_counts), None)


def _routes_text(routes: PlatformRoutes) -> str:
    active = []
    if routes.native:
        active.append("nvidia-fs")
    if routes.p2pdma:
        active.append("PCI P2PDMA")
    return " and ".join(active)


def _workload_result(obs: RuntimeObservation) -> CheckResult:
    if obs.exit_code == 0:
        return CheckResult(
            check="Workload exit status", mode=GDSMode.COMPAT, status=Status.PASS,
            why=f"The workload exited 0 after {obs.seconds:.1f} s.",
            evidence=obs.command)
    ended = f"exited {obs.exit_code}"
    if obs.exit_code < 0:
        try:
            ended = f"was killed by {signal.Signals(-obs.exit_code).name}"
        except ValueError:
            ended = f"was killed by signal {-obs.exit_code}"
    return CheckResult(
        check="Workload exit status", mode=GDSMode.COMPAT, status=Status.FAIL,
        why=f"The workload {ended} after {obs.seconds:.1f} s, so its I/O may be "
            "incomplete and the observation below may not represent a full run.",
        mitigation="Fix the workload first; run it once without runtime-check.",
        evidence=obs.command)


def _observed_results(obs: RuntimeObservation) -> List[CheckResult]:
    """Measurements. Always INFO: the verdict is the single Diagnosis row."""
    results: List[CheckResult] = []

    def add(check: str, mode: GDSMode, why: str, evidence: Optional[str] = None,
            mitigation: Optional[str] = None) -> None:
        results.append(CheckResult(check=check, mode=mode, status=Status.INFO, why=why,
                                   evidence=evidence, mitigation=mitigation))

    if obs.nvfs_reads is not None:
        add("nvidia-fs reads", GDSMode.NATIVE,
            f"nvidia-fs completed {obs.nvfs_reads} reads ({obs.nvfs_read_mib} MiB) during "
            "the run (all processes)." if obs.nvfs_reads else
            "nvidia-fs completed no reads during the run.",
            evidence=f"{NVFS_STATS}: Reads ok= delta {obs.nvfs_reads}")
    elif obs.nvfs_stats_enabled is False:
        add("nvidia-fs reads", GDSMode.NATIVE,
            "nvidia-fs read statistics are disabled, so reads on the nvidia-fs route "
            "were not counted.",
            mitigation=f"Enable them for the next run:\n  echo 1 | sudo tee {NVFS_RW_STATS}")

    kc = obs.kernel_counts
    if kc is not None:
        p2p_fn = p2pdma_marker(kc)
        if p2p_fn is not None:
            add("PCI P2PDMA mappings", GDSMode.P2PDMA,
                f"The kernel mapped peer-to-peer memory for I/O {kc[p2p_fn]} times "
                "(reads and writes, all processes)." if kc[p2p_fn] else
                "The kernel mapped no peer-to-peer memory for I/O.",
                evidence=f"{p2p_fn}: {kc[p2p_fn]} calls")
        else:
            add("PCI P2PDMA mappings", GDSMode.P2PDMA,
                "This kernel has none of the functions runtime-check uses to count "
                "P2PDMA mappings. It is older than Linux 6.0 or was built without "
                "CONFIG_PCI_P2PDMA.",
                evidence="not in available_filter_functions: " + ", ".join(P2PDMA_FNS))
        if NVFS_P2P_FN in kc:
            add("nvidia-fs P2P mappings", GDSMode.NATIVE,
                f"nvidia-fs mapped GPU memory for I/O {kc[NVFS_P2P_FN]} times (reads and "
                "writes, all processes)." if kc[NVFS_P2P_FN] else
                "nvidia-fs mapped no GPU memory for I/O.",
                evidence=f"{NVFS_P2P_FN}: {kc[NVFS_P2P_FN]} calls")
        host = [f"{kc[fn]} {what}" for fn, what in (
            (PAGE_CACHE_FN, "buffered reads through the page cache"),
            (DIRECT_IO_FN, "direct-I/O calls (reads and writes)")) if fn in kc]
        if host:
            add("Kernel I/O calls", GDSMode.COMPAT,
                f"{' and '.join(host)} during the run (all processes).",
                evidence=", ".join(f"{fn}={kc[fn]}" for fn in (PAGE_CACHE_FN, DIRECT_IO_FN)
                                   if fn in kc))
    elif obs.kernel_trace_note:
        add("Kernel data-path trace", GDSMode.P2PDMA,
            f"Not collected: {obs.kernel_trace_note}. Without it, reads on the PCI "
            "P2PDMA route cannot be seen, because they bypass nvidia-fs.",
            mitigation=TRACE_MITIGATION
            if obs.kernel_trace_note in (TRACE_NOT_REQUESTED, TRACE_NEEDS_ROOT) else None)

    if obs.device_read_mib is not None:
        add("Device reads", GDSMode.COMPAT,
            f"{obs.device_read_mib:.1f} MiB were read from {obs.device} during the run "
            "(all processes).",
            evidence=f"/sys/class/block/{obs.device}/stat sectors-read delta")
    return results


def _missing_evidence(obs: RuntimeObservation,
                      routes: PlatformRoutes) -> Tuple[List[str], List[str]]:
    """(reasons, next steps) for each direct route that may have been used but
    that this run could not observe. Empty when no direct read was missed."""
    kc = obs.kernel_counts
    reasons: List[str] = []
    steps: List[str] = []

    if routes.c2c:
        reasons.append("The C2C route is active and none of these counters can see it.")
        steps.append("Compare the read rate with a known direct run, or check cuFile's own "
                     "log and statistics.")
    if routes.p2pdma is not False and p2pdma_marker(kc) is None:
        reasons.append("The PCI P2PDMA route is active and it bypasses the nvidia-fs counters."
                       if routes.p2pdma else
                       "The PCI P2PDMA route may be active and it bypasses the nvidia-fs "
                       "counters.")
        steps.append(TRACE_MITIGATION if kc is None else
                     "This kernel lacks the P2PDMA marker functions ("
                     + ", ".join(P2PDMA_FNS) + "). Compare the read rate with a known "
                     "direct run, or check cuFile's own log and statistics.")
    nvfs_possible = routes.native or (routes.native is None
                                      and obs.nvfs_stats_enabled is not None)
    if nvfs_possible and obs.nvfs_reads is None and NVFS_P2P_FN not in (kc or {}):
        reasons.append("Reads on the nvidia-fs route were not counted.")
        if obs.nvfs_stats_enabled is False:
            steps.append("Enable nvidia-fs read statistics:\n"
                         f"  echo 1 | sudo tee {NVFS_RW_STATS}")
        elif kc is None and TRACE_MITIGATION not in steps:
            steps.append(TRACE_MITIGATION)
    return reasons, steps


def _diagnosis_result(obs: RuntimeObservation, routes: PlatformRoutes) -> CheckResult:
    kc = obs.kernel_counts or {}
    p2p_fn = p2pdma_marker(obs.kernel_counts)
    p2pdma_maps = kc.get(p2p_fn, 0) if p2p_fn is not None else 0
    nvfs_maps = kc.get(NVFS_P2P_FN, 0)
    device_idle = (obs.device_read_mib is not None
                   and obs.device_read_mib < MIN_DEVICE_READ_MIB)

    # A mapping can belong to a write, so it only counts as a direct read when
    # the device was read from (or cannot be measured).
    if obs.nvfs_reads or ((p2pdma_maps or nvfs_maps) and not device_idle):
        paths = []
        if obs.nvfs_reads or nvfs_maps:
            paths.append("nvidia-fs")
        if p2pdma_maps:
            paths.append("PCI P2PDMA")
        return CheckResult(
            check="Direct GDS in this run",
            mode=GDSMode.P2PDMA if p2pdma_maps else GDSMode.NATIVE, status=Status.PASS,
            why=f"Reads reached GPU memory directly through {' and '.join(paths)}. Some reads "
                "may still have taken the host path; this check covers the run as a whole."
                + ("" if obs.nvfs_reads else " The mapping count behind this verdict also "
                   "includes direct writes."))

    if device_idle:
        return CheckResult(
            check="Direct GDS in this run", mode=GDSMode.COMPAT, status=Status.INFO,
            why=f"Less than {MIN_DEVICE_READ_MIB:.0f} MiB was read from the device during the "
                "run. The data may have been cached in host memory, or the workload did not "
                "read from this device.",
            mitigation="Drop the page cache before the run, or check that --path names the "
                       "filesystem the workload reads.")

    reasons, steps = _missing_evidence(obs, routes)
    if obs.device_read_mib is None:
        reasons.append("No local block device backs this path, so the reads that did not go "
                       "through nvidia-fs cannot be measured.")
    if reasons:
        return CheckResult(
            check="Direct GDS in this run", mode=GDSMode.COMPAT, status=Status.INFO,
            why="There is not enough evidence to tell whether reads went directly to GPU "
                "memory. " + " ".join(reasons),
            mitigation="\n".join(steps) or None)

    route_text = _routes_text(routes)
    if route_text:
        return CheckResult(
            check="Host-staged reads despite an active direct route", mode=GDSMode.COMPAT,
            status=Status.WARN,
            why=f"gdscheck reports the {route_text} route active for this filesystem, yet no "
                f"direct read was seen while {obs.device_read_mib:.1f} MiB were read from the "
                "device. The data went through host memory, which points to the application "
                "or an I/O library rather than the platform.",
            mitigation="Check that the workload reads into GPU memory through cuFile, and "
                       "whether the application or a library stages reads in host memory: an "
                       "I/O library cache (HDF5's raw-data chunk cache stages chunks that fit "
                       "in it), file descriptors opened without O_DIRECT, reads below a "
                       "library's GDS size threshold, or cuFile settings that force compat "
                       "mode (`gds-diag.py config-audit`).\n"
                       "To attribute reads to the calls that issued them, use cuFile's log "
                       "(CUFILE_LOGGING_LEVEL=TRACE) or a per-operation tracer.")
    if routes.native is False and routes.p2pdma is False:
        why = ("No direct GDS route is active for this filesystem, so reads went through "
               "host memory (compat mode or plain POSIX I/O).")
    else:
        why = ("No direct read was seen, so reads went through host memory. The active GDS "
               f"routes are unknown ({routes.detail or 'gdscheck gave no answer'}), so this "
               "does not tell whether the platform or the application is the cause.")
    return CheckResult(
        check="Host-staged reads", mode=GDSMode.COMPAT, status=Status.WARN, why=why,
        mitigation="Run `gds-diag.py mount-check <path>` to find what blocks the direct "
                   "routes on this filesystem.")


def diagnose(obs: RuntimeObservation, routes: PlatformRoutes) -> Dict[str, List[CheckResult]]:
    """Turn one run's observation into sections of CheckResults."""
    return {
        SECTION_WORKLOAD: [_workload_result(obs)],
        SECTION_OBSERVED: _observed_results(obs),
        SECTION_DIAGNOSIS: [_diagnosis_result(obs, routes)],
    }
