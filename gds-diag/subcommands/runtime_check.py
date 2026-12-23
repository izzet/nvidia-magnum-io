# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
runtime-check subcommand.

Runs a workload and reports which data path its reads took: direct to GPU
memory (nvidia-fs or PCI P2PDMA) or through host memory. Combined with the
platform's active routes from `gdscheck -p`, it helps to separate platform
causes from application causes: a host-staged run on a path whose direct route
is active points to the application or an I/O library.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from contextlib import contextmanager

from ._base import Subcommand

_DESCRIPTION = """\
Run a workload and report the data path its reads took.

Usage:
  gds-diag.py runtime-check --path /mnt/data -- ./my_app --input /mnt/data/x.h5
  sudo -E python3 gds-diag.py runtime-check --kernel-trace --path /mnt/data -- ./my_app

Evidence collected around the run:
  - nvidia-fs read counter (/proc/driver/nvidia-fs/stats; needs
    rw_stats_enabled=1). Blind to the PCI P2PDMA route.
  - Reads from the local block device backing --path
    (/sys/class/block/<dev>/stat).
  - With --kernel-trace (root): ftrace call counts of pci_p2pdma_map_segment
    (__pci_p2pdma_update_state on Linux 6.16 and later),
    nvfs_get_p2p_dma_mapping, filemap_read and iomap_dio_rw.

Platform context: the direct routes gdscheck -p reports as active for the
filesystem of --path.

All counters are system-wide: run on a quiet host, and drop the page cache
first. The verdict covers reads only, and the run as a whole.

--kernel-trace uses the ftrace function profiler. It does not start if the
profiler is already in use, and it restores the function filter afterwards.

With sudo, the workload runs as the invoking user. sudo removes
LD_LIBRARY_PATH and may reset PATH even with -E; pass them on explicitly:
  ... --path /mnt/data -- env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" ./my_app

Exit status: 1 if the workload fails or cannot be started (its own exit code
is in the report), 3 for a usage error, otherwise 0. Host-staged reads are a
WARN and do not change the exit status.
"""


def _platform_routes(path: str, fs_type: str):
    """Direct routes active for a path, chosen the way mount-check does it."""
    from checks import gds_report as gp
    from checks.fs_matrix import (get_dm_info, get_nvme_transport, get_raid_level,
                                  is_nvme_backed)
    from checks.gdscheck import (_find_gdscheck, _run_gdscheck_raw,
                                 driver_config_has_native,
                                 driver_config_status_supported,
                                 driver_config_tokens)
    from checks.runtime import PlatformRoutes

    route_fs = fs_type
    nvme_backed = True
    if fs_type in gp._LOCAL_BLOCK_FS:
        # gdscheck reports per driver, not per device: rule out devices that no
        # driver line applies to.
        raid_level, dm_kind = get_raid_level(path), get_dm_info(path)
        nvme_backed = is_nvme_backed(path)
        blocker = None
        if dm_kind:
            blocker = f"{dm_kind} device, not supported by GDS"
        elif raid_level and raid_level != "raid0":
            blocker = f"{raid_level} device, not supported by GDS"
        elif not nvme_backed:
            blocker = "not on an NVMe device"
        if blocker:
            return PlatformRoutes(native=False, p2pdma=False, c2c=False, detail=blocker)
        if raid_level:
            route_fs = raid_level
        elif get_nvme_transport(path) not in (None, "pcie"):
            route_fs = "nvme-of"

    gdscheck = _find_gdscheck()
    if not gdscheck:
        return PlatformRoutes(detail="gdscheck not found")
    output, err = _run_gdscheck_raw(gdscheck, required_section="DRIVER CONFIGURATION")
    if output is None:
        return PlatformRoutes(detail=err or "gdscheck -p failed")
    keys = gp._FS_DRIVER_KEYS.get(route_fs, ())
    key, modes = next(((k, m) for k in keys
                       for m in [gp._driver_config_modes(output, k)] if m is not None),
                      (None, None))
    if modes is None:
        return PlatformRoutes(detail=f"no DRIVER CONFIGURATION entry for {route_fs}")
    tokens = driver_config_tokens(modes)
    p2pdma, c2c = "p2pdma" in tokens, "c2c" in tokens
    detail = f"{key}: {modes}"
    # Older gdscheck prints P2PDMA on its own line, e.g. "NVMe P2PDMA : Supported".
    separate = gp._driver_config_modes(output, f"{key} P2PDMA")
    if separate is not None:
        p2pdma = p2pdma or driver_config_status_supported(separate)
        detail += f"; {key} P2PDMA: {separate}"
    if not gp._route_supports_direct_p2pdma(route_fs, nvme_backed):
        p2pdma = c2c = False  # gdscheck can print the token for routes without support
    return PlatformRoutes(native=driver_config_has_native(modes), p2pdma=p2pdma, c2c=c2c,
                          detail=detail)


def _demote_to_invoking_user():
    """Run the workload as the sudo-invoking user, with that user's groups."""
    uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if os.geteuid() != 0 or not uid or not gid:
        return None
    import pwd

    uid, gid = int(uid), int(gid)
    try:
        groups = os.getgrouplist(pwd.getpwuid(uid).pw_name, gid)
    except KeyError:
        groups = [gid]

    def _demote():
        os.setgroups(groups)  # otherwise the workload keeps root's groups
        os.setgid(gid)
        os.setuid(uid)
    return _demote


class _Workload:
    """The workload process, and the signals to pass on to it."""

    def __init__(self) -> None:
        self.proc = None
        self.pending = None

    def forward(self, signum, _frame) -> None:
        if self.proc is None:
            self.pending = signum
        else:
            self.proc.send_signal(signum)

    def run(self, command: list, stdout) -> int:
        self.proc = subprocess.Popen(command, preexec_fn=_demote_to_invoking_user(),
                                     stdout=stdout)
        if self.pending is not None:
            self.proc.send_signal(self.pending)
        return self.proc.wait()


@contextmanager
def _signals_to(workload: _Workload):
    """Outlive the workload when interrupted, so that ftrace is restored and the
    report is still printed. Ctrl-C already reaches the workload through the
    terminal; SIGTERM and SIGHUP are passed on. Handlers, unlike SIG_IGN, are
    not inherited by the workload."""
    handlers = {signal.SIGINT: lambda *_: None,
                signal.SIGTERM: workload.forward,
                signal.SIGHUP: workload.forward}
    saved = {}
    try:
        for signum, handler in handlers.items():
            if signal.getsignal(signum) != signal.SIG_IGN:  # e.g. under nohup
                saved[signum] = signal.signal(signum, handler)
        yield
    finally:
        for signum, handler in saved.items():
            signal.signal(signum, handler)


def _observe(args: argparse.Namespace, command: list, device):
    """Run the workload between two readings of the counters. ``device`` is the
    /sys/class/block name, or None when no local block device backs the path."""
    from checks import runtime

    counts = None
    trace_note = None if args.kernel_trace else runtime.TRACE_NOT_REQUESTED
    profiler = None
    workload = _Workload()
    with _signals_to(workload):
        if args.kernel_trace:
            profiler = runtime.FunctionProfiler()
            trace_note = profiler.unavailable_reason()
            if trace_note is None:
                try:
                    profiler.start()
                except runtime.ProfilerError as exc:
                    trace_note = str(exc)
            if trace_note is not None:
                profiler = None
                print(f"WARNING: no kernel trace: {trace_note}", file=sys.stderr)

        stats_enabled = runtime.nvfs_rw_stats_enabled()
        nvfs_before = runtime.read_nvfs_reads() if stats_enabled else (None, None)
        sectors_before = runtime.read_block_sectors(device)
        start = time.monotonic()
        try:
            # With --json, stdout carries only the report: send the workload's
            # stdout to stderr.
            exit_code = workload.run(command, stdout=sys.stderr if args.json else None)
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"ERROR: could not run {command[0]}: {exc}", file=sys.stderr)
            exit_code = 127
        finally:
            seconds = time.monotonic() - start
            if profiler:
                try:
                    counts = profiler.stop()
                except runtime.ProfilerError as exc:
                    trace_note = str(exc)
                    print(f"WARNING: {trace_note}", file=sys.stderr)
        nvfs_after = runtime.read_nvfs_reads() if stats_enabled else (None, None)
        sectors_after = runtime.read_block_sectors(device)

    def _delta(after, before):
        # A counter that went backwards was reset during the run.
        if after is None or before is None or after < before:
            return None
        return after - before

    sectors = _delta(sectors_after, sectors_before)
    return runtime.RuntimeObservation(
        command=" ".join(shlex.quote(c) for c in command),
        exit_code=exit_code,
        seconds=seconds,
        device=device,
        device_read_mib=sectors * 512 / (1 << 20) if sectors is not None else None,
        nvfs_stats_enabled=stats_enabled,
        nvfs_reads=_delta(nvfs_after[0], nvfs_before[0]),
        nvfs_read_mib=_delta(nvfs_after[1], nvfs_before[1]),
        kernel_counts=counts,
        kernel_trace_note=None if counts is not None else trace_note,
    )


def render_report_sections(sections, verbose: bool = False) -> list:
    """Render the runtime-check sections. Unlike the shared default, the
    Diagnosis section is always shown, including a PASS verdict, and the
    Workload section only when it did not pass or in verbose mode."""
    from checks.output import render_section
    from checks.result import Status
    from checks.runtime import SECTION_DIAGNOSIS, SECTION_WORKLOAD

    lines = []
    for title, results in sections.items():
        if not results:
            continue
        if title == SECTION_DIAGNOSIS:
            lines.extend(render_section(title, results, verbose=True))
        elif title == SECTION_WORKLOAD and not verbose and all(
                r.status == Status.PASS for r in results):
            continue
        else:
            lines.extend(render_section(title, results, verbose=verbose))
    return lines


def _run(args: argparse.Namespace) -> int:
    from checks import runtime
    from checks.fs_matrix import (_sysfs_block_name, get_backing_device,
                                  get_fs_type)
    from checks.output import (bold, overall_exit_code, render_mitigation_plan,
                               render_summary, results_to_json)
    from checks.version import tool_metadata

    command = list(args.workload)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("ERROR: no workload given. Usage: runtime-check --path PATH -- COMMAND [ARGS...]",
              file=sys.stderr)
        return 3

    path = os.path.realpath(args.path)
    if not os.path.exists(path):
        print(f"ERROR: path does not exist: {path}", file=sys.stderr)
        return 3
    fs_type = get_fs_type(path)
    if not fs_type:
        print(f"ERROR: could not detect the filesystem type for {path}", file=sys.stderr)
        return 3
    source = get_backing_device(path)
    device = _sysfs_block_name(source) if source and source.startswith("/dev/") else None
    routes = _platform_routes(path, fs_type)

    obs = _observe(args, command, device)
    sections = runtime.diagnose(obs, routes)

    if args.json:
        out = {
            "tool": tool_metadata(),
            "mode": "runtime-check",
            "path": path,
            "fs_type": fs_type,
            "device": obs.device,
            "platform_routes": {"native": routes.native, "p2pdma": routes.p2pdma,
                                "c2c": routes.c2c, "detail": routes.detail},
            "observation": {
                "command": obs.command,
                "exit_code": obs.exit_code,
                "seconds": round(obs.seconds, 3),
                "device_read_mib": obs.device_read_mib,
                "nvfs_stats_enabled": obs.nvfs_stats_enabled,
                "nvfs_reads": obs.nvfs_reads,
                "nvfs_read_mib": obs.nvfs_read_mib,
                "kernel_counts": obs.kernel_counts,
                "kernel_trace_note": obs.kernel_trace_note,
            },
            "sections": {title: results_to_json(results) for title, results in sections.items()},
        }
        print(json.dumps(out, indent=2))
    else:
        print(bold("  GDS Runtime Check"))
        print(f"  Path        : {path} ({fs_type}{', ' + obs.device if obs.device else ''})")
        print(f"  Routes      : {routes.detail}")
        print(f"  Workload    : {obs.command}")
        print()
        print("\n".join(render_report_sections(sections, verbose=args.verbose)))
        print(render_summary(sections))
        print()
        print("\n".join(render_mitigation_plan(sections)))

    return overall_exit_code(sections)


class RuntimeCheckCommand(Subcommand):
    name = "runtime-check"
    help = "run a workload and report the data path its reads took"
    description = _DESCRIPTION
    order = 45

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--path", required=True,
            help="a path on the filesystem the workload reads (selects the device and route)",
        )
        parser.add_argument(
            "--kernel-trace", action="store_true",
            help="count kernel data-path functions with ftrace (needs root); required to "
                 "see the PCI P2PDMA route",
        )
        parser.add_argument(
            "workload", nargs=argparse.REMAINDER,
            help="the command to run, after --",
        )

    def run(self, args: argparse.Namespace) -> int:
        return _run(args)


COMMAND = RuntimeCheckCommand()
