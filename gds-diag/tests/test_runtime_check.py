# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from checks import runtime
from checks.result import Status
from checks.runtime import (PlatformRoutes, RuntimeObservation, SECTION_DIAGNOSIS,
                            SECTION_OBSERVED, SECTION_WORKLOAD)

NVFS_STATS_SAMPLE = """\
GDS Version: 1.17.1.13
NVFS statistics(ver: 4.0)
NVFS Driver(version: 2.28.4)
Mellanox PeerDirect Supported: False
IO stats: Enabled, peer IO stats: Disabled
Logging level: info

Active Shadow-Buffer (MiB): 0
Active Process: 0
Reads				: n=256 ok=256 err=0 readMiB=64 io_state_err=0
Reads				: Bandwidth(MiB/s)=812 Avg-Latency(usec)=1203
Sparse Reads			: n=0 io=0 holes=0 pages=0
Writes				: n=0 ok=0 err=0 writeMiB=0 io_state_err=0 pg-cache=0 pg-cache-fail=0 pg-cache-eio=0
"""

PROFILE_CPU0 = """\
  Function                               Hit    Time            Avg             s^2
  --------                               ---    ----            ---             ---
  pci_p2pdma_map_segment                 200    120.3 us        0.601 us        0.010 us
  filemap_read                            90    80.0 us         0.888 us        0.050 us
"""
PROFILE_CPU1 = """\
  Function                               Hit    Time            Avg             s^2
  --------                               ---    ----            ---             ---
  pci_p2pdma_map_segment                  57    34.1 us         0.598 us        0.008 us
"""


def _obs(**kw) -> RuntimeObservation:
    base = dict(command="./app", exit_code=0, seconds=1.0, device="nvme1n1")
    base.update(kw)
    return RuntimeObservation(**base)


def _diag(sections):
    (result,) = sections[SECTION_DIAGNOSIS]
    return result


class ParserTests(unittest.TestCase):
    def test_parse_nvfs_reads(self):
        self.assertEqual(runtime.parse_nvfs_reads(NVFS_STATS_SAMPLE), (256, 64))

    def test_parse_nvfs_reads_counts_completed_reads_only(self):
        # A read that fails on the nvidia-fs route did not reach GPU memory through it.
        text = "Reads : n=256 ok=0 err=256 readMiB=0 io_state_err=0\n"
        self.assertEqual(runtime.parse_nvfs_reads(text), (0, 0))

    def test_parse_ftrace_filter_is_writable_again(self):
        text = ("vfs_read\nnvfs_get_dma [nvidia_fs]\n"
                "schedule:traceoff:unlimited\n")
        self.assertEqual(runtime.parse_ftrace_filter(text), ["vfs_read", "nvfs_get_dma"])
        self.assertEqual(runtime.parse_ftrace_filter("#### all functions enabled ####\n"), [])

    def test_parse_nvfs_reads_missing(self):
        self.assertEqual(runtime.parse_nvfs_reads("NVFS statistics(ver: 4.0)\n"), (None, None))

    def test_parse_block_sectors_read(self):
        line = "  1234  0  98304  560  10  0  80  4  0  700  564  0  0  0  0  0  0\n"
        self.assertEqual(runtime.parse_block_sectors_read(line), 98304)
        self.assertIsNone(runtime.parse_block_sectors_read(""))

    def test_parse_function_profile_sums_cpus(self):
        counts = runtime.parse_function_profile([PROFILE_CPU0, PROFILE_CPU1])
        self.assertEqual(counts["pci_p2pdma_map_segment"], 257)
        self.assertEqual(counts["filemap_read"], 90)
        self.assertNotIn("Function", counts)


class DiagnosisTests(unittest.TestCase):
    def test_nvidia_fs_reads_are_direct(self):
        sections = runtime.diagnose(
            _obs(nvfs_stats_enabled=True, nvfs_reads=256, nvfs_read_mib=64, device_read_mib=64.0),
            PlatformRoutes(native=True, p2pdma=False))
        self.assertEqual(_diag(sections).status, Status.PASS)
        self.assertIn("nvidia-fs", _diag(sections).why)

    def test_p2pdma_mappings_are_direct(self):
        sections = runtime.diagnose(
            _obs(nvfs_stats_enabled=True, nvfs_reads=0, nvfs_read_mib=0, device_read_mib=64.0,
                 kernel_counts={runtime.P2PDMA_FN: 257, runtime.PAGE_CACHE_FN: 180}),
            PlatformRoutes(native=True, p2pdma=True))
        self.assertEqual(_diag(sections).status, Status.PASS)
        self.assertIn("PCI P2PDMA", _diag(sections).why)

    def test_p2pdma_mappings_on_newer_kernels_are_direct(self):
        # Linux 6.16+: no pci_p2pdma_map_segment. On 6.17+ NVMe maps once per request.
        sections = runtime.diagnose(
            _obs(nvfs_stats_enabled=True, nvfs_reads=0, nvfs_read_mib=0, device_read_mib=1024.0,
                 kernel_counts={"__pci_p2pdma_update_state": 1024, runtime.PAGE_CACHE_FN: 57,
                                runtime.DIRECT_IO_FN: 1024}),
            PlatformRoutes(native=True, p2pdma=True))
        self.assertEqual(_diag(sections).status, Status.PASS)
        observed = [r for r in sections[runtime.SECTION_OBSERVED] if r.check == "PCI P2PDMA mappings"]
        self.assertIn("__pci_p2pdma_update_state: 1024", observed[0].evidence)

    def test_p2pdma_marker_prefers_first_function(self):
        self.assertEqual(runtime.p2pdma_marker({runtime.P2PDMA_FN: 5, "__pci_p2pdma_update_state": 5}),
                         runtime.P2PDMA_FN)
        self.assertIsNone(runtime.p2pdma_marker({runtime.PAGE_CACHE_FN: 3}))
        self.assertIsNone(runtime.p2pdma_marker(None))

    def test_kernel_without_p2pdma_markers_is_inconclusive_not_host_staged(self):
        # A traced run on a kernel with none of the marker functions must not be called host-staged.
        sections = runtime.diagnose(
            _obs(nvfs_stats_enabled=True, nvfs_reads=0, nvfs_read_mib=0, device_read_mib=1024.0,
                 kernel_counts={runtime.PAGE_CACHE_FN: 57, runtime.DIRECT_IO_FN: 1024}),
            PlatformRoutes(native=True, p2pdma=True))
        result = _diag(sections)
        self.assertEqual(result.status, Status.INFO)
        self.assertIn("marker functions", result.mitigation)

    def test_host_staged_with_active_route_points_at_application(self):
        # HDF5 chunk cache on: cuFile is called, but every read is staged through host memory.
        sections = runtime.diagnose(
            _obs(nvfs_stats_enabled=True, nvfs_reads=0, nvfs_read_mib=0, device_read_mib=64.0),
            PlatformRoutes(native=True, p2pdma=False))
        result = _diag(sections)
        self.assertEqual(result.status, Status.WARN)
        self.assertIn("application or an I/O library", result.why)
        self.assertIn("chunk cache", result.mitigation)

    def test_host_staged_without_route_points_at_platform(self):
        sections = runtime.diagnose(
            _obs(nvfs_stats_enabled=True, nvfs_reads=0, nvfs_read_mib=0, device_read_mib=64.0),
            PlatformRoutes(native=False, p2pdma=False))
        result = _diag(sections)
        self.assertEqual(result.status, Status.WARN)
        self.assertIn("mount-check", result.mitigation)

    def test_p2pdma_route_without_kernel_trace_is_inconclusive(self):
        sections = runtime.diagnose(
            _obs(nvfs_stats_enabled=True, nvfs_reads=0, nvfs_read_mib=0, device_read_mib=64.0,
                 kernel_trace_note="--kernel-trace was not given"),
            PlatformRoutes(native=True, p2pdma=True))
        result = _diag(sections)
        self.assertEqual(result.status, Status.INFO)
        self.assertIn("bypasses the nvidia-fs counters", result.why)
        # Statistics are already on, so the only next step is the kernel trace.
        self.assertIn("--kernel-trace", result.mitigation)
        self.assertNotIn("rw_stats_enabled", result.mitigation)

    def test_no_evidence_is_inconclusive(self):
        sections = runtime.diagnose(
            _obs(nvfs_stats_enabled=False, device_read_mib=64.0,
                 kernel_trace_note="--kernel-trace was not given"),
            PlatformRoutes(native=True, p2pdma=False))
        self.assertEqual(_diag(sections).status, Status.INFO)
        checks = [r.check for r in sections[SECTION_OBSERVED]]
        self.assertIn("nvidia-fs reads", checks)       # stats-disabled hint
        self.assertIn("Kernel data-path trace", checks)

    def test_unloaded_nvidia_fs_is_not_asked_for_statistics(self):
        sections = runtime.diagnose(
            _obs(nvfs_stats_enabled=None, device_read_mib=64.0,
                 kernel_trace_note=runtime.TRACE_NOT_REQUESTED), PlatformRoutes())
        result = _diag(sections)
        self.assertEqual(result.status, Status.INFO)
        self.assertIn("--kernel-trace", result.mitigation)
        self.assertNotIn("rw_stats_enabled", result.mitigation)

    def test_unknown_routes_do_not_blame_the_platform(self):
        # gdscheck is missing: no direct read was seen, but the cause is unknown.
        sections = runtime.diagnose(
            _obs(nvfs_stats_enabled=True, nvfs_reads=0, nvfs_read_mib=0, device_read_mib=64.0,
                 kernel_counts={runtime.P2PDMA_FN: 0}),
            PlatformRoutes(detail="gdscheck not found"))
        result = _diag(sections)
        self.assertEqual(result.status, Status.WARN)
        self.assertIn("gdscheck not found", result.why)
        self.assertNotIn("No direct GDS route is active", result.why)

    def test_active_nvidia_fs_route_that_was_not_counted_is_inconclusive(self):
        sections = runtime.diagnose(
            _obs(nvfs_stats_enabled=False, device_read_mib=64.0,
                 kernel_counts={runtime.P2PDMA_FN: 0, runtime.PAGE_CACHE_FN: 5}),
            PlatformRoutes(native=True, p2pdma=True))
        result = _diag(sections)
        self.assertEqual(result.status, Status.INFO)
        self.assertIn("rw_stats_enabled", result.mitigation)

    def test_c2c_route_is_inconclusive(self):
        sections = runtime.diagnose(
            _obs(nvfs_stats_enabled=True, nvfs_reads=0, nvfs_read_mib=0, device_read_mib=64.0,
                 kernel_counts={runtime.P2PDMA_FN: 0}),
            PlatformRoutes(native=True, p2pdma=False, c2c=True))
        self.assertEqual(_diag(sections).status, Status.INFO)
        self.assertIn("C2C", _diag(sections).why)

    def test_mappings_of_a_write_only_run_are_not_direct_reads(self):
        for counts in ({runtime.P2PDMA_FN: 1024}, {runtime.NVFS_P2P_FN: 1024}):
            sections = runtime.diagnose(
                _obs(nvfs_stats_enabled=True, nvfs_reads=0, nvfs_read_mib=0,
                     device_read_mib=0.1, kernel_counts=counts),
                PlatformRoutes(native=True, p2pdma=True))
            self.assertEqual(_diag(sections).status, Status.INFO)

    def test_background_device_reads_are_not_host_staged_reads(self):
        sections = runtime.diagnose(
            _obs(nvfs_stats_enabled=True, nvfs_reads=0, nvfs_read_mib=0, device_read_mib=0.05),
            PlatformRoutes(native=True, p2pdma=False))
        self.assertEqual(_diag(sections).status, Status.INFO)

    def test_path_without_block_device(self):
        # NFS, Lustre, ...: device reads are not measurable, which is not "no reads".
        routes = PlatformRoutes(native=True, p2pdma=False, c2c=False)
        obs = _obs(device=None, nvfs_stats_enabled=True, nvfs_reads=0, nvfs_read_mib=0)
        result = _diag(runtime.diagnose(obs, routes))
        self.assertEqual(result.status, Status.INFO)
        self.assertIn("No local block device", result.why)
        obs.nvfs_reads, obs.nvfs_read_mib = 16, 16
        self.assertEqual(_diag(runtime.diagnose(obs, routes)).status, Status.PASS)

    def test_function_the_kernel_cannot_trace_is_not_reported_as_zero_calls(self):
        sections = runtime.diagnose(
            _obs(device_read_mib=64.0, kernel_counts={runtime.DIRECT_IO_FN: 3}),
            PlatformRoutes(native=False, p2pdma=False))
        (row,) = [r for r in sections[SECTION_OBSERVED] if r.check == "Kernel I/O calls"]
        self.assertNotIn("page cache", row.why)

    def test_workload_killed_by_signal(self):
        sections = runtime.diagnose(_obs(exit_code=-11), PlatformRoutes())
        self.assertIn("SIGSEGV", sections[SECTION_WORKLOAD][0].why)

    def test_no_device_reads(self):
        sections = runtime.diagnose(
            _obs(nvfs_stats_enabled=True, nvfs_reads=0, nvfs_read_mib=0, device_read_mib=0.0),
            PlatformRoutes(native=True, p2pdma=False))
        self.assertEqual(_diag(sections).status, Status.INFO)
        self.assertIn("did not read", _diag(sections).why)

    def test_failed_workload_is_fail(self):
        sections = runtime.diagnose(_obs(exit_code=2, nvfs_stats_enabled=True, nvfs_reads=0,
                                         nvfs_read_mib=0, device_read_mib=0.0),
                                    PlatformRoutes(native=True))
        (workload,) = sections[SECTION_WORKLOAD]
        self.assertEqual(workload.status, Status.FAIL)


class FunctionProfilerTests(unittest.TestCase):
    """The ftrace control files, on a directory that stands in for tracefs."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        (self.dir / "trace_stat").mkdir()
        (self.dir / "trace_stat" / "function0").write_text(PROFILE_CPU0)
        (self.dir / "trace_stat" / "function1").write_text(PROFILE_CPU1)
        self.put("available_filter_functions",
                 "vfs_read\npci_p2pdma_map_segment\nfilemap_read\n"
                 "nvfs_get_p2p_dma_mapping [nvidia_fs]\n")
        self.put("function_profile_enabled", "0\n")
        self.put("set_ftrace_filter", "vfs_read\nnvfs_get_dma [nvidia_fs]\n")
        with mock.patch.object(runtime, "TRACEFS_CANDIDATES", (str(self.dir),)):
            self.profiler = runtime.FunctionProfiler()

    def put(self, name, text):
        (self.dir / name).write_text(text)

    def get(self, name):
        return (self.dir / name).read_text()

    def test_counts_and_restores(self):
        self.profiler.start()
        self.assertEqual(self.get("function_profile_enabled"), "1")
        self.assertEqual(self.get("set_ftrace_filter").split(),
                         ["pci_p2pdma_map_segment", "nvfs_get_p2p_dma_mapping", "filemap_read"])
        self.assertEqual(self.profiler.stop(),
                         {"pci_p2pdma_map_segment": 257, "nvfs_get_p2p_dma_mapping": 0,
                          "filemap_read": 90})
        self.assertEqual(self.get("function_profile_enabled"), "0")
        self.assertEqual(self.get("set_ftrace_filter"), "vfs_read\nnvfs_get_dma\n")

    def test_refuses_a_profiler_that_is_in_use(self):
        self.put("function_profile_enabled", "1\n")
        with self.assertRaisesRegex(runtime.ProfilerError, "already in use"):
            self.profiler.start()
        self.assertEqual(self.get("function_profile_enabled"), "1\n")
        self.assertIn("[nvidia_fs]", self.get("set_ftrace_filter"))

    def test_never_profiles_every_function(self):
        self.put("available_filter_functions", "vfs_read\n")
        with self.assertRaises(runtime.ProfilerError):
            self.profiler.start()
        self.assertEqual(self.get("function_profile_enabled"), "0\n")

    def test_failed_start_and_failed_stop_restore(self):
        write = self.profiler._write

        def refuse_enable(name, value):
            if (name, value) == ("function_profile_enabled", "1"):
                raise OSError("busy")
            write(name, value)
        with mock.patch.object(self.profiler, "_write", refuse_enable):
            with self.assertRaisesRegex(runtime.ProfilerError, "busy"):
                self.profiler.start()
        self.assertEqual(self.get("set_ftrace_filter"), "vfs_read\nnvfs_get_dma\n")

        self.profiler.start()
        with mock.patch("os.listdir", side_effect=OSError("gone")):
            with self.assertRaisesRegex(runtime.ProfilerError, "gone"):
                self.profiler.stop()
        self.assertEqual(self.get("function_profile_enabled"), "0")
        self.assertEqual(self.get("set_ftrace_filter"), "vfs_read\nnvfs_get_dma\n")

    def test_failed_restore_is_reported_and_still_tries_the_rest(self):
        self.profiler.start()
        write = self.profiler._write

        def refuse_disable(name, value):
            if name == "function_profile_enabled":
                raise OSError("busy")
            write(name, value)
        with mock.patch.object(self.profiler, "_write", refuse_disable):
            with self.assertRaisesRegex(runtime.ProfilerError, "could not be restored"):
                self.profiler.restore()
        self.assertEqual(self.get("set_ftrace_filter"), "vfs_read\nnvfs_get_dma\n")


def _gdscheck(*lines):
    return "\n".join([" =====================", " DRIVER CONFIGURATION:",
                      " =====================", *lines, " ====================="]) + "\n"


class PlatformRoutesTests(unittest.TestCase):
    def routes(self, fs_type, *lines, raid=None, dm=None, transport="pcie", nvme=True):
        from subcommands import runtime_check
        with mock.patch.multiple("checks.fs_matrix", get_raid_level=lambda _p: raid,
                                 get_dm_info=lambda _p: dm, is_nvme_backed=lambda _p: nvme,
                                 get_nvme_transport=lambda _p: transport), \
             mock.patch.multiple("checks.gdscheck", _find_gdscheck=lambda: "gdscheck",
                                 _run_gdscheck_raw=lambda *_a, **_k: (_gdscheck(*lines), None)):
            r = runtime_check._platform_routes("/mnt/x", fs_type)
        return r.native, r.p2pdma, r.c2c

    def test_tokens(self):
        self.assertEqual(self.routes("ext4", "NVMe : p2pdma, nvfs, compat"), (True, True, False))
        self.assertEqual(self.routes("ext4", "NVMe : c2c, compat"), (False, False, True))

    def test_older_separate_p2pdma_line(self):
        self.assertEqual(self.routes("ext4", "NVMe : Supported", "NVMe P2PDMA : Supported"),
                         (True, True, False))
        self.assertEqual(self.routes("ext4", "NVMe : Supported", "NVMe P2PDMA : Unsupported"),
                         (True, False, False))

    def test_nvme_line_does_not_apply_to_other_devices(self):
        line = "NVMe : p2pdma, nvfs, compat"
        none = (False, False, False)
        self.assertEqual(self.routes("ext4", line, nvme=False), none)
        self.assertEqual(self.routes("xfs", line, dm="LVM"), none)
        self.assertEqual(self.routes("xfs", line, raid="raid5"), none)

    def test_nvmeof_has_its_own_line(self):
        self.assertEqual(self.routes("ext4", "NVMe : p2pdma, compat", "NVMeOF : compat",
                                     transport="rdma"), (False, False, False))

    def test_p2pdma_token_on_unsupported_filesystem_is_ignored(self):
        self.assertEqual(self.routes("wekafs", "WekaFS : p2pdma, compat"), (False, False, False))

    def test_missing_line_is_unknown(self):
        self.assertEqual(self.routes("ext4", "NVMeOF : compat"), (None, None, None))


class WorkloadProcessTests(unittest.TestCase):
    """Runs the CLI for real. These need no GDS: the verdict is not checked."""

    CLI = [sys.executable, str(Path(__file__).resolve().parent.parent / "gds-diag.py"),
           "runtime-check"]

    def run_cli(self, *args):
        return subprocess.run([*self.CLI, *args], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, universal_newlines=True, timeout=60)

    def test_exit_status(self):
        for command, code, status in ((["true"], 0, 0), (["sh", "-c", "exit 7"], 7, 1),
                                      (["/nonexistent/command"], 127, 1)):
            result = self.run_cli("--json", "--path", "/", "--", *command)
            self.assertEqual(result.returncode, status, result.stderr)
            self.assertEqual(json.loads(result.stdout)["observation"]["exit_code"], code)

    def test_usage_errors(self):
        self.assertEqual(self.run_cli("--path", "/").returncode, 3)
        self.assertEqual(self.run_cli("--", "true").returncode, 3)
        self.assertEqual(self.run_cli("--path", "/nonexistent/path", "--", "true").returncode, 3)

    def test_workload_keeps_its_own_options_and_separator(self):
        result = self.run_cli("--json", "--path", "/", "--", "echo", "--json", "--", "x")
        self.assertIn("--json -- x", result.stderr)  # its stdout is kept out of the report
        self.assertEqual(json.loads(result.stdout)["observation"]["command"], "echo --json -- x")

    def _interrupt(self, signum, workload):
        with tempfile.TemporaryDirectory() as tmp:
            ready = os.path.join(tmp, "ready")
            proc = subprocess.Popen(
                [*self.CLI, "--json", "--path", "/", "--", "sh", "-c", workload, ready],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
            try:
                deadline = time.monotonic() + 30
                while not os.path.exists(ready) and time.monotonic() < deadline:
                    time.sleep(0.02)
                if signum == signal.SIGINT:
                    os.killpg(proc.pid, signum)  # what the terminal does on Ctrl-C
                else:
                    proc.send_signal(signum)
                out, _err = proc.communicate(timeout=30)
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.communicate()
        self.assertEqual(proc.returncode, 1)
        return json.loads(out)["observation"]["exit_code"]

    def test_interrupted_run_still_reports(self):
        self.assertEqual(self._interrupt(signal.SIGTERM, ': > "$0"; exec sleep 60'),
                         -signal.SIGTERM)
        self.assertEqual(self._interrupt(signal.SIGINT, ': > "$0"; exec sleep 60'),
                         -signal.SIGINT)

    def test_workload_can_finish_its_own_cleanup_after_ctrl_c(self):
        self.assertEqual(self._interrupt(
            signal.SIGINT, 'trap "sleep 1; exit 9" INT; : > "$0"; while :; do sleep 0.1; done'), 9)

    def test_sudo_workload_gets_the_invoking_users_groups(self):
        from subcommands import runtime_check
        calls = []
        with mock.patch.dict(os.environ, SUDO_UID="1000", SUDO_GID="1000"), \
             mock.patch("os.geteuid", return_value=0), \
             mock.patch("pwd.getpwuid", return_value=mock.Mock(pw_name="user")), \
             mock.patch("os.getgrouplist", return_value=[1000, 44]), \
             mock.patch("os.setgroups", lambda g: calls.append(("groups", g))), \
             mock.patch("os.setgid", lambda g: calls.append(("gid", g))), \
             mock.patch("os.setuid", lambda u: calls.append(("uid", u))):
            runtime_check._demote_to_invoking_user()()
        self.assertEqual(calls, [("groups", [1000, 44]), ("gid", 1000), ("uid", 1000)])


class RenderingTests(unittest.TestCase):
    def test_pass_verdict_and_counts_shown_in_normal_mode(self):
        from subcommands import runtime_check
        sections = runtime.diagnose(
            _obs(nvfs_stats_enabled=True, nvfs_reads=256, nvfs_read_mib=64, device_read_mib=64.0),
            PlatformRoutes(native=True, p2pdma=False))
        text = "\n".join(runtime_check.render_report_sections(sections, verbose=False))
        self.assertIn("Direct GDS in this run", text)
        self.assertIn("256 reads (64 MiB)", text)
        self.assertNotIn("Workload exit status", text)  # a passing workload is not repeated

    def test_failed_workload_is_shown(self):
        from subcommands import runtime_check
        sections = runtime.diagnose(_obs(exit_code=1, nvfs_stats_enabled=True, nvfs_reads=0,
                                         nvfs_read_mib=0, device_read_mib=0.0),
                                    PlatformRoutes(native=True))
        text = "\n".join(runtime_check.render_report_sections(sections, verbose=False))
        self.assertIn("Workload exit status", text)


if __name__ == "__main__":
    unittest.main()
