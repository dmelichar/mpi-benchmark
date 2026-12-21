#!/usr/bin/env python3
"""Measure harness bookkeeping overhead with the empty-work probe.

The probe runs the shared warm-up/calibration/timed-loop/reporting path with a
no-op collective adapter. Its average per-iteration latency is the harness
overhead. The reference run is a 1-second `bcast` of 1,048,576 double
elements (8 MiB); the overhead ratio is probe_avg / reference_avg. The
default gate is 2%.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Optional, Sequence


PROBE_RE = re.compile(
        r"Harness overhead:\s+iterations=(?P<iterations>\d+)\s+avg_us=(?P<avg_us>[-+0-9.eE]+)\s+total_s=(?P<total_s>[-+0-9.eE]+)"
)


def run(cmd: Sequence[str], *, env: Optional[dict] = None, timeout: float = 120.0) -> subprocess.CompletedProcess:
        merged_env = os.environ.copy()
        merged_env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
        merged_env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
        if env:
                merged_env.update(env)
        return subprocess.run(
                list(cmd),
                env=merged_env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                check=True,
        )


def parse_global_summary(stdout: str) -> dict:
        lines = [line.strip() for line in stdout.splitlines()]
        for index, line in enumerate(lines):
                if line.startswith("Global messages count"):
                        values = lines[index + 1].split()
                        if len(values) != 5:
                                raise RuntimeError(f"Unexpected global summary row: {lines[index + 1]}")
                        return {
                                "messages": float(values[0]),
                                "avg_us": float(values[1]),
                                "min_us": float(values[2]),
                                "max_us": float(values[3]),
                                "iterations": int(values[4]),
                        }
        raise RuntimeError(f"Global summary not found in output:\n{stdout}")


def main() -> int:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--wd", default=".", help="Directory containing built benchmark binaries")
        parser.add_argument("--mpirun", default=shutil.which("mpirun") or "mpirun", help="MPI launcher")
        parser.add_argument("--nproc", type=int, default=4, help="Number of MPI ranks")
        parser.add_argument("--timeout", type=float, default=1.0, help="Reference benchmark timeout in seconds")
        parser.add_argument("--max-ratio", type=float, default=0.02, help="Maximum allowed overhead ratio")
        parser.add_argument(
                "--reference-elements",
                type=int,
                default=1024 * 1024,
                help="Number of double elements in the reference broadcast",
        )
        args = parser.parse_args()

        wd = pathlib.Path(args.wd).resolve()
        probe = wd / "harness_probe"
        bcast = wd / "bcast"
        for binary in (probe, bcast):
                if not binary.exists():
                        print(f"ERROR: missing binary {binary}", file=sys.stderr)
                        return 1

        with tempfile.TemporaryDirectory(prefix="mpi-benchmark-overhead-") as tmp:
                workdir = pathlib.Path(tmp)

                probe_result = run(
                        [
                                args.mpirun,
                                "-np",
                                str(args.nproc),
                                str(probe),
                                "--timeout",
                                "0.05",
                        ]
                )
                match = PROBE_RE.search(probe_result.stdout)
                if not match:
                        print(f"ERROR: probe output not understood:\n{probe_result.stdout}", file=sys.stderr)
                        return 1
                probe_iterations = int(match.group("iterations"))
                probe_avg_us = float(match.group("avg_us"))
                probe_total_s = float(match.group("total_s"))

                message_file = workdir / "bcast-bytes.txt"
                message_file.write_text(f"{args.reference_elements}\n", encoding="utf8")
                reference_csv = workdir / "reference.csv"
                reference_result = run(
                        [
                                args.mpirun,
                                "-np",
                                str(args.nproc),
                                str(bcast),
                                "--fmessages",
                                str(message_file),
                                "--foutput",
                                str(reference_csv),
                                "--timeout",
                                str(args.timeout),
                                "--dtype",
                                "double",
                                "--verbose",
                        ],
                        timeout=max(120.0, args.timeout + 60.0),
                )
                summary = parse_global_summary(reference_result.stdout)
                reference_avg_us = summary["avg_us"]
                reference_iterations = summary["iterations"]

                ratio = probe_avg_us / reference_avg_us if reference_avg_us > 0 else float("inf")
                harness_total_s = probe_avg_us * 1e-6 * reference_iterations

                print(f"Harness probe: iterations={probe_iterations} avg={probe_avg_us:.6f} us total={probe_total_s:.6f} s")
                print(
                        f"Reference bcast: elements={args.reference_elements} ranks={args.nproc} "
                        f"iterations={reference_iterations} avg={reference_avg_us:.6f} us "
                        f"min={summary['min_us']:.6f} us max={summary['max_us']:.6f} us"
                )
                print(
                        f"Estimated harness overhead over reference iterations: {harness_total_s:.6f} s "
                        f"({ratio * 100.0:.4f}% of reference latency)"
                )
                print(f"Overhead ratio threshold: {args.max_ratio * 100.0:.2f}%")

                if ratio > args.max_ratio:
                        print(f"ERROR: harness overhead ratio {ratio:.6f} exceeds {args.max_ratio:.6f}", file=sys.stderr)
                        return 1

        return 0


if __name__ == "__main__":
        try:
                raise SystemExit(main())
        except subprocess.CalledProcessError as exc:
                print(
                        f"ERROR: command failed ({exc.returncode}): {' '.join(exc.cmd)}\n"
                        f"stdout:\n{exc.stdout}\nstderr:\n{exc.stderr}",
                        file=sys.stderr,
                )
                raise SystemExit(1)
