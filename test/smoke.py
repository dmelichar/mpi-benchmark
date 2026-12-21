#!/usr/bin/env python3
"""Correctness and smoke tests for the MPI benchmark binaries and Python tooling."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple


ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_PY = ROOT / "test" / "data.py"
SUITE_PY = ROOT / "test" / "suite.py"
PLOT_PY = ROOT / "test" / "plot.py"


class SmokeFailure(RuntimeError):
        pass


def check(condition: bool, message: str) -> None:
        if not condition:
                raise SmokeFailure(message)


def command_text(cmd: Sequence[str]) -> str:
        return " ".join(str(part) for part in cmd)


def run(
        cmd: Sequence[str],
        *,
        cwd: Optional[pathlib.Path] = None,
        env: Optional[Dict[str, str]] = None,
        timeout: float = 120.0,
        expect_success: Optional[bool] = None,
) -> subprocess.CompletedProcess:
        merged_env = os.environ.copy()
        # Allow small oversubscribed test allocations when the launcher supports it.
        merged_env.setdefault("OMPI_MCA_rmaps_base_oversubscribe", "1")
        merged_env.setdefault("PRTE_MCA_rmaps_default_mapping_policy", ":oversubscribe")
        if env:
                merged_env.update(env)

        result = subprocess.run(
                list(cmd),
                cwd=str(cwd) if cwd else None,
                env=merged_env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
        )
        if expect_success is True:
                check(
                        result.returncode == 0,
                        f"command failed ({result.returncode}): {command_text(cmd)}\n"
                        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
                )
        elif expect_success is False:
                check(
                        result.returncode != 0,
                        f"command unexpectedly succeeded: {command_text(cmd)}\nstdout:\n{result.stdout}",
                )
        return result


class BenchmarkHarness:
        def __init__(self, wd: pathlib.Path, mpirun: str, nproc: int) -> None:
                self.wd = wd
                self.mpirun = mpirun
                self.nproc = nproc

        def binary(self, name: str) -> pathlib.Path:
                path = self.wd / name
                check(path.exists(), f"benchmark binary not found: {path}")
                return path

        def command(self, name: str, args: Sequence[str], nproc: Optional[int] = None) -> List[str]:
                return [
                        self.mpirun,
                        "-np",
                        str(nproc or self.nproc),
                        str(self.binary(name)),
                        *args,
                ]

        def run_benchmark(
                self,
                name: str,
                args: Sequence[str],
                *,
                nproc: Optional[int] = None,
                expect_success: bool = True,
        ) -> subprocess.CompletedProcess:
                return run(self.command(name, args, nproc), expect_success=expect_success)


def write_text(path: pathlib.Path, content: str) -> pathlib.Path:
        path.write_text(content, encoding="utf8")
        return path


def read_all_csv_rows(path: pathlib.Path) -> List[List[str]]:
        check(path.exists(), f"expected CSV file missing: {path}")
        with path.open("r", encoding="utf8", newline="") as handle:
                rows = list(csv.reader(handle))
        check(rows, f"CSV file is empty: {path}")
        return rows


def read_csv_rows(path: pathlib.Path) -> Tuple[List[str], List[List[str]]]:
        rows = read_all_csv_rows(path)
        return rows[0], rows[1:]


def validate_latency_csv(path: pathlib.Path, nproc: int) -> Dict[int, int]:
        header, rows = read_csv_rows(path)
        check(header == ["Rank", "Iteration", "Starttime", "Endtime"], f"unexpected CSV header: {header}")

        seen = set()
        iterations_by_rank: Dict[int, List[int]] = {rank: [] for rank in range(nproc)}
        iteration_counts: Dict[int, int] = {}

        for row in rows:
                check(len(row) == 4, f"malformed CSV row: {row}")
                rank = int(row[0])
                iteration = int(row[1])
                start = float(row[2])
                end = float(row[3])
                check(0 <= rank < nproc, f"rank out of range: {rank}")
                key = (rank, iteration)
                check(key not in seen, f"duplicate (rank, iteration): {key}")
                seen.add(key)
                check(end >= start, f"non-monotonic timestamps at {key}: {start} > {end}")
                iterations_by_rank[rank].append(iteration)

        for rank, iterations in iterations_by_rank.items():
                check(iterations, f"rank {rank} has no recorded iterations")
                check(
                        iterations == list(range(len(iterations))),
                        f"rank {rank} iterations are not contiguous from 0: first={iterations[:3]} last={iterations[-3:]}",
                )
                iteration_counts[rank] = len(iterations)

        check(
                len(set(iteration_counts.values())) == 1,
                f"ranks recorded different iteration counts: {iteration_counts}",
        )
        check(next(iter(iteration_counts.values())) > 0, "no iterations recorded")
        return iteration_counts


def latency_stats_from_csv(path: pathlib.Path) -> Dict[str, float]:
        _, rows = read_csv_rows(path)
        latencies = [(float(row[3]) - float(row[2])) * 1e6 for row in rows]
        check(latencies, f"no latencies in {path}")
        return {
                "avg_us": sum(latencies) / len(latencies),
                "min_us": min(latencies),
                "max_us": max(latencies),
        }


def parse_global_summary(stdout: str) -> Dict[str, float]:
        lines = [line.strip() for line in stdout.splitlines()]
        for index, line in enumerate(lines):
                if line.startswith("Global messages count"):
                        values = lines[index + 1].split()
                        check(len(values) == 5, f"unexpected global summary row: {lines[index + 1]}")
                        return {
                                "messages": float(values[0]),
                                "avg_us": float(values[1]),
                                "min_us": float(values[2]),
                                "max_us": float(values[3]),
                                "iterations": int(values[4]),
                        }
        raise SmokeFailure(f"global summary not found in output:\n{stdout}")


def test_help_and_cli_errors(harness: BenchmarkHarness) -> None:
        for name in ("scatterv", "gatherv", "allgatherv", "bcast"):
                result = run([str(harness.binary(name)), "--help"], expect_success=True)
                for option in ("--help", "--fmessages", "--foutput", "--timeout", "--dtype", "--verbose"):
                        check(option in result.stdout, f"{name} --help missing {option}")

        result = run([str(harness.binary("scatterv")), "--definitely-not-an-option"], expect_success=False)
        check("Unknown option" in result.stderr, f"unknown option diagnostic missing: {result.stderr}")

        result = run([str(harness.binary("scatterv")), "--dtype", "bogus"], expect_success=False)
        check("Unknown dtype option" in result.stderr, f"dtype diagnostic missing: {result.stderr}")

        result = run([str(harness.binary("bcast")), "--timeout", "abc"], expect_success=False)
        check("Invalid timeout" in result.stderr, f"timeout diagnostic missing: {result.stderr}")


def test_input_errors(harness: BenchmarkHarness, workdir: pathlib.Path) -> None:
        valid = write_text(workdir / "valid.csv", "10,20,30,40\n")
        bad_files = {
                "wrong-columns": "1,2,3\n",
                "negative": "1,2,-3,4\n",
                "malformed": "1,2,three,4\n",
                "extra-line": "1,2,3,4\n5,6,7,8\n",
        }

        for label, content in bad_files.items():
                path = write_text(workdir / f"{label}.csv", content)
                result = harness.run_benchmark(
                        "scatterv",
                        ["--fmessages", str(path), "--foutput", str(workdir / f"{label}.out.csv"), "--timeout", "0.05"],
                        expect_success=False,
                )
                check("ERROR" in result.stderr, f"{label} input did not produce an ERROR diagnostic:\n{result.stderr}")

        result = harness.run_benchmark(
                "scatterv",
                [
                        "--fmessages",
                        str(workdir / "does-not-exist.csv"),
                        "--foutput",
                        str(workdir / "missing.out.csv"),
                        "--timeout",
                        "0.05",
                ],
                expect_success=False,
        )
        check("Could not open file" in result.stderr, f"missing input diagnostic missing:\n{result.stderr}")

        invalid_dtype = harness.run_benchmark(
                "gatherv",
                ["--fmessages", str(valid), "--foutput", str(workdir / "dtype.out.csv"), "--dtype", "invalid"],
                expect_success=False,
        )
        check("Unknown dtype option" in invalid_dtype.stderr, "invalid dtype diagnostic missing")

        unwritable = harness.run_benchmark(
                "gatherv",
                ["--fmessages", str(valid), "--foutput", str(workdir), "--timeout", "0.05"],
                expect_success=False,
        )
        check("Unable to open file" in unwritable.stderr, f"unwritable output diagnostic missing:\n{unwritable.stderr}")

        single_rank_file = write_text(workdir / "one-rank.csv", "10\n")
        single_rank = harness.run_benchmark(
                "scatterv",
                [
                        "--fmessages",
                        str(single_rank_file),
                        "--foutput",
                        str(workdir / "one-rank.out.csv"),
                        "--timeout",
                        "0.05",
                ],
                nproc=1,
                expect_success=False,
        )
        check(
                "Need more than one process" in single_rank.stderr,
                f"fewer-than-two-ranks diagnostic missing:\n{single_rank.stderr}",
        )


def test_collective_runs(harness: BenchmarkHarness, workdir: pathlib.Path) -> None:
        messages = write_text(workdir / "messages4.csv", "10,20,30,40\n")

        for name in ("scatterv", "gatherv", "allgatherv"):
                for dtype in ("char", "int", "double"):
                        output = workdir / f"{name}-{dtype}.csv"
                        result = harness.run_benchmark(
                                name,
                                [
                                        "--fmessages",
                                        str(messages),
                                        "--foutput",
                                        str(output),
                                        "--timeout",
                                        "0.05",
                                        "--dtype",
                                        dtype,
                                ],
                        )
                        check(result.stdout == "", f"non-verbose {name} printed a result table:\n{result.stdout}")
                        validate_latency_csv(output, harness.nproc)

        # Verbose mode prints exactly one per-rank table and one global summary from rank 0.
        verbose_output = workdir / "scatterv-verbose.csv"
        result = harness.run_benchmark(
                "scatterv",
                [
                        "--fmessages",
                        str(messages),
                        "--foutput",
                        str(verbose_output),
                        "--timeout",
                        "0.05",
                        "--verbose",
                ],
        )
        check(result.stdout.count("Global messages count") == 1, "verbose global summary count is not one")
        check("Rank 0" in result.stdout and "Rank 3" in result.stdout, "verbose per-rank table missing ranks")
        summary = parse_global_summary(result.stdout)
        check(summary["messages"] == 100.0, f"unexpected global message count: {summary['messages']}")
        validate_latency_csv(verbose_output, harness.nproc)
        latencies_us = latency_stats_from_csv(verbose_output)
        check(
                abs(summary["avg_us"] - latencies_us["avg_us"]) <= 0.05 + 1e-4 * abs(latencies_us["avg_us"]),
                f"verbose avg latency {summary['avg_us']} does not match CSV {latencies_us['avg_us']}",
        )
        check(
                abs(summary["min_us"] - latencies_us["min_us"]) <= 0.05 + 1e-4 * abs(latencies_us["min_us"]),
                f"verbose min latency {summary['min_us']} does not match CSV {latencies_us['min_us']}",
        )
        check(
                abs(summary["max_us"] - latencies_us["max_us"]) <= 0.05 + 1e-4 * abs(latencies_us["max_us"]),
                f"verbose max latency {summary['max_us']} does not match CSV {latencies_us['max_us']}",
        )

        bcast_file = write_text(workdir / "bcast-1024.txt", "1024\n")
        for dtype in ("char", "int", "double"):
                output = workdir / f"bcast-{dtype}.csv"
                args = [
                        "--fmessages",
                        str(bcast_file),
                        "--foutput",
                        str(output),
                        "--timeout",
                        "0.05",
                        "--dtype",
                        dtype,
                ]
                if dtype == "double":
                        args.append("--verbose")
                result = harness.run_benchmark("bcast", args)
                validate_latency_csv(output, harness.nproc)
                if dtype == "double":
                        summary = parse_global_summary(result.stdout)
                        check(summary["messages"] == 1024.0, f"unexpected bcast message count: {summary}")
                else:
                        check(result.stdout == "", f"non-verbose bcast printed a result table:\n{result.stdout}")

        bad_bcast = write_text(workdir / "bcast-bad.txt", "1024 2048\n")
        result = harness.run_benchmark(
                "bcast",
                ["--fmessages", str(bad_bcast), "--foutput", str(workdir / "bcast-bad.csv"), "--timeout", "0.05"],
                expect_success=False,
        )
        check("ERROR" in result.stderr, "malformed bcast length did not fail with diagnostic")


def test_iteration_mismatch(harness: BenchmarkHarness) -> None:
        result = harness.run_benchmark("iteration_mismatch_test", [], nproc=2, expect_success=False)
        check(
                "Iteration count mismatch" in result.stderr,
                f"iteration-count mismatch diagnostic missing:\n{result.stderr}",
        )


def test_alltoallw_experimental(harness: BenchmarkHarness, workdir: pathlib.Path) -> None:
        matrix = write_text(workdir / "matrix4.csv", "1,2,3,4\n5,6,7,8\n9,10,11,12\n13,14,15,16\n")
        output = workdir / "alltoallw.csv"
        result = harness.run_benchmark(
                "alltoallw",
                ["--fmessages", str(matrix), "--foutput", str(output), "--timeout", "0.05"],
        )
        check(result.returncode == 0, "experimental alltoallw failed")
        validate_latency_csv(output, harness.nproc)


def data_cli_test(python: str, workdir: pathlib.Path) -> None:
        specs = [
                ("equal", ["4", "10"], "4-equal.csv", (1, 4)),
                ("normal", ["4"], "4-normal.csv", (1, 4)),
                ("exponential", ["4"], "4-exponential.csv", (1, 4)),
                ("increasing", ["4", "10"], "4-increasing.csv", (1, 4)),
                ("decreasing", ["4", "10"], "4-decreasing.csv", (1, 4)),
                ("zipfian", ["4"], "4-zipfian.csv", (1, 4)),
                ("uniform", ["4", "10"], "4-uniform.csv", (1, 4)),
                ("bucket", ["4", "10"], "4-bucket.csv", (1, 4)),
                ("spikes", ["4", "10"], "4-spikes.csv", (1, 4)),
                ("alternating", ["4", "10"], "4-alternating.csv", (1, 4)),
                ("two_blocks", ["4", "10"], "4-two_blocks.csv", (1, 4)),
        ]

        for subcommand, positional, filename, shape in specs:
                savedir = workdir / f"data-{subcommand}"
                savedir.mkdir()
                result = run(
                        [python, str(DATA_PY), subcommand, *positional, "--savedir", str(savedir)],
                        expect_success=True,
                )
                check(result.returncode == 0, f"data.py {subcommand} failed")
                path = savedir / filename
                rows = read_all_csv_rows(path)
                check((len(rows), len(rows[0])) == shape, f"{subcommand} generated shape {(len(rows), len(rows[0]))}")
                for row in rows:
                        for value in row:
                                check(int(value) >= 0, f"negative generated count in {path}")

        m2m_dir = workdir / "data-m2m"
        m2m_dir.mkdir()
        for subcommand, positional, _, _ in specs:
                run(
                        [
                                python,
                                str(DATA_PY),
                                subcommand,
                                *positional,
                                "--m2m",
                                "--savedir",
                                str(m2m_dir),
                        ],
                        expect_success=True,
                )
                m2m_file = m2m_dir / f"4-m2m-{subcommand}.csv"
                rows = read_all_csv_rows(m2m_file)
                check((len(rows), len(rows[0])) == (4, 4), f"m2m {subcommand} shape incorrect: {m2m_file}")

        seed_a = workdir / "seed-a"
        seed_b = workdir / "seed-b"
        seed_a.mkdir()
        seed_b.mkdir()
        for directory in (seed_a, seed_b):
                run(
                        [python, str(DATA_PY), "normal", "4", "--seed", "7", "--savedir", str(directory)],
                        expect_success=True,
                )
        check(
                (seed_a / "4-normal.csv").read_bytes() == (seed_b / "4-normal.csv").read_bytes(),
                "data.py output is not deterministic for a fixed seed",
        )

        run([python, str(DATA_PY), "not-a-distribution"], expect_success=False)


def suite_cli_test(python: str, harness: BenchmarkHarness, workdir: pathlib.Path) -> None:
        help_result = run([python, str(SUITE_PY), "--help"], expect_success=True)
        check("--executor" in help_result.stdout and "--mpi-impl" in help_result.stdout, "suite.py options missing")
        check("--wd" in help_result.stdout, "suite.py --wd option missing")
        check("--ask" not in help_result.stdout, "suite.py still exposes unused --ask option")
        run([python, str(SUITE_PY), "--unknown-option"], expect_success=False)

        invalid_json = write_text(workdir / "invalid-suite.json", "{}")
        run([python, str(SUITE_PY), str(invalid_json)], expect_success=False)

        unknown_dist_json = write_text(
                workdir / "unknown-dist.json",
                json.dumps(
                        {
                                "benchmark_name": "invalid-dist",
                                "test_suite": [
                                        {
                                                "test_name": "bad",
                                                "test_type": "latency",
                                                "collective": "scatterv",
                                                "messages_data": {"data": "not-a-distribution", "params": {"nproc": 2}},
                                        }
                                ],
                        }
                ),
        )
        run([python, str(SUITE_PY), str(unknown_dist_json)], expect_success=False)

        msg_file = write_text(workdir / "bcast.txt", "1024\n")
        results_base = workdir / "suite-results"
        suite_json = write_text(
                workdir / "suite.json",
                json.dumps(
                        {
                                "benchmark_name": "smoke-bcast",
                                "test_suite": [
                                        {
                                                "test_name": "bcast-smoke",
                                                "test_type": "latency",
                                                "collective": "bcast",
                                                "messages_data": msg_file.name,
                                                "timeout": 0.05,
                                        },
                                        {
                                                "test_name": "scatterv-smoke",
                                                "test_type": "latency",
                                                "collective": "scatterv",
                                                "messages_data": {
                                                        "data": "equal",
                                                        "params": {"nproc": 2, "val": 10},
                                                },
                                                "timeout": 0.05,
                                        },
                                ],
                                "global_config": {
                                        "max_runtime": 120,
                                        "nproc": 3,
                                        "output": {"directory": str(results_base), "verbose": False},
                                },
                        }
                ),
        )
        result = run(
                [
                        python,
                        str(SUITE_PY),
                        "--executor",
                        "mpirun",
                        "--mpi-impl",
                        "openmpi",
                        "--wd",
                        str(harness.wd),
                        str(suite_json),
                ],
                expect_success=True,
                timeout=180.0,
        )
        check(result.returncode == 0, "suite.py smoke run failed")
        run_dir = results_base / "smoke-bcast-openmpi"
        check((run_dir / "bcast-smoke.bash").exists(), "suite.py did not write the bash script")
        check((run_dir / "bcast-smoke.log").exists(), "suite.py did not write the log file")
        validate_latency_csv(run_dir / "bcast-smoke.csv", 3)
        check((run_dir / "2-equal.csv").exists(), "suite.py did not save generated distribution CSV")
        validate_latency_csv(run_dir / "scatterv-smoke.csv", 2)

        write_text(workdir / "bad-bcast.txt", "1024 2048\n")
        failed_subprocess = write_text(
                workdir / "failed-subprocess.json",
                json.dumps(
                        {
                                "benchmark_name": "failed-subprocess",
                                "test_suite": [
                                        {
                                                "test_name": "bad-bcast",
                                                "test_type": "latency",
                                                "collective": "bcast",
                                                "messages_data": "bad-bcast.txt",
                                                "timeout": 0.05,
                                        }
                                ],
                                "global_config": {
                                        "max_runtime": 120,
                                        "nproc": 2,
                                        "output": {"directory": str(results_base), "verbose": False},
                                },
                        }
                ),
        )
        failed_result = run(
                [python, str(SUITE_PY), "--wd", str(harness.wd), str(failed_subprocess)],
                expect_success=False,
                timeout=180.0,
        )
        check(
                "Got non-zero error code" in failed_result.stderr,
                f"suite.py did not report benchmark subprocess failure:\n{failed_result.stderr}",
        )

        bad_verbose = write_text(
                workdir / "bad-verbose.json",
                json.dumps(
                        {
                                "benchmark_name": "bad-verbose",
                                "test_suite": [
                                        {
                                                "test_name": "bad",
                                                "test_type": "latency",
                                                "collective": "bcast",
                                                "messages_data": "bcast.txt",
                                        }
                                ],
                                "global_config": {"output": {"directory": str(results_base), "verbose": "yes"}},
                        }
                ),
        )
        run([python, str(SUITE_PY), str(bad_verbose)], expect_success=False)

        runtime_json = write_text(
                workdir / "runtime.json",
                json.dumps(
                        {
                                "benchmark_name": "runtime-limit",
                                "test_suite": [
                                        {
                                                "test_name": "too-long",
                                                "test_type": "latency",
                                                "collective": "bcast",
                                                "messages_data": "bcast.txt",
                                        }
                                ],
                                "global_config": {
                                        "max_runtime": 0,
                                        "nproc": 2,
                                        "output": {"directory": str(results_base), "verbose": False},
                                },
                        }
                ),
        )
        runtime_result = run([python, str(SUITE_PY), str(runtime_json)], expect_success=False)
        check("Max runtime reached" in runtime_result.stderr, "suite.py did not enforce max_runtime")


def plot_smoke_test(python: str, workdir: pathlib.Path) -> None:
        if importlib.util.find_spec("pandas") is None or importlib.util.find_spec("seaborn") is None:
                print("Skipping plot.py smoke test: pandas/seaborn not installed")
                return

        csv_path = write_text(
                workdir / "plot-input.csv",
                "Rank,Iteration,Starttime,Endtime\n"
                + "\n".join(
                        f"{rank},{iteration},{1.0 + 0.0001 * iteration:.8f},{1.0 + 0.0001 * iteration + 0.00005:.8f}"
                        for rank in (0, 1)
                        for iteration in range(10)
                )
                + "\n",
        )
        run(
                [python, str(PLOT_PY), str(csv_path)],
                env={"MPLBACKEND": "Agg"},
                expect_success=True,
                timeout=120.0,
        )
        missing = run(
                [python, str(PLOT_PY), str(workdir / "missing.csv")],
                env={"MPLBACKEND": "Agg"},
                expect_success=False,
        )
        check("not found" in missing.stderr.lower(), f"plot.py missing file diagnostic unclear:\n{missing.stderr}")
        bad_csv = write_text(
                workdir / "plot-bad.csv",
                "Rank,Iteration,Latency\n0,0,1.0\n1,0,1.0\n",
        )
        bad = run(
                [python, str(PLOT_PY), str(bad_csv)],
                env={"MPLBACKEND": "Agg"},
                expect_success=False,
        )
        check("Expected CSV header" in bad.stderr, f"plot.py header diagnostic unclear:\n{bad.stderr}")


def main() -> int:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--wd", default=".", help="Directory containing built benchmark binaries")
        parser.add_argument("--mpirun", default=shutil.which("mpirun") or "mpirun", help="MPI launcher")
        parser.add_argument("--nproc", type=int, default=4, help="Number of ranks for smoke runs")
        parser.add_argument("--python", default=sys.executable, help="Python interpreter for test scripts")
        parser.add_argument(
                "--include-experimental",
                action="store_true",
                help="Also exercise the experimental alltoallw binary",
        )
        args = parser.parse_args()

        wd = pathlib.Path(args.wd).resolve()
        harness = BenchmarkHarness(wd=wd, mpirun=args.mpirun, nproc=args.nproc)

        with tempfile.TemporaryDirectory(prefix="mpi-benchmark-smoke-") as tmp:
                workdir = pathlib.Path(tmp)
                steps = [
                        ("help/CLI", lambda: test_help_and_cli_errors(harness)),
                        ("input validation", lambda: test_input_errors(harness, workdir)),
                        ("collectives", lambda: test_collective_runs(harness, workdir)),
                        ("iteration mismatch", lambda: test_iteration_mismatch(harness)),
                        ("data.py CLI", lambda: data_cli_test(args.python, workdir)),
                        ("suite.py CLI", lambda: suite_cli_test(args.python, harness, workdir)),
                        ("plot.py", lambda: plot_smoke_test(args.python, workdir)),
                ]
                if args.include_experimental:
                        steps.insert(4, ("alltoallw (experimental)", lambda: test_alltoallw_experimental(harness, workdir)))
                for name, step in steps:
                        print(f"==> {name}", flush=True)
                        step()

        print("All smoke tests passed")
        return 0


if __name__ == "__main__":
        try:
                raise SystemExit(main())
        except SmokeFailure as exc:
                print(f"SMOKE FAILURE: {exc}", file=sys.stderr)
                raise SystemExit(1)
