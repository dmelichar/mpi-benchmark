from __future__ import annotations

import argparse
import datetime
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError, field_validator

from data import GENERATORS


DistributionName = Literal[
        "equal",
        "normal",
        "exponential",
        "increasing",
        "decreasing",
        "zipfian",
        "uniform",
        "bucket",
        "spikes",
        "alternating",
        "two_blocks",
]


class MessagesData(BaseModel):
        model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

        data: DistributionName = Field(description="Distribution generator name")
        params: Dict[str, Any] = Field(description="Generator parameters")

        @field_validator("params")
        @classmethod
        def validate_params(cls, params: Dict[str, Any]) -> Dict[str, Any]:
                if "nproc" not in params:
                        raise ValueError("params must include nproc")
                nproc = params["nproc"]
                if isinstance(nproc, bool) or not isinstance(nproc, int) or nproc < 2:
                        raise ValueError("params.nproc must be an integer of at least 2")
                return params


class TestSuiteItem(BaseModel):
        model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

        test_name: str = Field(min_length=1, description="Identifier for the specific test")
        test_type: str = Field(min_length=1, description="Type of measurement to perform")
        collective: str = Field(min_length=1, description="Collective program to run")
        messages_data: Union[str, MessagesData] = Field(
                description="Filename of messages from data.py or function parameters"
        )
        timeout: float = Field(default=1, gt=0, description="Timeout for individual tests in seconds")


class GlobalConfigOutput(BaseModel):
        model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

        directory: Optional[str] = Field(default=None, description="Directory to save results and parameters to")
        verbose: StrictBool = Field(default=False, description="Verbose output")


class GlobalConfig(BaseModel):
        model_config = ConfigDict(extra="forbid")

        max_runtime: Optional[int] = Field(
                default=None, ge=0, description="Maximum runtime in seconds for each test"
        )
        nproc: Optional[int] = Field(default=None, ge=2, description="Number of processes")
        output: Optional[GlobalConfigOutput] = Field(default=None, description="Output settings")


class OpenMPIBenchmarkConfig(BaseModel):
        model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

        benchmark_name: str = Field(min_length=1, description="Name of the benchmark configuration")
        test_suite: List[TestSuiteItem] = Field(min_length=1)
        global_config: Optional[GlobalConfig] = Field(default=None)


def generate_data_file(data: str, params: dict) -> Tuple[Any, str]:
        generator = GENERATORS.get(data)
        if generator is None:
                raise ValueError(f"Unknown test name {data}")
        return generator(**params)


def parse_file(filename: str) -> OpenMPIBenchmarkConfig:
        try:
                json_string = pathlib.Path(filename).read_text(encoding="utf8")
                return OpenMPIBenchmarkConfig.model_validate_json(json_string)
        except ValidationError as exc:
                print("==> Validation error", file=sys.stderr)
                print(exc, file=sys.stderr)
                raise SystemExit(1)
        except OSError as exc:
                print(f"==> Could not read suite configuration {filename}: {exc}", file=sys.stderr)
                raise SystemExit(1)


def create_output(dirname: str, verbose: bool, savename: Optional[str]) -> pathlib.Path:
        base = pathlib.Path(dirname)
        base.mkdir(parents=True, exist_ok=True)

        if savename is not None:
                output = base / savename
                suffix = 1
                while output.exists():
                        output = base / f"{savename}-{suffix}"
                        suffix += 1
        else:
                timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
                output = base / f"results-{timestamp}"
                suffix = 1
                while output.exists():
                        output = base / f"results-{timestamp}-{suffix}"
                        suffix += 1

        output.mkdir(parents=True)
        if verbose:
                print(f"==> Created output directory: {output}")
        return output


def parse_message_data(
        messages_data: Union[str, MessagesData],
        output: pathlib.Path,
        config_dir: pathlib.Path,
) -> pathlib.Path:
        if isinstance(messages_data, str):
                if not messages_data:
                        print("==> Empty messages_data filename", file=sys.stderr)
                        raise SystemExit(1)
                path = pathlib.Path(messages_data)
                if not path.is_absolute():
                        path = config_dir / path
                path = path.resolve()
                if not path.exists():
                        print(f"==> Message data file not found: {path}", file=sys.stderr)
                        raise SystemExit(1)
                return path

        params = dict(messages_data.params)
        params["savedir"] = str(output)
        try:
                _, messages_file = generate_data_file(messages_data.data, params)
        except (TypeError, ValueError) as exc:
                print(f"==> Invalid message distribution parameters: {exc}", file=sys.stderr)
                raise SystemExit(1)
        path = pathlib.Path(messages_file).resolve()
        if not path.exists():
                print(f"==> Generated message data file not found: {path}", file=sys.stderr)
                raise SystemExit(1)
        return path


def resolve_local_launcher(mpi_impl: str) -> str:
        for candidate in (f"mpirun.{mpi_impl}", "mpirun", "mpiexec"):
                if shutil.which(candidate) is not None:
                        return candidate
        raise RuntimeError("No local MPI launcher found (tried mpirun.<impl>, mpirun, mpiexec)")


def schedule_script(collective: str, executor: str, nproc: str, mpi_impl: str) -> str:
        script = "#!/bin/bash\n"
        if executor == "srun":
                script += "#SBATCH --job-name=benchmark_mpi_job\n"
                script += f"#SBATCH --nodes={nproc}\n"
                script += "#SBATCH --ntasks-per-node=1\n"
                if mpi_impl == "openmpi":
                        script += "spack load openmpi@4.1.6\n"
                else:
                        script += "spack load mpich@4.1.2\n"
                script += f"srun {collective}\n"
        elif executor == "mpirun":
                launcher = resolve_local_launcher(mpi_impl)
                script += f"{shlex.quote(launcher)} -np {nproc} {collective}\n"
        else:
                raise ValueError(f"Unsupported executor: {executor}")
        return script


def run_test(command: List[str], log_path: pathlib.Path, verbose: bool) -> None:
        env = os.environ.copy()
        try:
                result = subprocess.run(command, check=False, env=env, text=True, capture_output=True)
        except OSError as exc:
                print(f"==> Could not execute {' '.join(command)}: {exc}", file=sys.stderr)
                raise SystemExit(1)

        log_content = result.stdout
        if result.stderr:
                log_content += ("\n" if log_content and not log_content.endswith("\n") else "") + result.stderr
        log_path.write_text(log_content, encoding="utf8")
        if verbose:
                if result.stdout:
                        sys.stdout.write(result.stdout)
                if result.stderr:
                        sys.stderr.write(result.stderr)

        if result.returncode != 0:
                print(f"==> Got non-zero error code: {result.returncode}", file=sys.stderr)
                print(f"==> Command: {' '.join(command)}", file=sys.stderr)
                print(f"==> See log: {log_path}", file=sys.stderr)
                raise SystemExit(1)


def _format_timeout(timeout: float) -> str:
        return format(timeout, "g")


def check_max_runtime(start: datetime.datetime, max_runtime: Optional[int]) -> None:
        if max_runtime is not None:
                diff = (datetime.datetime.now() - start).total_seconds()
                if diff > max_runtime:
                        print(f"==> Max runtime reached: EXIT ({diff:.2f}s > {max_runtime}s)", file=sys.stderr)
                        raise SystemExit(1)


def main(
        filename: str,
        executor: str,
        wd: str = ".",
        mpi_impl: str = "openmpi",
) -> None:
        start = datetime.datetime.now()

        benchmark = parse_file(filename)
        config_dir = pathlib.Path(filename).expanduser().resolve().parent
        global_config = benchmark.global_config if benchmark.global_config is not None else GlobalConfig()
        output_config = global_config.output if global_config.output is not None else GlobalConfigOutput()
        verbose = bool(output_config.verbose)
        default_nproc = global_config.nproc
        max_runtime = global_config.max_runtime
        output_directory = output_config.directory or "./results"

        cwd = pathlib.Path(wd).expanduser().resolve()
        savename = f"{benchmark.benchmark_name}-{mpi_impl}"
        output = create_output(dirname=output_directory, savename=savename, verbose=verbose)

        for test in benchmark.test_suite:
                check_max_runtime(start, max_runtime)

                test_nproc = default_nproc
                if isinstance(test.messages_data, MessagesData) and "nproc" in test.messages_data.params:
                        test_nproc = int(test.messages_data.params["nproc"])
                if test_nproc is None:
                        print("==> Number of processes required.", file=sys.stderr)
                        raise SystemExit(1)
                if test_nproc < 2:
                        print(f"==> Number of processes must be at least 2 (got {test_nproc}).", file=sys.stderr)
                        raise SystemExit(1)

                if verbose:
                        print(f"==> Started {test.test_name}", flush=True)

                messages_data = parse_message_data(test.messages_data, output=output, config_dir=config_dir)

                foutput = output / f"{test.test_name}.csv"
                binary = cwd / test.collective
                if not binary.exists():
                        print(f"==> Benchmark binary not found: {binary}", file=sys.stderr)
                        raise SystemExit(1)
                collective_call = " ".join(
                        [
                                shlex.quote(str(binary)),
                                "--fmessages",
                                shlex.quote(str(messages_data)),
                                "--foutput",
                                shlex.quote(str(foutput.resolve())),
                                "--timeout",
                                shlex.quote(_format_timeout(test.timeout)),
                        ]
                )
                if verbose:
                        collective_call += " --verbose"

                script = schedule_script(
                        executor=executor,
                        nproc=str(test_nproc),
                        mpi_impl=mpi_impl,
                        collective=collective_call,
                )
                extension = "slurm" if executor == "srun" else "bash"
                script_save = output / f"{test.test_name}.{extension}"
                script_save.write_text(script, encoding="utf8")
                script_save.chmod(script_save.stat().st_mode | os.X_OK)

                executable = "sbatch" if executor == "srun" else "bash"
                if shutil.which(executable) is None:
                        print(f"==> Required executor not found on PATH: {executable}", file=sys.stderr)
                        raise SystemExit(1)
                log_path = output / f"{test.test_name}.log"
                run_test([executable, str(script_save.resolve())], log_path=log_path, verbose=verbose)
                check_max_runtime(start, max_runtime)

        if verbose:
                now = datetime.datetime.now()
                diff = (now - start).total_seconds()
                print(f"==> Completed. Required {diff} seconds.")


def build_arg_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="Run a JSON-configured MPI benchmark test suite.")
        parser.add_argument("filename", help="Path to the suite JSON configuration")
        parser.add_argument(
                "--executor",
                default="mpirun",
                choices=["mpirun", "srun"],
                help="The job scheduler to use (default: mpirun)",
        )
        parser.add_argument(
                "--mpi-impl",
                default="openmpi",
                choices=["openmpi", "mpich"],
                help="MPI implementation to use (default: openmpi)",
        )
        parser.add_argument(
                "--wd",
                default=".",
                help="Working directory with binaries (default: .)",
        )
        return parser


if __name__ == "__main__":
        args = build_arg_parser().parse_args()
        try:
                main(
                        filename=args.filename,
                        executor=args.executor,
                        mpi_impl=args.mpi_impl,
                        wd=args.wd,
                )
        except RuntimeError as exc:
                print(f"==> ERROR: {exc}", file=sys.stderr)
                raise SystemExit(1)
