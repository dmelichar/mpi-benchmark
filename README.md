# MPI Benchmark

> A work-in-progress benchmark suite for measuring MPI collective latencies

> [!WARNING]
> **Work in progress.** This repository is actively developed and refactored.
> Benchmark inputs, CLI options, output formats, and test configurations may
> change without notice. Results should be treated as experimental
> measurements, not as authoritative benchmarks of an MPI implementation.

## Table of Contents

- [Project status](#project-status)
- [Documentation](#documentation)
- [Overview](#overview)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Building](#building)
- [Usage](#usage)
- [Message distributions](#message-distributions)
- [Measurement protocol and output](#measurement-protocol-and-output)
- [Test suite](#test-suite)
- [Tests, sanitizers, baseline, and profiling](#tests-sanitizers-baseline-and-profiling)
- [Known limitations](#known-limitations)

## Project status

This is a learning and experimentation project. The current v0.1 scope covers
the `scatterv`, `gatherv`, `allgatherv`, and `bcast` benchmark binaries, backed
by a shared C++20 harness in `src/core/`. The `alltoallw` binary builds and has
a typed adapter, but it remains **experimental** and is excluded from v0.1
acceptance tests (it is only registered/run when explicitly opted in).

The benchmark harness has been refactored for reproducible measurement:
warm-up and calibration phases, a pre-agreed fixed iteration count, a timed
region containing only the target collective and two `MPI_Wtime()` calls,
single-pass statistics, contiguous gathers, and buffered canonical CSV output.
See [`baseline/README.md`](baseline/README.md) for a recorded reference
baseline and harness-overhead measurement (`0.0008%` against a `2%` threshold).

## Documentation

- [Requirements specification](docs/requirements.md) — target v0.1 requirements, verification matrix, and gap disposition
- [Software design description](docs/design.md) — architecture, design views, and decisions
- [Optimization roadmap](TODO.md) — phased implementation checklist with book references
- [Reproducible baseline](baseline/README.md) — reference environment, methodology, results, and limitations

## Overview

MPI Benchmark measures the latency of selected MPI collective operations.
The benchmark binaries are small C++20 programs that repeatedly invoke one MPI
collective, record per-iteration start/stop timestamps, compute local and global
latency statistics, and write raw timestamps to a CSV file.

A shared header-only core in `src/core/` provides:

- a common CLI (`--help`, `--fmessages`, `--foutput`, `--timeout`, `--dtype`,
  `--verbose`) and validation;
- compile-time datatype mapping (`char` -> `MPI_CHAR`, `int` -> `MPI_INT`,
  `double` -> `MPI_DOUBLE`) via `MpiDatatype<T>`;
- message-distribution and broadcast-size loading/validation;
- RAII storage for buffers, counts, displacements, and timestamps;
- the warm-up/calibration/timing/reporting protocol;
- coordinated error handling and iteration-count consistency validation.

Each collective source file contains only an entry point and a small
collective-specific adapter. The Python tooling in `test/` generates
deterministic message distributions (`data.py`), validates and runs JSON test
suites (`suite.py`), plots canonical latency CSVs (`plot.py`), and provides
verification scripts (`smoke.py`, `overhead.py`).

## Repository layout

```text
CMakeLists.txt                 CMake build, install-free targets, and CTest registration
CMakePresets.json              Configure/build presets (Release, native, LTO, sanitizers, experimental)
README.md                      This document
TODO.md                        Optimization/refactoring roadmap and completion notes
docs/
  requirements.md              Requirements specification (REQ-*) and verification matrix
  design.md                    Software design description (DES-*, DEC-*)
baseline/
  README.md                    Reproducible baseline report and limitations
  environment.txt              Captured toolchain, MPI, hardware, and Python environment
  overhead.txt                 Harness-overhead probe and reference-bcast output
  csv/                         Recorded canonical latency CSVs for reference runs
  logs/                        Verbose statistics and unit-test logs from reference runs
scripts/
  record_baseline.sh           Build Release and record environment/CSV/verbose/probe artifacts
  run_sanitizers.sh            Configure/build and run unit + smoke tests under ASan/UBSan
  profile.sh                   Profile an optimized benchmark run with Linux perf
src/
  core/
    benchmark.hpp              Umbrella header including the shared core headers
    cli.hpp                    Option parsing, validation, help output
    datatype.hpp               Compile-time MpiDatatype<T> traits
    distribution.hpp           One-to-many, bcast-size, and m2m distribution loaders
    entry.hpp                  Dispatch, lifecycle helpers, coordinated abort
    runner.hpp                 Warm-up/calibration, timed loop, stats gather, CSV writer
    stats.hpp                  Single-pass local min/max/avg computation
  scatterv.cpp                 Thin entry point + Scatterv adapter
  gatherv.cpp                  Thin entry point + Gatherv adapter
  allgatherv.cpp               Thin entry point + Allgatherv adapter
  bcast.cpp                    Thin entry point + Bcast adapter
  alltoallw.cpp                Experimental WIP binary (outside v0.1 acceptance)
  probe.cpp                    Empty-work harness probe (harness_probe)
test/
  requirements.txt             Pinned Python dependencies
  data.py                      Deterministic message-distribution generator + CLI
  suite.py                     JSON suite validation and orchestration
  plot.py                      Canonical latency CSV plotting helper
  smoke.py                     Correctness, CLI, tooling, and negative smoke tests
  overhead.py                  Harness-overhead probe/reference gate
  unit_tests.cpp               C++ unit tests for parsing, stats, and validation
  iteration_mismatch.cpp       Negative test helper for iteration-count mismatch
  example.json, custom.csv     Example suite configuration and distribution file
  bcast/, scatterv/, gatherv/,
  allgatherv/, alltoallw/      Per-collective suite JSON fixtures and inputs
```

## Installation

### Prerequisites

- CMake 3.18.4 or newer
- A C++20-capable compiler (GCC or Clang recommended; warnings enabled)
- An installed MPI implementation with C++ bindings/targets, for example
  OpenMPI 4.1.6+ or MPICH 4.1.2+ (verified locally with OpenMPI 5.0.9)
- An MPI launcher on `PATH` (`mpirun` or `mpiexec`; Slurm `sbatch`/`srun` for
  remote suite execution)
- Python 3.9 or newer for the tooling in `test/`

### Python environment

```bash
cd test
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`test/requirements.txt` pins `pydantic==2.9.1`, `numpy==2.0.2`,
`matplotlib==3.9.2`, `pandas==2.2.3`, and `seaborn==0.13.2`. Activate this
environment (or pass `-DPython3_EXECUTABLE=...`) before configuring CMake and
running the Python test tooling, because `suite.py` requires Pydantic.

## Building

A plain CMake configure defaults to an optimized Release build (`-O3
-DNDEBUG` with GCC/Clang). Use the provided presets for common configurations:

```bash
cmake --preset release
cmake --build --preset release
```

Available configure presets (with matching build presets):

| Preset | Build directory | Purpose |
|--------|-----------------|---------|
| `release` | `build/release` | Default optimized Release build for measurements |
| `release-native` | `build/release-native` | Release with `-march=native` (`MPI_BENCHMARK_NATIVE=ON`) |
| `release-lto` | `build/release-lto` | Release with LTO/IPO when supported (`MPI_BENCHMARK_LTO=ON`) |
| `debug-sanitizers` | `build/debug-sanitizers` | Debug + ASan/UBSan + warnings as errors (`MPI_BENCHMARK_SANITIZERS=ON`) |
| `experimental` | `build/experimental` | Release that also registers experimental `alltoallw` CTest cases |

Without presets:

```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --parallel
```

CMake options:

| Option | Default | Effect |
|--------|---------|--------|
| `MPI_BENCHMARK_NATIVE` | `OFF` | Adds `-march=native` for GCC/Clang |
| `MPI_BENCHMARK_LTO` | `OFF` | Enables interprocedural/LTO optimization if supported |
| `MPI_BENCHMARK_SANITIZERS` | `OFF` | Adds ASan + UBSan flags (use with a Debug build) |
| `MPI_BENCHMARK_WARNINGS_AS_ERRORS` | `OFF` | Adds `-Werror` for GCC/Clang |
| `MPI_BENCHMARK_ENABLE_EXPERIMENTAL_TESTS` | `OFF` | Registers the experimental `alltoallw` CTest cases |

Targets are emitted into the build directory: `scatterv`, `gatherv`,
`allgatherv`, `bcast`, `alltoallw` (experimental), `harness_probe`,
`unit_tests`, and `iteration_mismatch_test`. Verify the linked MPI library
with, for example:

```bash
ldd build/release/scatterv | grep -i mpi
```

## Usage

### Common CLI contract

All in-scope binaries (`scatterv`, `gatherv`, `allgatherv`, `bcast`) accept the
same options:

```text
  -h, --help            Show this help message
  -m, --fmessages FILE  Specify file with messages (default: default_messages.txt)
  -o, --foutput FILE    Specify output file (default: default_output.txt)
  -t, --timeout NUM     Specify timeout value in seconds (default: 10)
  -d, --dtype TYPE      Specify char for MPI_CHAR, double for MPI_DOUBLE or int for MPI_INT (default: double)
  -v, --verbose         Enable verbose mode
```

`--help` prints usage and options to standard output and exits with status 0.
Unknown options, a non-numeric or non-positive `--timeout`, an unsupported
`--dtype`, fewer than two MPI ranks, missing/malformed input files, or an
unwritable output path produce a diagnostic on standard error and a nonzero
status (or a coordinated `MPI_Abort`).

### Message input files

- `scatterv`, `gatherv`, and `allgatherv` require `-m`/`--fmessages FILE`
  containing exactly one CSV row of `nproc` non-negative integers, one count
  per rank. Example for 4 ranks: `10,20,30,40`.
- `bcast` requires `-m`/`--fmessages FILE` containing a single non-negative
  integer: the broadcast length in elements. Example: `1024`.
- The experimental `alltoallw` requires `nproc` rows of `nproc` non-negative
  integers (an `nproc x nproc` matrix).

Generate a distribution with `test/data.py`:

```bash
python test/data.py equal 4 10 --seed 42 --savedir .
```

This writes `4-equal.csv` in the current directory (`--savedir` defaults to
`.`). Supplying `--m2m` changes the filename to include `-m2m` and writes an
`nproc x nproc` matrix instead of one row. By default `--seed` is `42`, so
generated files are deterministic for identical arguments.

An example `scatterv` run:

```bash
mpirun -np 4 build/release/scatterv \
  --fmessages 4-equal.csv \
  --foutput scatterv.csv \
  --timeout 1 \
  --dtype double \
  --verbose
```

An example `bcast` run:

```bash
printf '1048576\n' > bcast-8mib.txt
mpirun -np 4 build/release/bcast \
  --fmessages bcast-8mib.txt \
  --foutput bcast.csv \
  --timeout 1 \
  --dtype double \
  --verbose
```

The experimental `alltoallw` binary accepts the same CLI flags but consumes an
m2m matrix (generate one with `--m2m`).

## Message distributions

`test/data.py` generates message-distribution CSV files. All eleven subcommands
match the `messages_data.data` names accepted by `suite.py` and support
`--m2m`, `--seed` (default `42`), and `--savedir` (default `.`). Output files are
named `<nproc>-<name>.csv` or `<nproc>-m2m-<name>.csv`.

Let `i = 0, 1, ..., nproc - 1`. For random distributions, values are converted
to non-negative unsigned integers. In `--m2m` mode the output shape is
`nproc x nproc`; random distributions draw independently per cell, while the
deterministic patterns (`increasing`, `decreasing`, `alternating`, `two_blocks`)
tile the one-dimensional pattern across rows.

| Subcommand | Arguments | Formula/behavior |
|------------|-----------|------------------|
| `equal` | `nproc val` | `m_i = val` |
| `normal` | `nproc` | `|N(10, 15)|` per entry |
| `exponential` | `nproc` | `Exp(50)` per entry |
| `increasing` | `nproc avg` | `floor(2 * avg * (i + 1) / nproc)` |
| `decreasing` | `nproc avg` | `floor(2 * avg * (nproc - i) / nproc) + 1` |
| `zipfian` | `nproc` | Zipf distribution with exponent `2` per entry |
| `uniform` | `nproc avg` | Integer uniform in `[1, 2 * avg)` (requires `avg >= 1`) |
| `bucket` | `nproc avg` | `avg // 2 + Uniform{1, ..., avg - 1}` (requires `avg >= 2`) |
| `spikes` | `nproc avg [--rho R]` | `rho * avg` with probability `1/rho`, else `1` (default `rho=2`, requires `rho > 1`) |
| `alternating` | `nproc avg` | Even `i`: `avg + avg // 2`; odd `i`: `avg - avg // 2` |
| `two_blocks` | `nproc avg` | `avg` at indices `0` and `nproc - 1`; `0` otherwise |

## Measurement protocol and output

Each benchmark run performs:

1. Rank 0 parses/loads the message input; validation success/failure and the
   counts/size are broadcast to all ranks through the shared core. Fatal input
   errors trigger a coordinated `MPI_Abort`.
2. Buffers, counts, displacements, and MPI datatype/pointer invariants are
   prepared once before timing.
3. An `MPI_Barrier` precedes 5 untimed warm-up iterations, followed by another
   `MPI_Barrier`.
4. A 5-iteration calibration phase estimates a local average; an
   `MPI_Allreduce(MPI_MAX)` selects the slowest rank's average (floored at
   `1e-9` s). Rank 0 computes a fixed iteration count
   `N = floor(timeout / max_average)`, clamped to at least `1`, at most
   `10,000,000` (or `100,000` for the overhead probe), and at most
   `INT_MAX / (2 * nproc)` so `MPI_Gatherv` displacements remain representable.
   The agreed `N` is explicitly broadcast to every rank and timestamp storage is
   allocated for `2 * N` doubles before timing.
5. After a barrier, each iteration executes only:
   `start = MPI_Wtime(); adapter.invoke(); stop = MPI_Wtime();` and stores the
   pair in the preallocated vector. There are no control broadcasts, barriers,
   allocations, or I/O in the timed loop.
6. After the loop, `MPI_Allgather` collects iteration counts from every rank.
   Any mismatch is reported and triggers a coordinated `MPI_Abort` before
   output is written.
7. Local min/max/avg latencies are computed in one pass over the timestamp
   pairs. One contiguous `MPI_Gather` transfers each rank's
   `(min, max, avg)` values to rank 0, which computes the global statistics.
8. When `--verbose` is set, rank 0 prints a per-rank table (avg/min/max in
   microseconds) and a global summary row (global message count, avg/min/max,
   iteration count). Non-root ranks and non-verbose runs print no result table.
9. One `MPI_Gatherv` transfers all timestamp pairs to rank 0. Rank 0 truncates
   and writes the canonical CSV in rank-then-iteration order, using buffered
   `std::to_chars` formatting (8 fixed decimal places for timestamps) and
   flushing in chunks.

Canonical latency CSV format:

```csv
Rank,Iteration,Starttime,Endtime
0,0,123.45678901,123.45682456
1,0,123.45678905,123.45681250
```

## Test suite

`test/suite.py` validates a JSON suite configuration with Pydantic, generates
or resolves each test's message distribution, writes and executes a launcher
script per test, and saves logs and latency CSVs.

```bash
python test/suite.py CONFIG.json \
  [--executor {mpirun,srun}] \
  [--mpi-impl {openmpi,mpich}] \
  [--wd DIR]
```

- `--executor mpirun` (default) creates an executable `.bash` script invoking
  the resolved launcher (`mpirun.<mpi_impl>`, `mpirun`, or `mpiexec`) with
  `-np <nproc>` and runs it with `bash`.
- `--executor srun` creates an executable `.slurm` script with `#SBATCH`
  directives and `spack load` for the selected MPI implementation, and submits
  it with `sbatch` (writing `srun <binary> ...`).
- `--mpi-impl` selects `openmpi` or `mpich` naming/loading conventions.
- `--wd` is the directory containing the built benchmark binaries (default `.`).

Configuration schema:

- `benchmark_name`: non-empty name.
- `test_suite`: non-empty list of tests, each with:
  - `test_name`, `test_type`, `collective`;
  - `messages_data`: either a filename string (resolved relative to the suite
    JSON file) or an object `{ "data": <distribution>, "params": { ... } }`;
  - `timeout`: positive number of seconds per benchmark run (default `1`).
- `global_config` (optional):
  - `max_runtime`: optional non-negative limit in seconds, enforced before and
    after every test;
  - `nproc`: optional default process count (`>= 2`);
  - `output`: optional `directory` (default `./results`) and `verbose` strict
    boolean (default `false`).

If a test's `messages_data.params` contains `nproc`, that value overrides
`global_config.nproc` for that test (and determines the generated distribution
dimensions). Output is written under
`<output.directory>/<benchmark_name>-<mpi_impl>/` (with a `-1`, `-2`, ... suffix
if that directory already exists). Each test produces `<test_name>.csv`,
`<test_name>.log`, and `<test_name>.bash` or `<test_name>.slurm`, plus any
generated distribution CSV (for example `4-equal.csv` or `4-m2m-equal.csv`).
Invalid configurations, missing files/binaries, non-zero benchmark exits, and
`max_runtime` violations produce diagnostics and a non-zero suite exit.

See `test/example.json` for a sample configuration; run it with:

```bash
python test/suite.py test/example.json --wd build/release
```

## Tests, sanitizers, baseline, and profiling

> [!IMPORTANT]
> Run benchmark measurements **sequentially**. Do not use `ctest -j` or run
> other CPU/network-intensive work concurrently with benchmarks: contention
> invalidates latency measurements. The CTest benchmark tests are marked
> `RUN_SERIAL` and share a resource lock, but sequential invocation is still
> required.

### CTest

```bash
ctest --test-dir build/release --output-on-failure
```

By default this registers 37 tests: `unit-tests`, 33 `scatterv`/`gatherv`/
`allgatherv` distribution fixtures, `bcast-1024-4p`, `smoke`, and
`harness-overhead`, with labels such as `unit`, `benchmark`, `latency`,
`smoke`, `correctness`, `overhead`, and `analysis`. The experimental
`alltoallw` fixtures are excluded from the default build. To register them:

```bash
cmake --preset experimental
cmake --build --preset experimental
ctest --test-dir build/experimental --output-on-failure
ctest --test-dir build/experimental -N -L experimental   # 11 experimental tests
```

The experimental tests carry the `experimental` label in addition to
`benchmark;latency;alltoallw`; with them, CTest registers 48 tests. You can
also exclude them explicitly with `ctest -LE experimental` on a tree where they
are enabled.

### Direct verification scripts

```bash
# Correctness, CLI, negative, collective, dtype, suite, data.py, and plot.py checks
python test/smoke.py --wd build/release --mpirun mpirun

# Include the experimental alltoallw check
python test/smoke.py --wd build/release --mpirun mpirun --include-experimental

# Empty-work harness overhead probe against a 1-second 8 MiB bcast reference (2% gate)
python test/overhead.py --wd build/release --mpirun mpirun
```

`smoke.py` runs `iteration_mismatch_test` under 2 ranks to verify that a
deliberately mismatched iteration count is detected and aborted without
hanging. It also validates canonical CSV schemas, all three dtypes, verbose
statistics against CSV latencies, invalid inputs/options, unwritable outputs,
`data.py` subcommands (including `--m2m` and deterministic seeds), `suite.py`
(orchestration, per-test `nproc` override, output logs/CSVs, invalid configs,
and `max_runtime` enforcement), and `plot.py` positive/negative cases.

### Sanitizers (ASan + UBSan)

```bash
# Auto-detect sanitizer runtime libraries via the compiler
scripts/run_sanitizers.sh --build-dir build/debug-sanitizers

# If libasan/libubsan are not on the compiler's default library path:
scripts/run_sanitizers.sh --build-dir build/debug-sanitizers \
  --runtime-dir /path/with/libasan.so-and-libubsan.so

# Also exercise experimental alltoallw under sanitizers
scripts/run_sanitizers.sh --build-dir build/debug-sanitizers --include-experimental
```

The script configures `Debug` with `MPI_BENCHMARK_SANITIZERS=ON` and
`MPI_BENCHMARK_WARNINGS_AS_ERRORS=ON`, builds, runs `unit_tests` with leak
detection enabled, and runs `smoke.py` with AddressSanitizer and
UndefinedBehaviorSanitizer enabled. On OpenMPI 5 the script sets
`OMPI_MCA_patcher='^overwrite'` to avoid an OpenMPI optional binary-patcher
crash during `MPI_Init` under ASan. Smoke runs use `detect_leaks=0` because
OpenMPI/PMIx intentionally retain process-global allocations until exit; memory
safety and UB instrumentation remain active.

### Reproducible baseline

```bash
scripts/record_baseline.sh --build-dir build/release --out-dir baseline
```

`record_baseline.sh` requires an optimized Release (or RelWithDebInfo) build,
captures environment metadata to `environment.txt`, runs `overhead.py` and
unit tests, and records verbose logs plus canonical CSVs for `scatterv`,
`gatherv`, `allgatherv` (equal 262,144 doubles per rank = 8 MiB total payload
at 4 ranks), and `bcast` (1,048,576 doubles = 8 MiB) with `--timeout 1`. The
committed reference artifacts are in [`baseline/`](baseline/README.md); the
harness-overhead probe measured `0.025699 µs/iteration` against a
`3,080.53 µs` reference broadcast, i.e. `0.0008%` overhead versus the `2%`
threshold.

### Profiling

```bash
scripts/profile.sh --build-dir build/release --out-dir build/profile --collective bcast
```

`profile.sh` requires Linux `perf` on `PATH` and fails clearly if it is absent.
It generates a test distribution, records a `perf record -g` profile, and
writes `perf report --stdio` output plus a latency CSV. On the reference host
`perf` was not installed, so no hardware profile could be recorded and no
allocator/alignment changes were made without profiling evidence; see
[`baseline/README.md`](baseline/README.md) limitations.

## Known limitations

- `alltoallw` is experimental and outside v0.1 acceptance. Its binary, m2m
  distribution support, and tests remain available for opt-in development.
- The recorded baseline and sanitizer verification were performed on one host
  with OpenMPI 5.0.9 and local `mpirun`. MPICH, other MPI versions, and Slurm
  execution could not be exercised locally; `suite.py` script generation and
  launcher fallback are covered by inspection and tests, so portability
  across MPI implementations/executors is partially verified.
- `perf` was unavailable on the reference host, so profiling-based
  justification of low-level optimizations could not be captured.
- The sanitizer run on the reference host required manually provided sanitizer
  runtime libraries (`SANITIZER_RUNTIME_DIR` / `--runtime-dir`) because the
  system packages did not provide `libasan.so`/`libubsan.so` in the default
  path.
- MPI timestamps depend on `MPI_Wtime()` accuracy and the execution
  environment; shared/virtualized hosts exhibit latency noise (min/max ranges
  are reported as-is in the baseline).
