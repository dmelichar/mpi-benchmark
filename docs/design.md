# Software Design Description
## For MPI Benchmark

Version 0.2  
Prepared by Daniel Melichar  
Independent project  
2026-12-21

## Table of Contents
<!-- TOC -->
* [1. Introduction](#1-introduction)
  * [1.1 Document Purpose](#11-document-purpose)
  * [1.2 Subject Scope](#12-subject-scope)
  * [1.3 Definitions, Acronyms, and Abbreviations](#13-definitions-acronyms-and-abbreviations)
  * [1.4 References](#14-references)
  * [1.5 Document Overview](#15-document-overview)
* [2. Design Overview](#2-design-overview)
  * [2.1 Stakeholder Concerns](#21-stakeholder-concerns)
  * [2.2 Selected Viewpoints](#22-selected-viewpoints)
* [3. Design Views](#3-design-views)
* [4. Decisions](#4-decisions)
* [5. Appendixes](#5-appendixes)
<!-- TOC -->

## Revision History

| Name | Date | Reason For Changes | Version |
|------|------|--------------------|---------|
| Daniel Melichar | 2026-12-20 | Initial target-state design for the v0.1 documentation baseline | 0.1 |
| Daniel Melichar | 2026-12-21 | Updated implementation layout, views for delivered shared core and verification artifacts, and gap disposition/limitations | 0.2 |

## 1. Introduction

### 1.1 Document Purpose

This Software Design Description (SDD) describes the architecture and design of MPI Benchmark v0.1 as implemented through the refactoring and optimization roadmap in `TODO.md`. It is intended for maintainers and contributors extending the benchmark and for users who need to understand component boundaries, data formats, and measurement behavior. It is a companion to `docs/requirements.md`; the requirements document defines *what* must be achieved and records verification evidence, while this document describes *how* the system achieves it and records the rationale for key decisions.

### 1.2 Subject Scope

MPI Benchmark is a work-in-progress benchmark suite that measures latency of selected MPI collective operations under configurable message distributions. The v0.1 design covers:

- C++20/MPI benchmark executables for `scatterv`, `gatherv`, `allgatherv`, and `bcast`, built from a shared harness core.
- Python tooling for deterministic message-distribution generation (`test/data.py`), JSON-configured suite orchestration (`test/suite.py`), and result plotting (`test/plot.py`).
- Canonical CSV output for per-iteration timestamps and verbose summary reporting.

Excluded from v0.1 acceptance: `alltoallw` (experimental WIP), MPI library implementation, GPU/energy measurement, and distributed result storage.

### 1.3 Definitions, Acronyms, and Abbreviations

| Term | Definition |
|------|------------|
| Adapter | Collective-specific code implementing buffer/count setup and the target MPI call behind the shared harness boundary. |
| Core / harness | Shared C++ component owning CLI parsing, distribution loading, buffers, timing, statistics, and output. |
| CSV | Comma-separated values format used for message distributions and latency results. |
| dtype | Data type (`char`, `int`, `double`) mapped at compile time to `MPI_CHAR`, `MPI_INT`, `MPI_DOUBLE`. |
| Iteration | One timed invocation of the target collective. |
| m2m | Many-to-many message distribution represented as an `nproc x nproc` matrix. |
| MPI | Message Passing Interface. |
| nproc | Number of MPI processes in a benchmark run. |
| Rank | Zero-based process index within `MPI_COMM_WORLD`; rank 0 is the root. |
| SDD | Software Design Description (this document). |
| Suite | JSON-defined collection of benchmark test cases executed by `test/suite.py`. |
| Timed region | Interval between the start and stop `MPI_Wtime()` readings around one collective call. |
| Warm-up | Untimed initial iterations used to stabilize execution before recording. |

### 1.4 References

| Reference | Owner | Version/Date | Location | Normative? |
|-----------|-------|--------------|----------|------------|
| Software Requirements Specification | Repository maintainer | v0.2, 2026-12-21 | `requirements.md` | Normative |
| MPI Benchmark README | Repository maintainer | v0.2, 2026-12-21 | `../README.md` | Informative |
| Optimization Roadmap | Repository maintainer | 2026-12-20 | `../TODO.md` | Informative |
| MPI: A Message-Passing Interface Standard | MPI Forum | 4.0 (or later) | https://www.mpi-forum.org/ | Informative |
| CMake documentation | Kitware | 3.18.4 or later | https://cmake.org/documentation/ | Informative |
| Pydantic documentation | Pydantic | 2.9.1 | https://docs.pydantic.dev/ | Informative |
| *The Art of Writing Efficient Programs* | Fedor G. Pikus | 2021 | `../doc/` (local, git-ignored) | Informative |
| *C++ High Performance*, 2nd ed. | Björn Andrist, Viktor Sehr | 2020 | `../doc/` (local, git-ignored) | Informative |

### 1.5 Document Overview

Section 1 introduces the SDD and its context. Section 2 summarizes stakeholder concerns and the selected architectural viewpoints. Section 3 contains the design views (`DES-001` through `DES-011`), each traceable to requirements and decisions. Section 4 records architectural decisions (`DEC-001` through `DEC-008`) using a MADR-style format. Section 5 summarizes the disposition of baseline implementation gaps and documentation conventions.

## 2. Design Overview

### 2.1 Stakeholder Concerns

| Stakeholder | Main design concerns | How the design addresses them |
|-------------|----------------------|-------------------------------|
| Researchers/users | Accurate, reproducible latency measurements; simple CLI; analyzable output; easy suite configuration | Minimal timed region and low-overhead loop protocol (DES-007, DEC-005); canonical CSV schema (DES-004, DEC-004); JSON suite validation (DES-005); deterministic data generation (DES-003). |
| Maintainers/contributors | No duplicated logic; clear extension point; memory safety; testability; traceable docs | Shared templated harness and adapter boundary (DES-002/003, DEC-003, REQ-MAINT-001/REQ-REUSE-001); RAII ownership (DES-010, REQ-REL-001); requirements traceability and gap appendix (DES-011, Appendix A). |
| Operators/integrators | Portable build; predictable binary locations; support for local and Slurm executors; clear failures | CMake targets/presets (DES-009, REQ-BUILD-001/002); launcher script adapter (DES-005/DES-009); validated errors and coordinated aborts (DES-006/DES-008, REQ-REL-002/003). |
| Performance analysts | Stable input/output formats; comparable results across MPI implementations and process counts | CSV distribution formats and canonical latency schema (DES-004); implementation/executor portability (DES-009, REQ-PORT-001); versioned test fixtures. |

### 2.2 Selected Viewpoints

The following viewpoints are used because they address the concerns above without duplicating detail:

| Viewpoint | Purpose in this SDD | Primary concerns addressed |
|-----------|---------------------|----------------------------|
| Context | Define system boundary, actors, and external dependencies. | Scope, external interfaces |
| Composition | Decompose the system into C++ core, executables, and Python components. | Modularity, reuse |
| Logical | Describe key types/abstractions and their responsibilities. | Encapsulation, extension |
| Information | Define persistent data formats and result layout. | Data integrity, comparability |
| Interface | Specify user/software interfaces and contracts. | Interoperability, automation |
| Interaction | Show runtime message/command order for benchmark and suite flows. | Sequencing, failure handling |
| Algorithm | Describe the measurement and post-processing algorithm. | Performance, determinism, reproducibility |
| Concurrency | Describe MPI process structure, rank responsibilities, and synchronization. | Coordination, deadlock avoidance |
| Deployment | Map components to build artifacts and execution environments. | Installation, portability |
| Resources | Describe memory/time/file-handle ownership and bounds. | Resource management, performance |
| Patterns | Record reusable design patterns and where they apply. | Consistency, maintainability |

Physical, Structure, State Dynamics, and Dependency details are captured within the Context, Composition, Logical, and Interaction views where relevant; they are not maintained as separate views to avoid duplicating information.

## 3. Design Views

### DES-001 — Context View

- **ID:** DES-001
- **Title:** System context and external actors
- **Viewpoint:** Context
- **Representation:**

```mermaid
flowchart LR
    User[User / researcher] -->|CLI options| Bin[Benchmark binaries]
    User -->|data.py CLI| DataGen[test/data.py]
    User -->|JSON suite config| Suite[test/suite.py]
    User -->|plot.py CLI| Plot[test/plot.py]

    DataGen -->|distribution CSV| Bin
    DataGen -->|distribution CSV| Suite
    Suite -->|generates distribution CSV & run scripts| Bin
    Suite -->|mpirun / sbatch / srun| Launcher[MPI launcher / Slurm]
    Launcher --> Bin
    Bin -->|MPI collectives| MPI[MPI library]
    Bin -->|canonical latency CSV / verbose stdout| User
    Bin -->|canonical latency CSV| Plot
    Plot -->|figures| User
```

- **More Information:** The system boundary includes the C++ benchmark binaries and Python tooling in this repository. The MPI library, MPI launcher, Slurm scheduler, compiler toolchain, and Python interpreter are external dependencies. Inputs are user-provided CLI options, message-distribution CSVs, and suite JSON files; outputs are latency CSVs, verbose reports, generated scripts, and plots. See REQ-INT-001 through REQ-INT-007, REQ-FUNC-001 through REQ-FUNC-007, and REQ-PORT-001.

### DES-002 — Composition View

- **ID:** DES-002
- **Title:** Component decomposition
- **Viewpoint:** Composition
- **Representation:**

Implemented repository layout (component boundaries are normative):

```text
CMakeLists.txt                 CMake build, options, and CTest registration helper/loops
CMakePresets.json              release, release-native, release-lto, debug-sanitizers, experimental
README.md                      Usage, contracts, repository layout, verification instructions
TODO.md                        Phased roadmap with completion notes
docs/
  requirements.md              SRS (REQ-*) and verification matrix
  design.md                    SDD (this document)
scripts/
  record_baseline.sh           Reproducible Release baseline capture
  run_sanitizers.sh            Debug ASan/UBSan unit + smoke verification
  profile.sh                   Linux perf profile workflow (fails clearly if perf absent)
baseline/
  README.md                    Reference environment, methodology, results, limitations
  environment.txt              Environment capture
  overhead.txt                 Harness-overhead probe and reference measurement
  csv/, logs/                  Recorded canonical CSVs, verbose logs, unit-test log
src/
  core/                        Shared header-only C++20 harness
    benchmark.hpp              Umbrella header
    cli.hpp                    Common CLI parsing, validation, help output
    datatype.hpp               Compile-time MpiDatatype<T> traits
    distribution.hpp           One-to-many, bcast-size, and m2m distribution loading
    entry.hpp                  Dispatch, lifecycle, coordinated abort
    runner.hpp                 Warm-up/calibration, timed loop, stats gather, CSV writer
    stats.hpp                  Single-pass local min/max/avg computation
  scatterv.cpp                 Thin entry point + Scatterv adapter
  gatherv.cpp                  Thin entry point + Gatherv adapter
  allgatherv.cpp               Thin entry point + Allgatherv adapter
  bcast.cpp                    Thin entry point + Bcast adapter
  alltoallw.cpp                Experimental m2m binary (outside v0.1 acceptance)
  probe.cpp                    Empty-work harness probe (harness_probe)
test/
  requirements.txt             Pinned Python dependencies
  data.py                      Distribution generators and CLI
  suite.py                     Suite config validation and orchestration
  plot.py                      Latency visualization
  smoke.py                     Correctness/CLI/tooling smoke tests
  overhead.py                  Overhead probe and 2% gate
  unit_tests.cpp               C++ unit tests
  iteration_mismatch.cpp       Negative mismatch-detection test binary
  example.json, custom.csv     Example suite configuration and distribution file
  bcast/, scatterv/, gatherv/,
  allgatherv/, alltoallw/      Per-collective fixture configurations and inputs
```

Dependency direction:

- **Executables → core → MPI library.** Executables never duplicate timing/reporting; they configure a collective adapter and invoke the shared runner via `run_distribution`, `run_bcast`, `run_m2m`, or `run_probe`.
- **Suite → data.py / launcher / executables.** `suite.py` calls `data.py` generator functions directly to generate CSVs, writes execution scripts, and invokes `bash` or `sbatch`; the launcher then starts the benchmark binaries.
- **Plot → canonical CSV.** `plot.py` depends only on the output CSV schema, not on benchmark internals.
- **Data generator → CSV files.** `data.py` has no MPI or benchmark runtime dependency.

- **More Information:** Traceability: REQ-MAINT-001, REQ-REUSE-001, REQ-BUILD-001, REQ-PORT-001. The shared core replaces the earlier duplicated per-collective classes (see Appendix A and DEC-003).

### DES-003 — Logical View

- **ID:** DES-003
- **Title:** Core abstractions and Python models
- **Viewpoint:** Logical
- **Representation:**

| Component/type | Responsibility | Key relationships |
|----------------|----------------|-------------------|
| `BenchmarkSpec`, `Options` | Holds benchmark name/input description and parsed CLI values (input/output paths, timeout, dtype, verbose, help). | Created by `parse_options` in `core/cli.hpp`; consumed by `entry.hpp` and runner. |
| `Distribution`, `M2mDistribution` | Validated one-to-many counts/displacements/total, broadcast message size, or m2m matrix. | Loaded by `core/distribution.hpp` on rank 0, success/counts broadcast to all ranks, validated before timing. |
| `MpiDatatype<T>` / `mpi_datatype<T>()` | Compile-time mapping from C++ element type (`char`, `int`, `double`) to `MPI_CHAR`, `MPI_INT`, `MPI_DOUBLE`. | Used by collective adapters to cache `MPI_Datatype`. |
| `CollectiveAdapter` concept and `ScattervAdapter<T>`, `GathervAdapter<T>`, `AllgathervAdapter<T>`, `BcastAdapter<T>`, `AlltoallwAdapter<T>`, `EmptyAdapter<T>` | Collective-specific RAII buffer/count/displacement setup, cached invariants, `invoke()` target collective, and `message_count()`. | Instantiated by `entry.hpp` and passed to `BenchmarkRunner<Adapter>`. |
| `BenchmarkRunner<Adapter>` | Owns preallocated timestamps and stats; performs warm-up/calibration, fixed-N broadcast, timed loop, iteration-count check, stats gather, verbose report, and `save_latencies()`. | Uses `CollectiveAdapter`, `Options`; `write_csv()` formats gathered timestamps on rank 0. |
| `LocalStats`, `all_stats_`, `global_stats_` | Per-rank and global min/max/avg latency values. | Produced by `compute_local_stats` from timestamp pairs; transferred with one `MPI_Gather`. |
| `write_csv()` (in `BenchmarkRunner`) | Writes canonical `Rank,Iteration,Starttime,Endtime` rows on rank 0 using buffered `std::to_chars` formatting. | Receives gathered timestamp vector from one `MPI_Gatherv`; truncates output once. |
| `SuiteConfig`, `MessagesData`, `TestSuiteItem`, `GlobalConfig`, `GlobalConfigOutput` | Pydantic models validating suite JSON. | Used by `suite.py`; drive distribution generation and script creation. |
| `GENERATORS` distribution functions | Deterministic NumPy-based distribution functions and CLI wrappers. | Called by `data.py` CLI and `suite.py`. |
| `schedule_script`, `parse_message_data`, `run_test` | Builds bash/Slurm script text, resolves/generates distribution files, and executes/logs suite commands. | Used by `suite.py`. |

Ownership invariants:

- Rank 0 owns reading/validating user input that is broadcast to other ranks; all ranks construct deterministic buffers from broadcast counts.
- Buffers, counts, displacements, and timestamp arrays are owned through RAII containers (`std::vector`) in adapters and `BenchmarkRunner`; cached raw pointers are non-owning views populated before timing.
- `CollectiveAdapter` implementations do not perform timing, statistics, or CSV I/O; those responsibilities stay in the shared runner (REQ-REUSE-001).

- **More Information:** Traceability: REQ-FUNC-003, REQ-FUNC-004, REQ-MAINT-001, REQ-REUSE-001, REQ-REL-001, REQ-INT-003, REQ-INT-005. Decisions: DEC-003, DEC-004.

### DES-004 — Information View

- **ID:** DES-004
- **Title:** Data formats and result layout
- **Viewpoint:** Information
- **Representation:**

**Message distribution CSV (one-to-many in-scope collectives):**

- Exactly one line with `nproc` comma-separated non-negative integers.
- Each entry is the message count for the corresponding rank; entry `i` maps to rank `i`.
- Example for 4 ranks: `10,10,10,10`.
- Applies to `scatterv`, `gatherv`, and `allgatherv`.

**Broadcast message file (`bcast`):**

- A single non-negative integer representing the number of elements broadcast.
- Example: `1024`.

**Many-to-many distribution CSV (m2m generation; retained for future/alltoallw):**

- `nproc` lines, each with `nproc` comma-separated non-negative integers.
- Generated by `test/data.py` for distributions supporting `--m2m`; not consumed by the in-scope one-to-many binaries.

**Suite JSON configuration:**

```json
{
  "benchmark_name": "test_scatterv",
  "test_suite": [
    {
      "test_name": "scatterv-equal-100",
      "test_type": "latency",
      "collective": "scatterv",
      "messages_data": {
        "data": "equal",
        "params": { "nproc": 4, "val": 100 }
      },
      "timeout": 1
    }
  ],
  "global_config": {
    "max_runtime": 3600,
    "nproc": 4,
    "output": { "directory": "./results", "verbose": true }
  }
}
```

- `messages_data` may be a path string to an existing CSV or an object with `data` (distribution name) and `params` (generator arguments).
- `timeout` defaults to 1 second; `nproc >= 2`; `verbose` is a boolean.

**Results directory layout:**

- Base output directory comes from `global_config.output.directory` (default `./results`).
- Run directory: `<benchmark_name>-<mpi_impl>`, suffixed with `-1`, `-2`, ... if it already exists (created by `create_output`).
- Per test: `<test_name>.csv` (canonical latency output), `<test_name>.log` (captured stdout/stderr), and `<test_name>.bash` or `<test_name>.slurm` (generated script), plus generated message CSVs named by the generator (e.g. `4-equal.csv`, `4-m2m-equal.csv`).

**Canonical latency CSV:**

```csv
Rank,Iteration,Starttime,Endtime
0,0,123.45678901,123.45681234
1,0,123.45678905,123.45681250
```

- Header is exact; one row per recorded iteration per rank; rank iterations start at 0 and are contiguous.
- Timestamps are `MPI_Wtime()` seconds formatted with `std::to_chars` fixed precision of 8 decimal places; `Endtime >= Starttime`.
- Rank 0 is the sole writer and truncates the file once at the start of saving, using a reusable 1 MiB formatting buffer.

**Verbose standard output (rank 0 only):**

- Per-rank table with columns for rank label and avg/min/max latency in microseconds.
- Global summary row with global message count, avg/min/max latency in microseconds, and iteration count.
- When verbose is off, no result tables are printed.

- **More Information:** Traceability: REQ-INT-002, REQ-INT-004, REQ-INT-005, REQ-INT-007, REQ-FUNC-004, REQ-FUNC-006, REQ-OBS-001. Distribution formulas are documented in `README.md` and implemented in `test/data.py`.

### DES-005 — Interface View

- **ID:** DES-005
- **Title:** Command-line and software interfaces
- **Viewpoint:** Interface
- **Representation:**

**Benchmark binaries — implemented CLI contract:**

| Option | bcast | scatterv | gatherv | allgatherv | Semantics |
|--------|:-----:|:--------:|:-------:|:----------:|-----------|
| `-h`, `--help` | yes | yes | yes | yes | Print usage/options and exit 0. |
| `-o`, `--foutput FILE` | yes | yes | yes | yes | Output latency CSV path (default `default_output.txt`). |
| `-t`, `--timeout NUM` | yes | yes | yes | yes | Target timed-run duration in seconds (default 10). |
| `-v`, `--verbose` | yes | yes | yes | yes | Print summary tables on rank 0. |
| `-m`, `--fmessages FILE` | yes (single integer length) | yes (one-row counts) | yes (one-row counts) | yes (one-row counts) | Message input file; validated before running. |
| `-d`, `--dtype TYPE` | yes | yes | yes | yes | `char`, `int`, or `double` (default `double`). |

Invalid options/values produce a diagnostic on stderr and a nonzero exit.

**Python suite CLI:**

```text
python test/suite.py CONFIG.json [--executor {mpirun,srun}]
                                [--mpi-impl {openmpi,mpich}]
                                [--wd DIR]
```

- Positional path to a suite JSON file.
- `--executor` selects local `mpirun` or Slurm `srun`/`sbatch` script generation (default `mpirun`).
- `--mpi-impl` selects the MPI implementation naming/loading convention (default `openmpi`).
- `--wd` is the directory containing built benchmark executables (default `.`).
- Unknown options are rejected. CMake tests must only pass supported options.

**Python distribution generator CLI (`test/data.py`):**

- Subcommands: `equal`, `normal`, `exponential`, `increasing`, `decreasing`, `zipfian`, `uniform`, `bucket`, `spikes`, `alternating`, `two_blocks`.
- Common options where relevant: `--m2m`, `--seed`, `--savedir`.
- Distribution-specific numeric parameters (`nproc`, `val`, `avg`, `rho`) as documented by `--help` and README.

**Software interface to MPI:**

- Binaries call `MPI_Init`, `MPI_Comm_rank`, `MPI_Comm_size`, the target collective, coordination/output collectives, and `MPI_Finalize` (or coordinated `MPI_Abort` on fatal errors).
- Executables link against the selected MPI library through CMake's imported MPI targets.

**Generated execution scripts:**

- Local mode (`mpirun`): executable bash script invoking the resolved launcher (`mpirun.<mpi_impl>`, else `mpirun`, else `mpiexec`) with `-np <nproc> <binary> <options>`; executed with `bash`.
- Slurm mode (`srun`): executable `.slurm` script with `#SBATCH` directives (`--job-name=benchmark_mpi_job`, `--nodes=<nproc>`, `--ntasks-per-node=1`), `spack load` for the selected MPI implementation (`openmpi@4.1.6` or `mpich@4.1.2`), and `srun <binary> <options>`; submitted with `sbatch`.

- **More Information:** Traceability: REQ-INT-001 through REQ-INT-007, REQ-FUNC-005, REQ-PORT-001. Baseline CLI/output discrepancies were resolved in the shared core; see requirements Appendix A for disposition and remaining verification limitations.

### DES-006 — Interaction View

- **ID:** DES-006
- **Title:** Runtime interactions for a benchmark run and a suite run
- **Viewpoint:** Interaction
- **Representation:**

Single benchmark run (happy path):

```mermaid
sequenceDiagram
    participant R0 as Rank 0
    participant Ri as Rank i (i>0)
    participant M as MPI

    R0->>R0: Parse/validate CLI options
    Note over R0,Ri: Invalid CLI/input handled consistently so no rank hangs
    R0->>R0: Load and validate message input
    R0->>M: Broadcast counts/message length
    M->>Ri: Counts/message length
    R0->>R0: Allocate buffers, counts, displacements
    Ri->>Ri: Allocate buffers, counts, displacements
    R0->>M: Barrier (startup)
    M->>Ri: Barrier
    R0->>R0: Warm-up (5) + calibration (5) iterations (untimed)
    Ri->>Ri: Warm-up (5) + calibration (5) iterations (untimed)
    R0->>M: Broadcast agreed iteration count N
    M->>Ri: N
    loop i = 0..N-1 on every rank
        R0->>M: t0 = Wtime(); target collective; t1 = Wtime()
        M->>Ri: target collective (same sequence)
        Ri->>Ri: record t0, t1 in preallocated storage
    end
    R0->>M: Allgather iteration counts / verify equality
    M->>Ri: Allgather
    R0->>M: Gather per-rank statistics (single contiguous gather)
    M->>Ri: Gather
    R0->>M: Gather timestamp records to rank 0 (MPI_Gatherv)
    M->>Ri: Gatherv
    R0->>R0: Write canonical CSV (buffered) and verbose report
```

Failure path: input/config errors detected on rank 0 are reported through a broadcast status flag; all ranks then throw and call `abort_job()` (`MPI_Abort`) together so non-root ranks never block waiting for a collective that rank 0 skipped. Iteration-count mismatches after the timed loop are reported and trigger the same coordinated abort. Output/launcher failures produce diagnostics and nonzero exits.

Suite run:

```mermaid
sequenceDiagram
    participant U as User
    participant S as suite.py
    participant D as data.py
    participant L as bash/sbatch + launcher
    participant B as Benchmark binary

    U->>S: suite.py CONFIG.json [--executor] [--mpi-impl] [--wd]
    S->>S: Validate JSON via Pydantic; create run directory
    loop Each test in test_suite (in order)
        S->>D: Generate CSV when messages_data is an object
        D-->>S: Distribution CSV path
        S->>S: Build command with binary, messages, output CSV, timeout, verbose
        S->>S: Write executable .bash or .slurm script
        S->>L: bash script OR sbatch script
        L->>B: mpirun.<impl> -np N binary ... OR srun binary ...
        B-->>S: latency CSV / verbose output (or failure exit code)
    end
    S-->>U: Completed status or error diagnostic
```

- **More Information:** Traceability: REQ-FUNC-002, REQ-FUNC-004, REQ-FUNC-005, REQ-PERF-001, REQ-PERF-002, REQ-PERF-004, REQ-REL-002, REQ-REL-003.

### DES-007 — Algorithm View

- **ID:** DES-007
- **Title:** Measurement, calibration, statistics, and output algorithm
- **Viewpoint:** Algorithm
- **Representation:**

Implemented benchmark lifecycle pseudocode (runs on every rank unless marked rank 0):

```text
parse_and_validate_options()          # --help prints and exits 0; invalid -> abort_job()
check_world_size(csize >= 2)
counts_or_size = (rank == 0) ? load_and_validate_message_input() : unset
rank 0 broadcasts ok flag (and error) then counts or broadcast message size
if !ok: every rank throws diagnostic -> abort_job() (MPI_Abort)
allocate buffers, counts, displacements once (RAII std::vector)
cache MPI datatype, data pointers, counts/displacements in adapter
MPI_Barrier()

# Warm-up and calibration: untimed
MPI_Barrier(); repeat 5 times: adapter.invoke(); MPI_Barrier()
calibration_start = MPI_Wtime()
repeat 5 times: adapter.invoke()
local_average = (MPI_Wtime() - calibration_start) / 5
MPI_Allreduce(local_average, max_average, MPI_MAX)
max_average = max(max_average, 1e-9)

# Derive and agree fixed iteration count before timing
N = floor(max_seconds / max_average)
N = clamp(N, 1, max_iterations)       # default 10,000,000; probe 100,000
N = min(N, INT_MAX / (2 * csize))     # keep MPI_Gatherv displacements representable
agreed_N = (rank == 0) ? N : 0
MPI_Bcast(&agreed_N, MPI_UNSIGNED_LONG_LONG, root=0)
timestamps.assign(2 * agreed_N, 0.0)  # preallocated 2*N doubles

# Timed phase
MPI_Barrier()
for i in 0 .. agreed_N-1:
    t_start = MPI_Wtime()             # timed region begins
    adapter.invoke()                  # only target collective here
    t_stop  = MPI_Wtime()             # timed region ends
    timestamps[2*i] = t_start; timestamps[2*i+1] = t_stop
MPI_Barrier()                         # outside all timed regions

# Reporting (linear work)
MPI_Allgather iteration counts; validate equality
if mismatch -> rank 0 diagnostic + coordinated abort_job()
local = compute_local_stats(timestamps, agreed_N)  # one pass over pairs
[local.min, local.max, local.avg] gathered per rank in one MPI_Gather (3 doubles)
rank 0 computes global min/max/avg and prints verbose report only if requested
MPI_Gatherv(timestamps, 2*agreed_N doubles per rank) to rank 0
rank 0 writes canonical CSV via std::to_chars into 1 MiB buffer, truncating output once
```

Key invariants:

- **Timed-region purity:** only `adapter.invoke()` and two `MPI_Wtime()` calls occur between `t_start` and `t_stop`; the adapter performs no bookkeeping or allocation.
- **No per-iteration control communication:** warm-up/calibration derives a fixed count that is broadcast once before timing, and an `MPI_Allgather` validates equal counts after the loop; no stop-flag broadcast or barrier happens inside the timed loop.
- **Storage preallocation:** buffers, count/displacement arrays, cached invariants, and `2 * N` timestamp doubles are prepared before timing; capacity is sufficient for all `N` iterations.
- **Single-pass statistics:** local min/max/avg are computed in one pass over `N` start/stop pairs in `core/stats.hpp`; no intermediate latency vector is built.
- **Contiguous reporting:** one `MPI_Gather` transfers per-rank stats; one `MPI_Gatherv` transfers timestamp pairs; rank 0 formats rows into a reusable buffer before writing, avoiding per-row reopen/seek and per-field stream manipulators.
- **Coordinated failure:** input-loading failures are communicated to all ranks via broadcast status before any collective data dependency, all fatal setup/reporting errors print a diagnostic on rank 0 and call `abort_job()` (`MPI_Abort`), and iteration mismatches abort before CSV output, so ranks do not deadlock.

- **More Information:** Traceability: REQ-PERF-001 through REQ-PERF-005, REQ-FUNC-002, REQ-FUNC-003, REQ-FUNC-004, REQ-REL-001, REQ-REL-003. Decisions: DEC-003, DEC-004, DEC-005. Implemented in `src/core/runner.hpp`, `src/core/entry.hpp`, `src/core/stats.hpp`, and `src/core/distribution.hpp`.

### DES-008 — Concurrency View

- **ID:** DES-008
- **Title:** MPI process and synchronization structure
- **Viewpoint:** Concurrency
- **Representation:**

- **Process model:** each benchmark run is an MPI job with `nproc >= 2` ranks in `MPI_COMM_WORLD`; there are no application threads.
- **Rank 0 responsibilities:** parse/validate user input that depends on global process count, load message distribution, initialize output writing, compute/print summaries, and write the canonical CSV.
- **All ranks:** allocate their own buffers/displacements deterministically from broadcast counts; participate in barriers, 5 warm-up and 5 calibration iterations, calibration `MPI_Allreduce`, the explicit N broadcast, every timed target collective, iteration-count check, stats gather, and timestamp gather in matching order.
- **Synchronization:** the target collective itself is the only synchronization inside the timed region; barriers delimit warm-up and timed phases outside timed regions, calibration uses one `MPI_Allreduce(MAX)`, and stop/finish decisions are agreed before the timed loop via an explicit broadcast of N. After timing, `MPI_Allgather` checks equal iteration counts across ranks.
- **Error coordination:** rank-0 validation/load failures are broadcast as an ok flag before any rank enters data-dependent collectives (followed by error broadcast/broadcasted counts), then all ranks invoke `abort_job()` (`MPI_Abort`). Detected iteration-count mismatches after the loop are reported by rank 0 and trigger coordinated abort before any misleading output is saved.
- **Single-threaded:** no extra worker threads or parallel algorithms are created in benchmark binaries (REQ-PERF-005).

- **More Information:** Traceability: REQ-FUNC-001, REQ-FUNC-002, REQ-PERF-005, REQ-REL-003, REQ-PORT-001.

### DES-009 — Deployment View

- **ID:** DES-009
- **Title:** Build artifacts and execution environments
- **Viewpoint:** Deployment
- **Representation:**

```mermaid
flowchart TB
    subgraph Build[CMake build directory]
        Binaries[scatterv, gatherv, allgatherv, bcast]
        CTests[CTest registrations]
    end
    subgraph PyEnv[Python environment]
        Venv[test/venv or system Python]
        Suite[suite.py / data.py / plot.py]
    end
    subgraph Run[Execution environment]
        Local[Local node: mpirun.<impl>]
        Cluster[Slurm cluster: sbatch -> srun + spack load]
        MPI[OpenMPI 4.1.6 or MPICH 4.1.2]
    end
    CTests --> Suite
    Suite --> Local
    Suite --> Cluster
    Local --> Binaries
    Cluster --> Binaries
    Binaries --> MPI
```

- **Build:** CMake defaults to an optimized Release build when no build type is specified and emits executables into `${CMAKE_BINARY_DIR}`; `CMakePresets.json` provides `release`, `release-native`, `release-lto`, `debug-sanitizers`, and `experimental` configurations. Test registration uses a helper and loops to register fixture suites with `--wd` pointing to the binary directory, labels them, and includes `alltoallw` only when `MPI_BENCHMARK_ENABLE_EXPERIMENTAL_TESTS=ON`.
- **Python environment:** a virtual environment (documented in README) installs pinned packages from `test/requirements.txt`; the interpreter found by CMake is used for CTest Python tests.
- **Local execution:** `suite.py --executor mpirun --mpi-impl <impl>` writes a bash script invoking the resolved launcher (`mpirun.<impl>`, else `mpirun`, else `mpiexec`) with `-np <nproc> <binary> ...` and executes it with `bash`.
- **Slurm execution:** `suite.py --executor srun --mpi-impl <impl>` writes a `.slurm` script with `#SBATCH` directives (`--job-name=benchmark_mpi_job`, `--nodes=<nproc>`, `--ntasks-per-node=1`), loads the selected MPI via `spack load` (`openmpi@4.1.6` or `mpich@4.1.2`), invokes `srun <binary> ...`, and submits it with `sbatch`.
- **Verification and baseline artifacts:** `scripts/record_baseline.sh` records environment metadata, probe output, logs, and CSVs under `baseline/`; `scripts/run_sanitizers.sh` uses the Debug sanitizer configuration; `scripts/profile.sh` writes `perf` output under the build directory.
- **Result storage:** local filesystem under the configured output directory; results are not shipped to a remote service.

- **More Information:** Traceability: REQ-BUILD-001, REQ-BUILD-002, REQ-BUILD-003, REQ-INST-001, REQ-PORT-001. Baseline CMake/CTest option and CLI inconsistencies were resolved; remaining verification limitations (MPICH/Slurm execution and `perf`) are recorded in requirements Appendix A and `baseline/README.md`.

### DES-010 — Resources View

- **ID:** DES-010
- **Title:** Memory, time, and file-handle resources
- **Viewpoint:** Resources
- **Representation:**

| Resource | Owner/lifetime | Bounds and strategy |
|----------|----------------|---------------------|
| Send/receive data buffers | Per-collective adapter (`std::vector<T>`) | Size proportional to sum of message counts (`nproc` entries) or broadcast element count; allocated once before timing with at least one element for valid MPI pointers. |
| Counts/displacements arrays | `Distribution` / adapter `std::vector<int>` | `O(nproc)` each (or `nproc` for m2m counts/types), allocated once; no per-iteration allocation. Raw pointers cached in adapter are non-owning views. |
| Timestamp storage | `BenchmarkRunner::timestamps_` | `std::vector<double>` with `2 * N` elements per rank, assigned before the timed loop. |
| Local/global statistics | `LocalStats`, `all_stats_`, `global_stats_` | `O(nproc)` gathered entries (`3 * csize` doubles); single-pass local calculation in `compute_local_stats`. |
| CSV report buffer | `write_csv()` on rank 0 | Reusable `std::string` reserved to 1 MiB; formatted with `std::to_chars` and flushed in chunks. |
| File handles | `write_csv()` on rank 0 (`std::ofstream`) | Opened once with truncation via RAII per save; no repeated open/seek per rank or per row. |
| MPI communicators | Process lifetime | `MPI_COMM_WORLD` only; initialized once and finalized before exit. |

- **More Information:** Traceability: REQ-PERF-004, REQ-REL-001. Reference *C++ High Performance* Ch. 7 and Pikus Ch. 4 for allocation/memory-access considerations. No custom allocator or alignment changes were made because profiling evidence was unavailable.

### DES-011 — Patterns View

- **ID:** DES-011
- **Title:** Applied design and implementation patterns
- **Viewpoint:** Patterns
- **Representation:**

| Pattern | Where applied | Purpose |
|---------|---------------|---------|
| RAII / Rule of Zero | C++ buffers/counts/displacements (`std::vector`), timestamp storage, file streams | Exception-safe ownership, no leaks, no manual `new[]`/`delete` mismatches (REQ-REL-001). |
| Strategy / adapter | `CollectiveAdapter` concept and `ScattervAdapter`, `GathervAdapter`, `AllgathervAdapter`, `BcastAdapter`, `AlltoallwAdapter`, `EmptyAdapter` | Isolate collective-specific calls/setup from shared timing/reporting; clean extension point (REQ-REUSE-001, REQ-MAINT-001). |
| Compile-time policy/traits | `MpiDatatype<T>` / `mpi_datatype<T>()` dtype dispatch | Zero-overhead type selection without runtime type erasure (REQ-INT-003, DEC-003). |
| Facade | `BenchmarkRunner<Adapter>` API and `entry.hpp` dispatch helpers used by thin executables | Keep entry points simple and behavior consistent across collectives. |
| Adapter/script builder | `suite.py` `schedule_script` for `mpirun`/Slurm | Encapsulate environment-specific invocation formats (REQ-PORT-001, REQ-FUNC-005). |
| Data validation models | Pydantic models (`OpenMPIBenchmarkConfig`, `TestSuiteItem`, etc.) | Reject invalid suite JSON before execution (REQ-INT-005). |
| Single-pass streaming/aggregation | `compute_local_stats` and buffered CSV formatting in `write_csv` | Avoid intermediate copies and repeated scans (REQ-PERF-004). |

Patterns deliberately not applied: threads/coroutines/parallel algorithms in the benchmark path (adds noise; REQ-PERF-005); custom memory allocators/pooling unless profiling justifies them (avoid premature complexity; profiling was unavailable on the reference host, so no allocator/alignment changes were made).

- **More Information:** Traceability: REQ-MAINT-001, REQ-REUSE-001, REQ-PERF-004, REQ-PERF-005, REQ-REL-001. References: *C++ High Performance* Ch. 2, 7, 8; Pikus Ch. 10, 12.

## 4. Decisions

### DEC-001 — C++20/MPI benchmark core with Python orchestration

- **ID:** DEC-001
- **Title:** Use C++20 and MPI for benchmark binaries, Python for tooling
- **Context:** Benchmark binaries must call MPI collectives with minimal timing overhead and broad MPI portability; suite/data/plot tooling benefits from Python's ecosystem (Pydantic, NumPy, pandas, matplotlib).
- **Options:** Implement everything in C++; implement everything in Python (e.g., mpi4py); split as C++ benchmark binaries plus Python tooling.
- **Outcome:** Chosen option: "Split as C++ benchmark binaries plus Python tooling", because C++ gives direct control over the timed loop, memory layout, and compile-time type dispatch, while Python keeps orchestration and analysis concise and already has established dependencies in `test/`.
- **More Information:** REQ-FUNC-001, REQ-MAINT-001, REQ-PORT-001.

### DEC-002 — Separate executable per in-scope collective with a shared core

- **ID:** DEC-002
- **Title:** Keep individual collective executables backed by one shared core library
- **Context:** Existing suite JSON, CMake tests, and README conventions invoke binaries by collective name (`scatterv`, `gatherv`, `allgatherv`, `bcast`). Duplicating implementation per binary causes drift and repeated bugs.
- **Options:** Single multi-command binary; separate executable per collective with duplicated code; separate thin executable per collective linked to/shared core code.
- **Outcome:** Chosen option: "Separate thin executable per collective with shared core", because it preserves existing invocation compatibility and clear CLI help per collective while eliminating duplicated timing/reporting logic.
- **More Information:** REQ-MAINT-001, REQ-REUSE-001, REQ-BUILD-001; DES-002.

### DEC-003 — Shared templated harness with compile-time dtype dispatch

- **ID:** DEC-003
- **Title:** Replace duplicated collective classes and runtime type erasure with a shared templated harness
- **Context:** Current `src/*.cpp` files duplicate buffer/timing/stats/output code; one file uses `std::any` for buffer storage. This spreads UB bugs and complicates optimization.
- **Options:** Keep duplicated classes; keep shared harness with runtime type dispatch (`std::variant`/`std::any`); shared harness templated on element type with compile-time traits and operation adapters.
- **Outcome:** Chosen option: "Shared templated harness with compile-time traits and adapters", because it removes duplication, lets the compiler specialize per dtype, and isolates collective-specific behavior behind a narrow boundary (`CollectiveAdapter<T>`).
- **More Information:** REQ-MAINT-001, REQ-REUSE-001, REQ-INT-003; *C++ High Performance* Ch. 8; DES-003.

### DEC-004 — Canonical latency CSV schema for all in-scope collectives

- **ID:** DEC-004
- **Title:** Standardize output on `Rank,Iteration,Starttime,Endtime`
- **Context:** Four binaries emit start/end timestamps while `bcast.cpp` emits cumulative `Latency` values every 100 iterations and `plot.py` expects start/end columns. A single schema is needed for consistent analysis and plotting.
- **Options:** Per-collective CSV schemas; canonical schema with `Rank,Iteration,Starttime,Endtime`; canonical schema with `Rank,Iteration,Latency`.
- **Outcome:** Chosen option: "Canonical schema with `Rank,Iteration,Starttime,Endtime`", because it preserves raw timestamps (allowing latency recomputation and analysis), matches the majority of existing binaries and `plot.py`, and requires only aligning `bcast.cpp` and shared reporting.
- **More Information:** REQ-INT-004, REQ-FUNC-004, REQ-OBS-001; DES-004.

### DEC-005 — Single-threaded minimal-overhead measurement protocol

- **ID:** DEC-005
- **Title:** Warm-up, pre-agreed iteration count, and pure timed region
- **Context:** Current loops broadcast a continue flag every iteration (and `bcast.cpp` adds a barrier), and there is no warm-up. These extra collectives and cold starts perturb small-message latency measurements and add harness overhead.
- **Options:** Keep per-iteration stop-flag broadcast; use elapsed-time checks on each rank independently (risks mismatched iteration counts); use warm-up/calibration to derive a fixed iteration count agreed before timing and keep the timed region to collective + timestamps only; add extra threads/async measurement (adds noise).
- **Outcome:** Chosen option: "Warm-up/calibration + pre-agreed iteration count + pure timed region", because it removes per-iteration control communication, guarantees equal iteration counts without in-loop synchronization, and keeps the timed region minimal. Benchmark binaries stay single-threaded.
- **More Information:** REQ-PERF-001, REQ-PERF-002, REQ-PERF-005, REQ-FUNC-002, REQ-REL-003; DES-007/008; Pikus Ch. 2.

### DEC-006 — v0.1 scope: four collectives in, `alltoallw` experimental

- **ID:** DEC-006
- **Title:** Limit v0.1 acceptance to `scatterv`, `gatherv`, `allgatherv`, and `bcast`
- **Context:** `alltoallw.cpp` contains an incomplete/commented-out collective call and TODOs; it cannot be verified as a benchmark yet. The repo is WIP and needs a scoped v0.1 baseline.
- **Options:** Include `alltoallw` in v0.1 acceptance (requires completing its functionality first); exclude it from v0.1 acceptance while retaining the source/tests as clearly marked experimental.
- **Outcome:** Chosen option: "Exclude `alltoallw` from v0.1 acceptance and mark it experimental", because v0.1 should deliver reliable measurement and refactoring for the functioning collectives first. m2m distribution generation remains available for future many-to-many support. All four in-scope collectives share the canonical CLI/dtype/output contract.
- **More Information:** REQ-FUNC-001, REQ-INT-001 through REQ-INT-004, REQ-MAINT-002; requirements Appendix A.

### DEC-007 — Release-by-default build with sanitizer-preserving Debug preset

- **ID:** DEC-007
- **Title:** Default CMake configuration builds optimized binaries; sanitizers live in a separate preset
- **Context:** Current CMake configuration sets no default build type, so a plain `cmake ..` produces unoptimized code; optimizing harness code is meaningless if generated code is unoptimized. Sanitizer checks are still needed for correctness.
- **Options:** Leave build type unspecified; always inject optimization flags globally; default to Release-style optimization with separate Debug/sanitizer preset and documented flags.
- **Outcome:** Chosen option: "Default to Release-style optimization with separate Debug/sanitizer preset", because benchmark runs need optimized build artifacts while sanitizer verification (REQ-REL-001) needs its own unoptimized/instrumented configuration.
- **More Information:** REQ-BUILD-001, REQ-BUILD-002, REQ-REL-001; Pikus Ch. 10; *C++ High Performance* Ch. 3.

### DEC-008 — Target-state specifications in `docs/` with a gap appendix

- **ID:** DEC-008
- **Title:** Document target state and track current gaps separately in `docs/`
- **Context:** The repo is a WIP learning project with known defects and an optimization roadmap. Writing current buggy behavior as requirements would institutionalize defects, but ignoring current state makes verification planning hard.
- **Options:** Document current implementation only; document target state only; document target state with an explicit current-gaps/verification appendix linked to `TODO.md`.
- **Outcome:** Chosen option: "Target state with explicit gap appendix", because it provides stable requirements/design targets while honestly tracking what remains to implement and verify. Formal spec documents live in `docs/`; root `README.md` and `TODO.md` link to them.
- **More Information:** REQ-MAINT-002; `docs/requirements.md` Appendix A; `TODO.md`. Implementation note (v0.2): the gap appendix is retained as a disposition record showing resolved gaps and the remaining verification limitations (`perf`, MPICH/Slurm, sanitizer runtime environment).

## 5. Appendixes

### Appendix A — Implementation Gap Disposition

`docs/requirements.md` Appendix A contains the detailed gap-to-requirement mapping
and verification limitations. The categories identified in the baseline and
their disposition after the roadmap implementation are:

| Category | Baseline gap | Implemented design/evidence | Disposition |
|----------|--------------|-----------------------------|-------------|
| Correctness/UB | Off-by-one latency loops, mismatched `delete`/`delete[]`, double allocation/leak in `allgatherv` | RAII `std::vector` ownership, bounds-safe fixed loop and single-pass stats (DES-003/007/010); unit tests and ASan/UBSan pass | Resolved |
| Measurement protocol | Per-iteration control collectives/barrier, no warm-up, no overhead baseline | Pure timed region, 5 warm-up + 5 calibration iterations, broadcast fixed N, mismatch check, `harness_probe`/`overhead.py` at 0.0008% overhead (DES-007, DEC-005) | Resolved; profiling partial (`perf` unavailable) |
| Data path/reporting | `std::deque` timestamps, multiple stats gathers, serial rank sends, repeated file open/append, per-field formatting, non-canonical `bcast` output | Preallocated `2N` timestamps, single-pass stats, one `MPI_Gather` for stats, one `MPI_Gatherv`, buffered `std::to_chars` CSV, canonical schema for all in-scope binaries (DES-004/007/010, DEC-004) | Resolved |
| Code structure | Duplicated collective classes, raw pointers, `std::any` | Shared header-only core with `BenchmarkRunner<Adapter>`, `CollectiveAdapter` concept, compile-time `MpiDatatype<T>` (DES-002/003, DEC-002/003); `src/core/` | Resolved |
| Build | No default build type, raw MPI flags | CMake imported `MPI::MPI_CXX` target, Release-by-default `-O3`, warnings, options, `CMakePresets.json` including Debug sanitizer preset (DES-009, DEC-007) | Resolved |
| Tooling/CLI | Unsupported `suite.py` flags in CMake; `data.py` CLI inconsistencies; stale README; `alltoallw` included in CTest though experimental | Valid CLI contracts, deterministic `data.py` subcommands, `suite.py --ask` removed and runtime/error checks enforced, helper/loop CTest registration with labels, experimental gating, rewritten README/docs (DES-005/009, DEC-006) | Resolved for in-scope; `alltoallw` intentionally experimental |

Residual verification limitations are tracked in `docs/requirements.md`
Appendix A, item 1–3: `perf` unavailable on the reference host; MPICH and
Slurm not installed locally; sanitizer verification required externally
supplied runtime libraries and the OpenMPI 5 `OMPI_MCA_patcher='^overwrite'`
workaround.

### Appendix B — Documentation Conventions

- Formal specifications live in `docs/`: `docs/requirements.md` defines requirements (`REQ-[AREA]-[NNN]`); this design document defines views (`DES-NNN`) and decisions (`DEC-NNN`).
- `README.md` describes usage and project status; `TODO.md` is the phased roadmap with references to the books in `doc/`.
- Requirement IDs are immutable; changes in scope increment document versions and are recorded in each document's Revision History table. Version 0.2 records the implemented design and verified limits as of 2026-12-21.
- The PDF books referenced in `doc/` are local, git-ignored learning resources; references in docs cite them by title/chapter.
