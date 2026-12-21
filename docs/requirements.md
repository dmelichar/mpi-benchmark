# Software Requirements Specification
## For MPI Benchmark

Version 0.2  
Prepared by Daniel Melichar  
Independent project  
2026-12-21

## Table of Contents
<!-- TOC -->
* [1. Introduction](#1-introduction)
    * [1.1 Document Purpose](#11-document-purpose)
    * [1.2 Product Scope](#12-product-scope)
    * [1.3 Definitions, Acronyms, and Abbreviations](#13-definitions-acronyms-and-abbreviations)
    * [1.4 References](#14-references)
    * [1.5 Document Overview](#15-document-overview)
* [2. Product Overview](#2-product-overview)
    * [2.1 Product Perspective](#21-product-perspective)
    * [2.2 Product Functions](#22-product-functions)
    * [2.3 Product Constraints](#23-product-constraints)
    * [2.4 User Characteristics](#24-user-characteristics)
    * [2.5 Assumptions and Dependencies](#25-assumptions-and-dependencies)
    * [2.6 Apportioning of Requirements](#26-apportioning-of-requirements)
* [3. Requirements](#3-requirements)
    * [3.1 External Interfaces](#31-external-interfaces)
    * [3.2 Functional](#32-functional)
    * [3.3 Quality of Service](#33-quality-of-service)
    * [3.4 Compliance](#34-compliance)
    * [3.5 Design and Implementation](#35-design-and-implementation)
    * [3.6 AI/ML](#36-aiml)
* [4. Verification](#4-verification)
* [5. Appendixes](#5-appendixes)
<!-- TOC -->

## Revision History

| Name | Date | Reason For Changes | Version |
|------|------|--------------------|---------|
| Daniel Melichar | 2026-12-20 | Initial target-state specification for the v0.1 documentation baseline | 0.1 |
| Daniel Melichar | 2026-12-21 | Updated verification status/evidence, implementation-gap disposition, and remaining limitations after roadmap implementation | 0.2 |

## 1. Introduction

This document specifies the target-state requirements for the MPI Benchmark suite. Version 0.2 records the status of the v0.1 roadmap implementation described in `TODO.md`. The requirements are implemented and verified within the limits documented in Section 4 and Appendix A; remaining verification limitations (notably unavailable `perf`, MPICH, and Slurm on the reference host) are recorded in Section 5.

### 1.1 Document Purpose

This SRS defines *what* the MPI Benchmark product shall do and the quality attributes it shall satisfy. It is intended for maintainers and contributors who design, implement, and verify the benchmark harness, and for users who need to know the supported interfaces and guarantees. The companion `docs/design.md` describes *how* the system is intended to satisfy these requirements.

### 1.2 Product Scope

MPI Benchmark is a command-line benchmark suite for measuring the latency of selected MPI collective operations under configurable message distributions. The v0.1 product includes the `scatterv`, `gatherv`, `allgatherv`, and `bcast` benchmark binaries, the Python message-distribution generator (`test/data.py`), the JSON-configured test-suite runner (`test/suite.py`), and the plotting helper (`test/plot.py`).

In scope: reproducible single-collective latency measurement; generation of structured message distributions; orchestration of benchmark suites through local (`mpirun`) and Slurm (`srun`/`sbatch`) executors; and export of per-iteration timestamps as CSV.

Out of scope: implementing or modifying an MPI library; `alltoallw`, which is retained as an experimental work-in-progress binary outside v0.1 acceptance; GPU, energy, or network-fabric profiling; distributed result storage; and serving as an authoritative benchmark of a particular MPI implementation.

### 1.3 Definitions, Acronyms, and Abbreviations

| Term | Definition |
|------|------------|
| Collective operation | An MPI operation in which every rank in a communicator participates, such as `MPI_Scatterv` or `MPI_Allgatherv`. |
| Communicator | An MPI group of processes that can communicate; the benchmark uses `MPI_COMM_WORLD`. |
| CSV | Comma-separated values. Used for message distributions and latency output. |
| dtype | Element data type selected for a benchmark: `char`, `int`, or `double`, mapped to `MPI_CHAR`, `MPI_INT`, or `MPI_DOUBLE`. |
| Harness | The benchmark code that parses options, prepares buffers, times the collective, computes statistics, and writes output. |
| Iteration | One timed invocation of the target MPI collective. |
| m2m | Many-to-many message distribution, represented as an `nproc x nproc` matrix, used by many-to-many collectives. |
| Message distribution | A CSV file describing the number of messages/elements associated with each rank or rank pair. |
| MPI | Message Passing Interface. |
| nproc | Number of MPI processes used for a benchmark run. |
| Rank | Zero-based identifier of a process within an MPI communicator. |
| Root | Rank 0, which owns configuration loading and result output for the benchmark binaries. |
| SRS | Software Requirements Specification (this document). |
| Suite | A JSON-configured collection of benchmark test cases executed by `test/suite.py`. |
| Timed region | The section between the start and stop timestamps around one collective invocation. |
| Warm-up | Initial untimed iterations used to stabilize caches, communication paths, and timing behavior. |

### 1.4 References

| Reference | Owner | Version/Date | Location | Normative? |
|-----------|-------|--------------|----------|------------|
| MPI Benchmark README | Repository maintainer | v0.2, 2026-12-21 | `../README.md` | Informative |
| Software Design Description | Repository maintainer | v0.2, 2026-12-21 | `design.md` | Normative |
| Optimization Roadmap | Repository maintainer | 2026-12-20 | `../TODO.md` | Informative |
| MPI: A Message-Passing Interface Standard | MPI Forum | 4.0 (or later) | https://www.mpi-forum.org/ | Informative |
| CMake documentation | Kitware | 3.18.4 or later | https://cmake.org/documentation/ | Informative |
| Pydantic documentation | Pydantic | 2.9.1 | https://docs.pydantic.dev/ | Informative |
| *The Art of Writing Efficient Programs* | Fedor G. Pikus | 2021 | `../doc/` (local, git-ignored) | Informative |
| *C++ High Performance*, 2nd ed. | Björn Andrist, Viktor Sehr | 2020 | `../doc/` (local, git-ignored) | Informative |

### 1.5 Document Overview

Section 1 introduces the SRS and defines its scope, terminology, and references. Section 2 describes the product context, functions, constraints, users, assumptions, and requirement allocation. Section 3 contains the verifiable requirements using unique `REQ-[AREA]-[NNN]` identifiers. Section 4 maps each requirement to its verification method and current status. Section 5 records the disposition of implementation gaps identified in the baseline and the remaining verification limitations.

## 2. Product Overview

### 2.1 Product Perspective

MPI Benchmark is a standalone, open-source repository rather than a library embedded in another product. It sits on top of an installed MPI implementation and launcher (`mpirun` or Slurm `srun`/`sbatch`) and provides:

1. C++20 benchmark executables linked against MPI that call one collective repeatedly and record per-iteration timestamps.
2. A Python layer that generates message distributions, validates JSON suite configurations, schedules benchmark executions, and plots latency data.

The repository remains a work in progress. The roadmap work in `TODO.md` is implemented as a shared C++20 harness in `src/core/` with thin per-collective adapters; `alltoallw` remains experimental and outside v0.1 acceptance. This SRS describes the target v0.1 behavior and records its verification status.

### 2.2 Product Functions

- Build one benchmark executable per in-scope collective: `scatterv`, `gatherv`, `allgatherv`, and `bcast`.
- Load and validate a message distribution from CSV (or a single message length for `bcast`).
- Run a warm-up phase and then perform repeated timed collective calls targeting the configured timeout.
- Record start/stop timestamps for every iteration on every rank and write them to a canonical CSV file.
- Compute and report per-rank and global minimum, maximum, and average latency in verbose mode.
- Generate deterministic message-distribution CSV files for the common patterns in `test/data.py`.
- Execute JSON-defined test suites through `mpirun` or Slurm, with per-test process count overrides and a maximum runtime.
- Visualize latency CSV results with `test/plot.py`.

### 2.3 Product Constraints

- The benchmark binaries **must** be written in C++20 and use MPI for all inter-process communication.
- The build **must** support CMake 3.18.4 or newer and link against an installed OpenMPI 4.1.6 or MPICH 4.1.2 implementation.
- The Python tooling **must** run on Python 3.9 or newer with dependencies pinned in `test/requirements.txt`.
- The target platform **must** be a POSIX/Linux environment with at least two MPI ranks available.
- The executable names and common output directory layout **must** remain compatible with existing suite JSON files and invocation scripts.
- The benchmark harness **must not** change the semantics of the MPI collective being measured, and the timed loop **must not** introduce extra threads or non-target collectives.
- `alltoallw` **must** be treated as experimental and excluded from v0.1 acceptance criteria.
- Usage on a cluster **must** work through the repository's existing `mpirun.<mpi_impl>` and Slurm script conventions; no new scheduler is required.

### 2.4 User Characteristics

- **Researchers and students:** run predefined or custom test suites to compare collective latency across message distributions, process counts, and MPI implementations. They need reproducible inputs, clear CLI options, and analyzable CSV output.
- **Maintainers and contributors:** extend the harness, fix performance defects, and keep documentation and tests aligned. They need a single, well-structured C++ core, clear interfaces, and traceability to requirements.
- **Operators/integrators:** build and launch the suite on local workstations or Slurm clusters. They need documented prerequisites, predictable build outputs, and reliable error reporting.

### 2.5 Assumptions and Dependencies

| Assumption or dependency | Impact if false |
|-------------------------|-----------------|
| A supported MPI implementation and launcher are installed and visible on `PATH`. | Binaries cannot be built or launched; build/setup fails early. |
| At least two MPI ranks are available (`-np >= 2`). | Benchmarks abort with an error explaining that more than one process is required. |
| `MPI_Wtime()` is available and sufficiently synchronized for elapsed-time measurement on the target system. | Latency timestamps and duration calculations would be unreliable; methodology must be revisited. |
| The message distribution file has dimensions matching `nproc` (one row of `nproc` entries for one-to-many collectives; `nproc` rows/columns for m2m). | Input validation rejects the file with a nonzero exit rather than reading invalid memory. |
| The Python environment can install the pinned packages in `test/requirements.txt`. | Suite generation and plotting cannot run; benchmark binaries remain buildable. |
| The working directory argument (`--wd`) points to the directory containing built benchmark binaries. | Suite execution fails when the launcher cannot find the executable. |
| Slurm is available when `--executor srun` is selected, and `spack load` commands match the cluster environment. | Slurm script generation succeeds but job submission fails; local `mpirun` mode is unaffected. |
| A C++20-capable compiler and CMake are present. | Configuration or compilation fails; requirements cannot be verified. |

### 2.6 Apportioning of Requirements

| Milestone (see `TODO.md`) | Primary components | Requirements allocated |
|---------------------------|--------------------|-----------------------|
| Phase 0 — Correctness and measurement baseline | C++ harness core, benchmark binaries, verification tests | REQ-REL-001, REQ-REL-002, REQ-REL-003, REQ-PERF-001, REQ-PERF-002, REQ-PERF-003, REQ-FUNC-002, REQ-INT-001, REQ-INT-002, REQ-INT-003 |
| Phase 1 — Hot path and reporting | C++ harness core, CSV writer, `bcast` alignment | REQ-PERF-004, REQ-FUNC-003, REQ-FUNC-004, REQ-OBS-001, REQ-INT-004 |
| Phase 2 — Structure and build | Shared C++ library, CMake presets | REQ-MAINT-001, REQ-REUSE-001, REQ-BUILD-001, REQ-BUILD-002, REQ-PERF-005 |
| Phase 3 — Tooling and guardrails | Python tooling, CTest registration, documentation | REQ-INT-005, REQ-INT-006, REQ-INT-007, REQ-FUNC-005, REQ-FUNC-006, REQ-FUNC-007, REQ-PORT-001, REQ-INST-001, REQ-BUILD-003, REQ-MAINT-002 |

## 3. Requirements

### 3.1 External Interfaces

#### 3.1.1 User Interfaces

##### REQ-INT-001 — Common benchmark command-line interface

- **Statement:** Every in-scope benchmark binary (`bcast`, `scatterv`, `gatherv`, `allgatherv`) shall support `-h`/`--help`, `-o`/`--foutput FILE`, `-t`/`--timeout NUM`, and `-v`/`--verbose`. Help shall print usage and options to standard output and exit with status 0. Unknown options or non-numeric `--timeout` values shall print a diagnostic to standard error and exit with a nonzero status.
- **Rationale:** A consistent CLI makes the executables predictable for both human users and `suite.py` script generation.
- **Acceptance Criteria:** For each in-scope binary, `--help` exits 0 and lists all supported options; invoking with an unknown flag exits nonzero; defaults are documented in help (`foutput=default_output.txt`, `timeout=10`, verbose off).
- **Verification Method:** Test, Inspection
- **More Information:** `README.md` Usage section; `docs/design.md` DES-005.

##### REQ-INT-002 — Message input interface

- **Statement:** `scatterv`, `gatherv`, and `allgatherv` shall accept `-m`/`--fmessages FILE`, where the file contains a single CSV row of exactly `nproc` non-negative integers giving the message count associated with each rank. `bcast` shall accept `-m`/`--fmessages FILE` containing a single non-negative integer giving the broadcast message length in elements. Missing/unreadable files and malformed content shall fail with a clear diagnostic and nonzero status before any timed measurement starts.
- **Rationale:** The message distribution defines the workload and must be validated consistently across ranks.
- **Acceptance Criteria:** A valid one-row file with `nproc` entries is accepted by `scatterv`/`gatherv`/`allgatherv`; a valid single-integer file is accepted by `bcast`; wrong column counts, non-integer values, negative values, and missing files all produce nonzero exits with diagnostics.
- **Verification Method:** Test, Inspection
- **More Information:** `docs/design.md` DES-004; `bcast` message-size input implemented in `src/core/distribution.hpp` and verified by unit/smoke tests.

##### REQ-INT-003 — Data type selection

- **Statement:** Every in-scope benchmark binary shall support `-d`/`--dtype TYPE`, where `TYPE` is one of `char`, `int`, or `double` (default `double`). The value shall map to `MPI_CHAR`, `MPI_INT`, or `MPI_DOUBLE` respectively. An unsupported value shall produce a diagnostic and a nonzero exit.
- **Rationale:** Element type affects message size and collective behavior and must be selectable consistently.
- **Acceptance Criteria:** All three supported values run successfully on each in-scope binary; `--dtype invalid` fails with nonzero exit; default behavior corresponds to `double`.
- **Verification Method:** Test, Inspection
- **More Information:** `docs/design.md` DES-005; shared CLI and compile-time datatype mapping in `src/core/cli.hpp`, `src/core/datatype.hpp`; verified for all in-scope binaries by `test/smoke.py`.

##### REQ-INT-004 — Canonical latency CSV output

- **Statement:** Every in-scope benchmark binary shall write its latency output as a CSV file with the header `Rank,Iteration,Starttime,Endtime` and exactly one row per recorded iteration per rank. Rows shall be ordered by rank then iteration (ranks `0..nproc-1`, iterations `0..N-1`); `Starttime` and `Endtime` shall be non-decreasing values in seconds from `MPI_Wtime()`, formatted with fixed precision of at least 8 decimal places. Rank 0 shall be the only writer and shall truncate/create the output file.
- **Rationale:** A single schema allows `plot.py` and downstream analysis to consume any collective's result without special cases.
- **Acceptance Criteria:** Output for any successful in-scope run parses as CSV, has the exact header, contains no duplicate or missing `(Rank, Iteration)` pairs, has `Endtime >= Starttime`, and matches the expected rank/iteration counts.
- **Verification Method:** Test, Inspection
- **More Information:** `docs/design.md` DES-004; canonical CSV writing implemented by `BenchmarkRunner::save_latencies`/`write_csv` in `src/core/runner.hpp` and validated by `test/smoke.py`.

##### REQ-INT-005 — Suite JSON configuration interface

- **Statement:** `test/suite.py` shall parse and validate a JSON suite configuration with a non-empty `benchmark_name`, a `test_suite` list where each item has `test_name`, `test_type`, `collective`, `messages_data` (either a filename string or an object with `data` and `params`), and optional `timeout` (default 1), and an optional `global_config` containing `max_runtime`, `nproc` (at least 2), and `output` (`directory`, `verbose`). Validation errors shall print details and exit nonzero.
- **Rationale:** JSON validation prevents malformed benchmark definitions from causing cryptic runtime failures.
- **Acceptance Criteria:** Valid example configurations parse; invalid/missing fields, wrong types, and unknown distribution names produce a validation error and nonzero exit; boolean output settings accept proper booleans.
- **Verification Method:** Test
- **More Information:** `test/example.json`, `test/*/*.json`, Pydantic models in `test/suite.py`.

##### REQ-INT-006 — Suite runner command-line interface

- **Statement:** `test/suite.py` shall accept a positional JSON configuration path and the options `--executor {mpirun,srun}`, `--mpi-impl {openmpi,mpich}`, and `--wd DIR`. It shall reject unknown options. Every command line used by CMake/CTest to invoke `suite.py` shall use only supported options.
- **Rationale:** CMake and users need a stable, truthful interface; obsolete options must not silently fail.
- **Acceptance Criteria:** `python test/suite.py --help` shows the supported options; unknown options exit nonzero; CMake-registered tests invoke `suite.py` without obsolete flags such as `--no-compress` or `--no-plot`.
- **Verification Method:** Test, Inspection
- **More Information:** `CMakeLists.txt` passes only supported `suite.py` options (verified by inspection and CTest registration).

##### REQ-INT-007 — Distribution generator CLI

- **Statement:** `test/data.py` shall expose CLI subcommands for all eleven supported distributions using names matching the suite `messages_data.data` keys: `equal`, `normal`, `exponential`, `increasing`, `decreasing`, `zipfian`, `uniform`, `bucket`, `spikes`, `alternating`, and `two_blocks`. Commands shall support the parameters defined for each distribution, including optional `--seed` and `--savedir` where applicable and `--m2m` for distributions that support many-to-many output. Invalid arguments shall exit nonzero.
- **Rationale:** Suite configurations and direct CLI invocations must agree on distribution names and parameters.
- **Acceptance Criteria:** Each of the eleven subcommands can be invoked with valid arguments and creates a CSV file in the requested directory; default seed is deterministic; unknown subcommands or missing required arguments fail; `two_blocks` works as a subcommand and is accepted by suite validation.
- **Verification Method:** Test, Demonstration
- **More Information:** `test/data.py` exposes all eleven canonical subcommands with shared `--m2m`/`--seed`/`--savedir` options (verified by `test/smoke.py`).

#### 3.1.2 Hardware Interfaces

No application-specific hardware interfaces are required beyond a multi-core POSIX/Linux machine capable of running an MPI implementation for at least two ranks. Accelerators and specialized interconnects are outside v0.1 scope. Target hardware is constrained only by the installed MPI implementation (see REQ-PORT-001).

#### 3.1.3 Software Interfaces

The system shall interface with:

- C++20 compiler, CMake 3.18.4+, and an MPI implementation (OpenMPI 4.1.6 or MPICH 4.1.2) for building and executing benchmark binaries.
- An MPI launcher (`mpirun`, or Slurm `sbatch`/`srun` for remote script generation).
- Python 3.9+ with `test/requirements.txt` packages (Pydantic, NumPy, pandas, matplotlib, seaborn) for data generation, suite orchestration, and plotting.

These dependencies are covered by REQ-INST-001, REQ-BUILD-001, and REQ-PORT-001.

### 3.2 Functional

#### REQ-FUNC-001 — Supported collectives

- **Statement:** The product shall provide executable benchmarks for `scatterv`, `gatherv`, `allgatherv`, and `bcast`. Each binary shall invoke the corresponding MPI collective (`MPI_Scatterv`, `MPI_Gatherv`, `MPI_Allgatherv`, `MPI_Bcast`) with rank 0 as the root where required, using the configured message distribution/buffer and data type, and shall exit with status 0 after a successful run and `MPI_Finalize`. `alltoallw` is experimental and not part of v0.1 acceptance.
- **Rationale:** Correct invocation of the intended collective is the core function of the benchmark.
- **Acceptance Criteria:** Each in-scope binary builds and runs successfully with at least two ranks and produces the expected latency CSV; inspection confirms the correct MPI call and root argument; non-root ranks do not write output files.
- **Verification Method:** Test, Inspection
- **More Information:** `src/*.cpp`; `alltoallw` remains out of scope.

#### REQ-FUNC-002 — Warm-up and timed execution

- **Statement:** Each benchmark run shall perform warm-up iterations (not included in reported results) and then execute a pre-agreed number of timed iterations targeting the configured `--timeout` duration. All ranks shall execute the same number of recorded iterations.
- **Rationale:** Warm-up reduces cold-start bias, and a pre-agreed iteration count avoids per-iteration control communication that perturbs latency.
- **Acceptance Criteria:** Verbose output reports a positive iteration count and timestamps exclude warm-up; CMake/suite runs complete without iteration-count mismatch errors; all ranks report identical iteration counts.
- **Verification Method:** Test, Inspection
- **More Information:** `docs/design.md` DES-007; timing protocol details in REQ-PERF-001/002.

#### REQ-FUNC-003 — Statistics computation

- **Statement:** For each recorded run, the harness shall compute per-rank minimum, maximum, and average latency from the recorded start/stop timestamps and gather per-rank statistics to rank 0 to compute global minimum, maximum, and average latency. Computation shall use all recorded iterations and shall not read outside the recorded ranges.
- **Rationale:** Users need accurate summary statistics in addition to raw timestamps.
- **Acceptance Criteria:** Given a known synthetic timestamp sequence, computed per-rank and global min/max/avg values match arithmetic expectations; statistics are finite and defined for at least one iteration; no out-of-bounds accesses occur under sanitizers.
- **Verification Method:** Test, Analysis
- **More Information:** `docs/design.md` DES-007; `src/core/stats.hpp`; `test/unit_tests.cpp`.

#### REQ-FUNC-004 — Latency persistence

- **Statement:** After the timed run, rank 0 shall persist every rank's recorded timestamps to the configured output file in the canonical schema of REQ-INT-004. Collecting timestamps from non-root ranks shall not require rank 0 to serially open/reopen the output file per rank, and failure to open or write the output shall produce a diagnostic and nonzero/abort handling.
- **Rationale:** Complete, reliable output is required for later analysis and plotting.
- **Acceptance Criteria:** Output contains all ranks and all iterations; missing output path permission produces a clear error; no temporary/copy buffers cause data loss or out-of-range reads for large runs.
- **Verification Method:** Test, Inspection
- **More Information:** `docs/design.md` DES-006/007; timestamp transfer uses one `MPI_Gatherv` and buffered CSV writing in `src/core/runner.hpp`.

#### REQ-FUNC-005 — Suite orchestration

- **Statement:** `test/suite.py` shall, for each configured test in order, create a unique output directory named from `benchmark_name` and `mpi_impl`, generate or resolve the message distribution CSV, write an executable bash or Slurm script, execute it through `bash` or `sbatch`, save verbose/benchmark output, enforce `global_config.max_runtime` across the suite, and apply a per-test `nproc` override when specified in `messages_data.params`. Execution errors or exceeding the maximum runtime shall terminate the suite with a nonzero status/diagnostic.
- **Rationale:** Automated orchestration is the primary way suites of benchmark cases are run reproducibly.
- **Acceptance Criteria:** Running `suite.py` on `test/example.json` creates one directory per run, one script and one CSV per test, uses the requested executor/MPI implementation, respects per-test `nproc`, and fails cleanly on invalid config or failed subprocess.
- **Verification Method:** Test, Demonstration
- **More Information:** `test/suite.py`; `test/example.json`.

#### REQ-FUNC-006 — Deterministic distribution generation

- **Statement:** `test/data.py` distributions shall generate deterministic non-negative integer counts for a given seed. One-to-many distributions shall produce a single row with `nproc` entries; distributions supporting `--m2m` shall produce an `nproc x nproc` matrix when requested. Output CSV files shall be named consistently with their distribution, process count, and m2m flag and saved in the requested directory.
- **Rationale:** Reproducible inputs are essential for comparing benchmark results across runs and machines.
- **Acceptance Criteria:** Re-running the same generator with the same seed produces byte-identical CSV output; output shapes match the distribution type; all values are non-negative integers; generated files can be consumed by the corresponding benchmark binaries.
- **Verification Method:** Test, Analysis
- **More Information:** `test/data.py`; distribution formulas in `README.md`.

#### REQ-FUNC-007 — Plotting

- **Statement:** `test/plot.py` shall read a canonical latency CSV file and render plots of per-rank latency distribution and rolling average latency over iterations.
- **Rationale:** Basic visualization helps users inspect benchmark results and detect anomalies.
- **Acceptance Criteria:** Running `plot.py` on a valid canonical CSV produces a figure without errors; missing file or missing required columns/header fails with a clear error.
- **Verification Method:** Test, Demonstration
- **More Information:** `test/plot.py`.

### 3.3 Quality of Service

#### 3.3.1 Performance

##### REQ-PERF-001 — Timed-region purity

- **Statement:** Between the start and stop timestamps of a recorded iteration, the benchmark binary shall execute only the target MPI collective call and the two `MPI_Wtime()` timestamp reads. No memory allocation, file I/O, formatting, validation, barrier, broadcast, or unrelated collective call shall occur inside the timed region.
- **Rationale:** Any extra work in the timed region biases the measured latency and undermines the benchmark's purpose.
- **Acceptance Criteria:** Source inspection confirms the timed region contains only the collective and timestamp calls; profiling shows the timed loop is dominated by the target collective and timestamp overhead.
- **Verification Method:** Inspection, Analysis
- **More Information:** `docs/design.md` DES-007; `src/core/runner.hpp`; `scripts/profile.sh`; profiling was not completed because `perf` is unavailable on the reference host (Appendix A).

##### REQ-PERF-002 — Low-overhead loop control

- **Statement:** The measurement loop shall not perform a control collective (`MPI_Bcast`/`MPI_Barrier`, etc.) on every iteration. The stop condition shall be agreed before the timed loop (e.g., a fixed iteration count derived during warm-up/calibration) or checked only at block boundaries, such that all ranks execute the same number of timed iterations without extra per-iteration communication.
- **Rationale:** Per-iteration control traffic pollutes small-message latency measurements and adds avoidable overhead.
- **Acceptance Criteria:** Source inspection shows no non-target collective inside the timed iteration loop; tests verify all ranks record identical iteration counts; wall-clock runtime targets the configured timeout.
- **Verification Method:** Inspection, Test
- **More Information:** `docs/design.md` DEC-005 and DES-007; reference Pikus Ch. 2.

##### REQ-PERF-003 — Harness overhead validation

- **Statement:** The repository shall include a reproducible harness-overhead probe and documented baseline methodology. The overhead of timing/bookkeeping (excluding the measured MPI collective) shall be measured and reported, and shall not exceed 2% of wall-clock runtime for a 1-second reference run on the reference environment, or an explicitly documented and justified threshold.
- **Rationale:** A benchmark must demonstrate that its own bookkeeping is not a significant fraction of the measurement.
- **Acceptance Criteria:** Probe and baseline procedure exist in documentation/tests; overhead measurement is reproducible; recorded overhead meets the documented threshold; deviations and hardware/software environment are recorded.
- **Verification Method:** Test, Analysis
- **More Information:** `docs/design.md` DES-007; `test/overhead.py`; `scripts/record_baseline.sh`; `baseline/README.md`; reference Pikus Ch. 2 ("Micro-benchmarks are lies"); `TODO.md` Phase 0.

##### REQ-PERF-004 — Efficient data path and post-processing

- **Statement:** Timestamp and buffer storage shall be allocated before the timed loop (or with capacity guaranteed not to reallocate inside it). Local statistics shall be computed in a single pass over recorded timestamps. Reporting shall use one contiguous gather for per-rank statistics and one gather operation for timestamp transfer to rank 0, and CSV output shall be buffered rather than written through repeated file open/seek and unbuffered per-field formatting. Time and memory for post-processing shall be linear in `ranks x iterations`.
- **Rationale:** Preallocation and contiguous operations reduce harness overhead and memory/cache pressure, while bounded linear processing keeps large suites practical.
- **Acceptance Criteria:** Inspection confirms preallocated storage, single-pass statistics, single gather for stats, gather-based timestamp collection, and buffered CSV writing; large-run post-processing time scales linearly.
- **Verification Method:** Inspection, Test, Analysis
- **More Information:** `TODO.md` Phase 1; reference *C++ High Performance* Ch. 4, 7 and Pikus Ch. 4, 9.

##### REQ-PERF-005 — Single-threaded timed path

- **Statement:** Benchmark binaries shall use MPI process-level parallelism only; they shall not create additional threads or execute parallel algorithms inside the timed measurement loop.
- **Rationale:** Extra concurrency introduces scheduling noise and perturbs latency measurements.
- **Acceptance Criteria:** Source inspection shows no thread creation or parallel-algorithm execution in benchmark binaries; timing runs are single-threaded per rank.
- **Verification Method:** Inspection
- **More Information:** `TODO.md` Phase 3; reference *C++ High Performance* Ch. 11–14.

#### 3.3.2 Security

Not applicable for v0.1: MPI Benchmark is a local developer/research command-line tool with no network service, authentication, authorization, user data storage, or secrets handling. Input files should still be validated to avoid memory-safety issues (REQ-REL-001, REQ-REL-002).

#### 3.3.3 Reliability

##### REQ-REL-001 — Memory safety and resource ownership

- **Statement:** Benchmark binaries shall have no out-of-bounds memory accesses, no mismatched allocation/deallocation, and no memory leaks during normal runs. Dynamically owned resources shall use RAII containers (`std::vector`, `std::unique_ptr`, etc.) rather than manual `new[]`/`delete` pairs. All tests shall pass under AddressSanitizer and UndefinedBehaviorSanitizer where supported by the toolchain.
- **Rationale:** Undefined behavior invalidates measurements and can produce crashes or silently wrong results.
- **Acceptance Criteria:** Sanitizer smoke runs for all in-scope binaries exit cleanly; valgrind/ASan leak checks show no leaks; code inspection finds no raw owning `new[]`/mismatched `delete`.
- **Verification Method:** Test, Inspection
- **More Information:** `docs/design.md` DES-010; RAII ownership in `src/core/` and adapters; sanitizer workflow in `scripts/run_sanitizers.sh`; evidence in `baseline/README.md`; reference Pikus Ch. 11 and *C++ High Performance* Ch. 2, 7.

##### REQ-REL-002 — Input and runtime error handling

- **Statement:** The product shall detect and report invalid inputs and runtime failures, including missing/unreadable input files, malformed CSV data, wrong matrix/row dimensions, fewer than two MPI processes, invalid CLI options, unsupported dtypes, unwritable output files, and failed suite subprocesses. Errors shall produce a clear diagnostic on standard error and a nonzero exit status (or coordinated `MPI_Abort` across ranks) without hanging other ranks or leaving partially written rows that look like a successful result.
- **Rationale:** Clear, consistent failure behavior is necessary for usability and automation.
- **Acceptance Criteria:** Negative tests for each listed condition produce diagnostics and nonzero/aborted exits; no test hangs; no output CSV with an incomplete/ambiguous record is reported as success.
- **Verification Method:** Test, Inspection
- **More Information:** `docs/design.md` DES-006 failure paths.

##### REQ-REL-003 — Iteration consistency and deadlock avoidance

- **Statement:** All ranks shall participate in the same sequence of collectives and complete the same number of recorded iterations. If a mismatch in iteration counts is detected during reporting, rank 0 shall report an error and terminate the run via coordinated MPI abort before writing misleading output. Setup/runtime errors on rank 0 shall not leave other ranks blocked indefinitely.
- **Rationale:** Collective mismatches cause hangs or corrupted measurements in MPI programs.
- **Acceptance Criteria:** Injected iteration-count mismatch test triggers the diagnostic and terminates; code inspection confirms every rank follows matching collective order and error paths use coordinated abort; no hangs in negative tests.
- **Verification Method:** Test, Inspection
- **More Information:** `docs/design.md` DES-008.

#### 3.3.4 Availability

Not applicable for v0.1: the product is a short-lived batch/CLI benchmark tool, not a continuously available service. Reliability requirements in 3.3.3 apply to individual runs.

#### 3.3.5 Observability

##### REQ-OBS-001 — Verbose benchmark reporting

- **Statement:** When `--verbose` is enabled, rank 0 shall print a per-rank table containing average, minimum, and maximum latency (in microseconds) for every rank, followed by a global summary containing the global message count, global average/minimum/maximum latency, and iteration count. Only rank 0 shall print benchmark result tables. When verbose is disabled, the benchmark shall not print result tables.
- **Rationale:** Human-readable summaries are needed during exploration, alongside machine-readable CSV output.
- **Acceptance Criteria:** Verbose output for a run with `nproc` ranks contains all rank rows and the global summary with consistent units/labels; non-verbose runs produce no result table; CSV output remains the complete raw data source.
- **Verification Method:** Test, Inspection
- **More Information:** `src/core/runner.hpp`; `docs/design.md` DES-004; verified by `test/smoke.py` and `baseline/logs/`.

### 3.4 Compliance

No external regulatory, contractual, accessibility, or records-retention compliance requirements apply to v0.1. Use of the MPI API is expected to conform to the MPI standard as implemented by the linked MPI library; the project does not claim formal MPI certification.

### 3.5 Design and Implementation

#### 3.5.1 Installation

##### REQ-INST-001 — Reproducible installation and environment setup

- **Statement:** The README shall document prerequisites and setup steps that allow building the C++ binaries and creating the Python virtual environment from a clean clone on a supported Linux system. Python dependencies shall be pinned in `test/requirements.txt`, and documented commands shall work with the supported versions (CMake 3.18.4+, C++20 compiler, supported MPI implementation, Python 3.9+).
- **Rationale:** New users and CI environments must be able to reproduce the build and test environment.
- **Acceptance Criteria:** Following README installation steps from a clean clone succeeds; `pip install -r test/requirements.txt` installs the pinned dependencies; documentation matches actual binary/script paths and invoked commands.
- **Verification Method:** Demonstration, Inspection
- **More Information:** `README.md` Installation section; `test/requirements.txt`.

#### 3.5.2 Build and Delivery

##### REQ-BUILD-001 — CMake build configuration

- **Statement:** The CMake build shall use minimum version 3.18.4, compile with C++20, find MPI through CMake's MPI package/targets, build the in-scope benchmark executables into the configured binary output directory, and produce them with a clean configure/build when the documented prerequisites are met. Compiler warnings shall be enabled for the project targets.
- **Rationale:** A clean, portable build system is required for reproducible benchmarking across environments.
- **Acceptance Criteria:** A fresh `cmake` configure and build from an empty build directory succeeds for all in-scope binaries, links the selected MPI implementation, and reports no project warnings under the supported toolchain; target names match executable names used by the suite.
- **Verification Method:** Test, Inspection
- **More Information:** `CMakeLists.txt`.

##### REQ-BUILD-002 — Optimized benchmark builds

- **Statement:** When no build type is specified, CMake configuration shall default to a Release-style optimized build (at least `-O3` or equivalent for the compiler), with optional documented flags for native tuning/LTO. A separate Debug/preset configuration shall enable sanitizers and warnings for verification. Official benchmark results shall be produced from an optimized build.
- **Rationale:** Unoptimized harness code distorts measurements and wastes runtime; sanitizer builds support REQ-REL-001.
- **Acceptance Criteria:** Default configure shows optimization flags in the compile commands for benchmark targets; Debug preset enables ASan/UBSan; baseline benchmark procedure records the build type/flags used.
- **Verification Method:** Inspection, Test
- **More Information:** `CMakeLists.txt`; `CMakePresets.json`; reference Pikus Ch. 10 and *C++ High Performance* Ch. 3.

##### REQ-BUILD-003 — CTest registration and execution

- **Statement:** CMake shall register the documented benchmark test cases with CTest using valid `suite.py` invocations and labels, generated without duplicating each test definition manually. `ctest` shall pass for the in-scope test suite on a supported environment when run sequentially. Documentation shall warn that benchmark tests must not be parallelized with `ctest -j` because CPU/network contention invalidates latency measurements. Experimental `alltoallw` cases shall be excluded from v0.1 acceptance or clearly labeled as experimental.
- **Rationale:** Automated tests guard regressions and should not contradict the suite CLI or distort measurements.
- **Acceptance Criteria:** CTest lists the registered tests with expected names/labels; sequential `ctest` exits 0 for in-scope cases; no test command passes unsupported flags; parallel benchmark invocation is discouraged in README/design docs.
- **Verification Method:** Test, Inspection
- **More Information:** `CMakeLists.txt`; `test/suite.py`; sequential CTest evidence in `baseline/README.md`.

#### 3.5.3 Distribution

Not applicable for v0.1: there is no distributed deployment or service topology managed by the product. Distribution across cluster nodes is delegated to the selected MPI launcher (see REQ-PORT-001 and `docs/design.md` DES-009).

#### 3.5.4 Maintainability

##### REQ-MAINT-001 — Shared benchmark harness

- **Statement:** Common benchmark functionality (CLI parsing, message loading/validation, buffer/count/displacement management, warm-up/timing loop, statistics, reporting, and CSV output) shall be implemented once in a shared C++ core used by all in-scope benchmark executables. Each collective executable shall contain only thin setup/wiring and its collective-specific operation adapter. Type dispatch shall use compile-time mechanisms (e.g., `if constexpr`/traits) rather than runtime type erasure such as `std::any` in the benchmark path.
- **Rationale:** Duplicated implementations diverge, harbor repeated bugs, and obscure optimization work; a single core improves correctness and maintainability.
- **Acceptance Criteria:** All in-scope executables link/use the shared core; inspection shows no duplicated timing/statistics/CSV processing across `src/*.cpp`; adding a collective requires no copy of timing/reporting logic; no `std::any`/raw owning pointer arrays in the benchmark path.
- **Verification Method:** Inspection, Analysis
- **More Information:** Shared core in `src/core/` and adapters in `src/*.cpp`; `docs/design.md` DES-002/003 and DEC-003; verified by inspection and `test/smoke.py`.

##### REQ-MAINT-002 — Documentation and traceability

- **Statement:** Repository documentation shall include an accurate `README.md`, this requirements specification, the software design description, and the optimization roadmap, with working links and consistent stated scope/status. Design views and verification artifacts shall reference requirement IDs; changes to scope or interfaces shall update the affected documents and revision history.
- **Rationale:** The repository is a work-in-progress learning project; accurate docs and traceability keep refactoring focused and make verification auditable.
- **Acceptance Criteria:** README tree and links match repository contents; design views reference requirement IDs; every requirement in Section 3 appears in the Section 4 verification matrix; revision history records document changes; `alltoallw` is consistently marked experimental/out of v0.1 scope.
- **Verification Method:** Inspection
- **More Information:** `README.md`, `docs/requirements.md`, `docs/design.md`, `TODO.md`.

#### 3.5.5 Reusability

##### REQ-REUSE-001 — Extensible collective adapter boundary

- **Statement:** The shared harness shall isolate collective-specific behavior behind a narrow adapter/trait boundary so that a new collective or data type can be added by providing buffer/count setup and the MPI call without modifying timing, statistics, validation, or output logic.
- **Rationale:** An explicit extension point lowers the cost and risk of adding supported collectives.
- **Acceptance Criteria:** Design inspection demonstrates the adapter boundary and compile-time datatype mapping; implementation adds the next collective by implementing only the adapter/wiring; existing runner/reporting code remains unchanged for a new adapter.
- **Verification Method:** Inspection, Analysis
- **More Information:** `docs/design.md` DES-003, DEC-003, DES-011.

#### 3.5.6 Portability

##### REQ-PORT-001 — MPI implementation and executor portability

- **Statement:** The product shall build and run on POSIX/Linux with both OpenMPI 4.1.6 and MPICH 4.1.2, support benchmark execution through both local `mpirun` and Slurm (`srun`/`sbatch`) script generation, and preserve the same CLI behavior and canonical CSV schema across MPI implementations. It shall not depend on GPU-specific APIs or non-portable hardware features.
- **Rationale:** The benchmark exists to compare collectives across MPI implementations and environments.
- **Acceptance Criteria:** In-scope binaries build against both MPI implementations; smoke runs on both produce valid canonical CSVs; `suite.py` generates and executes correct local commands for `mpirun` and Slurm scripts for `srun`; no hardware-specific dependency is introduced.
- **Verification Method:** Test, Demonstration, Inspection
- **More Information:** `README.md` prerequisites; `test/suite.py`; `docs/design.md` DES-009; OpenMPI 5.0.9/local `mpirun` verified, while MPICH and Slurm remain partial verification limitations documented in Appendix A and `baseline/README.md`.

#### 3.5.7 Cost

Not applicable for v0.1: the project has no financial budget, licensing cost, or cloud-spend target. Execution cost is limited to local/scheduler compute resources under the user's control.

#### 3.5.8 Deadline

No fixed delivery deadline is imposed. Work is organized into the phases in `TODO.md`, which serves as the milestone plan for the WIP refactoring.

#### 3.5.9 Proof of Concept

The repository serves as the working prototype. Phase 0 of `TODO.md` contains the de-risking activities (sanitizer smoke tests, reproducible baseline, and harness-overhead probe); these are recorded in `baseline/`, with profiling noted as partial because `perf` is unavailable on the reference host.

#### 3.5.10 Change Management

The project is pre-1.0 work in progress and makes no backward-compatibility guarantees. Changes that alter the target interfaces or scope shall update this SRS, `docs/design.md`, `README.md`, and `TODO.md`, and be recorded in the Revision History tables of the affected specification documents.

### 3.6 AI/ML

Not applicable for v0.1: MPI Benchmark contains no machine-learning model, training, inference, or data-driven component.

## 4. Verification

Verification status legend:

- **Not verified:** No test/evidence exists yet.
- **Partial:** Some behavior exists but does not yet meet all acceptance criteria.
- **Verified:** Acceptance criteria are met with linked evidence.

Status reflects verification on the reference environment recorded in
`baseline/environment.txt` (Linux x86_64, GCC 16.2.1, CMake 4.3.0, OpenMPI
5.0.9, Python 3.9.24, 2026-12-21). **Partial** marks requirements whose full
acceptance evidence could not be produced locally because `perf`, MPICH, and
Slurm were unavailable; those limitations are detailed in Appendix A.

| Requirement ID | Verification Method | Test/Artifact Link | Status | Evidence |
|----------------|---------------------|--------------------|--------|----------|
| REQ-INT-001 | Test, Inspection | `test/smoke.py::test_help_and_cli_errors`; `README.md` Usage | Verified | All four in-scope binaries print help with all options and exit 0; unknown options, bad dtype, and bad timeout exit nonzero with stderr diagnostics. |
| REQ-INT-002 | Test, Inspection | `test/smoke.py::test_input_errors`; `test/unit_tests.cpp` | Verified | Valid one-row and single-integer inputs accepted; missing, malformed, wrong-width, negative, and extra-row files rejected before timing. |
| REQ-INT-003 | Test, Inspection | `test/smoke.py::test_collective_runs`; `test/unit_tests.cpp` | Verified | `char`/`int`/`double` matrix passes for all in-scope binaries; invalid dtype rejected; default `double` documented and parsed. |
| REQ-INT-004 | Test, Inspection | `test/smoke.py::validate_latency_csv`; `baseline/csv/` | Verified | Exact header, unique contiguous iterations, `Endtime >= Starttime`, rank ordering, 8-decimal timestamps, rank-0-only writing verified across runs. |
| REQ-INT-005 | Test | `test/suite.py` Pydantic models; `test/smoke.py::suite_cli_test`; CTest fixtures | Verified | Valid configs execute; invalid JSON, missing fields, unknown distribution, and non-boolean `verbose` are rejected; all fixture JSONs validate and run. |
| REQ-INT-006 | Test, Inspection | `test/smoke.py::suite_cli_test`; `CMakeLists.txt` | Verified | `--executor`, `--mpi-impl`, `--wd`, and positional config work; unknown options rejected; CTest passes no obsolete flags. |
| REQ-INT-007 | Test, Demonstration | `test/smoke.py::data_cli_test` | Verified | All eleven canonical subcommands produce expected shapes, `--m2m` produces `nproc x nproc`, fixed seed is byte-identical, and invalid subcommands fail. |
| REQ-FUNC-001 | Test, Inspection | `test/smoke.py::test_collective_runs`; `src/*.cpp`; `baseline/csv/` | Verified | Each in-scope adapter invokes the intended MPI collective (inspection) and exits 0 with valid canonical CSV; `alltoallw` remains opt-in. |
| REQ-FUNC-002 | Test, Inspection | `test/smoke.py`; `test/iteration_mismatch.cpp`; `src/core/runner.hpp` | Verified | 5 untimed warm-up and 5 calibration iterations precede a broadcast fixed iteration count; all ranks recorded equal counts in CSV tests. |
| REQ-FUNC-003 | Test, Analysis | `test/unit_tests.cpp`; `src/core/stats.hpp` | Verified | Synthetic timestamp min/max/avg match arithmetic; empty stats are zero; one-pass local computation and one stats gather verified. |
| REQ-FUNC-004 | Test, Inspection | `test/smoke.py::test_input_errors`/`test_collective_runs`; `baseline/logs/` | Verified | All ranks/iterations present in output; unwritable path fails with diagnostic; single `MPI_Gatherv` and buffered CSV writer inspected. |
| REQ-FUNC-005 | Test, Demonstration | `test/smoke.py::suite_cli_test`; CTest suite fixtures | Verified | Directory/script/log/CSV creation, per-test `nproc` override, invalid config, failed benchmark subprocess, and `max_runtime` enforcement verified; sequential CTest 37/37. |
| REQ-FUNC-006 | Test, Analysis | `test/smoke.py::data_cli_test`; `test/data.py` | Verified | Same-seed runs byte-identical; one-to-many and m2m shapes correct; all generated values are non-negative integers. |
| REQ-FUNC-007 | Test, Demonstration | `test/smoke.py::plot_smoke_test`; `test/plot.py` | Verified | Valid canonical CSV renders a figure; missing file and wrong header fail with clear diagnostics. |
| REQ-PERF-001 | Inspection, Analysis | `src/core/runner.hpp`; `scripts/profile.sh`; `baseline/README.md` | Partial | Timed loop inspection confirms only collective + two `MPI_Wtime()` calls; profiling acceptance evidence not captured because `perf` is unavailable on the reference host. |
| REQ-PERF-002 | Inspection, Test | `src/core/runner.hpp`; `test/iteration_mismatch.cpp`; `test/smoke.py` | Verified | No control collective inside timed loop; N broadcast before timing; equal iteration counts checked and mismatch aborts. |
| REQ-PERF-003 | Test, Analysis | `test/overhead.py`; `baseline/overhead.txt`; `scripts/record_baseline.sh` | Verified | Probe `0.025699 µs/iteration` vs reference `3080.53 µs`; overhead `0.0008%` (`< 2%`); environment and procedure recorded. |
| REQ-PERF-004 | Inspection, Test, Analysis | `src/core/runner.hpp`; `src/core/stats.hpp`; `baseline/README.md` | Verified | Preallocated `2N` timestamps, single-pass stats, one `MPI_Gather`, one `MPI_Gatherv`, buffered `std::to_chars` CSV; linear `ranks x iterations` loops. |
| REQ-PERF-005 | Inspection | `src/` source audit | Verified | No threads, coroutines, or parallel algorithms in benchmark binaries; MPI process parallelism only. |
| REQ-REL-001 | Test, Inspection | `scripts/run_sanitizers.sh`; `test/unit_tests.cpp`; `baseline/README.md` | Verified | Unit tests (leak-enabled) and MPI smoke pass under ASan/UBSan; RAII `std::vector` ownership; no raw owning `new[]`/`delete`; runtime-library workaround documented. |
| REQ-REL-002 | Test, Inspection | `test/smoke.py::test_input_errors`, `suite_cli_test` | Verified | Negative tests cover missing/malformed inputs, wrong dimensions, negative values, one MPI rank, invalid options/dtype, unwritable output, and failed suite subprocess; clear diagnostics/nonzero exits, no hangs. |
| REQ-REL-003 | Test, Inspection | `test/iteration_mismatch.cpp`; `test/smoke.py::test_iteration_mismatch`; `src/core/runner.hpp` | Verified | Injected 5-vs-6 iteration mismatch reports diagnostic and aborts without hanging; setup errors use coordinated `MPI_Abort`. |
| REQ-OBS-001 | Test, Inspection | `test/smoke.py::test_collective_runs`; `baseline/logs/` | Verified | Verbose rank-0 per-rank table plus global summary matches CSV statistics; non-verbose runs print no result table. |
| REQ-INST-001 | Demonstration, Inspection | `README.md` Installation/Building; fresh Release configure/build; `test/requirements.txt` | Verified | Documented CMake preset/plain build and pinned venv dependency flow work on the reference host; README paths match repository. |
| REQ-BUILD-001 | Test, Inspection | `CMakeLists.txt`; fresh configure/build | Verified | Minimum 3.18.4, C++20, imported `MPI::MPI_CXX`, warnings for project targets, clean build emits all executables. |
| REQ-BUILD-002 | Inspection, Test | `CMakeLists.txt`; `CMakePresets.json`; `baseline/environment.txt` | Verified | Default Release (`-O3 -DNDEBUG`), optional native/LTO, Debug ASan/UBSan preset, baseline flags recorded. |
| REQ-BUILD-003 | Test, Inspection | `CMakeLists.txt`; sequential `ctest`; `baseline/README.md` | Verified | Function/loop registration with labels, supported CLI only, sequential warning and `RUN_SERIAL` lock, experimental `alltoallw` opt-in/labeled; 37/37 in-scope tests pass sequentially. |
| REQ-MAINT-001 | Inspection, Analysis | `src/core/`; `src/*.cpp`; `docs/design.md` DES-002/003 | Verified | Shared core owns parsing/loading/timing/stats/CSV; executables hold thin adapters; compile-time `MpiDatatype<T>` dispatch; no `std::any`. |
| REQ-MAINT-002 | Inspection | `README.md`; `docs/requirements.md`; `docs/design.md`; `TODO.md` | Verified | Documentation matches repository tree and behavior; links verified; revision history and verification evidence updated; `alltoallw` consistently experimental/out of v0.1. |
| REQ-REUSE-001 | Inspection, Analysis | `src/core/runner.hpp` `CollectiveAdapter`; `src/*.cpp` | Verified | Adapter concept requires `invoke()` and `message_count()`; collective-specific setup is isolated in adapters; runner/reporting unchanged for a new adapter. |
| REQ-PORT-001 | Test, Demonstration, Inspection | `baseline/environment.txt`; `test/suite.py`; `test/smoke.py` | Partial | OpenMPI 5.0.9 with local `mpirun` verified end-to-end (smoke, CTest, baseline); MPICH and Slurm `sbatch`/`srun` unavailable locally, so cross-implementation/Slurm execution remains unverified beyond script-generation inspection. |

## 5. Appendixes

### Appendix A — Implementation-Gap Disposition

The following gaps were identified in the v0.1 baseline and their disposition
after completing the `TODO.md` roadmap. All baseline gaps are resolved or
intentionally scoped out; remaining verification limitations follow the table.

| Baseline gap | Affected requirements | Disposition and evidence | Status |
|--------------|-----------------------|--------------------------|--------|
| Off-by-one latency loop (`for (int i = 0; i <= iter; ++i)`) in four collective files | REQ-REL-001, REQ-FUNC-003 | Replaced by shared `BenchmarkRunner` loop `for (i < iterations_)`; verified by unit/smoke tests, ASan/UBSan, and baseline iteration counts. | Resolved |
| Mismatched `delete` for arrays; double `sbuffer` allocation/leak in `allgatherv.cpp` | REQ-REL-001 | Adapters use RAII `std::vector` buffers/counts/displacements; no manual ownership remains; sanitizer and unit leak checks pass. | Resolved |
| Per-iteration control `MPI_Bcast` and barrier in `bcast.cpp` loop | REQ-PERF-001, REQ-PERF-002 | Warm-up/calibration derives fixed N; explicit N broadcast occurs before timing; timed loop contains only collective + timestamps; inspected and tested. | Resolved |
| No warm-up phase before recorded timings | REQ-FUNC-002 | Shared runner performs 5 untimed warm-up and 5 calibration iterations bounded by barriers; recorded in baseline logs. | Resolved |
| No harness-overhead probe or documented baseline | REQ-PERF-003, REQ-MAINT-002 | Added `harness_probe`/`test/overhead.py` and `scripts/record_baseline.sh`; `baseline/` records environment, probe, logs, and CSVs; overhead 0.0008% `< 2%`. | Resolved |
| `std::deque` timestamp storage and growth during runs | REQ-PERF-004 | Runner preallocates `std::vector<double>` of `2 * N` timestamps before timing. | Resolved |
| Separate `lat` vector, repeated scans, three stats gathers | REQ-PERF-004, REQ-FUNC-003 | `compute_local_stats` is single-pass; one contiguous `MPI_Gather` of 3 doubles per rank; unit tests cover synthetic stats. | Resolved |
| Serial rank-0 sends/receives, repeated file open/append, per-field stream formatting | REQ-FUNC-004, REQ-PERF-004 | One `MPI_Gatherv` transfers timestamps; rank 0 truncates/writes once using buffered `std::to_chars` formatting (8 decimals). | Resolved |
| `bcast.cpp` non-canonical `Rank,Iteration,Latency`, cumulative timings every 100 iterations, ignored `-m`, fixed `double` | REQ-INT-002, REQ-INT-003, REQ-INT-004, REQ-FUNC-002 | `bcast` uses shared CLI/runner/dtype dispatch, single-integer message file, and canonical per-iteration CSV; verified by smoke and fixture tests. | Resolved |
| Duplicated benchmark classes; raw `new[]`/destructors; `std::any` in `alltoallw.cpp` | REQ-MAINT-001, REQ-REUSE-001, REQ-REL-001 | Shared header-only core in `src/core/` with adapter concept and RAII storage; `MpiDatatype<T>` compile-time dispatch; `alltoallw` has a typed m2m adapter. | Resolved |
| CMake had no default build type/optimization flags and raw MPI variables | REQ-BUILD-001, REQ-BUILD-002 | Default Release `-O3 -DNDEBUG`, imported `MPI::MPI_CXX`, warnings/options, `CMakePresets.json` presets; verified by compile commands and fresh configure/build. | Resolved |
| CMake passed obsolete `--no-compress --no-plot` to `suite.py`; CTest included incomplete `alltoallw` | REQ-INT-006, REQ-BUILD-003 | Registration helper/loops with valid CLI and labels; `alltoallw` excluded unless `MPI_BENCHMARK_ENABLE_EXPERIMENTAL_TESTS=ON` and labeled `experimental`; sequential CTest 37/37. | Resolved |
| `data.py` CLI inconsistencies (`two-blocks` vs `two_blocks`, missing options, empty default savedir) | REQ-INT-007, REQ-FUNC-006 | All eleven subcommands canonical with shared `--m2m`/`--seed`/`--savedir` (default `.`); deterministic `<nproc>[-m2m]-<name>.csv`; verified by smoke. | Resolved |
| `suite.py` unused `--ask` option and output/error edge-case inconsistencies | REQ-INT-005, REQ-INT-006, REQ-FUNC-005 | `--ask` removed; Pydantic validation, per-test nproc override, `max_runtime` before/after each test, failed-subprocess reporting, logs/scripts/CSV verified by smoke. | Resolved |
| `README.md` stale tree/usage and missing `src/bcast.cpp`; non-existent notebook listed | REQ-MAINT-002 | Rewrote README with accurate layout, CLI/input contracts, measurement protocol, tooling, presets, tests, baseline, and limitations; docs reconciled. | Resolved |
| `alltoallw.cpp` incomplete/commented-out `MPI_Alltoallw` call and TODOs | Excluded from v0.1 scope; retained experimental | Implemented typed m2m adapter behind the shared core, but remains outside v0.1 acceptance; builds always, tests only via explicit experimental opt-in (`--include-experimental` / CMake option). | Intentionally excluded from v0.1 |

Remaining verification limitations:

1. **Profiling (REQ-PERF-001, TODO.md profile item):** `perf` is not installed on
   the reference host. `scripts/profile.sh` is provided and fails with a clear
   diagnostic when `perf` is missing. Source inspection confirms timed-region
   purity and the harness-overhead probe validates bookkeeping cost; no
   allocator/alignment changes were made without profiling evidence.
2. **MPICH and Slurm (REQ-PORT-001):** Only OpenMPI 5.0.9 with local `mpirun`
   was available locally. The MPICH/OpenMPI launcher fallback and Slurm `.slurm`
   script generation are implemented and inspected, but execution against
   MPICH and `sbatch`/`srun` remains unverified.
3. **Sanitizer runtime environment:** The reference host had no system
   `libasan`/`libubsan` packages in the default path; `scripts/run_sanitizers.sh`
   was run with `SANITIZER_RUNTIME_DIR` pointing at compatible runtime
   libraries. OpenMPI 5's optional binary patcher crashed under ASan during
   `MPI_Init`, so sanitizer runs set `OMPI_MCA_patcher='^overwrite'`.
   LeakSanitizer was enabled for `unit_tests`; MPI smoke runs use
   `detect_leaks=0` because OpenMPI/PMIx retain process-global allocations to
   exit while ASan/UBSan instrumentation remains active.

### Appendix B — Verification Environment Checklist

When executing verification, record at minimum:

- Compiler name/version and build type/flags (REQ-BUILD-002).
- CMake version and MPI implementation/version (REQ-BUILD-001, REQ-PORT-001).
- Host hardware, CPU/affinity configuration, and launcher command (`mpirun`/`srun`).
- Python version and installed package versions from `test/requirements.txt` (REQ-INST-001).
- Run date, random seeds, message distributions, and process counts.
- Whether sanitizers were enabled (REQ-REL-001).
- Whether benchmark tests were run sequentially (REQ-BUILD-003).

The reference verification capture is recorded in `baseline/environment.txt`
and summarized in `baseline/README.md`: AMD Ryzen 7 5800U (16 logical CPUs),
Fedora Linux 44, GCC 16.2.1, CMake 4.3.0, OpenMPI 5.0.9,
Python 3.9.24 with `pydantic==2.9.1`, `numpy==2.0.2`, `matplotlib==3.9.2`,
`pandas==2.2.3`, and `seaborn==0.13.2`; 4 ranks, timeout 1 s, `--dtype double`,
sequential execution, sanitizer run in Debug with ASan/UBSan enabled.
