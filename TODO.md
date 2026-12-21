# Optimization Roadmap

Status: implemented and verified for the v0.1 scope as of 2026-12-21. Evidence
and detailed limitations are recorded in [`baseline/README.md`](baseline/README.md),
[`docs/requirements.md`](docs/requirements.md), and [`docs/design.md`](docs/design.md).
Release sequential CTest passes 37/37 tests; sanitizer verification passes; the
measured harness-overhead ratio is 0.0008% against a 2% threshold. Two items
have partial verification noted inline (`perf` unavailable on the reference
host; vectorization reviewed and not needed).

- [x] **Fix off-by-one latency loop** (`i <= iter` → `i < iter`) in `src/scatterv.cpp:184`, `src/gatherv.cpp:180`, `src/allgatherv.cpp:190`, `src/alltoallw.cpp:259`
  *Refs:* P Ch. 11 · H Ch. 2, 7
- [x] **Fix mismatched array deletes** (`delete` → `delete[]`) in `src/scatterv.cpp:120-121`, `src/gatherv.cpp:116-117`, `src/allgatherv.cpp:127-128` — replaced with RAII `std::vector` ownership in the shared core/adapters
  *Refs:* H Ch. 2, 7 · P Ch. 11
- [x] **Fix buffer leak/double allocation** in `src/allgatherv.cpp:109-112`; keep `alltoallw` experimental and out of v0.1 scope (label/exclude it from default acceptance tests rather than completing it) — fixed by shared RAII buffers; `alltoallw` marked experimental and excluded from default CTest/smoke runs (`MPI_BENCHMARK_ENABLE_EXPERIMENTAL_TESTS=ON` or `smoke.py --include-experimental` opts in)
  *Refs:* P Ch. 11
- [x] **Add correctness/smoke tests** and run them under ASan/UBSan — unit tests, `test/smoke.py`, `test/overhead.py`, `test/iteration_mismatch.cpp`, and `scripts/run_sanitizers.sh` added and passing
  *Refs:* P Ch. 2, 11
- [x] **Record reproducible baseline**: pin compiler/MPI versions, use Release build, save CSVs and verbose stats — recorded in `baseline/` via `scripts/record_baseline.sh`
  *Refs:* P Ch. 2 · H Ch. 3
- [x] **Measure harness overhead** with an empty-work probe — `harness_probe`/`test/overhead.py` measured 0.025699 µs/iteration versus a 3080.53 µs reference broadcast (0.0008%, below the 2% threshold)
  *Refs:* P Ch. 2 (micro-benchmarking; "micro-benchmarks are lies")
- [x] **Remove per-iteration control traffic** from measurement loops (`src/scatterv.cpp:150-156`, `src/gatherv.cpp:146-152`, `src/allgatherv.cpp:156-162`, `src/bcast.cpp:92-101`): use a fixed iteration count or check the clock every K iterations — warm-up/calibration derives a fixed count, explicitly broadcast before timing; no control collectives inside the timed loop
  *Refs:* P Ch. 2
- [x] **Add a warm-up phase** before collecting timings — 5 untimed warm-up iterations bounded by barriers in the shared runner
  *Refs:* P Ch. 2 · H Ch. 3
- [x] **Preallocate timestamp storage**: replace `std::deque<double> times` with a reserved `std::vector<double>` (or fixed-capacity buffer) — preallocated `std::vector<double>` sized to `2 * N` before the timed loop
  *Refs:* H Ch. 4, 7 · P Ch. 4
- [x] **Compute statistics in one pass** instead of building `lat` and scanning it repeatedly — `compute_local_stats` scans timestamp pairs once
  *Refs:* H Ch. 5 · P Ch. 12
- [x] **Merge min/max/avg gathers** into one contiguous gather (e.g. `src/scatterv.cpp:197-199`) — one `MPI_Gather` of three doubles per rank
  *Refs:* P Ch. 9, 12
- [x] **Optimize CSV output**: replace rank-0 serial `MPI_Send`/`MPI_Recv`, repeated open/append, and per-line stream formatting (`src/scatterv.cpp:265-318`) with one `MPI_Gatherv` and buffered formatting — single `MPI_Gatherv` transfer plus buffered `std::to_chars` CSV writing with one truncating open
  *Refs:* H Ch. 7 · P Ch. 9
- [x] **Hoist loop invariants** (MPI datatype, displacements, buffer pointers) out of the timed loop — adapters cache datatype, counts, displacements, and data pointers before timing
  *Refs:* P Ch. 10 · H Ch. 8
- [x] **Align `bcast.cpp` with the canonical contract**: per-iteration timestamps in the canonical CSV schema, `--dtype` support, and defined message-size input, instead of cumulative timings every 100 iterations — single-integer message file, shared CLI/dtype handling, and canonical per-iteration output implemented
  *Refs:* P Ch. 12
- [x] **Consolidate duplicated collective classes** into one shared templated harness — header-only core in `src/core/` (`BenchmarkRunner<Adapter>`, shared CLI/distribution/stats/reporting) with thin adapters in `src/*.cpp`
  *Refs:* H Ch. 2, 7, 8 · P Ch. 12
- [x] **Apply RAII / Rule of Zero**: replace raw `new[]` and manual destructors with `std::vector`/`std::unique_ptr`; replace `std::any` in `src/alltoallw.cpp` with typed dispatch — RAII containers and compile-time `MpiDatatype<T>` dispatch used throughout; no `std::any` or raw owning allocations remain
  *Refs:* H Ch. 2, 4, 7, 9 · P Ch. 11
- [x] **Improve `CMakeLists.txt`**: default Release build, `-O3`, optional `-march=native`/LTO, warnings, sanitizer Debug preset, imported MPI targets — Release default, `MPI::MPI_CXX`, options/presets in `CMakePresets.json`, warnings and ASan/UBSan preset added
  *Refs:* P Ch. 10 · H Ch. 3
- [x] **Profile with `perf`**; only pursue allocator/alignment changes if justified — **partial verification:** `scripts/profile.sh` is implemented and diagnostics are clear when `perf` is missing, but `perf` is not installed on the reference host so no profile was recorded; no allocator/alignment changes were made without evidence
  *Refs:* P Ch. 2, 4 · H Ch. 3, 7
- [x] **Simplify test registration**: replace 44 hand-written `add_test` calls with a loop/function and CTest labels — helper function + loops register 34 suite fixtures with `benchmark;latency;<collective>;<distribution>` labels, plus unit/smoke/overhead labels
- [x] **Fix CMake/CTest integration**: remove obsolete `--no-compress`/`--no-plot` flags unsupported by `suite.py`, and exclude or label experimental `alltoallw` cases — unsupported flags removed; `alltoallw` cases are opt-in via `MPI_BENCHMARK_ENABLE_EXPERIMENTAL_TESTS` and labeled `experimental`
- [x] **Fix `test/data.py` CLI inconsistencies**: `two-blocks` vs `two_blocks` subcommand name, missing `--savedir`/`--seed` on `decreasing`, and empty default `savedir` on `alternating`/`two_blocks` — all eleven subcommands use canonical names, accept `--m2m`/`--seed`/`--savedir` (default `.`), and produce deterministic `<nproc>[-m2m]-<name>.csv` output
- [x] **Clean up `test/suite.py` CLI**: remove/implement the unused `--ask` flag and align options with `docs/requirements.md` — `--ask` removed; CLI exposes `filename`, `--executor`, `--mpi-impl`, `--wd`; per-test `nproc`, `max_runtime` checks, and log/CSV handling verified
- [x] **Never parallelize benchmark measurements** with `ctest -j`; contention invalidates latency results — tests are `RUN_SERIAL` with a shared resource lock, and README/design/CMake output warn to run sequentially
  *Refs:* P Ch. 2
- [x] **Vectorize analysis only if slow** (NumPy/pandas in `test/plot.py` or CSV processing) — reviewed: analysis/post-processing is linear in `ranks x iterations` and not a measured bottleneck; no vectorization change required
  *Refs:* H Ch. 14 — analysis only
- [x] **Do not add threads/coroutines/parallel algorithms to the timed loop** — benchmark binaries remain single-threaded per rank; only MPI process parallelism is used
  *Refs:* H Ch. 11–14 · P Ch. 5–8
