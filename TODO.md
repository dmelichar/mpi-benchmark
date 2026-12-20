# Optimization Roadmap

- [ ] **Fix off-by-one latency loop** (`i <= iter` → `i < iter`) in `src/scatterv.cpp:184`, `src/gatherv.cpp:180`, `src/allgatherv.cpp:190`, `src/alltoallw.cpp:259`  
  *Refs:* P Ch. 11 · H Ch. 2, 7
- [ ] **Fix mismatched array deletes** (`delete` → `delete[]`) in `src/scatterv.cpp:120-121`, `src/gatherv.cpp:116-117`, `src/allgatherv.cpp:127-128`  
  *Refs:* H Ch. 2, 7 · P Ch. 11
- [ ] **Fix buffer leak/double allocation** in `src/allgatherv.cpp:109-112`; keep `alltoallw` experimental and out of v0.1 scope (label/exclude it from default acceptance tests rather than completing it)  
  *Refs:* P Ch. 11
- [ ] **Add correctness/smoke tests** and run them under ASan/UBSan  
  *Refs:* P Ch. 2, 11
- [ ] **Record reproducible baseline**: pin compiler/MPI versions, use Release build, save CSVs and verbose stats  
  *Refs:* P Ch. 2 · H Ch. 3
- [ ] **Measure harness overhead** with an empty-work probe  
  *Refs:* P Ch. 2 (micro-benchmarking; "micro-benchmarks are lies")
- [ ] **Remove per-iteration control traffic** from measurement loops (`src/scatterv.cpp:150-156`, `src/gatherv.cpp:146-152`, `src/allgatherv.cpp:156-162`, `src/bcast.cpp:92-101`): use a fixed iteration count or check the clock every K iterations  
  *Refs:* P Ch. 2
- [ ] **Add a warm-up phase** before collecting timings  
  *Refs:* P Ch. 2 · H Ch. 3
- [ ] **Preallocate timestamp storage**: replace `std::deque<double> times` with a reserved `std::vector<double>` (or fixed-capacity buffer)  
  *Refs:* H Ch. 4, 7 · P Ch. 4
- [ ] **Compute statistics in one pass** instead of building `lat` and scanning it repeatedly  
  *Refs:* H Ch. 5 · P Ch. 12
- [ ] **Merge min/max/avg gathers** into one contiguous gather (e.g. `src/scatterv.cpp:197-199`)  
  *Refs:* P Ch. 9, 12
- [ ] **Optimize CSV output**: replace rank-0 serial `MPI_Send`/`MPI_Recv`, repeated open/append, and per-line stream formatting (`src/scatterv.cpp:265-318`) with one `MPI_Gatherv` and buffered formatting  
  *Refs:* H Ch. 7 · P Ch. 9
- [ ] **Hoist loop invariants** (MPI datatype, displacements, buffer pointers) out of the timed loop  
  *Refs:* P Ch. 10 · H Ch. 8
- [ ] **Align `bcast.cpp` with the canonical contract**: per-iteration timestamps in the canonical CSV schema, `--dtype` support, and defined message-size input, instead of cumulative timings every 100 iterations  
  *Refs:* P Ch. 12
- [ ] **Consolidate duplicated collective classes** into one shared templated harness  
  *Refs:* H Ch. 2, 7, 8 · P Ch. 12
- [ ] **Apply RAII / Rule of Zero**: replace raw `new[]` and manual destructors with `std::vector`/`std::unique_ptr`; replace `std::any` in `src/alltoallw.cpp` with typed dispatch  
  *Refs:* H Ch. 2, 4, 7, 9 · P Ch. 11
- [ ] **Improve `CMakeLists.txt`**: default Release build, `-O3`, optional `-march=native`/LTO, warnings, sanitizer Debug preset, imported MPI targets  
  *Refs:* P Ch. 10 · H Ch. 3
- [ ] **Profile with `perf`**; only pursue allocator/alignment changes if justified  
  *Refs:* P Ch. 2, 4 · H Ch. 3, 7
- [ ] **Simplify test registration**: replace 44 hand-written `add_test` calls with a loop/function and CTest labels
- [ ] **Fix CMake/CTest integration**: remove obsolete `--no-compress`/`--no-plot` flags unsupported by `suite.py`, and exclude or label experimental `alltoallw` cases
- [ ] **Fix `test/data.py` CLI inconsistencies**: `two-blocks` vs `two_blocks` subcommand name, missing `--savedir`/`--seed` on `decreasing`, and empty default `savedir` on `alternating`/`two_blocks`
- [ ] **Clean up `test/suite.py` CLI**: remove/implement the unused `--ask` flag and align options with `docs/requirements.md`
- [ ] **Never parallelize benchmark measurements** with `ctest -j`; contention invalidates latency results  
  *Refs:* P Ch. 2
- [ ] **Vectorize analysis only if slow** (NumPy/pandas in `test/plot.py` or CSV processing)  
  *Refs:* H Ch. 14 — analysis only
- [ ] **Do not add threads/coroutines/parallel algorithms to the timed loop**  
  *Refs:* H Ch. 11–14 · P Ch. 5–8
