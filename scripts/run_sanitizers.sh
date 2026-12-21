#!/usr/bin/env bash
# Configure, build, and run unit + smoke tests under AddressSanitizer and
# UndefinedBehaviorSanitizer. Run sequentially; never parallelize measurements.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build/debug-sanitizers}"
PYTHON="${PYTHON:-python3}"
MPIRUN="${MPIRUN:-$(command -v mpirun || command -v mpiexec || true)}"
BUILD_JOBS="${BUILD_JOBS:-$(nproc 2>/dev/null || echo 2)}"
INCLUDE_EXPERIMENTAL="${INCLUDE_EXPERIMENTAL:-0}"

usage() {
  cat <<'EOF'
Usage: scripts/run_sanitizers.sh [options]

Options:
  --build-dir DIR           Build directory (default: build/debug-sanitizers)
  --python PATH             Python interpreter used by smoke tests (default: python3)
  --mpirun PATH             MPI launcher (default: mpirun or mpiexec)
  --include-experimental    Also run the experimental alltoallw smoke check
  --runtime-dir DIR         Directory containing libasan/libubsan (or set
                            SANITIZER_RUNTIME_DIR)
  -h, --help                Show this help

Environment:
  BUILD_DIR, PYTHON, MPIRUN, SANITIZER_RUNTIME_DIR, BUILD_JOBS
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir)
      BUILD_DIR="$2"
      shift 2
      ;;
    --python)
      PYTHON="$2"
      shift 2
      ;;
    --mpirun)
      MPIRUN="$2"
      shift 2
      ;;
    --runtime-dir)
      SANITIZER_RUNTIME_DIR="$2"
      shift 2
      ;;
    --include-experimental)
      INCLUDE_EXPERIMENTAL=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$MPIRUN" ]]; then
  echo "ERROR: no MPI launcher found (set MPIRUN or --mpirun)" >&2
  exit 1
fi

# Resolve sanitizer runtime libraries. Some minimal systems compile with a
# toolchain whose libasan/libubsan runtime packages are not installed in the
# default loader path; allow an explicit directory override for that case.
runtime_dir="${SANITIZER_RUNTIME_DIR:-}"
if [[ -z "$runtime_dir" ]]; then
  cxx="${CXX:-c++}"
  asan_path="$("$cxx" -print-file-name=libasan.so 2>/dev/null || true)"
  ubsan_path="$("$cxx" -print-file-name=libubsan.so 2>/dev/null || true)"
  if [[ -f "$asan_path" && -f "$ubsan_path" ]]; then
    runtime_dir="$(cd "$(dirname "$asan_path")" && pwd)"
  fi
fi

if [[ -z "$runtime_dir" || ! -d "$runtime_dir" ]]; then
  echo "ERROR: could not locate libasan/libubsan runtime libraries." >&2
  echo "       Set SANITIZER_RUNTIME_DIR (or --runtime-dir) to a directory containing them." >&2
  exit 1
fi
if [[ ! -e "$runtime_dir/libasan.so" || ! -e "$runtime_dir/libubsan.so" ]]; then
  echo "ERROR: $runtime_dir must contain libasan.so and libubsan.so for linking." >&2
  exit 1
fi

linker_flags="-L$runtime_dir -Wl,-rpath,$runtime_dir"
experimental_cmake=OFF
smoke_args=(--wd "$BUILD_DIR" --mpirun "$MPIRUN" --python "$PYTHON")
if [[ "$INCLUDE_EXPERIMENTAL" == "1" ]]; then
  experimental_cmake=ON
  smoke_args+=(--include-experimental)
fi

echo "==> Configuring sanitizer build in $BUILD_DIR"
cmake -S "$ROOT" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Debug \
  -DMPI_BENCHMARK_SANITIZERS=ON \
  -DMPI_BENCHMARK_WARNINGS_AS_ERRORS=ON \
  -DMPI_BENCHMARK_ENABLE_EXPERIMENTAL_TESTS="$experimental_cmake" \
  -DPython3_EXECUTABLE="$PYTHON" \
  -DCMAKE_EXE_LINKER_FLAGS="$linker_flags"

echo "==> Building sanitizer targets"
cmake --build "$BUILD_DIR" --parallel "$BUILD_JOBS"

export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1"

# Open MPI 5's binary patcher rewrites mprotect() calls; under ASan its
# interceptor trampoline can crash during MPI_Init. Disabling the optional
# patcher component keeps sanitizer smoke runs working.
if [[ -z "${OMPI_MCA_patcher+x}" ]] && "$MPIRUN" --version 2>&1 | grep -q "Open MPI"; then
  ompi_major="$("$MPIRUN" --version 2>&1 | sed -n 's/.*Open MPI) \([0-9][0-9]*\)\..*/\1/p' | head -n 1)"
  if [[ "${ompi_major:-0}" -ge 5 ]]; then
    export OMPI_MCA_patcher='^overwrite'
  fi
fi

echo "==> Running unit_tests under ASan/LSan/UBSan"
ASAN_OPTIONS="detect_leaks=1:abort_on_error=1:halt_on_error=1" \
  "$BUILD_DIR/unit_tests"

# Open MPI/PMIx intentionally retain process-global allocations until exit;
# leak detection is validated by unit_tests, while MPI smoke runs focus on
# memory-safety and UB errors in the benchmark binaries.
echo "==> Running smoke tests under ASan/UBSan"
ASAN_OPTIONS="detect_leaks=0:abort_on_error=1:halt_on_error=1" \
  "$PYTHON" "$ROOT/test/smoke.py" "${smoke_args[@]}"

echo "Sanitizer verification passed."
