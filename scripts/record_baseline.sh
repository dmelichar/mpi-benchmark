#!/usr/bin/env bash
# Build an optimized Release tree and record a reproducible baseline:
# environment metadata, harness-overhead probe, verbose logs, and canonical CSVs.
# Run measurements sequentially (do not parallelize benchmark executions).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT/build/release}"
OUT_DIR="${OUT_DIR:-$ROOT/baseline}"
PYTHON="${PYTHON:-python3}"
MPIRUN="${MPIRUN:-$(command -v mpirun || command -v mpiexec || true)}"
BUILD_JOBS="${BUILD_JOBS:-$(nproc 2>/dev/null || echo 2)}"
BASELINE_NPROC="${BASELINE_NPROC:-4}"
BASELINE_TIMEOUT="${BASELINE_TIMEOUT:-1}"
# 262,144 doubles per rank = 8 MiB total payload for 4 ranks.
BASELINE_ELEMENTS="${BASELINE_ELEMENTS:-262144}"
# 1,048,576 doubles = 8 MiB broadcast payload.
BASELINE_BCAST_ELEMENTS="${BASELINE_BCAST_ELEMENTS:-1048576}"

usage() {
  cat <<'EOF'
Usage: scripts/record_baseline.sh [options]

Options:
  --build-dir DIR   Release build directory (default: build/release)
  --out-dir DIR     Baseline output directory (default: baseline)
  --python PATH     Python interpreter (default: python3)
  --mpirun PATH     MPI launcher (default: mpirun or mpiexec)
  -h, --help        Show this help

Environment:
  BUILD_DIR, OUT_DIR, PYTHON, MPIRUN, BUILD_JOBS, BASELINE_NPROC,
  BASELINE_TIMEOUT, BASELINE_ELEMENTS, BASELINE_BCAST_ELEMENTS
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir)
      BUILD_DIR="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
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

if [[ -f "$BUILD_DIR/CMakeCache.txt" ]]; then
  build_type="$(sed -n 's/^CMAKE_BUILD_TYPE:STRING=//p' "$BUILD_DIR/CMakeCache.txt")"
  if [[ "$build_type" != "Release" && "$build_type" != "RelWithDebInfo" ]]; then
    echo "ERROR: baseline requires an optimized Release build; $BUILD_DIR has CMAKE_BUILD_TYPE=$build_type" >&2
    exit 1
  fi
else
  echo "==> Configuring Release build in $BUILD_DIR"
  cmake -S "$ROOT" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DPython3_EXECUTABLE="$PYTHON"
fi

echo "==> Building benchmark targets"
cmake --build "$BUILD_DIR" --parallel "$BUILD_JOBS"

for binary in scatterv gatherv allgatherv bcast harness_probe unit_tests; do
  if [[ ! -x "$BUILD_DIR/$binary" ]]; then
    echo "ERROR: missing built binary: $BUILD_DIR/$binary" >&2
    exit 1
  fi
done

mkdir -p "$OUT_DIR/logs" "$OUT_DIR/csv"

{
  echo "MPI Benchmark baseline environment"
  echo "Generated (UTC): $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  echo "Hostname: $(hostname)"
  echo "Kernel: $(uname -srvmo)"
  if [[ -f /etc/os-release ]]; then
    grep -E '^(PRETTY_NAME|VERSION_ID)=' /etc/os-release || true
  fi
  cpu_model="$(lscpu 2>/dev/null | sed -n 's/^Model name:[[:space:]]*//p' | head -n 1 || true)"
  if [[ -z "$cpu_model" ]]; then
    cpu_model="$(grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //' || true)"
  fi
  echo "CPU: ${cpu_model:-unknown}"
  echo "Logical CPUs: $(nproc 2>/dev/null || echo unknown)"
  compiler="$(sed -n 's/^CMAKE_CXX_COMPILER:FILEPATH=//p' "$BUILD_DIR/CMakeCache.txt" | head -n 1)"
  compiler="${compiler:-${CXX:-c++}}"
  echo "Compiler: $("$compiler" --version 2>&1 | head -n 1)"
  echo "CMake: $(cmake --version | head -n 1)"
  echo "MPI launcher: $(command -v "$MPIRUN")"
  "$MPIRUN" --version 2>&1 | head -n 3 | sed 's/^/MPI version: /' || true
  echo "Linked MPI (scatterv):"
  ldd "$BUILD_DIR/scatterv" 2>/dev/null | grep -i mpi | sed 's/^/  /' || true
  echo "Build directory: $BUILD_DIR"
  echo "Build type: $(sed -n 's/^CMAKE_BUILD_TYPE:STRING=//p' "$BUILD_DIR/CMakeCache.txt")"
  echo "C++ standard: 20"
  echo "Compiler flags (from compile_commands.json):"
  "$PYTHON" - "$BUILD_DIR/compile_commands.json" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
if path.exists():
    entries = json.loads(path.read_text(encoding="utf8"))
    for entry in entries:
        if entry.get("file", "").endswith("src/scatterv.cpp"):
            print("  " + entry.get("command", ""))
            break
PY
  echo "Python: $("$PYTHON" --version 2>&1)"
  echo "Python packages:"
  "$PYTHON" - <<'PY'
try:
    import pydantic
    print("  pydantic==" + pydantic.__version__)
except Exception as exc:
    print("  pydantic: unavailable (" + str(exc) + ")")
try:
    import numpy
    print("  numpy==" + numpy.__version__)
except Exception as exc:
    print("  numpy: unavailable (" + str(exc) + ")")
try:
    import matplotlib
    print("  matplotlib==" + matplotlib.__version__)
except Exception as exc:
    print("  matplotlib: unavailable (" + str(exc) + ")")
try:
    import pandas
    print("  pandas==" + pandas.__version__)
except Exception as exc:
    print("  pandas: unavailable (" + str(exc) + ")")
try:
    import seaborn
    print("  seaborn==" + seaborn.__version__)
except Exception as exc:
    print("  seaborn: unavailable (" + str(exc) + ")")
PY
  echo "Pinned requirements (test/requirements.txt):"
  sed 's/^/  /' "$ROOT/test/requirements.txt"
  echo "Git commit: $(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unavailable)"
  git -C "$ROOT" status --short 2>/dev/null | sed 's/^/Git status: /' || true
  if command -v perf >/dev/null 2>&1; then
    echo "perf: $(command -v perf)"
  else
    echo "perf: unavailable on PATH (profiling gap documented in baseline/README.md)"
  fi
  echo "Measurement settings: nproc=$BASELINE_NPROC timeout=${BASELINE_TIMEOUT}s"
  echo "Workload: equal distribution ${BASELINE_ELEMENTS} double elements/rank; bcast ${BASELINE_BCAST_ELEMENTS} double elements"
} > "$OUT_DIR/environment.txt"

echo "==> Running unit_tests"
"$BUILD_DIR/unit_tests" > "$OUT_DIR/logs/unit_tests.txt" 2>&1

echo "==> Running harness-overhead probe (sequential)"
"$PYTHON" "$ROOT/test/overhead.py" \
  --wd "$BUILD_DIR" \
  --mpirun "$MPIRUN" \
  --nproc "$BASELINE_NPROC" \
  --timeout "$BASELINE_TIMEOUT" \
  > "$OUT_DIR/overhead.txt"

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

"$PYTHON" "$ROOT/test/data.py" equal "$BASELINE_NPROC" "$BASELINE_ELEMENTS" --savedir "$tmpdir" >/dev/null
printf '%s\n' "$BASELINE_BCAST_ELEMENTS" > "$tmpdir/bcast.txt"
distribution="$tmpdir/${BASELINE_NPROC}-equal.csv"

run_case() {
  local name="$1"
  local binary="$2"
  local messages="$3"
  echo "==> Running $name ($binary)"
  "$MPIRUN" -np "$BASELINE_NPROC" "$BUILD_DIR/$binary" \
    --fmessages "$messages" \
    --foutput "$OUT_DIR/csv/${name}.csv" \
    --timeout "$BASELINE_TIMEOUT" \
    --dtype double \
    --verbose \
    > "$OUT_DIR/logs/${name}.log" 2>&1
}

run_case scatterv scatterv "$distribution"
run_case gatherv gatherv "$distribution"
run_case allgatherv allgatherv "$distribution"
run_case bcast bcast "$tmpdir/bcast.txt"

echo "Baseline written to $OUT_DIR"
